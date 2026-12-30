import asyncio
import json
from typing import Annotated, Literal

from anyio import CancelScope
from fastapi import FastAPI, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import Field, ValidationError

from .audio import FORMATS, MAX_BYTES, OUTPUT_RATE, Format, VoiceError, decode
from .catalog import CATALOG
from .config import Config, Settings
from .engine import Engine
from .management import mount_library
from .native import pocket_voices
from .realtime import Session, Turn
from .vad import speech_only


class Speech(Settings):
    input: str = Field(max_length=4096)
    model: str | None = None
    voice: str = Field(default="default", max_length=128)
    speed: float = Field(1, ge=0.25, le=4)
    response_format: Format = "mp3"
    instructions: str | None = Field(None, max_length=4096)
    stream_format: Literal["audio"] = "audio"


async def read_audio(file: UploadFile):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise VoiceError("File exceeds 25 MiB", 413)
    return await asyncio.to_thread(decode, data)


class SocketOutput:
    def __init__(self, ws: WebSocket):
        self.ws = ws

    async def event(self, kind, **data):
        await self.ws.send_json({"type": kind, **data})

    async def play(self, pcm):
        # Pace playback so the client never needs a large uncancellable queue.
        size = OUTPUT_RATE * 2 // 50
        for i in range(0, len(pcm), size):
            await self.ws.send_bytes(pcm[i : i + size])
            await asyncio.sleep(0.020)

    async def clear(self):
        await self.event("interrupted")


def create_app(config: Config | None = None):
    app = FastAPI(title="Soulsteads Agent Voice")
    engine = app.state.engine = Engine(config or Config())

    mount_library(app, engine)

    @app.exception_handler(VoiceError)
    async def error(request: Request, exc: VoiceError):
        kind = "invalid_request_error" if exc.status < 500 else "server_error"
        return JSONResponse({"error": {"message": str(exc), "type": kind}}, status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def validation(request: Request, exc: RequestValidationError):
        first = exc.errors()[0]
        field = ".".join(map(str, first["loc"]))
        return await error(request, VoiceError(f"{field}: {first['msg']}"))

    @app.middleware("http")
    async def limit(request: Request, call_next):
        # This service is intended for trusted local clients, not cross-origin browsers.
        if request.method == "POST" and request.headers.get("origin") not in (
            None,
            str(request.base_url).rstrip("/"),
        ):
            return await error(request, VoiceError("Browser origins disabled", 403))
        size = request.headers.get("content-length")
        if size and (not size.isdecimal() or int(size) > MAX_BYTES + 65536):
            return await error(request, VoiceError("Request too large", 413))
        return await call_next(request)

    @app.get("/models", include_in_schema=False)
    @app.get("/v1/models")
    async def models():
        data = []
        for key, task in engine.models.items():
            item = {"id": key, "object": "model", "created": 0, "owned_by": "local", "task": task}
            bundle = CATALOG.get(key)
            if bundle and bundle.language_hints:
                item["language_hints"] = bundle.language_hints
            if key == "pocket-tts-int8":
                item["voices"] = sorted(pocket_voices(engine.config))
            data.append(item)
            for alias, target in engine.config.openai.models.items():
                if target == key:
                    data.append({**item, "id": alias, "alias_of": key})
        return {"object": "list", "data": data}

    @app.post("/audio/transcriptions", include_in_schema=False)
    @app.post("/v1/audio/transcriptions")
    async def transcriptions(
        file: UploadFile,
        model: Annotated[str | None, Form()] = None,
        language: Annotated[str | None, Form(max_length=32)] = None,
        prompt: Annotated[str | None, Form(max_length=4096)] = None,
        response_format: Annotated[Literal["text", "json"], Form()] = "json",
        temperature: Annotated[float | None, Form(ge=0, le=1)] = None,
        stream: Annotated[bool, Form()] = False,
        vad_filter: Annotated[bool, Form()] = False,
    ):
        if stream:
            raise VoiceError("Streaming transcription is not supported on this route")
        model = engine.resolve(model, "stt")
        pcm = await read_audio(file)
        if vad_filter:
            pcm = await asyncio.to_thread(speech_only, pcm, engine.config.vad)
        text = await engine.transcribe(model, pcm, language, prompt, temperature) if pcm else ""
        return PlainTextResponse(text) if response_format == "text" else {"text": text}

    @app.post("/audio/speech", include_in_schema=False)
    @app.post("/v1/audio/speech")
    async def speech(body: Speech):
        data = await engine.speech(
            engine.resolve(body.model, "tts"),
            body.input,
            body.voice,
            body.speed,
            body.response_format,
            body.instructions,
        )
        return Response(data, media_type=FORMATS[body.response_format][2])

    @app.post("/v1/voice/turns")
    async def voice_turn(
        file: UploadFile,
        agent: Annotated[str, Form()],
        stt_model: Annotated[str | None, Form()] = None,
        tts_model: Annotated[str | None, Form()] = None,
        voice: Annotated[str, Form(min_length=1, max_length=128)] = "default",
        language: Annotated[str | None, Form(max_length=32)] = None,
        response_format: Annotated[Format, Form()] = "wav",
    ):
        try:
            turn = Turn(
                agent=agent,
                stt_model=stt_model,
                tts_model=tts_model,
                voice=voice,
                language=language,
            )
        except ValidationError as exc:
            raise VoiceError("Invalid turn settings") from exc
        conversation = turn.connect(engine)
        try:
            transcript = await engine.transcribe(
                turn.stt_model, await read_audio(file), turn.language
            )
            reply = await conversation.ask(transcript)
            audio = await engine.speech(
                turn.tts_model, reply, turn.voice, turn.speed, response_format
            )
            return Response(audio, media_type=FORMATS[response_format][2])
        finally:
            await conversation.close()

    @app.websocket("/v1/voice/realtime")
    async def realtime(ws: WebSocket):
        if ws.headers.get("origin") not in (
            None,
            str(ws.base_url).rstrip("/").replace("ws", "http", 1),
        ):
            await ws.close(code=1008)
            return
        await ws.accept()
        output = SocketOutput(ws)
        session = None
        try:
            turn = Turn.model_validate_json(await asyncio.wait_for(ws.receive_text(), 10))
            session = Session(engine, turn, output)
            await output.event("ready", input_rate=16000, output_rate=OUTPUT_RATE)
            while True:
                packet = await ws.receive()
                if packet["type"] == "websocket.disconnect":
                    break
                if (pcm := packet.get("bytes")) is not None:
                    if len(pcm) > 32000 or len(pcm) % 2:
                        raise VoiceError("Expected up to one second of PCM16")
                    await session.feed(pcm)
                elif json.loads(packet["text"]) == {"type": "interrupt"}:
                    await session.interrupt()
                else:
                    raise VoiceError("Invalid control message")
        except WebSocketDisconnect:
            pass
        except (TimeoutError, ValidationError, ValueError, KeyError, VoiceError) as exc:
            await output.event(
                "error", message=str(exc) if isinstance(exc, VoiceError) else "Invalid session"
            )
            await ws.close(code=1008)
        finally:
            if session:
                with CancelScope(shield=True):
                    await session.close()

    return app

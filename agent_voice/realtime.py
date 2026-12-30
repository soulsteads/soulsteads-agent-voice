import asyncio
import logging
import re
import textwrap
from typing import Protocol

from pydantic import Field

from .agents import Conversation
from .audio import VoiceError
from .config import Settings
from .engine import Engine
from .vad import Detector


class Turn(Settings):
    agent: str
    stt_model: str | None = None
    tts_model: str | None = None
    language: str | None = Field(None, max_length=32)
    voice: str = Field("default", max_length=128)
    speed: float = Field(1, ge=0.25, le=4)

    def connect(self, engine: Engine):
        self.stt_model = engine.resolve(self.stt_model, "stt")
        self.tts_model = engine.resolve(self.tts_model, "tts")
        if self.agent not in engine.config.agents:
            raise VoiceError("Unknown agent", 404)
        return Conversation(engine.config.agents[self.agent])


class Output(Protocol):
    async def event(self, kind: str, **data): ...
    async def play(self, pcm: bytes): ...
    async def clear(self): ...


class Session:
    def __init__(self, engine: Engine, turn: Turn, output: Output):
        self.engine = engine
        self.turn = turn
        self.output = output
        self.agent = turn.connect(engine)
        self.detector = Detector(engine.config.vad)
        self.current = None
        self.tasks = set()

    async def interrupt(self):
        if self.current and not self.current.done():
            self.current.cancel()
            self.current = None
            # Keep receiving mic frames while the prior agent is shutting down.
            await self.output.clear()

    async def feed(self, pcm: bytes):
        for kind, audio in self.detector.feed(pcm):
            if kind == "speech_started":
                await self.interrupt()
            await self.output.event(kind)
            if audio:
                self.current = asyncio.create_task(self.respond(audio))
                self.tasks.add(self.current)
                self.current.add_done_callback(self.tasks.discard)

    async def respond(self, pcm: bytes):
        try:
            text = await self.engine.transcribe(self.turn.stt_model, pcm, self.turn.language)
            await self.output.event("transcript", text=text)
            if text:
                reply = await self.agent.ask(text)
                await self.output.event("reply", text=reply)
                # Bound wasted synthesis on interruption and start playback promptly.
                for sentence in re.split(r"(?<=[.!?])\s+", reply):
                    for part in textwrap.wrap(sentence, 240):
                        audio = await self.engine.speech(
                            self.turn.tts_model, part, self.turn.voice, self.turn.speed, "pcm"
                        )
                        await self.output.play(audio)
            await self.output.event("done")
        except VoiceError as exc:
            await self.output.event("error", message=str(exc))
        except Exception:
            logging.getLogger(__name__).exception("Real-time turn failed")
            await self.output.event("error", message="Turn failed")

    async def close(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.agent.close()

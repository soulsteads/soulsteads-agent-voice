import asyncio
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from agent_voice.agents import Conversation
from agent_voice.api import create_app
from agent_voice.audio import FORMATS, decode, encode
from agent_voice.catalog import CATALOG
from agent_voice.config import A2A, Config
from agent_voice.vad import Detector


def signal():
    t = np.arange(16000) / 16000
    return (np.sin(2 * np.pi * t * 220) * 10000).astype("<i2").tobytes()


@pytest.fixture
def service(tmp_path):
    for name in ("whisper-tiny.en", "piper"):
        (tmp_path / CATALOG[name].directory).mkdir()
    echo = Path(__file__).with_name("echo_agent.py")
    config = Config(
        model_dir=tmp_path,
        agents={"echo": {"protocol": "acp", "command": [sys.executable, str(echo)]}},
    )
    app = create_app(config)
    engine = app.state.engine
    engine.local["whisper-tiny.en"].transcribe = lambda data, *args: "Hi"
    engine.local["piper"].speak = lambda text, *args: (signal(), 16000)
    return app


@pytest.mark.parametrize("fmt", FORMATS)
def test_audio(service, fmt):
    with TestClient(service) as client:
        r = client.post(
            "/v1/audio/speech",
            json={"model": "piper", "input": "Hi", "voice": "0", "response_format": fmt},
        )
        assert r.status_code == 200
        assert r.headers["content-type"] == FORMATS[fmt][2]
        if fmt == "pcm":
            assert abs(len(r.content) - 48000) < 100
        else:
            assert len(decode(r.content)) >= 31000


def test_stt(service):
    with TestClient(service) as client:
        assert len(client.get("/v1/models").json()["data"]) == 2
        files = {"file": ("voice.wav", encode(signal(), 16000, "wav"))}
        url = "/v1/audio/transcriptions"
        fields = {"model": "whisper-tiny.en"}
        assert client.post(url, data=fields, files=files).json() == {"text": "Hi"}
        assert (
            client.post(url, data={**fields, "response_format": "text"}, files=files).text == "Hi"
        )
        silent = {"file": ("silent.wav", encode(bytes(32000), 16000, "wav"))}
        assert client.post(url, data={**fields, "vad_filter": "true"}, files=silent).json() == {
            "text": ""
        }
        assert client.post(url, data=fields, files={"file": ("x", b"not audio")}).status_code == 400


@pytest.mark.parametrize(
    "fields,status",
    [
        ({"model": "other"}, 404),
        ({"model": "whisper-tiny.en"}, 400),
        ({"speed": 5}, 400),
        ({"response_format": "png"}, 400),
        ({"input": " "}, 400),
    ],
)
def test_bad_requests(service, fields, status):
    with TestClient(service) as client:
        r = client.post("/v1/audio/speech", json={"model": "piper", "input": "Hi", **fields})
        assert r.status_code == status
        assert "message" in r.json()["error"]


TURN = {"agent": "echo", "stt_model": "whisper-tiny.en", "tts_model": "piper"}


def test_acp_turn(service):
    spoken = []

    def speak(text, *args):
        spoken.append(text)
        return signal(), 16000

    service.state.engine.local["piper"].speak = speak
    with TestClient(service) as client:
        r = client.post(
            "/v1/voice/turns",
            data=TURN,
            files={"file": ("mic.wav", encode(signal(), 16000, "wav"))},
        )
        assert r.content.startswith(b"RIFF")
        assert spoken == ["You said Hi"]


@pytest.mark.parametrize("version", ["1.0", "0.3"])
def test_a2a(monkeypatch, version):
    calls = []

    async def post(self, url, json, headers):
        calls.append(json)
        assert json["method"] == ("SendMessage" if version == "1.0" else "message/send")
        assert json["params"]["message"]["parts"][0]["text"] == "Hi"
        if len(calls) > 1:
            assert json["params"]["message"]["contextId"] == "ctx"
        task = {"contextId": "ctx", "artifacts": [{"parts": [{"text": "Hello"}]}]}
        result = {"task": task} if version == "1.0" else task
        return httpx.Response(
            200, request=httpx.Request("POST", url), json={"id": json["id"], "result": result}
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)

    async def run():
        agent = Conversation(A2A(protocol="a2a", url="http://localhost", version=version))
        for _ in range(2):
            assert await agent.ask("Hi") == "Hello"

    asyncio.run(run())


def test_interruption(service):
    # Use real WebRTC VAD, ACP subprocess, and a long enough output to interrupt.
    with TestClient(service) as client, client.websocket_connect("/v1/voice/realtime") as ws:
        ws.send_json(TURN)
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(signal())
        ws.send_bytes(bytes(32000))
        for kind in ["speech_started", "speech_stopped", "transcript", "reply"]:
            assert ws.receive_json()["type"] == kind
        assert ws.receive_bytes()
        ws.send_bytes(signal())
        for _ in range(51):
            packet = ws.receive()
            if packet.get("text"):
                assert "interrupted" in packet["text"]
                break
        else:
            pytest.fail("did not clear playback")
        assert ws.receive_json()["type"] == "speech_started"


def test_vad_split_frames():
    vad = Detector(Config().vad)
    audio = signal() + bytes(32000)
    events = [event for i in range(0, len(audio), 130) for event in vad.feed(audio[i : i + 130])]
    assert [e[0] for e in events] == ["speech_started", "speech_stopped"]
    assert events[-1][1].startswith(signal()[:640])


def test_nemotron(monkeypatch):
    from agent_voice.engine import Engine

    engine = Engine(
        Config(
            servers={
                "nemotron": {
                    "api": "nemotron",
                    "model": "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
                    "task": "stt",
                    "base_url": "http://localhost:8111/v1",
                }
            }
        )
    )

    async def post(self, url, json, headers):
        assert url == "http://localhost:8111/v1/chat/completions"
        part = json["messages"][0]["content"][1]
        assert part["audio_url"]["url"].startswith("data:audio/wav;base64,UklG")
        assert not json["chat_template_kwargs"]["enable_thinking"]
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": "heard"}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    assert asyncio.run(engine.transcribe("nemotron", signal())) == "heard"


def test_livekit_queue():
    rtc = pytest.importorskip("livekit.rtc")
    from agent_voice.room import RoomOutput

    async def run():
        source = rtc.AudioSource(24000, 1, queue_size_ms=100)
        out = RoomOutput(source)
        try:
            playback = asyncio.create_task(out.play(signal() * 4))
            await asyncio.sleep(0.08)
            assert not playback.done()
            playback.cancel()
            await out.clear()
            await asyncio.gather(playback, return_exceptions=True)
            assert source.queued_duration == 0
        finally:
            await source.aclose()

    asyncio.run(run())


def test_example_configs():
    from agent_voice.engine import Engine

    for path in Path("examples").glob("*.toml"):
        Engine(Config.read(path))


def test_compatible_server(monkeypatch):
    from agent_voice.engine import Engine

    base = "http://127.0.0.1:8766/v1"
    engine = Engine(
        Config(
            servers={
                "rust-asr": {"model": "moonshine-tiny", "task": "stt", "base_url": base},
                "rust-tts": {"model": "piper", "task": "tts", "base_url": base},
            }
        )
    )

    async def post(self, url, headers, **options):
        request = httpx.Request("POST", url)
        if url.endswith("transcriptions"):
            assert options["files"]["file"][1].startswith(b"RIFF")
            return httpx.Response(200, request=request, json={"text": "heard"})
        assert options["json"]["model"] == "piper"
        return httpx.Response(200, request=request, content=encode(signal(), 16000, "wav"))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    assert asyncio.run(engine.transcribe("rust-asr", signal())) == "heard"
    assert asyncio.run(engine.speech("rust-tts", "Hi", "0", 1, "wav")).startswith(b"RIFF")


def test_optional_synthesizers(tmp_path):
    from types import SimpleNamespace

    from agent_voice.engine import Engine

    engine = Engine(
        Config(
            model_dir=tmp_path,
            neutts=True,
            qwen_tts={"custom": {"model": "custom-voice"}},
            mlx={"mini": {"task": "tts", "model": "tts", "options": {"voice": "demo"}}},
        )
    )
    audio = np.ones(24000, dtype=np.float32)
    engine.local["custom"].model = SimpleNamespace(
        generate_custom_voice=lambda **kwargs: ([audio], 24000)
    )
    engine.local["neutts-mini-1"].model = SimpleNamespace(
        infer=lambda text, speaker: audio, sample_rate=24000
    )
    engine.local["mini"].model = SimpleNamespace(
        generate=lambda text, voice, speed: [SimpleNamespace(audio=audio, sample_rate=24000)]
    )
    for name in ("custom", "mini", "neutts-mini-1"):
        assert len(asyncio.run(engine.speech(name, "Hello", "demo", 1, "pcm"))) == 48000


def test_catalog_install(tmp_path, monkeypatch):
    import hashlib
    import io
    import tarfile

    from agent_voice import catalog

    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:bz2") as f:
        item = tarfile.TarInfo("bundle/tokens.txt")
        item.size = 2
        f.addfile(item, io.BytesIO(b"ok"))
    monkeypatch.setattr(catalog, "urlopen", lambda *a, **kw: io.BytesIO(data.getvalue()))
    with pytest.raises(ValueError, match="Checksum"):
        catalog.Bundle("stt", "bundle", "invalid").install(tmp_path)
    assert not (tmp_path / "bundle").exists()
    catalog.Bundle("stt", "bundle", hashlib.sha256(data.getvalue()).hexdigest()).install(tmp_path)
    assert (tmp_path / "bundle/tokens.txt").read_bytes() == b"ok"


def test_cancel_inflight_reply(service):
    from unittest.mock import AsyncMock

    from agent_voice.realtime import Session, Turn

    async def run():
        output = AsyncMock()
        session = Session(service.state.engine, Turn(**TURN), output)
        started = asyncio.Event()

        async def ask(text):
            started.set()
            await asyncio.Future()

        session.agent.ask = ask
        await session.feed(signal() + bytes(32000))
        await asyncio.wait_for(started.wait(), 5)
        task = session.current
        await session.feed(signal())
        await session.close()
        assert task.cancelled()
        output.clear.assert_awaited_once()
        output.play.assert_not_awaited()

    asyncio.run(run())


def test_room_subscription(service, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    rtc = pytest.importorskip("livekit.rtc")
    from agent_voice.realtime import Turn
    from agent_voice.room import MIC, join

    events = {}
    chosen = SimpleNamespace(source=MIC, set_subscribed=Mock())
    other = SimpleNamespace(source=MIC, set_subscribed=Mock())
    share = SimpleNamespace(source=rtc.TrackSource.SOURCE_SCREENSHARE_AUDIO, set_subscribed=Mock())
    participants = {
        "alice": SimpleNamespace(
            identity="alice", track_publications={"in": chosen, "share": share}
        ),
        "bob": SimpleNamespace(identity="bob", track_publications={"in": other}),
    }
    room = SimpleNamespace(
        remote_participants=participants,
        local_participant=SimpleNamespace(publish_track=AsyncMock()),
        disconnect=AsyncMock(),
    )
    room.on = lambda key: lambda fn: events.setdefault(key, fn)

    async def connect(url, token, options):
        assert not options.auto_subscribe
        asyncio.get_running_loop().call_soon(events["disconnected"])

    room.connect = connect
    monkeypatch.setattr(rtc, "Room", lambda: room)
    asyncio.run(join(service.state.engine, Turn(**TURN), "alice", "ws://localhost", "test"))
    chosen.set_subscribed.assert_called_once_with(True)
    other.set_subscribed.assert_not_called()
    share.set_subscribed.assert_not_called()
    room.local_participant.publish_track.assert_awaited_once()
    room.disconnect.assert_awaited_once()

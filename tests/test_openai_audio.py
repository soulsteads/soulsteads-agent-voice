"""Exercise OpenAI clients and upstream URLs without contacting paid APIs."""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI
from pydantic import ValidationError

from agent_voice.api import create_app
from agent_voice.audio import encode
from agent_voice.catalog import CATALOG
from agent_voice.config import Config, Server


@pytest.mark.parametrize("prefix", ["", "/v1"])
def test_sdk_can_use_local_aliases(prefix, tmp_path):
    config = Config.read(Path("examples/openai-local.toml"))
    config.model_dir = tmp_path
    for key in config.openai.models.values():
        (tmp_path / CATALOG[key].directory).mkdir()
    app = create_app(config)

    def speak(text, voice, speed):
        assert (text, voice, speed) == ("Hello", "0", 1)
        return bytes(32000), 16000

    def transcribe(pcm, language, prompt):
        assert pcm and language == "en" and prompt is None
        return "Hello"

    app.state.engine.local["piper-en-gb"].speak = speak
    app.state.engine.local["whisper-base"].transcribe = transcribe
    with TestClient(app) as transport:
        client = OpenAI(
            base_url="http://testserver" + prefix,
            api_key="local",
            http_client=transport,
            max_retries=0,
        )
        models = {m.id: m for m in client.models.list()}
        assert models["whisper-1"].alias_of == "whisper-base"
        assert models["tts-1"].alias_of == "piper-en-gb"
        wav = client.audio.speech.create(
            model="tts-1", voice="alloy", input="Hello", response_format="wav"
        ).content
        assert wav.startswith(b"RIFF")
        result = client.audio.transcriptions.create(
            model="whisper-1", file=("sound.wav", wav), language="en", temperature=0
        )
        assert result.text == "Hello"


@pytest.mark.parametrize(
    "key, address, expected",
    [
        ("base_url", "https://api.openai.com", "https://api.openai.com/v1/audio/speech"),
        ("base_url", "http://localhost:9000/v1/", "http://localhost:9000/v1/audio/speech"),
        (
            "base_url",
            "http://localhost:9000/proxy/v1/audio/speech/",
            "http://localhost:9000/proxy/v1/audio/speech",
        ),
        ("url", "http://localhost:9000/audio/speech", "http://localhost:9000/audio/speech"),
        ("url", "https://api.openai.com/v1/audio/speech", "https://api.openai.com/v1/audio/speech"),
    ],
)
def test_resolve_server_url(key, address, expected):
    assert Server(task="tts", model="demo", **{key: address}).endpoint == expected


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"url": "https://example.org/v1"},
        {"url": "https://example.org/v1/audio/transcriptions"},
        {"base_url": "https://example.org/v1/chat/completions"},
        {"base_url": "https://example.org/v1", "url": "https://example.org/v1/audio/speech"},
        {"base_url": "https://example.org/v1?key=secret"},
        {"base_url": "https://name:password@example.org/v1"},
    ],
)
def test_reject_ambiguous_or_mismatched_url(fields):
    with pytest.raises(ValidationError):
        Server(task="tts", model="demo", **fields)


def test_upstream_requests_use_only_configured_endpoints(tmp_path, monkeypatch):
    config = Config.read(Path("examples/openai.toml"))
    config.model_dir = tmp_path
    monkeypatch.setenv("OPENAI_API_KEY", "test-value")
    calls = []
    wav = encode(bytes(32000), 16000, "wav", 16000)

    async def post(self, url, headers, **options):
        assert headers == {"Authorization": "Bearer test-value"}
        calls.append(url)
        req = httpx.Request("POST", url)
        if url.endswith("/transcriptions"):
            assert options["files"]["file"][1].startswith(b"RIFF")
            assert options["data"] == {
                "model": "gpt-4o-mini-transcribe",
                "language": "it",
                "prompt": "Ciao",
                "temperature": "0.2",
                "response_format": "json",
            }
            return httpx.Response(200, request=req, json={"text": "Ciao!"})
        assert options["json"] == {
            "model": "gpt-4o-mini-tts",
            "input": "Ciao!",
            "voice": "alloy",
            "response_format": "wav",
            "speed": 1.25,
            "instructions": "Speak softly",
        }
        return httpx.Response(200, request=req, content=wav)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with TestClient(create_app(config)) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("speech.wav", wav)},
            data={
                "model": "gpt-4o-mini-transcribe",
                "language": "it",
                "prompt": "Ciao",
                "temperature": "0.2",
                "response_format": "text",
            },
        )
        assert response.text == "Ciao!"
        fields = {
            "model": "gpt-4o-mini-tts",
            "input": "Ciao!",
            "instructions": "Speak softly",
            "speed": 1.25,
            "response_format": "wav",
            "stream_format": "audio",
        }
        assert client.post("/v1/audio/speech", json=fields).content.startswith(b"RIFF")
        assert (
            client.post(
                "/v1/audio/speech", json={**fields, "url": "https://example.org"}
            ).status_code
            == 400
        )
        assert calls == [
            "https://api.openai.com/v1/audio/transcriptions",
            "https://api.openai.com/v1/audio/speech",
        ]
        monkeypatch.delenv("OPENAI_API_KEY")
        assert client.post("/v1/audio/speech", json=fields).status_code == 503
        assert len(calls) == 2


def test_no_implicit_redirect_or_alias_shadowing(tmp_path):
    with pytest.raises(ValueError, match="unique alias"):
        create_app(Config(model_dir=tmp_path, openai={"models": {"piper": "kokoro"}}))
    config = Config(model_dir=tmp_path, openai={"models": {"whisper-1": "whisper-base"}})
    with TestClient(create_app(config)) as client:
        assert not client.get("/models").json()["data"]
        assert (
            client.post("/audio/speech", json={"input": "Hello", "model": "tts-1"}).status_code
            == 404
        )


def test_upstream_error_is_redacted(monkeypatch, tmp_path):
    async def post(self, url, **kwargs):
        return httpx.Response(
            429, request=httpx.Request("POST", url), text="private request details"
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    config = Config(
        model_dir=tmp_path,
        servers={
            "remote": {
                "task": "tts",
                "model": "demo",
                "url": "http://localhost:9001/v1/audio/speech",
            }
        },
    )
    with TestClient(create_app(config)) as client:
        response = client.post("/v1/audio/speech", json={"model": "remote", "input": "Test"})
        assert response.status_code == 429 and "private" not in response.text

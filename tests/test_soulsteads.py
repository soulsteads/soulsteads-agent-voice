import asyncio
import json
import sys
from pathlib import Path

import pytest

from agent_voice.agents import Conversation
from agent_voice.audio import VoiceError
from agent_voice.catalog import CATALOG
from agent_voice.cli import main
from agent_voice.config import ACP, Config
from agent_voice.engine import Engine
from agent_voice.router import router_config


def test_router_config_uses_saved_pair_without_reading_credentials(tmp_path, monkeypatch, capsys):
    for name in ("moonshine-tiny", "piper", "whisper-tiny.en"):
        (tmp_path / CATALOG[name].directory).mkdir()
    engine = Engine(Config(model_dir=tmp_path))
    engine.activate("whisper-tiny.en")
    config = tmp_path / "voice.toml"
    config.write_text(f"model_dir = {json.dumps(str(tmp_path))}")
    key = tmp_path / "client.key"
    monkeypatch.setattr(
        sys,
        "argv",
        ["agent-voice", "--config", str(config), "router-config", "--key-file", str(key)],
    )
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["bind"] == "127.0.0.1"
    assert result["credentials"][0]["key_file"] == str(key)
    assert not key.exists()
    assert result["credentials"][0]["aliases"] == ["local-tts", "local-stt"]
    assert result["credentials"][0]["allowed_routes"] == ["tts-local", "stt-local"]
    assert [route["model"] for route in result["routes"]] == ["piper", "whisper-tiny.en"]
    assert all(route["base_url"] == "http://127.0.0.1:8765/v1" for route in result["routes"])
    assert result["aliases"]["local-stt"]["endpoint"] == "transcriptions"
    assert result["aliases"]["local-tts"]["endpoint"] == "speech"


def test_router_rejects_upstream_defaults_and_bad_listener(tmp_path):
    engine = Engine(
        Config(
            model_dir=tmp_path,
            servers={
                "forward": {
                    "task": "tts",
                    "base_url": "http://localhost:14821/v1",
                    "model": "local-tts",
                }
            },
        )
    )
    engine.activate("forward")
    with pytest.raises(ValueError, match="local TTS"):
        router_config(engine, tmp_path / "client.key", 14821, 8765)
    with pytest.raises(ValueError, match="different"):
        router_config(engine, tmp_path / "client.key", 8765, 8765)
    with pytest.raises(ValueError, match="absolute"):
        router_config(engine, Path("relative"), 14821, 8765)


def test_acp_environment_is_explicit(monkeypatch, tmp_path):
    source = Path(__file__).with_name("echo_agent.py").read_text()
    peer = tmp_path / "peer.py"
    peer.write_text(
        'import os\nassert os.getenv("HARNESS_BASE_URL") == "fixture"\nassert "UNRELATED_ENV" not in os.environ\n'
        + source
    )
    spec = ACP(protocol="acp", command=[sys.executable, str(peer)], pass_env=["HARNESS_BASE_URL"])
    monkeypatch.delenv("HARNESS_BASE_URL", raising=False)
    with pytest.raises(VoiceError, match="Missing configured ACP"):
        asyncio.run(Conversation(spec).ask("test"))
    monkeypatch.setenv("HARNESS_BASE_URL", "fixture")
    monkeypatch.setenv("UNRELATED_ENV", "private")

    async def talk():
        conversation = Conversation(spec)
        try:
            assert await conversation.ask("test") == "You said test"
        finally:
            await conversation.close()

    asyncio.run(talk())

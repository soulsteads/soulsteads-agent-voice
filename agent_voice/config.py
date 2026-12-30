import os
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from .audio import VoiceError


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_min_length=1)


class ACP(Settings):
    protocol: Literal["acp"]
    command: list[str] = Field(min_length=1)
    cwd: Path = Path.cwd()


class A2A(Settings):
    protocol: Literal["a2a"]
    url: HttpUrl
    version: Literal["1.0", "0.3"] = "1.0"
    token_env: str | None = None


class Model(Settings):
    task: Literal["stt", "tts"]
    model: str


class Mlx(Model):
    options: dict = {}


class Server(Model):
    api: Literal["audio", "nemotron"] = "audio"
    base_url: HttpUrl
    token_env: str | None = None


class QwenTTS(Settings):
    task: Literal["tts"] = "tts"
    model: str
    device: str = "cuda:0"
    speaker: str = "Vivian"


class Whisper(Settings):
    model: str
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    compute_type: str = "int8"


class VadSettings(Settings):
    mode: int = Field(2, ge=0, le=3)
    onset_ms: int = Field(100, ge=20, le=500, multiple_of=20)
    silence_ms: int = Field(500, ge=100, le=3000, multiple_of=20)


class Config(Settings):
    model_dir: Path = Path.home() / ".cache" / "agent-voice"
    provider: Literal["cpu", "cuda", "coreml"] = "cpu"
    neutts: bool = False
    pocket_voices: dict[str, Path] = {}
    mlx: dict[str, Mlx] = {}
    threads: int = Field(2, ge=1)
    servers: dict[str, Server] = {}
    qwen_tts: dict[str, QwenTTS] = {}
    whisper: dict[str, Whisper] = {}
    agents: dict[str, Annotated[ACP | A2A, Field(discriminator="protocol")]] = {}
    vad: VadSettings = VadSettings()

    @classmethod
    def read(cls, path: Path | None):
        return cls.model_validate(tomllib.loads(path.read_text()) if path else {})


def auth(token_env: str | None):
    if token_env is None:
        return {}
    if not (token := os.getenv(token_env)):
        raise VoiceError("Missing configured server credential", 503)
    return {"Authorization": f"Bearer {token}"}

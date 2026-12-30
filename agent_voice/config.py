import os
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from .audio import VoiceError


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_min_length=1)


class ACP(Settings):
    protocol: Literal["acp"]
    command: list[str] = Field(min_length=1)
    cwd: Path = Path.cwd()
    pass_env: list[Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]] = []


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
    base_url: HttpUrl | None = None
    url: HttpUrl | None = None
    token_env: str | None = None
    voice: str | None = Field(None, max_length=128)

    @property
    def route(self) -> str:
        if self.api == "nemotron":
            return "/chat/completions"
        return "/audio/transcriptions" if self.task == "stt" else "/audio/speech"

    @model_validator(mode="after")
    def check_endpoint(self):
        if (self.base_url is None) == (self.url is None):
            raise ValueError("Set either base_url or url")
        address = self.url or self.base_url
        if (
            address.username
            or address.password
            or address.query is not None
            or address.fragment is not None
        ):
            raise ValueError("Use token_env for credentials and a URL without a query or fragment")
        if self.voice is not None and self.task != "tts":
            raise ValueError("Only speech servers accept a default voice")
        path = address.path.rstrip("/")
        endpoint = self.url or path.endswith(
            ("/audio/transcriptions", "/audio/speech", "/chat/completions")
        )
        if endpoint and not path.endswith(self.route):
            raise ValueError(f"Expected an endpoint ending in {self.route}")
        return self

    @property
    def endpoint(self) -> str:
        address = self.url or self.base_url
        base = str(address).rstrip("/")
        path = address.path.rstrip("/")
        if path.endswith(self.route):
            return base
        return base + ("" if path else "/v1") + self.route


class OpenAISettings(Settings):
    models: dict[str, str] = {}
    voices: dict[str, str] = {}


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
    openai: OpenAISettings = OpenAISettings()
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

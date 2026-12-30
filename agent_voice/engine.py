import asyncio
import base64
import json
import logging
import tempfile
from pathlib import Path

import httpx

from .audio import INPUT_RATE, OUTPUT_RATE, Format, VoiceError, decode, encode
from .catalog import CATALOG
from .config import Config, Server, auth
from .native import Native


class Engine:
    def __init__(self, config: Config):
        self.config = config
        # Only installed presets may become defaults without explicit selection.
        self.models = {}
        self.defaults = {}
        for name, bundle in CATALOG.items():
            if (config.model_dir / bundle.directory).is_dir():
                self.models[name] = bundle.task
                self.defaults.setdefault(bundle.task, name)

        if config.neutts:
            self.models["neutts-mini-1"] = "tts"
        for source in (config.whisper, config.mlx, config.qwen_tts, config.servers):
            for name, spec in source.items():
                if isinstance(spec, Server) and spec.api == "nemotron" and spec.task != "stt":
                    raise ValueError("Nemotron Transcribe is an STT model")
                if name in self.models or name in CATALOG:
                    raise ValueError(f"Duplicate or reserved model ID {name}")
                self.models[name] = getattr(spec, "task", "stt")
        self.local = {k: Native(k, config) for k in self.models if k not in config.servers}

        self.preferences = config.model_dir / "defaults.json"
        self._restore_defaults()

    def _restore_defaults(self):
        try:
            saved = json.loads(self.preferences.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError):
            logging.getLogger(__name__).warning("Could not read model defaults")
            return
        if not isinstance(saved, dict):
            return
        for task in ("stt", "tts"):
            name = saved.get(task)
            if isinstance(name, str) and self.models.get(name) == task:
                self.defaults[task] = name

    def is_loaded(self, name: str) -> bool:
        preset = self.local.get(name)
        return preset is not None and preset.model is not None

    def activate(self, name: str):
        if name not in self.models:
            raise VoiceError("Model is not installed", 404)
        defaults = {**self.defaults, self.models[name]: name}
        root = self.config.model_dir
        try:
            root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as staging:
                path = Path(staging) / self.preferences.name
                path.write_text(json.dumps(defaults))
                path.replace(self.preferences)
        except OSError as exc:
            raise VoiceError("Could not save model defaults", 500) from exc
        self.defaults = defaults

    def register(self, name: str):
        self.local[name] = Native(name, self.config)
        task = self.models[name] = CATALOG[name].task
        if task not in self.defaults:
            self.activate(name)

    def resolve(self, name: str | None, task: str) -> str:
        if name is None:
            name = self.defaults.get(task)
            if not name:
                raise VoiceError(f"Choose a {task.upper()} model first", 409)
        self.require(name, task)
        return name

    def require(self, name: str, task: str):
        if name not in self.models:
            raise VoiceError(f"Unknown or uninstalled model: {name}", 404)
        if self.models[name] != task:
            raise VoiceError(f"{name} does not support {task}")

    async def transcribe(self, model: str, pcm: bytes, language=None, prompt=None) -> str:
        self.require(model, "stt")
        try:
            if server := self.config.servers.get(model):
                fields = {"model": server.model, "response_format": "json"}
                if language:
                    fields["language"] = language
                if prompt:
                    fields["prompt"] = prompt
                wav = await asyncio.to_thread(encode, pcm, INPUT_RATE, "wav", INPUT_RATE)
                if server.api == "nemotron":
                    instruction = "Transcribe the following audio."
                    if language:
                        instruction += f" Source language: {language}."
                    if prompt:
                        instruction += f" Context: {prompt}"
                    url = "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")
                    response = await post(
                        server,
                        "chat/completions",
                        json={
                            "model": server.model,
                            "temperature": 0,
                            "skip_special_tokens": False,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": instruction},
                                        {"type": "audio_url", "audio_url": {"url": url}},
                                    ],
                                }
                            ],
                        },
                    )
                    return response.json()["choices"][0]["message"]["content"].strip()
                response = await post(
                    server,
                    "audio/transcriptions",
                    data=fields,
                    files={"file": ("audio.wav", wav, "audio/wav")},
                )
                return response.json()["text"].strip()
            return await asyncio.to_thread(self.local[model].transcribe, pcm, language, prompt)
        except VoiceError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).exception("Transcription failed for %s", model)
            raise VoiceError("Transcription backend failed", 502) from exc

    async def speech(self, model: str, text: str, voice: str, speed: float, fmt: Format) -> bytes:
        self.require(model, "tts")
        if "\0" in text or not 1 <= len(text.strip()) <= 4096:
            raise VoiceError("Speech input must contain 1 to 4096 characters")
        try:
            if server := self.config.servers.get(model):
                response = await post(
                    server,
                    "audio/speech",
                    json={
                        "model": server.model,
                        "input": text,
                        "voice": voice,
                        "speed": speed,
                        "response_format": "wav",
                    },
                )
                rate = OUTPUT_RATE
                try:
                    pcm = await asyncio.to_thread(decode, response.content, rate)
                except VoiceError as exc:
                    raise VoiceError("Invalid audio from speech server", 502) from exc
            else:
                pcm, rate = await asyncio.to_thread(self.local[model].speak, text, voice, speed)
            return await asyncio.to_thread(encode, pcm, rate, fmt)
        except VoiceError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).exception("Speech generation failed for %s", model)
            raise VoiceError("Speech backend failed", 502) from exc


async def post(server: Server, endpoint: str, **kwargs):
    url = f"{str(server.base_url).rstrip('/')}/{endpoint}"
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        response = await client.post(url, headers=auth(server.token_env), **kwargs)
        response.raise_for_status()
        return response

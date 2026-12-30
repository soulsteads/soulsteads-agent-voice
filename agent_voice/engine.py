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
        self.models = {
            name: bundle.task
            for name, bundle in CATALOG.items()
            if (config.model_dir / bundle.directory).is_dir()
        }
        if config.neutts:
            self.models["neutts-mini-1"] = "tts"
        for source in (config.whisper, config.mlx, config.qwen_tts, config.servers):
            for name, spec in source.items():
                if isinstance(spec, Server) and spec.api == "nemotron" and spec.task != "stt":
                    raise ValueError("Nemotron Transcribe is an STT model")
                if name in self.models or name in CATALOG:
                    raise ValueError(f"Duplicate or reserved model ID {name}")
                self.models[name] = getattr(spec, "task", "stt")
        for alias, target in config.openai.models.items():
            if alias in self.models or alias in CATALOG or target not in CATALOG:
                raise ValueError(f"Expected a unique alias and a local preset for {alias}")
        self.local = {k: Native(k, config) for k in self.models if k not in config.servers}

        self.preferences = config.model_dir / "defaults.json"
        self.defaults = {}
        try:
            saved = json.loads(self.preferences.read_text())
        except FileNotFoundError:
            saved = {}
        except (OSError, ValueError):
            logging.getLogger(__name__).warning("Could not read model defaults")
            saved = {}
        for task in ("stt", "tts"):
            key = saved.get(task) if isinstance(saved, dict) else None
            if isinstance(key, str) and self.models.get(key) == task:
                self.defaults[task] = key
            else:
                # Never implicitly forward an omitted model to a configured server.
                for name in CATALOG:
                    if self.models.get(name) == task:
                        self.defaults[task] = name
                        break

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
        name = self.config.openai.models.get(name, name)
        self.require(name, task)
        return name

    def require(self, name: str, task: str):
        if name not in self.models:
            raise VoiceError(f"Unknown or uninstalled model: {name}", 404)
        if self.models[name] != task:
            raise VoiceError(f"{name} does not support {task}")

    async def transcribe(
        self, model: str, pcm: bytes, language=None, prompt=None, temperature=None
    ) -> str:
        self.require(model, "stt")
        server = self.config.servers.get(model)
        if temperature and (not server or server.api != "audio"):
            raise VoiceError("This model does not support temperature")
        try:
            if server:
                fields = {"model": server.model, "response_format": "json"}
                if temperature is not None:
                    fields["temperature"] = str(temperature)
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

    async def speech(
        self,
        model: str,
        text: str,
        voice: str,
        speed: float,
        fmt: Format,
        instructions: str | None = None,
    ) -> bytes:
        self.require(model, "tts")
        if "\0" in text or not 1 <= len(text.strip()) <= 4096:
            raise VoiceError("Speech input must contain 1 to 4096 characters")
        try:
            if server := self.config.servers.get(model):
                if voice == "default":
                    voice = server.voice or (
                        "alloy"
                        if (server.url or server.base_url).host == "api.openai.com"
                        else "default"
                    )
                response = await post(
                    server,
                    json={
                        "model": server.model,
                        "input": text,
                        "voice": voice,
                        "speed": speed,
                        **({"instructions": instructions} if instructions else {}),
                        "response_format": "wav",
                    },
                )
                rate = OUTPUT_RATE
                try:
                    pcm = await asyncio.to_thread(decode, response.content, rate)
                except VoiceError as exc:
                    raise VoiceError("Invalid audio from speech server", 502) from exc
            else:
                if instructions:
                    raise VoiceError("This model does not support speech instructions")
                voice = self.config.openai.voices.get(voice, voice)
                pcm, rate = await asyncio.to_thread(self.local[model].speak, text, voice, speed)
            return await asyncio.to_thread(encode, pcm, rate, fmt)
        except VoiceError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).exception("Speech generation failed for %s", model)
            raise VoiceError("Speech backend failed", 502) from exc


async def post(server: Server, **kwargs):
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        try:
            response = await client.post(server.endpoint, headers=auth(server.token_env), **kwargs)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise VoiceError("Speech server timed out", 504) from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            # Do not expose upstream response bodies, which can include private data.
            code = status if status in (400, 413, 422, 429) else 502
            raise VoiceError(f"Speech server returned HTTP {status}", code) from exc
        return response

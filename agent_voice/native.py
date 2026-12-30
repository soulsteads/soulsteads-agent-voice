"""Local models are loaded lazily and each instance is used by one worker at a time."""

import re
import threading

import numpy as np
import sherpa_onnx as sherpa

from .audio import INPUT_RATE, VoiceError, samples
from .catalog import CATALOG
from .config import Config


def load_model(name: str, config: Config):
    if name == "neutts-mini-1" and config.neutts:
        import os

        os.environ.setdefault("NEUTTS_TELEMETRY", "0")
        try:
            from neutts import NeuTTSMini
        except ImportError as exc:
            raise VoiceError("Install the neutts extra", 503) from exc

        return NeuTTSMini()
    if name in config.qwen_tts:
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise VoiceError("Install the qwen extra", 503) from exc
        spec = config.qwen_tts[name]
        if spec.device.startswith("cuda") and not torch.cuda.is_available():
            raise VoiceError("CUDA is unavailable", 503)
        return Qwen3TTSModel.from_pretrained(
            spec.model,
            device_map=spec.device,
            dtype=torch.bfloat16 if spec.device.startswith("cuda") else torch.float32,
        )
    if name in config.mlx:
        try:
            from mlx_audio import stt, tts
        except ImportError as exc:
            raise VoiceError("Install the mlx extra on Apple Silicon", 503) from exc
        spec = config.mlx[name]
        return (stt if spec.task == "stt" else tts).load(spec.model)
    if name in config.whisper:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise VoiceError("Install the whisper extra", 503) from exc
        w = config.whisper[name]
        return WhisperModel(
            w.model, device=w.device, compute_type=w.compute_type, cpu_threads=config.threads
        )
    root = config.model_dir / CATALOG[name].directory
    threads = config.threads
    tokens = str(root / "tokens.txt")
    asr = sherpa.OfflineRecognizer
    if name == "cohere-transcribe-2-nano":
        from .cohere import Nano

        return Nano(root, threads, config.provider)
    if name == "whisper-large-v3-turbo":
        return asr.from_whisper(
            encoder=str(root / "turbo-encoder.int8.onnx"),
            decoder=str(root / "turbo-decoder.int8.onnx"),
            tokens=str(root / "turbo-tokens.txt"),
            language="en",
            num_threads=threads,
            provider=config.provider,
        )
    if name == "whisper-tiny.en":
        return asr.from_whisper(
            encoder=str(root / "tiny.en-encoder.int8.onnx"),
            decoder=str(root / "tiny.en-decoder.int8.onnx"),
            tokens=str(root / "tiny.en-tokens.txt"),
            num_threads=threads,
            provider=config.provider,
        )
    if name == "moonshine-tiny":
        return asr.from_moonshine_v2(
            encoder=str(root / "encoder_model.ort"),
            decoder=str(root / "decoder_model_merged.ort"),
            tokens=tokens,
            num_threads=threads,
            provider=config.provider,
        )
    if name == "sensevoice":
        return asr.from_sense_voice(
            model=str(root / "model.int8.onnx"),
            tokens=tokens,
            use_itn=True,
            num_threads=threads,
            provider=config.provider,
        )
    if name == "parakeet-v3":
        return asr.from_transducer(
            encoder=str(root / "encoder.int8.onnx"),
            decoder=str(root / "decoder.int8.onnx"),
            joiner=str(root / "joiner.int8.onnx"),
            tokens=tokens,
            model_type="nemo_transducer",
            num_threads=threads,
            provider=config.provider,
        )
    if name == "qwen3-asr":
        return asr.from_qwen3_asr(
            conv_frontend=str(root / "conv_frontend.onnx"),
            encoder=str(root / "encoder.int8.onnx"),
            decoder=str(root / "decoder.int8.onnx"),
            tokenizer=str(root / "tokenizer"),
            num_threads=threads,
            provider=config.provider,
            max_new_tokens=256,
        )

    data = str(root / "espeak-ng-data")
    if name == "piper":
        model = {
            "vits": sherpa.OfflineTtsVitsModelConfig(
                model=str(root / "en_US-lessac-medium.onnx"), tokens=tokens, data_dir=data
            )
        }
    elif name in ("kokoro", "kitten"):
        cls, filename = (
            (sherpa.OfflineTtsKokoroModelConfig, "model.onnx")
            if name == "kokoro"
            else (sherpa.OfflineTtsKittenModelConfig, "model.int8.onnx")
        )
        model = {
            name: cls(
                model=str(root / filename),
                tokens=tokens,
                data_dir=data,
                voices=str(root / "voices.bin"),
            )
        }
    elif name == "supertonic-3":
        model = {
            "supertonic": sherpa.OfflineTtsSupertonicModelConfig(
                duration_predictor=str(root / "duration_predictor.int8.onnx"),
                text_encoder=str(root / "text_encoder.int8.onnx"),
                vector_estimator=str(root / "vector_estimator.int8.onnx"),
                vocoder=str(root / "vocoder.int8.onnx"),
                tts_json=str(root / "tts.json"),
                unicode_indexer=str(root / "unicode_indexer.bin"),
                voice_style=str(root / "voice.bin"),
            )
        }
    else:
        raise VoiceError("Unknown model")
    settings = sherpa.OfflineTtsConfig(
        model=sherpa.OfflineTtsModelConfig(num_threads=threads, provider=config.provider, **model)
    )
    if not settings.validate():
        raise VoiceError("Invalid speech model files", 503)
    return sherpa.OfflineTts(settings)


class Native:
    def __init__(self, name: str, config: Config):
        self.name = name
        self.config = config
        self.model = None
        self.lock = threading.Lock()

    def load(self):
        if self.model is None:
            self.model = load_model(self.name, self.config)
        return self.model

    def transcribe(self, pcm: bytes, language: str | None, prompt: str | None) -> str:
        audio = samples(pcm)
        with self.lock:
            if self.name in self.config.mlx:
                if prompt:
                    raise VoiceError("The MLX adapter does not support prompts")
                options = {"language": language} if language else {}
                return self.load().generate(audio, **options).text.strip()
            if self.name in self.config.whisper:
                segments, _ = self.load().transcribe(
                    audio, language=language, initial_prompt=prompt
                )
                return "".join(s.text for s in segments).strip()
            if prompt or (
                language
                and self.name not in ("cohere-transcribe-2-nano", "whisper-large-v3-turbo")
                and not (self.name in ("whisper-tiny.en", "moonshine-tiny") and language == "en")
            ):
                raise VoiceError("This preset uses fixed or automatic language and no prompt")
            if language and not re.fullmatch(r"[a-z]{2,3}|auto", language):
                raise VoiceError("Invalid language code")
            model = self.load()
            results = []
            # Bound context and memory for short-form offline recognizers.
            for i in range(0, len(audio), 25 * INPUT_RATE):
                chunk = audio[i : i + 25 * INPUT_RATE]
                if len(chunk) < INPUT_RATE:
                    chunk = np.pad(chunk, (0, INPUT_RATE - len(chunk)))
                if self.name == "cohere-transcribe-2-nano":
                    results.append(model.transcribe(chunk, language))
                    continue
                stream = model.create_stream()
                if language:
                    stream.set_option("language", language)
                stream.accept_waveform(INPUT_RATE, chunk)
                model.decode_stream(stream)
                results.append(stream.result.text.strip())
            return " ".join(results).strip()

    def speak(self, text: str, voice: str, speed: float) -> tuple[bytes, int]:
        with self.lock:
            if not re.fullmatch(r"[\w -]+", voice):
                raise VoiceError("Use a speaker name or ID")
            model = self.load()
            if self.name in self.config.qwen_tts:
                if speed != 1:
                    raise VoiceError("Qwen3 CustomVoice requires speed=1")
                spec = self.config.qwen_tts[self.name]
                speaker = spec.speaker if voice == "default" else voice
                audio, rate = model.generate_custom_voice(
                    text=text, language="Auto", speaker=speaker
                )
                return (np.clip(audio[0], -1, 1) * 32767).astype("<i2").tobytes(), rate
            if self.name == "neutts-mini-1" and self.config.neutts:
                if speed != 1:
                    raise VoiceError("NeuTTS Mini 1 requires speed=1")
                wav = model.infer(text, **({} if voice == "default" else {"speaker": voice}))
                return (np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes(), model.sample_rate
            if self.name in self.config.mlx:
                options = self.config.mlx[self.name].options.copy()
                if voice != "default":
                    options["voice"] = voice
                parts = []
                for chunk in model.generate(text=text, speed=speed, **options):
                    parts.append(np.asarray(chunk.audio, dtype=np.float32).flatten())
                    rate = chunk.sample_rate
                if not parts:
                    raise VoiceError("No speech generated for this input")
                return (np.clip(np.concatenate(parts), -1, 1) * 32767).astype("<i2").tobytes(), rate
            if voice == "default":
                voice = "0"
            if not voice.isdecimal() or int(voice) >= max(1, model.num_speakers):
                raise VoiceError(f"Use a speaker ID from 0 to {max(0, model.num_speakers - 1)}")
            result = model.generate(text, sid=int(voice), speed=speed)
            if not len(result.samples):
                raise VoiceError("No speech generated for this input")
            return (np.clip(result.samples, -1, 1) * 32767).astype(
                "<i2"
            ).tobytes(), result.sample_rate

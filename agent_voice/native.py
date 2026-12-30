"""Local models are loaded lazily and each instance is used by one worker at a time."""

import re
import threading
import wave

import numpy as np
import sherpa_onnx as sherpa

from .audio import INPUT_RATE, VoiceError, samples
from .catalog import CATALOG
from .config import Config


def load_model(name: str, config: Config, language: str = "en"):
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
    bundle = CATALOG[name]
    family = bundle.family
    root = config.model_dir / bundle.directory
    threads = config.threads
    tokens = str(root / "tokens.txt")
    asr = sherpa.OfflineRecognizer
    if name == "cohere-transcribe-2-nano":
        from .cohere import Nano

        return Nano(root, threads, config.provider)
    if family == "whisper":
        prefix = bundle.directory.removeprefix("sherpa-onnx-whisper-")
        return asr.from_whisper(
            encoder=str(root / f"{prefix}-encoder.int8.onnx"),
            decoder=str(root / f"{prefix}-decoder.int8.onnx"),
            tokens=str(root / f"{prefix}-tokens.txt"),
            language=language,
            num_threads=threads,
            provider=config.provider,
        )
    if family == "canary-flash":
        return asr.from_nemo_canary(
            encoder=str(root / "encoder.int8.onnx"),
            decoder=str(root / "decoder.int8.onnx"),
            src_lang=language,
            tgt_lang=language,
            tokens=tokens,
            num_threads=threads,
            provider=config.provider,
        )
    if family in ("fastconformer", "omnilingual-300m"):
        factory = asr.from_nemo_ctc if family == "fastconformer" else asr.from_omnilingual_asr_ctc
        return factory(
            model=str(root / "model.int8.onnx"),
            tokens=tokens,
            num_threads=threads,
            provider=config.provider,
        )
    if family in ("dolphin", "paraformer"):
        factory = asr.from_dolphin_ctc if family == "dolphin" else asr.from_paraformer
        return factory(
            str(root / bundle.model_file),
            tokens=tokens,
            num_threads=threads,
            provider=config.provider,
        )
    if family == "moonshine":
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
    if family in ("parakeet", "zipformer-tiny"):
        return asr.from_transducer(
            encoder=str(root / "encoder.int8.onnx"),
            decoder=str(root / "decoder.int8.onnx"),
            joiner=str(root / "joiner.int8.onnx"),
            tokens=tokens,
            model_type="nemo_transducer" if family == "parakeet" else "transducer",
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
    rules = ""
    if family == "melo":
        bilingual = name == "melo-zh-en"
        if bilingual:
            rules = ",".join(
                str(root / f"{key}.fst") for key in ("phone", "date", "number", "new_heteronym")
            )
        model = {
            "vits": sherpa.OfflineTtsVitsModelConfig(
                model=str(root / bundle.model_file),
                tokens=tokens,
                lexicon=str(root / "lexicon.txt"),
            )
        }
    elif family == "piper":
        model = {
            "vits": sherpa.OfflineTtsVitsModelConfig(
                model=str(root / bundle.model_file), tokens=tokens, data_dir=data
            )
        }
    elif family in ("kokoro", "kitten"):
        cls = (
            sherpa.OfflineTtsKokoroModelConfig
            if family == "kokoro"
            else sherpa.OfflineTtsKittenModelConfig
        )
        options = {}
        if name == "kokoro-multi":
            options["lexicon"] = ",".join(
                str(root / f"lexicon-{lang}.txt") for lang in ("us-en", "zh")
            )
        model = {
            family: cls(
                model=str(root / bundle.model_file),
                tokens=tokens,
                data_dir=data,
                voices=str(root / "voices.bin"),
                **options,
            )
        }
    elif family == "pocket-tts-int8":
        model = {
            "pocket": sherpa.OfflineTtsPocketModelConfig(
                lm_flow=str(root / "lm_flow.int8.onnx"),
                lm_main=str(root / "lm_main.int8.onnx"),
                encoder=str(root / "encoder.onnx"),
                decoder=str(root / "decoder.int8.onnx"),
                text_conditioner=str(root / "text_conditioner.onnx"),
                vocab_json=str(root / "vocab.json"),
                token_scores_json=str(root / "token_scores.json"),
            )
        }
    elif family == "supertonic":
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
        model=sherpa.OfflineTtsModelConfig(num_threads=threads, provider=config.provider, **model),
        rule_fsts=rules,
    )
    if not settings.validate():
        raise VoiceError("Invalid speech model files", 503)
    return sherpa.OfflineTts(settings)


def pocket_voices(config: Config):
    root = config.model_dir / CATALOG["pocket-tts-int8"].directory / "test_wavs"
    return {"bria": root / "bria.wav", "loona": root / "loona.wav", **config.pocket_voices}


def pocket_settings(config: Config, voice: str, speed: float):
    if speed != 1:
        raise VoiceError("Pocket TTS requires speed=1")
    voices = pocket_voices(config)
    path = voices.get("bria" if voice in ("0", "default") else voice)
    if path is None:
        raise VoiceError("Unknown Pocket TTS voice")
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 24000):
                raise VoiceError("Pocket voices require 24 kHz mono PCM16 WAV", 503)
            audio = samples(wav.readframes(240000))
    except (OSError, EOFError, wave.Error) as exc:
        raise VoiceError("Cannot read configured Pocket voice", 503) from exc
    if len(audio) < 24000:
        raise VoiceError("Pocket voices require at least one second of audio", 503)
    settings = sherpa.GenerationConfig()
    settings.reference_audio = audio
    settings.reference_sample_rate = 24000
    return settings


class Native:
    def __init__(self, name: str, config: Config):
        self.name = name
        self.config = config
        self.model = None
        self.lock = threading.Lock()
        self.loaded_language = None

    def load(self, language=None):
        # Configure the decoder once for the requested language. A stream
        # option alone can cause Whisper to emit English for non-English input.
        bundle = CATALOG.get(self.name)
        selected = (
            (language or "en") if bundle and bundle.family in ("canary-flash", "whisper") else None
        )
        if self.model is None or self.loaded_language != selected:
            self.model = load_model(self.name, self.config, selected or "en")
            self.loaded_language = selected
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
            bundle = CATALOG[self.name]
            hints = bundle.language_hints
            if prompt:
                raise VoiceError("This preset does not support prompts")
            if language and self.name != "cohere-transcribe-2-nano" and language not in hints:
                raise VoiceError("Unsupported language hint")
            if language and not re.fullmatch(r"[a-z]{2,3}|auto", language):
                raise VoiceError("Invalid language code")
            model = self.load(language)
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
                stream.accept_waveform(INPUT_RATE, chunk)
                model.decode_stream(stream)
                results.append(stream.result.text.strip().removeprefix("▁"))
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
            if self.name == "pocket-tts-int8":
                result = model.generate(text, pocket_settings(self.config, voice, speed))
            else:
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

"""Exercise preset routing without downloading model weights."""

import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from agent_voice import native
from agent_voice.api import create_app
from agent_voice.audio import VoiceError
from agent_voice.catalog import CATALOG
from agent_voice.config import Config


def test_catalog_metadata(tmp_path):
    for bundle in CATALOG.values():
        assert bundle.task in {"stt", "tts"}
        assert len(bytes.fromhex(bundle.sha256)) == 32
        assert bundle.family
        if bundle.family in {"kitten", "piper", "kokoro", "melo", "dolphin", "paraformer"}:
            assert bundle.model_file.endswith(".onnx")
        (tmp_path / bundle.directory).mkdir()
    config = Config(model_dir=tmp_path, pocket_voices={"narrator": tmp_path / "private.wav"})
    with TestClient(create_app(config)) as client:
        res = client.get("/v1/models")
        models = {m["id"]: m for m in res.json()["data"]}
    assert models.keys() == CATALOG.keys()
    assert models["canary-flash"]["language_hints"] == ["en", "es", "fr", "de"]
    assert models["moonshine-tiny-ko"]["language_hints"] == ["ko"]
    assert models["pocket-tts-int8"]["voices"] == ["bria", "loona", "narrator"]
    assert "private.wav" not in res.text


@pytest.mark.parametrize(
    "name,language", [("canary-flash", "zh"), ("moonshine-base-es", "fr"), ("fastconformer", "en")]
)
def test_invalid_language_rejected_before_load(name, language):
    preset = native.Native(name, Config())
    with pytest.raises(VoiceError, match="Unsupported language"):
        preset.transcribe(bytes(32000), language, None)
    assert preset.model is None


def test_canary_switches_transcription_language(monkeypatch):
    def build(**kwargs):
        assert kwargs["src_lang"] == kwargs["tgt_lang"]
        model = Mock()
        model.create_stream.return_value.result.text = "▁" + kwargs["src_lang"]
        return model

    factory = Mock(side_effect=build)
    monkeypatch.setattr(native.sherpa.OfflineRecognizer, "from_nemo_canary", factory)
    preset = native.Native("canary-flash", Config())
    assert [preset.transcribe(bytes(32000), lang, None) for lang in ("fr", "fr", "es", None)] == [
        "fr",
        "fr",
        "es",
        "en",
    ]
    assert factory.call_count == 3


def test_pocket_named_reference(tmp_path):
    ref = tmp_path / "example.wav"
    with wave.open(str(ref), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes(b"\x00\x40" * 264000)
    config = Config(pocket_voices={"narrator": ref})
    preset = native.Native("pocket-tts-int8", config)

    def synthesize(text, options):
        assert text == "Hello"
        assert options.reference_sample_rate == 24000
        assert len(options.reference_audio) == 240000
        assert options.reference_audio[0] == 0.5
        return SimpleNamespace(samples=[0.0, 0.25], sample_rate=24000)

    preset.model = SimpleNamespace(generate=synthesize)
    assert preset.speak("Hello", "narrator", 1) == (b"\x00\x00\xff\x1f", 24000)
    with pytest.raises(VoiceError, match="voice"):
        native.pocket_settings(config, str(ref), 1)
    with pytest.raises(VoiceError, match="speed"):
        native.pocket_settings(config, "narrator", 2)


def test_pocket_reference_validation(tmp_path):
    path = tmp_path / "short.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        wav.writeframes(bytes(2000))
    with pytest.raises(VoiceError, match="at least one second") as error:
        native.pocket_settings(Config(pocket_voices={"short": path}), "short", 1)
    assert error.value.status == 503


def test_multilingual_whisper_switches_decoder_language(monkeypatch):
    def create(**kwargs):
        assert kwargs["encoder"].endswith("/base-encoder.int8.onnx")
        assert kwargs["decoder"].endswith("/base-decoder.int8.onnx")
        model = Mock()
        model.create_stream.return_value.result.text = kwargs["language"]
        return model

    factory = Mock(side_effect=create)
    monkeypatch.setattr(native.sherpa.OfflineRecognizer, "from_whisper", factory)
    model = native.Native("whisper-base", Config())
    assert [model.transcribe(bytes(32000), lang, None) for lang in ("pt", "pt", None)] == [
        "pt",
        "pt",
        "en",
    ]
    assert factory.call_count == 2
    with pytest.raises(VoiceError, match="Unsupported language"):
        model.transcribe(bytes(32000), "zz", None)
    assert CATALOG["whisper-tiny.en"].language_hints == ["en"]
    assert "yue" not in CATALOG["whisper-tiny"].language_hints
    assert "yue" in CATALOG["whisper-large-v3-turbo"].language_hints


@pytest.mark.parametrize(
    "key,method", [("dolphin-base", "from_dolphin_ctc"), ("paraformer-zh", "from_paraformer")]
)
def test_recognizers_use_pinned_model_file(key, method, monkeypatch, tmp_path):
    factory = Mock()
    monkeypatch.setattr(native.sherpa.OfflineRecognizer, method, factory)
    native.load_model(key, Config(model_dir=tmp_path))
    assert Path(factory.call_args.args[0]) == tmp_path / CATALOG[key].directory / "model.int8.onnx"

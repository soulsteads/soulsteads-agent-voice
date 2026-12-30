"""Cohere Transcribe 2 Nano. The v2 grouped-query cache differs from v1."""

import numpy as np
import onnxruntime as ort

from .audio import VoiceError

LANGUAGES = [
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
    "auto",
]


def mel_filters():
    # Slaney scale, with a linear section below 1 kHz.
    scale = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log(8) / scale, 130)
    edges = np.where(mel < 15, mel * 1000 / 15, 1000 * np.exp((mel - 15) * scale))
    delta = np.diff(edges)
    ramp = edges[:, None] - np.fft.rfftfreq(512, 1 / 16000)
    triangles = np.minimum(-ramp[:-2] / delta[:-1, None], ramp[2:] / delta[1:, None])
    return (np.maximum(triangles, 0) * (2 / (edges[2:] - edges[:-2]))[:, None]).astype("f")


FILTERS = mel_filters()


def features(audio):
    signal = audio.copy()
    signal[1:] -= 0.97 * audio[:-1]
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(signal, 200), 400)[::160]
    power = np.abs(np.fft.rfft(windows * np.hanning(400), n=512)) ** 2
    logmel = np.log(FILTERS @ power.T + 2**-24)
    norm = (logmel - logmel.mean(1, keepdims=True)) / (logmel.std(1, ddof=1, keepdims=True) + 1e-5)
    return norm[None].astype("f")


class Nano:
    def __init__(self, root, threads, provider):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        target = {
            "cpu": "CPUExecutionProvider",
            "cuda": "CUDAExecutionProvider",
            "coreml": "CoreMLExecutionProvider",
        }[provider]
        if target not in ort.get_available_providers():
            raise VoiceError("Install an ONNX Runtime for the configured device", 503)

        def load(name):
            return ort.InferenceSession(
                str(root / f"cohere-{name}.int8.onnx"), options, providers=[target]
            )

        self.encoder = load("encoder")
        self.decoder = load("decoder")
        self.tokens = {}
        for line in (root / "tokens.txt").read_text().splitlines():
            token, idx = line.rsplit(" ", 1)
            self.tokens[int(idx)] = token
        self.ids = {token: idx for idx, token in self.tokens.items()}

    def transcribe(self, audio, language):
        lang = language or "auto"
        if lang not in LANGUAGES:
            raise VoiceError("Unsupported Cohere language")
        if lang == "auto":
            lang = "unklang"
        prefix = [
            "▁",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|verbatim|>",
            f"<|{lang}|>",
        ]
        tokens = np.array([[self.ids[s] for s in prefix]], dtype=np.int64)
        cross_k, cross_v = self.encoder.run(None, {"mel": features(audio)})
        k = v = np.zeros((4, 1, 4, 1024, 128), dtype="f")
        offset = 0
        pieces = []
        while offset + tokens.size <= 1024:
            logits, k, v = self.decoder.run(
                None,
                {
                    "tokens": tokens,
                    "offset": np.array(offset, dtype=np.int64),
                    "in_n_layer_self_k_cache": k,
                    "in_n_layer_self_v_cache": v,
                    "n_layer_cross_k": cross_k,
                    "n_layer_cross_v": cross_v,
                },
            )
            offset += tokens.size
            token = int(logits[0, -1].argmax())
            if token in (1, 3):
                break
            pieces.append(self.tokens[token])
            tokens = np.array([[token]], dtype=np.int64)
        return "".join(pieces).replace("▁", " ").strip()

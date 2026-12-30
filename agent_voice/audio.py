"""Audio boundaries. All inference and mic input use mono signed PCM16 at 16 kHz."""

from io import BytesIO
from typing import Literal

import av
import numpy as np

INPUT_RATE = 16000
OUTPUT_RATE = 24000
MAX_BYTES = 25 * 1024 * 1024
Format = Literal["mp3", "wav", "pcm", "flac", "opus", "aac"]
# muxer, codec, MIME type
FORMATS = {
    "mp3": ("mp3", "libmp3lame", "audio/mpeg"),
    "wav": ("wav", "pcm_s16le", "audio/wav"),
    "pcm": ("s16le", "pcm_s16le", "audio/pcm"),
    "flac": ("flac", "flac", "audio/flac"),
    "opus": ("ogg", "libopus", "audio/ogg"),
    "aac": ("adts", "aac", "audio/aac"),
}


class VoiceError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def decode(data: bytes, rate: int = INPUT_RATE, max_seconds: int = 600) -> bytes:
    """Limit decoded duration even for highly compressed uploads."""
    pcm = bytearray()
    resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)

    def append(frame):
        for output in resampler.resample(frame):
            pcm.extend(output.to_ndarray().tobytes())
            if len(pcm) > rate * 2 * max_seconds:
                raise VoiceError("Audio exceeds the duration limit", 413)

    try:
        with av.open(BytesIO(data), options={"protocol_whitelist": "none"}) as src:
            if not src.streams.audio:
                raise VoiceError("No audio stream")
            for frame in src.decode(audio=0):
                append(frame)
            append(None)
    except (av.FFmpegError, ValueError, EOFError, IndexError) as exc:
        raise VoiceError("Invalid or unsupported audio file") from exc
    if not pcm:
        raise VoiceError("No audio samples")
    return bytes(pcm)


def samples(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


def encode(pcm: bytes, rate: int, fmt: Format, target: int = OUTPUT_RATE) -> bytes:
    if fmt == "pcm" and rate == target:
        return pcm
    container, codec, _ = FORMATS[fmt]
    buf = BytesIO()
    with av.open(buf, mode="w", format=container) as sink:
        stream = sink.add_stream(codec, rate=target)
        stream.codec_context.layout = "mono"
        for i in range(0, len(pcm), 32768):
            data = np.frombuffer(pcm[i : i + 32768], dtype="<i2")
            frame = av.AudioFrame.from_ndarray(data[None, :], format="s16", layout="mono")
            frame.sample_rate = rate
            sink.mux(stream.encode(frame))
        sink.mux(stream.encode(None))
    return buf.getvalue()

"""Frame-level WebRTC VAD with onset confirmation, pre-roll and endpointing."""

from collections import deque

import webrtcvad

from .audio import INPUT_RATE
from .config import VadSettings

FRAME_MS = 20
FRAME_BYTES = INPUT_RATE * 2 * FRAME_MS // 1000


class Detector:
    def __init__(self, settings: VadSettings):
        self.vad = webrtcvad.Vad(settings.mode)
        self.onset = settings.onset_ms // FRAME_MS
        self.silence = settings.silence_ms // FRAME_MS
        self.pre = deque(maxlen=self.onset + 10)
        self.buffer = bytearray()
        self.speech = bytearray()
        self.count = 0

    def feed(self, pcm: bytes):
        self.buffer.extend(pcm)
        end = len(self.buffer) - len(self.buffer) % FRAME_BYTES
        for i in range(0, end, FRAME_BYTES):
            frame = bytes(self.buffer[i : i + FRAME_BYTES])
            voiced = self.vad.is_speech(frame, INPUT_RATE)
            if not self.speech:
                self.pre.append(frame)
                self.count = self.count + 1 if voiced else 0
                if self.count >= self.onset:
                    self.speech.extend(b"".join(self.pre))
                    self.pre.clear()
                    self.count = 0
                    yield "speech_started", b""
            else:
                self.speech.extend(frame)
                self.count = 0 if voiced else self.count + 1
                if self.count >= self.silence or len(self.speech) >= 60 * INPUT_RATE * 2:
                    yield "speech_stopped", self.flush()
        del self.buffer[:end]

    def flush(self) -> bytes:
        pcm = bytes(self.speech)
        self.speech.clear()
        self.count = 0
        self.pre.clear()
        return pcm


def speech_only(pcm: bytes, settings: VadSettings) -> bytes:
    detector = Detector(settings)
    return b"".join(data for _, data in detector.feed(pcm)) + detector.flush()

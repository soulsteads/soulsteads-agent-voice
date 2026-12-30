"""Same speech input, same audio file, sequential warm requests, median wall time."""

import argparse
import io
import statistics
import time
import wave

from openai import OpenAI

parser = argparse.ArgumentParser()
parser.add_argument(
    "--urls", nargs="+", default=["http://127.0.0.1:8765/v1", "http://127.0.0.1:8766/v1"]
)
parser.add_argument("--stt", default="moonshine-tiny")
parser.add_argument("--tts", default="piper")
parser.add_argument("--runs", type=int, default=3)
args = parser.parse_args()
clients = [OpenAI(base_url=url, api_key="local", timeout=300, max_retries=0) for url in args.urls]
sentence = "The sky is blue and the sun is shining today."


def synthesize(client):
    wav = client.audio.speech.create(
        model=args.tts, voice="0", input=sentence, response_format="wav"
    ).content
    with wave.open(io.BytesIO(wav)) as audio:
        assert audio.getframerate() == 24000 and audio.getnframes() > 0
    return wav


def recognize(client):
    transcript = client.audio.transcriptions.create(
        model=args.stt, file=("sample.wav", sample, "audio/wav")
    ).text
    assert transcript.strip(), "Empty transcript"
    return transcript


for client in clients:
    print(client.base_url, [m.id for m in client.models.list()], flush=True)
sample = synthesize(clients[0])
for client in clients:
    synthesize(client)
    print(client.base_url, recognize(client), flush=True)
for fn in (synthesize, recognize):
    timings = {c: [] for c in clients}
    for i in range(args.runs):
        for client in clients if i % 2 == 0 else reversed(clients):
            start = time.perf_counter()
            fn(client)
            timings[client].append(time.perf_counter() - start)
    for client, times in timings.items():
        print(
            fn.__name__, client.base_url, round(statistics.median(times) * 1000), "ms", flush=True
        )

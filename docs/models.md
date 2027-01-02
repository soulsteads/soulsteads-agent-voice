# Choose a local speech model

[Soulsteads Voice](../README.md) · [All guides](../README.md#guides)

Start with [Whisper Tiny.En and Piper Lessac](setup.md#choose-a-model-pair) for English. For more options, see [streaming speech](models.md#streaming-speech-on-cpu), [live transcription](#nvidia-nemotron-35-asr-streaming-06b), [ONNX presets](onnx.md) or [local GGUF files](gguf.md).

## CPU presets

The [Rust catalog](../assets/rust-models.json) runs on CPU by default. See [native acceleration on Linux and macOS](hardware.md) for supported accelerators. Whisper, Wav2Vec2 and Piper use FFai Mercury and Candle. Use the following IDs with `install` and `/v1/audio/transcriptions`. Prefix them with `rust-` in ONNX builds.

| Multilingual ASR | English-only ASR | Approximate download per checkpoint |
| --- | --- | --- |
| `whisper-tiny` | `whisper-tiny.en` | 154 MB |
| `whisper-base` | `whisper-base.en` | 293 MB |
| `whisper-small` | `whisper-small.en` | 969 MB |
| `whisper-medium` | `whisper-medium.en` | 3.06 GB |
| `whisper-large-v3` | — | 3.09 GB |
| `whisper-large-v3-turbo` | — | 1.62 GB |
| — | `whisper-tiny.en-gguf-q40` | 26 MB |
| — | `whisper-tiny.en-gguf-q80` | 44 MB |
| `whisper-large-v3-turbo-gguf-q40` | — | 466 MB |
| `whisper-large-v3-turbo-gguf-q41` | — | 516 MB |
| `whisper-large-v3-turbo-gguf-q80` | — | 867 MB |
| — | [`wav2vec2-base-960h`](https://huggingface.co/facebook/wav2vec2-base-960h) | 378 MB |

Whisper and streaming Nemotron support [optional speculative decoding](gguf.md#speculative-decoding-for-whisper) on CPU and supported GPUs.

Whisper IDs with `gguf` use [Candle Tiny English](https://huggingface.co/lmz/candle-whisper) or [Oxide Lab Turbo](https://huggingface.co/oxide-lab/whisper-large-v3-turbo-GGUF) weights. The other Whisper IDs use OpenAI Safetensors. Both large-v3 variants accept the Cantonese hint `yue`. Meta's Wav2Vec2 Base 960h uses greedy CTC decoding with overlapping audio windows. Expect uppercase English without automatic punctuation or word correction. Omit `language` or send `en` for English-only checkpoints.

`piper` reads Lessac's VITS weights directly from the ONNX file with a Rust reader and uses CMUdict for pronunciation. The ONNX file is a weight container. No native runtime is loaded for this implementation. Models are lazy-loaded and remain resident until unloaded. Check each model's license before deployment or redistribution.

On Unix, `qwen3-asr` uses the Qwen3-ASR 0.6B BF16 checkpoint (1.88 GB) with Rust CPU kernels and memory-mapped weights. BLAS and vDSP are disabled. The scalar fallback on x86 can be much slower than real time. First use can create a roughly 573 MiB decoder cache alongside the checkpoint. Set `QWEN_ASR_SIDECAR=0` to disable that cache. Use `rust-qwen3-asr` for this implementation when the ONNX feature is enabled. Omit the language to detect it automatically or pass a supported code such as `en`, `zh` or `yue`. Language selection and decoding state are per request. The `threads` setting applies to Qwen and Sherpa. Use `RAYON_NUM_THREADS` to limit Candle CPU parallelism.

## Local speech checkpoints

Build with `--features candle-tts` and adapt [examples/candle.toml](../examples/candle.toml) to the checkpoint directories on this machine. Remove any unused sections. The Qwen3-TTS, OmniVoice and Voxtral adapters accept the default speed of 1. Use a named speaker for Qwen3-TTS and Voxtral. For OmniVoice, omit the speaker and optionally configure `instructions`.

For [Mistral Voxtral 4B TTS](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603), keep `params.json`, `tekken.json`, `consolidated.safetensors` and the complete `voice_embedding/` directory together. The Rust adapter uses preset voices. With the example configuration and server running, try

```sh
curl -fsS http://127.0.0.1:8765/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxtral-tts","voice":"neutral_male","input":"The microphone is ready.","response_format":"wav"}' \
  -o voice.wav
```

## Streaming speech on CPU

Use **Models** to download a preset, activate it for speech and see its voice names. These English models accept speed 1. Omit `voice` to use the first speaker in each row. Installed presets advertise `voices` and `streaming_pcm` in `GET /v1/models`. In an ONNX build, prefix the IDs below with `rust-`.

| Model ID | Voices | Download | Build and weights |
| --- | --- | --- | --- |
| `phonon-31m-en` | `default` | 65 MB | Default build, [Gradium Phonon Q8](https://huggingface.co/gradium/phonon-31m-en), Apache 2.0 |
| `phonon-31m-en-q4k` | `default` | 56 MB | Default build, [Gradium Phonon Q4_K](https://huggingface.co/gradium/phonon-31m-en), Apache 2.0 |
| `pocket-tts` | `alba`, `marius` | 232 MB | Default build, [Kyutai Pocket TTS](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning), CC BY 4.0. This release uses preset voices and has no cloning interface. |
| `vibevoice-realtime-0.5b` | `en-Emma_woman`, `en-Davis_man` | 2.05 GB | Enable `candle-tts` for [Microsoft VibeVoice Realtime](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B), MIT. The bundle includes the [Qwen2.5 tokenizer](https://huggingface.co/Qwen/Qwen2.5-0.5B) and [Microsoft voice presets](https://github.com/microsoft/VibeVoice/tree/16fb2cb1217c9934a886e1948ffb06120caa2df5/demo/voices/streaming_model). |

Phonon and Pocket TTS run in Rust through `ptts` and `xn`. For online installation of all these presets, build with `--features https,candle-tts`. For offline imports, keep the `voices/` subdirectory inside the VibeVoice bundle. Download sizes are decimal and exclude runtime memory.

```sh
soulsteads-voice install phonon-31m-en pocket-tts
soulsteads-voice serve
```

In a second terminal, request a raw stream. The output file has no WAV header.

```sh
curl -fsS --no-buffer http://127.0.0.1:8765/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"pocket-tts","voice":"alba","input":"Hello from Soulsteads.","response_format":"pcm"}' \
  --output hello.pcm
```

Read the response as 24 kHz mono signed little-endian PCM16. HTTP chunk boundaries can split samples. WAV, MP3 and other encoded responses wait for the complete utterance. A client disconnect or an interrupted live turn drops the playback queue and stops generation at the next audio callback. Initial model loading and a running inference step can still take time. A failure after audio starts terminates the stream.

## Speculative TTS decoding

Enable speculation per model in the server TOML. Existing clients keep sending the same `/v1/audio/speech` requests. See [examples/speculative.toml](../examples/speculative.toml) for all settings. Remove a model’s section and restart the server to disable speculation.

```toml
[speculative.phonon-31m-en]
codec_frames = 3

[speculative.pocket-tts]
codec_frames = 3
```

**Phonon and Pocket TTS** predict that speech will continue for a short block. The Rust flow model still generates each continuous latent in order. The causal Mimi codec decodes 2–4 frames together and the server checks the model’s end-of-speech scores before releasing PCM. Each sentence keeps its usual trailing frames. Unused noise from discarded frames is replayed at the next sentence so its random seed sequence stays aligned.

The first 80 ms frame goes straight to playback. Later frames can arrive in bursts. The server checks for cancellation between model steps and between audio callbacks. Try `codec_frames = 2` for voice conversations, and measure larger blocks on longer recordings. A larger block can increase gaps between updates or do extra work near the end of speech.

These modes run on the selected [audio device](hardware.md) with no auxiliary model. Phonon uses the same generic Rust flow implementation as Pocket when enabled. The default Phonon implementation can use a different precision or scheduling strategy. Compare sound, time to first audio and total time on your target machine. Fewer codec calls can still be slower on CPU.

**Chatterbox Original and Turbo** support [speech token lookup](onnx.md#chatterbox-speech) in ONNX builds. This method can skip language model calls when earlier speech tokens repeat.

**Measurements.** Model details, `/api/library` and `/v1/models` expose cumulative counters under `speculative`. For flow voices, `target_passes` counts latent steps and `codec_passes` counts Mimi calls. Each block proposes up to `codec_frames - 1` additional frames. The server counts retained extra frames as `accepted` and all retained frames as `committed`. For Chatterbox, the units are speech tokens and target language model passes. Counters reset at server restart.

## NVIDIA Nemotron 3.5 ASR Streaming 0.6B

The default Rust build accepts `nemotron-3.5-asr-streaming-0.6b`. An ONNX-enabled build uses `rust-nemotron-3.5-asr-streaming-0.6b` for the same Rust engine. This is a local recognizer distinct from the [separately hosted Transcribe 30B model](gguf.md#nemotron-35-transcribe-30b-gguf). Use the [NVIDIA model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) to review its license and the quality tiers for 40 locales. The installer verifies NVIDIA’s 742 MB Q8_0 GGUF at a pinned revision. Eligible CPU projections stay packed by default. Allow several GB of RAM if you choose FP32. No NeMo, Python, ONNX Runtime or external process is used.

With the HTTPS build, install the model and start the server. For an offline build, use **Get files** and the import command in the library.

```sh
soulsteads-voice install nemotron-3.5-asr-streaming-0.6b
soulsteads-voice serve
```

From another terminal, submit your own recording or [create `question.wav`](audio-api.md#first-round-trip-from-the-cli). The usual OpenAI-compatible route returns a single final transcript. Omit language or use `auto` for automatic selection. The library and `GET /v1/models` list accepted codes and locale hints.

```sh
curl -f http://127.0.0.1:8765/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming-0.6b -F language=en-US -F file=@question.wav
```

For word times, segment times and SRT or WebVTT exports, see [timestamps and subtitles](audio-api.md#timestamps-and-subtitles).

For live transcription without an agent, open `ws://127.0.0.1:8765/v1/audio/transcriptions/stream`. This is a Voice WebSocket extension. The multipart API does not implement SSE.

1. Send `{"model":"nemotron-3.5-asr-streaming-0.6b","language":"auto"}` as text within ten seconds. Wait for `ready` while weights load.
2. Send binary signed little-endian mono PCM16 at 16 kHz, at most 32,000 bytes per message. Frame boundaries need only align with samples. The engine processes 320 ms groups with per-connection attention, convolution and RNN-T state. Replace the displayed text on every `{"type":"partial","text":"…"}`.
3. Send `{"type":"commit"}` to flush the last short group. Read `{"type":"transcript","text":"…"}` before the server closes the connection. Each connection accepts ten minutes of audio with a 60-second input timeout. Close the stream to cancel.

Streaming refers to incremental output. A CPU may take longer than the audio duration to compute it. Measure on the deployment hardware. The voice-agent and LiveKit paths still recognize completed VAD turns.

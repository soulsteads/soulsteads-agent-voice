# Soulsteads Voice

`soulsteads-voice` runs local speech recognition, speech synthesis, voice detection and interruptible ACP or A2A conversations in Rust. The default CPU build uses Candle for Whisper, Wav2Vec2, Piper and Nemotron 3.5 ASR Streaming 0.6B, plus Phonon, Pocket TTS and, on Unix, Qwen3-ASR. It decodes, mixes, resamples and encodes audio in process. The model library and OpenAI-compatible HTTP and WebSocket routes share one listener.

**Keep this unauthenticated service on a trusted machine.** Anyone with API access can invoke configured agents. Use authentication, origin controls, TLS and request limits before exposing inference. Keep the library and `/api/` management routes private.

## Build and open the model library

Use stable Rust 1.95 or newer and initialize the pinned [Soulsteads Platform](https://github.com/soulsteads/soulsteads-platform) submodule. The default build uses Rust implementations of inference and all six audio output formats. It requires no Python, FFmpeg, ONNX Runtime or C++ speech SDK.

### Pure Rust runtime

```sh
git submodule update --init --recursive
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
soulsteads-voice catalog
soulsteads-voice install --from /path/to/model-mirror whisper-tiny.en piper
soulsteads-voice serve
```

On an empty machine, start the server and choose **Get files** next to a model. Save the linked files under the shown paths and run the displayed import command. The mirror contains `rust-whisper-tiny.en/` and `rust-piper/` with the files named in [the Rust manifest](assets/rust-models.json). Another Voice installation's model cache works as a mirror. The importer checks each file against the embedded size limit and SHA-256 and publishes the complete directory atomically.

### Download weights online

For a fresh workstation, use the optional HTTPS build to populate the cache. The same files work with the pure Rust executable. Keep the HTTPS build in its own target directory to avoid overwriting the offline executable.

```sh
cargo build --locked --release --features https --target-dir target/online
target/online/release/soulsteads-voice install whisper-tiny.en piper
target/online/release/soulsteads-voice serve
```

The `https` feature enables in-app downloads and HTTPS calls to configured providers. Rustls uses the native-code ring provider and operating system trust store. The default build can call HTTP endpoints on a trusted local network. It rejects HTTPS configuration and disables web downloads. The installation commands below assume the online binary is on PATH unless the weights are already installed.

**Upgrading from the previous service** — use `cargo build --locked --release --features https,onnx` to keep the full 50-preset ONNX catalog, existing IDs and cache directories. This build also lists the pure Rust presets with a `rust-` prefix. In an ONNX build, select `rust-piper` and `rust-whisper-tiny.en` to use the corresponding Candle files. When switching builds, activate the desired pair again. The listener defaults to port 8765. Use `--listen 127.0.0.1:8766` to keep the older Rust port.

Open **[http://127.0.0.1:8765](http://127.0.0.1:8765)** on the server machine. The library and management API accept only loopback clients and local hostnames. The executable embeds the UI and platform styles. No Node service or CDN is required.

1. Search **Models** for **Whisper Tiny.En** and **Piper Lessac**. Download both for a small English setup. The **Downloads** tab tracks the queue, extraction and retries. Downloads run one at a time and continue if you close the tab. Keep the server running.
2. Choose **Use model** or switch the active pair at the top. Selecting a model name shows its API ID, runtime support and file checksums. **Unload from memory** releases an idle model in the running process. Files stay installed and reload on the next request.
3. In **Playground**, generate and play speech or upload an audio file for transcription. Choose an optional [agent](#talk-to-soulsteads-harness) to hear a spoken reply.

The default catalog includes ten Safetensors and five GGUF Whisper checkpoints, English Wav2Vec2 Base 960h, NVIDIA Nemotron 3.5 ASR Streaming 0.6B, Piper, Phonon, Pocket TTS and, on Unix, Qwen3-ASR 0.6B. The optional ONNX build adds 26 ASR and 24 TTS presets. Additional configured adapters appear alongside them. Review server destinations before selecting one, since it will receive your audio or text. The library does not test adapter readiness or install external GPU runtimes.

### How switching works

Selections are saved atomically in `defaults.json` under `model_dir` (normally `~/.cache/agent-voice`). Without a saved selection, the service uses the first installed compatible preset in catalog order for that task. Configured servers require explicit selection. Omit `model` on the audio routes to use the default. Explicit model IDs always take priority.

CLI and UI installations become available on the next request. Use `soulsteads-voice activate piper` to save a default from the command line. A saved model missing from the current configuration causes an error until you select a replacement. HTTP turns also accept omitted `stt_model` and `tts_model`. WebSocket and LiveKit sessions keep the pair chosen at connection time. Omit `--stt-model` and `--tts-model` to use the saved pair when starting LiveKit.

## First round trip from the CLI

From the repository root, stop the server and restart it with the example agents. The basic example downloads about 220 MB of model files. The installer verifies SHA-256 before publishing the files. Model files stay under `~/.cache/agent-voice` by default.

```sh
cargo build --locked --release --example echo-agent
soulsteads-voice catalog
soulsteads-voice install whisper-tiny.en piper
soulsteads-voice --config examples/voice.toml serve
```

In another terminal, generate a WAV and send it back for transcription.

```sh
curl -f http://127.0.0.1:8765/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"piper","input":"The sky is blue and the sun is shining today.","voice":"0","response_format":"wav"}' \
  -o question.wav

curl -f http://127.0.0.1:8765/v1/audio/transcriptions \
  -F file=@question.wav -F model=whisper-tiny.en -F vad_filter=true
```

The OpenAI SDK can use `base_url="http://127.0.0.1:8765/v1"` and a placeholder API key. See [the Rust comparison client](rust/examples/compare.rs) for working calls. The service provides offline documentation at `/docs` and an OpenAPI schema at `/openapi.json`.

* **STT** accepts multipart `file`, `model`, optional `language`, `prompt` and `response_format` (`json` or `text`). JSON returns `{"text":"..."}`. Set `vad_filter=true` to skip silence. Upload at most 25 MiB and ten minutes of decodable audio. Most built-in recognizers process clips in 25-second windows, which can split words. Only compatible upstream servers accept prompts.
* **TTS** accepts JSON with `model`, `input` (1–4096 characters), optional `voice`, `speed` (0.25–4, default 1) and `response_format`. It returns binary MP3 by default. Other formats are WAV, FLAC, Opus in Ogg, AAC and raw 24 kHz mono signed little-endian PCM16. Use lowercase format names. Use `default`, a supported voice name or a numeric speaker ID. Individual models can restrict speed and voice selection.

## OpenAI-compatible audio URLs

Copy URLs for the running gateway from **Endpoints** in the model library. These are the default addresses.

| Client setting | URL |
| --- | --- |
| SDK base URL | `http://127.0.0.1:8765/v1` |
| ASR · POST multipart | `http://127.0.0.1:8765/v1/audio/transcriptions` |
| TTS · POST JSON | `http://127.0.0.1:8765/v1/audio/speech` |

We also accept `/audio/transcriptions`, `/audio/speech` and `/models` for clients that omit `/v1`. Send the installed model ID from `GET /v1/models`. For [streaming presets](#streaming-speech-on-cpu), `response_format="pcm"` returns binary audio as it is generated. SSE is unsupported. Local presets accept temperature 0 and return binary speech with `stream_format="audio"`.

### Run a client with fixed model names locally

For clients that require `whisper-1`, `tts-1` and `alloy`, try [the local configuration](examples/openai-local.toml).

```sh
soulsteads-voice install whisper-base piper
soulsteads-voice --config examples/openai-local.toml serve
```

```sh
cargo run --release --locked --example compare -- --tts tts-1 --stt whisper-1 --runs 3
```

The optional `[openai.models]` aliases point to local catalog IDs. Installed aliases appear in model discovery with an `alias_of` field. The example maps `alloy` to speaker 0 of the local voice through `[openai.voices]`. These names are routing choices and do not reproduce OpenAI voices. Explicit aliases stay pinned when you switch defaults.

### Forward requests to OpenAI or another speech server

The Rust service can send ASR and TTS to separate servers. [examples/openai.toml](examples/openai.toml) uses OpenAI’s full URLs for `gpt-4o-mini-transcribe` and `gpt-4o-mini-tts`. Set `OPENAI_API_KEY` in the server environment and start `soulsteads-voice --config examples/openai.toml serve`. Selecting a hosted model sends audio or text to its provider and may incur charges. Local presets continue to run locally.

For a self-hosted provider, set each server’s `task`, upstream `model` and one of the following in the trusted TOML configuration.

* `url` takes the complete endpoint, such as `http://localhost:9000/v1/audio/speech` or `http://localhost:9001/v1/audio/transcriptions`.
* `base_url` accepts a host (defaults to `/v1`), a base path such as `https://api.openai.com/v1`, or an already complete audio URL. Each route is appended at most once.

Use `token_env` for a bearer token environment variable and `voice` for a default TTS speaker. For compatible servers the gateway forwards ASR language, prompt and temperature, and TTS speed, voice and optional `instructions`. It requests JSON transcription and WAV synthesis, then converts the result to the client's requested format. Request bodies cannot specify the upstream address or credentials.

## Local models

The [Rust catalog](assets/rust-models.json) runs on CPU by default. See [native acceleration on Linux and macOS](#native-acceleration-on-linux-and-macos) for supported accelerators. Whisper, Wav2Vec2 and Piper use FFai Mercury and Candle. Use the following IDs with `install` and `/v1/audio/transcriptions`. Prefix them with `rust-` in ONNX builds.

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

Whisper IDs with `gguf` use [Candle Tiny English](https://huggingface.co/lmz/candle-whisper) or [Oxide Lab Turbo](https://huggingface.co/oxide-lab/whisper-large-v3-turbo-GGUF) weights. The other Whisper IDs use OpenAI Safetensors. Both large-v3 variants accept the Cantonese hint `yue`. Meta's Wav2Vec2 Base 960h uses greedy CTC decoding with overlapping audio windows. Expect uppercase English without automatic punctuation or word correction. Omit `language` or send `en` for English-only checkpoints.

`piper` reads Lessac's VITS weights directly from the ONNX file with a Rust reader and uses CMUdict for pronunciation. The ONNX file is a weight container. No native runtime is loaded for this implementation. Models are lazy-loaded and remain resident until unloaded. Check each model's license before deployment or redistribution.

On Unix, `qwen3-asr` uses the Qwen3-ASR 0.6B BF16 checkpoint (1.88 GB) with Rust CPU kernels and memory-mapped weights. BLAS and vDSP are disabled. The scalar fallback on x86 can be much slower than real time. First use can create a roughly 573 MiB decoder cache alongside the checkpoint. Set `QWEN_ASR_SIDECAR=0` to disable that cache. Use `rust-qwen3-asr` for this implementation when the ONNX feature is enabled. Omit the language to detect it automatically or pass a supported code such as `en`, `zh` or `yue`. Language selection and decoding state are per request. The `threads` setting applies to Qwen and Sherpa. Use `RAYON_NUM_THREADS` to limit Candle CPU parallelism.

### Local speech checkpoints

Build with `--features candle-tts` and adapt [examples/candle.toml](examples/candle.toml) to the checkpoint directories on this machine. Remove any unused sections. The Qwen3-TTS, OmniVoice and Voxtral adapters accept the default speed of 1. Use a named speaker for Qwen3-TTS and Voxtral. For OmniVoice, omit the speaker and optionally configure `instructions`.

For [Mistral Voxtral 4B TTS](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603), keep `params.json`, `tekken.json`, `consolidated.safetensors` and the complete `voice_embedding/` directory together. The Rust adapter uses preset voices. With the example configuration and server running, try

```sh
curl -fsS http://127.0.0.1:8765/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxtral-tts","voice":"neutral_male","input":"The microphone is ready.","response_format":"wav"}' \
  -o voice.wav
```

### Streaming speech on CPU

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

### NVIDIA Nemotron 3.5 ASR Streaming 0.6B

The default Rust build accepts `nemotron-3.5-asr-streaming-0.6b`. An ONNX-enabled build uses `rust-nemotron-3.5-asr-streaming-0.6b` for the same Rust engine. This is a local recognizer distinct from the separately hosted Transcribe 30B model. Use the [NVIDIA model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) to review its license and the quality tiers for 40 locales. The installer verifies NVIDIA’s 742 MB Q8_0 GGUF at a pinned revision. Eligible CPU projections stay packed by default. Allow several GB of RAM if you choose FP32. No NeMo, Python, ONNX Runtime or external process is used.

With the HTTPS build, install the model and start the server. For an offline build, use **Get files** and the import command in the library.

```sh
soulsteads-voice install nemotron-3.5-asr-streaming-0.6b
soulsteads-voice serve
```

From another terminal, submit a recording. The usual OpenAI-compatible route returns a single final transcript. Omit language or use `auto` for automatic selection. The library and `GET /v1/models` list accepted codes and locale hints.

```sh
curl -f http://127.0.0.1:8765/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming-0.6b -F language=en-US -F file=@question.wav
```

For live transcription without an agent, open `ws://127.0.0.1:8765/v1/audio/transcriptions/stream`. This is a Voice WebSocket extension. The multipart API does not implement SSE.

1. Send `{"model":"nemotron-3.5-asr-streaming-0.6b","language":"auto"}` as text within ten seconds. Wait for `ready` while weights load.
2. Send binary signed little-endian mono PCM16 at 16 kHz, at most 32,000 bytes per message. Frame boundaries need only align with samples. The engine processes 320 ms groups with per-connection attention, convolution and RNN-T state. Replace the displayed text on every `{"type":"partial","text":"…"}`.
3. Send `{"type":"commit"}` to flush the last short group. Read `{"type":"transcript","text":"…"}` before the server closes the connection. Each connection accepts ten minutes of audio with a 60-second input timeout. Close the stream to cancel.

Streaming refers to incremental output. A CPU may take longer than the audio duration to compute it. Measure on the deployment hardware. The voice-agent and LiveKit paths still recognize completed VAD turns.

### Optional ONNX catalog

The following [presets](assets/models.json) require `--features onnx`. This feature links Sherpa ONNX and ONNX Runtime and requires a C/C++ toolchain. For offline builds, prefetch the crate dependencies and set `SHERPA_ONNX_ARCHIVE_DIR` to the directory containing the matching 1.13.8 release archive. For archive-based offline installations supply the original `<directory>.tar.bz2` files to `install --from`.

| Model ID | Implementation and selection |
| --- | --- |
| `cohere-transcribe-2-nano` | Rust FFT frontend and ONNX Runtime, INT8. Defaults to automatic language. Optional two-letter language code. Uses the v2 decoder cache layout directly. |
| `parakeet-v3` | NVIDIA Parakeet TDT 0.6B v3, INT8, automatic language |
| `qwen3-asr` | Qwen3-ASR 0.6B, INT8, automatic language |
| `whisper-tiny`, `whisper-base`, `whisper-large-v3-turbo` | Multilingual Whisper, INT8. Defaults to English. Supply `language` for other languages. |
| `whisper-tiny.en`, `moonshine-tiny` | Small English recognizers |
| `sensevoice` | SenseVoice multilingual INT8 |
| `parakeet-110m`, `zipformer-tiny` | Compact English recognizers |
| `moonshine-base-es`, `moonshine-tiny-ja`, `moonshine-tiny-ko` | Spanish, Japanese and Korean Moonshine v2 models |
| `zipformer-tiny-es`, `zipformer-tiny-it`, `zipformer-tiny-pt` | Telegram TinyASR for Spanish, Italian and Portuguese |
| `moonshine-base-en`, `moonshine-base-ar`, `moonshine-base-uk`, `moonshine-base-vi` | English, Arabic, Ukrainian and Vietnamese Moonshine v2 |
| `dolphin-base`, `paraformer-zh` | Multilingual Dolphin Base CTC and Chinese Paraformer Small |
| `fastconformer` | NVIDIA CTC, automatic recognition for Belarusian, German, English, Spanish, French, Croatian, Italian, Polish, Russian and Ukrainian |
| `canary-flash` | NVIDIA Canary 180M Flash. Select `language` from `en` (default), `es`, `fr` or `de`. |
| `omnilingual-300m` | Meta Omnilingual ASR 300M CTC v2, automatic language |
| `piper`, `piper-es`, `piper-de`, `piper-fr` | English Lessac, Spanish DaveFX, German Thorsten or French Siwis. Use voice 0. |
| `piper-en-gb`, `piper-it`, `piper-pt`, `piper-nl` | British English Alan, Italian Paola, Brazilian Portuguese Faber and Dutch Ronnie |
| `piper-ar`, `piper-hi`, `piper-uk`, `piper-vi` | Arabic Kareem, Hindi Rohan, Ukrainian Lada and Vietnamese Vais1000 |
| `melo-en`, `melo-zh-en` | MeloTTS English and Chinese with English |
| [`chatterbox`](https://huggingface.co/onnx-community/chatterbox-ONNX) | Resemble AI Chatterbox Original, English, 1.55 GB. [Voice setup](#chatterbox-speech) |
| [`chatterbox-turbo`](https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX) | Resemble AI Chatterbox Turbo, English with expressive tags, 2.26 GB. [Voice setup](#chatterbox-speech) |
| `pocket-tts-int8` | Kyutai Pocket TTS, English. Use `bria` (default), `loona` or a named speaker, speed 1. |
| `kokoro-multi` | Kokoro 1.1 INT8 with Chinese and US English lexicons |
| `kitten-mini` | Kitten Mini 0.8, English |
| `kokoro`, `kokoro-int8` | English Kokoro 82M, full and INT8 versions |
| `kitten` | Kitten Nano 0.8, voices 0–7 |
| `supertonic-2`, `supertonic-3` | Supertonic 2 and 3 INT8 |

The service reports supported hints in `GET /v1/models` for presets with a fixed set. Pass `language` in a transcription request, an HTTP or WebSocket turn, or `--language` to the LiveKit client. For automatic-language presets, omit the hint. For Pocket TTS, configure authorized reference audio by name in the server TOML. Voice uses up to the first ten seconds of a mono PCM16 WAV at 24 kHz, with a one-second minimum.

```toml
[pocket_voices]
narrator = "/path/to/authorized.wav"
```

The installer uses [Sherpa's ASR](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) and [TTS](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) releases. The pinned runtime includes phonemization for the local English voices. After installation the built-in presets run offline. Optional libraries may download weights on first use. Clients cannot supply a model path, network address or command to load.

### Chatterbox speech

Install either English preset from **Models** or use the CLI to install both. Voice runs the tokenizer, speech token generation and playback in Rust. The four neural networks use ONNX Runtime, with Q4 weights for the language model. No Python service is required.

```sh
cargo build --locked --release --features https,onnx
target/release/soulsteads-voice install chatterbox chatterbox-turbo
target/release/soulsteads-voice serve
```

```sh
curl -fsS http://127.0.0.1:8765/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","input":"Oh, that was funny! [chuckle] How are you today?","voice":"default","response_format":"wav"}' \
  -o reply.wav
```

Choose `chatterbox` for Original or `chatterbox-turbo` for Turbo. Only Turbo supports expressive tags such as `[laugh]` and `[chuckle]`. Both accept speed 1 and produce 24 kHz mono speech. With `response_format: "pcm"`, playback receives each completed text segment as it becomes available. A short prompt returns one segment. Interruptions can stop generation between speech tokens. This integration omits the separate PerTh watermarking step.

The first request loads all four graphs. Allow a longer client timeout for cold starts, especially with Original on CPU. Voice keeps the model and the most recent reference conditioning in memory until you unload the model or stop the service.

Both bundles include the same `default_voice.wav` from the Original export. To use your own voice, add named references to the server TOML and restart. Use only recordings you have permission to use. Use 6–10 seconds of clear speech from one speaker in a mono 24 kHz PCM16 or float32 WAV. [Turbo requires more than five seconds](https://github.com/resemble-ai/chatterbox/blob/master/src/chatterbox/tts_turbo.py). Original accepts at least one second. Voice reads up to ten seconds. Set `default` here to override the bundled recording.

```toml
[chatterbox_voices]
narrator = "/path/to/authorized.wav"
```

Send `"voice":"narrator"` to select the recording. The library and `GET /v1/models` expose voice names. Clients cannot pass recording paths. For offline installation, place the files listed in [the catalog](assets/models.json) directly under `chatterbox-onnx-q4/` and `chatterbox-turbo-onnx-q4/` in your mirror. Keep each `.onnx_data` beside its graph. Run `install --from MIRROR chatterbox chatterbox-turbo` to verify and install both bundles.

With both models installed, run `cargo test --locked --features onnx chatterbox_audio -- --ignored` to exercise synthesis and model unloading. Set `VOICE_TEST_MODEL_DIR` if you use a custom cache directory.

### Local audio GGUF files

Register trusted files at startup using [examples/gguf.toml](examples/gguf.toml). Each section name becomes a model ID for the web library, `/v1/models`, the OpenAI audio endpoints and voice sessions. Weights load on first use. Clients choose IDs and cannot submit filesystem paths. Keep the following companion files in the same directory as the weights.

| Checkpoint layout | Companion files | Device behavior |
| --- | --- | --- |
| Whisper with Candle tensor names (`model.encoder.*`, `model.decoder.*`) | `config.json`, `tokenizer.json` | Uses `candle_device` on CPU, CUDA or Metal. Optional [speculative decoding](#speculative-decoding-for-whisper). |
| NVIDIA Nemotron 3.5 ASR Streaming 0.6B | Self-contained GGUF with embedded RNN-T vocabulary and prompts | Q8_0 matrix projections on supported devices. CUDA, Vulkan and WebGPU also run attention and keep its per-stream key/value cache on the device. |
| Gradium Phonon 31M English | `config.json`, `tokenizer.json`, `default-voice.safetensors` | CPU and CUDA keep Q8_0 and Q4_K projections packed. Vulkan, WebGPU and Metal run Q8_0 projections and expand Q4_K at load time. |
| Kyutai Pocket TTS English, six-layer flow LM | `tokenizer.json`, `alba.safetensors`, `marius.safetensors` | Packed Q8_0 on all supported devices and packed Q4_K on CPU and CUDA. Voice caches use FP32. |

GGUF describes the container. The engine still needs matching tensor names, shapes, tokenization and model architecture. Startup rejects unknown layouts, incomplete tensor data and missing companion files. Use verified files from a trusted source. Local registrations bypass the catalog downloader and its checksum verification.

#### GGUF tensor formats

Voice reads single-file, little-endian GGUF v1–v3 for the four layouts above. File labels such as `Q4_K_M` and `Q4_K_S` describe recipes. The reader checks the type of each tensor independently. Split checkpoints, legacy whisper.cpp GGML files (including renamed `.gguf` files), retired type IDs and unrecognized architectures are unsupported.

| Storage | Supported tensor types |
| --- | --- |
| Floating point | F64, F32, F16, BF16, F8_E4M3 |
| Integer | I64, I32, I16, I8 |
| Block quantization | Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 |
| K-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K |
| IQ | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS |
| Ternary and FP4 | TQ1_0, TQ2_0, PTQ1_0, MXFP4, NVFP4 |

The `hardware` command lists the original `tensor_types` and the number of `translated_tensors` per installed GGUF. For types outside the shared Candle and xn loader support, the Rust reader converts blocks to FP32 as requested, leaving the file unchanged. A Whisper checkpoint with any translated tensors loads entirely in FP32. Allow extra RAM or VRAM for expanded weights. The count describes file conversion, independent of the device's packed kernels.

#### Speculative decoding for Whisper

A draft model proposes tokens and the target verifies them together, correcting the first disagreement. To try this with Tiny English, install both checkpoints and edit the paths in [whisper-draft.toml](examples/whisper-draft.toml) to match your cache.

```sh
soulsteads-voice install whisper-tiny.en-gguf-q80 whisper-tiny.en-gguf-q40
soulsteads-voice --config examples/whisper-draft.toml serve
```

Send `model=assisted-whisper` to `/v1/audio/transcriptions`. Compare it with `whisper-tiny.en-gguf-q80` alone on the same audio. The example uses two Tiny networks with different weight precision. In local CPU testing this increased latency. Both encoders run and both models occupy memory. A smaller, accurate draft is preferable.

Set `draft` to a different Whisper GGUF with identical tokenizer JSON, vocabulary size and mel bins, and at least as much decoder context. `draft_tokens` ranges from 1 to 8 and defaults to 4. The model library and `/v1/models` show this limit. Omit both settings to disable speculation. This feature applies only to Whisper GGUF.

#### Convert Pocket TTS

To create a Pocket GGUF from the installed English bundle, run this Rust example. The default writes `pocket-tts.q8.gguf`. Pass `--quant` with `q8`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q2k`, `q3k`, `q4k`, `q5k` or `q6k`. All options quantize only the flow transformer projections and preserve the original files. Adjust the directory if you changed `model_dir`.

```sh
cargo run --release --locked --example pocket_gguf -- "$HOME/.cache/agent-voice/rust-pocket-tts" --quant q4k
```

Register the resulting path under `[gguf.pocket-local]` in your TOML. Use `soulsteads-voice --config voice.toml catalog` to check registration. The built-in `pocket-tts` ID continues to use its original Safetensors weights.

#### Packed weights and checkpoint loading

By default, Nemotron, Phonon and Pocket TTS keep eligible Q8_0 linear layers packed on CPU, CUDA, Vulkan, Metal and WebGPU. Nemotron still computes audio features, maintains the convolution and prediction histories and searches the RNN-T vocabulary on CPU. The speech codecs and voice caches remain in floating point.

On CPU, Nemotron can also keep individual Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q5_K and Q6_K projections packed. Phonon and Pocket TTS can mix those eight formats on CPU when every flow transformer projection uses one of them. The Q8_0 and Q4_K paths require uniform flow projections. Other mixtures expand to floating point. For packed Phonon Q4_K on CUDA, Phonon Q8 on Vulkan and Metal, Phonon on WebGPU, and Pocket on all GPU backends, Voice caches the speaker prefix, processes the text and first generation token together and reads each PCM frame and its stop signal in a single transfer. CUDA and Metal split long Q8_0 Pocket prompts into groups of at most 16 rows to avoid temporarily expanding weights. The same limit applies to Phonon Q8 on Metal. Phonon Q8 on CUDA keeps the ptts BF16 engine and its separate codec stream.

The Rust `audio-cuda` backend compiles a Q4_K device kernel with `nvcc`. It uploads each 144-byte GGUF block unchanged and decodes its 256 weights during multiplication. The kernel handles a single audio step or up to four prompt rows per warp. Activations stay in FP32 on the same CUDA stream. The 24 projection matrices occupy 10.125 MiB for Phonon and 40.5 MiB for English Pocket TTS, compared with 72 MiB and 288 MiB in FP32. These figures cover only the projection weights.

On CUDA, Vulkan and WebGPU, each eligible Nemotron layer uploads the normalized attention input once. The device computes queries, keys, values, relative-position scores, softmax and the output projection. Only the projected output returns to the host. Each feed-forward pair also runs on the device with its biases and SiLU activation. CUDA and Metal split long Q8_0 position projections into tiles of up to 16 rows to avoid an FP32 copy of the weight.

With packing enabled, device attention requires Q8_0 query, key, value, position and output matrices. Mixed-precision layers can still group compatible projections and use CPU attention. The dense setting also supports device attention. CPU and Metal keep their attention histories in host memory.

Each stream has an independent key/value cache. Attention sees the previous 56 frames and up to four new frames. Each GPU layer reserves 72 rows so it can append several chunks before moving the retained history. Across 24 layers this uses **13.5 MiB per stream** in FP32. The `hardware` command reports the planned layer count and buffer size under `gguf.<model>.attention.gpu_layers` and `gpu_kv_bytes_per_stream`. The estimate excludes temporary tensors, allocator overhead and shared weights.

Use `packed_q8 = false` at the top of the TOML or within a Nemotron, Phonon or Pocket `[gguf.name]` section to use dense projections. The independent `packed_q4k` setting also defaults to true. Set it to false globally or per registered voice to expand Q4_K weights during loading. A per-model setting overrides the global default. Registered Nemotron checkpoints use the packed backend only if at least one projection is Q8_0. Dense projections in a mixed Nemotron checkpoint stay dense. Restart after replacing a registered checkpoint with a different precision layout so device selection uses the new weights. Packed weights reduce memory use. Dense weights can be faster on CPUs without optimized integer kernels. Compare warm requests on your device before choosing a configuration. Differences in arithmetic can change the transcript or generated audio.

```toml
audio_device = "auto"
packed_q8 = true
packed_q4k = true

[gguf.meeting]
path = "/models/nemotron/nemotron-3.5-asr-streaming-0.6b.q8_0.gguf"

[gguf.narrator]
path = "/models/pocket/pocket-tts.q8.gguf"
device = "cpu"
packed_q8 = false
```

Enable the optional `gguf-mmap` Cargo feature to map Nemotron and Pocket GGUF files during loading. WebGPU, packed Vulkan and Metal, and packed CUDA Q4_K also map Phonon GGUF files. The loader takes a shared file lock and reads through a private, read-only mapping. It uses buffered reads if mapping fails. A lock conflict fails the load. The mapping is released once the backend has loaded its own weights. The default build uses buffered reads.

**Use mapping only with immutable checkpoints.** File locks are advisory. Replace a file by renaming a completed new file into place. Never truncate or modify a mapped file in place. Unload the model to pick up a replacement.

Run `soulsteads-voice --config voice.toml hardware --probe` to see installed GGUF models, selected devices and the sizes of Q8_0 and Q4_K projection data on disk and in FP32. These figures exclude other tensors, caches, device-specific packing overhead and workspaces. The Models detail view, `/api/library` and `/v1/models` report the effective packing policy for eligible GGUF models. The JSON fields are `packed_q8` and `packed_q4k`.

### Native acceleration on Linux and macOS

Both systems use CPU by default. Set `audio_device = "auto"` to probe compiled audio backends at startup. Voice tries CUDA, Metal, WebGPU and Vulkan in order, skips known software renderers and uses CPU if no probe succeeds. Explicit devices bypass automatic selection. A probe cannot guarantee a model will fit in memory, and load failures are surfaced to the caller. Choose a build and set the top-level TOML options before any model sections. The `audio_device` and `candle_device` settings are independent.

| Models | Setting | Linux | macOS on Apple Silicon |
| --- | --- | --- | --- |
| Nemotron 3.5 ASR Streaming, Phonon and Pocket TTS | `audio_device` | `cpu`, `cuda`, `vulkan`, `webgpu` | `cpu`, `metal`, `webgpu` |
| Whisper, including custom directories, and Wav2Vec2 | `candle_device` | `cpu`, `cuda` | `cpu`, `metal` |
| VibeVoice Realtime, Qwen3-TTS, Voxtral TTS and OmniVoice | `candle_device` with `candle-tts` | `cpu`, `cuda` | `cpu`, `metal` |

**Linux** — [examples/webgpu.toml](examples/webgpu.toml) selects the native wgpu adapter. This runs in the server and requires no browser. A Vulkan compute driver is recommended. Software adapters can be very slow.

```sh
cargo build --release --locked --features webgpu
target/release/soulsteads-voice hardware --probe
target/release/soulsteads-voice --config examples/webgpu.toml serve
```

**macOS** — Install the Xcode Command Line Tools. Use [examples/metal.toml](examples/metal.toml) to select Apple Metal for both settings. Omit `candle-tts` if you only need Whisper, Wav2Vec2, Pocket TTS, Phonon and Nemotron. Phonon uses BF16 Metal kernels and expands quantized GGUF linears on load.

```sh
cargo build --release --locked --features metal,candle-tts
target/release/soulsteads-voice hardware --probe
target/release/soulsteads-voice --config examples/metal.toml serve
```

Run `soulsteads-voice hardware` for a JSON list of compiled backends. Adding `--probe` initializes each compiled backend and checks matrix multiplication. Audio backends with packed Q8_0 also execute a tiny in-memory GGUF at three batch sizes. See `probe.ok` for the result. CPU and CUDA report a separate `q4k_probe.ok` after comparing 1, 4 and 17 rows against a CPU reference. Automatic device selection checks the precision requested by each model. Check the adapter name for software drivers such as llvmpipe. Probing requires no model downloads. Run a speech round trip to check model memory requirements and kernels.

A `device` inside a `[gguf.name]` section overrides `audio_device`. The `webgpu` device supports Phonon Q8_0 and Q4_K, including explicit overrides for registered checkpoints. Set `XN_WEBGPU_DEVICE` to select a raw adapter index. The model library and `GET /v1/models` show the effective backend. Drivers initialize on model load, automatic selection or explicit probe.

Safetensors Whisper uses Mercury on CPU and Candle’s greedy text decoder on CUDA and Metal. GGUF Whisper uses Candle on all three devices. These decoders can produce different transcripts. Piper and Qwen3-ASR remain on CPU. Sherpa uses `provider`.

### Native CUDA and Vulkan audio

Linux builds can combine accelerator features. For example, build with `--features candle-cuda,vulkan` and set

```toml
candle_device = "cuda"
audio_device = "vulkan"
```

| Build command | Requirements |
| --- | --- |
| `cargo build --locked --release --features vulkan` | Vulkan SDK with `glslc` on PATH at build time, Vulkan loader and a compute driver at runtime |
| `cargo build --locked --release --features audio-cuda` | NVIDIA CUDA Toolkit with `nvcc`, CUDA driver, cuBLAS and cuRAND. Use an Ampere or newer GPU for Phonon BF16. Set `CUDA_COMPUTE_CAP=80` for a build targeting SM 8.0 without a visible GPU. |
| `cargo build --locked --release --features candle-cuda` | NVIDIA CUDA Toolkit with `nvcc`, CUDA driver, CUDA runtime, cuBLAS and cuRAND. Safetensors Whisper and Wav2Vec2 run in FP32. Plan for additional RAM and VRAM beyond the download size. |
| `cargo build --locked --release --features candle-cuda,candle-tts` | Same toolkit, plus a BF16-capable GPU for speech synthesis. |
| `cargo build --locked --release --features audio-cuda,vulkan` | Both toolchains. Select the device through TOML. |

The `vulkan` feature includes packed kernels through wgpu. For packed Nemotron, Phonon and Pocket GGUF models, Voice checks that wgpu selected Vulkan and that its adapter name matches the native Vulkan selection. The hardware report labels this path `wgpu-vulkan`. Vulkan's `probe.ok` covers both direct and packed kernels. The `native_probe.ok` field reports direct Vulkan independently for dense models and Phonon Q4_K. In `auto` mode these models can use direct Vulkan even when the packed probe fails. A separate `webgpu` feature enables the explicit `audio_device = "webgpu"` option.

Vulkan may select a software driver. On a multi-GPU host, set `XN_VULKAN_DEVICE` and `XN_WEBGPU_DEVICE` to the indices of the desired GPU in each runtime. Enumeration order can differ, and identical adapter names cannot distinguish two cards of the same model. If the backend or name check fails, align the selections or set `packed_q8 = false`. CUDA uses device zero after `CUDA_VISIBLE_DEVICES` filtering. For a combined build, set `audio_device = "cuda"` globally and `device = "vulkan"` on a specific GGUF entry to split models between backends.

Add `https` to the feature list for in-app downloads. Accelerator memory usage can exceed the GGUF file size. Expanding Nemotron to FP32 requires several GB. Measure latency on the deployment machine, especially for small batches that transfer intermediate results between host and device.

**DGX Spark (GB10, Linux AArch64):** With CUDA 13.0 and `nvcc` on `PATH`, build for compute capability 12.1. The current `qwen-asr` dependency uses ARM dot-product instructions in its CPU kernels, so a generic AArch64 build can fail with `instruction requires: dotprod`, even when testing other models. Enable the feature for this build only on a CPU that reports `asimddp` (such as GB10):

```sh
CUDA_COMPUTE_CAP=121 RUSTFLAGS='-C target-feature=+dotprod' \
  cargo build --locked --release --features audio-cuda
```

Do not use that binary on an ARM CPU without dot-product support.

### ONNX GPU providers and additional voices

Choose a configuration file with `soulsteads-voice --config FILE serve`. Copy only the sections you need to `voice.toml`. Relative paths resolve from the working directory. The service lists configured adapters before loading their weights. Listing a model does not verify hardware availability.

For ONNX GPU inference with Sherpa, Chatterbox or Cohere, build with `--features cuda` or `--features coreml` and set top-level `provider = "cuda"` or `provider = "coreml"`. Set `SHERPA_ONNX_LIB_DIR` at build time to a compatible Sherpa ONNX shared library directory with a matching GPU-enabled ONNX Runtime. Provider and operator availability depend on the platform. Verify device use on the target machine.

### Migrating optional model configurations

The embedded interpreter and `python-sdks` feature have been removed. Legacy sections are rejected at startup. No model is automatically redirected to a server. Add only trusted paths and destinations.

| Former adapter | Rust configuration |
| --- | --- |
| `[whisper]` | Use a built-in Whisper ID or `[local.name]` with `engine = "whisper"` and a local `directory` containing `model.safetensors`, `tokenizer.json` and `config.json`. CTranslate2 weights and prompt settings require a different backend. |
| `[qwen_tts]`, MLX OmniVoice | Build with `--features candle-tts` and edit [the local checkpoints example](examples/candle.toml). Use compatible upstream checkpoint files and select CPU or CUDA with `candle_device`. The optional tokenizer training dependency uses a C++ build step. MLX quantized weights are not interchangeable. |
| `neutts = true` | Build with `--features neutts` and edit [the NeuTTS configuration](examples/neutts.toml). This integration loads the operator-provided native 2.0.1 runtime, voice data and model. Use only trusted, verified vendor binaries. |
| Other `[mlx]` models | [Explicit local server mappings](examples/apple.toml) cover Fish Drama 3, Breeze 2, Ming, Fish S2 Pro, Phonon and other specialist voices. These require a separately running compatible server. Configure its own model-specific generation options there. |
| CUDA services | [NVIDIA example](examples/nvidia.toml) shows local Whisper Turbo and separately served Qwen3-TTS and Nemotron 3.5 Transcribe 30B. The latter uses WAV input at `/v1/chat/completions`. |

`cuda` and `coreml` apply to ONNX presets. Shared ONNX builds require the accompanying shared libraries on the loader path or beside the executable. LiveKit uses the native WebRTC SDK. These integrations are outside the pure Rust build.

## Connect Soulsteads Model Router

Use [Model Router](https://github.com/soulsteads/soulsteads-model-router) to put a scoped bearer key in front of the two local audio endpoints. Start Voice first and choose an installed local preset for each task. In a separate terminal, create a fresh private directory and export the pair.

```sh
voice_router=$(mktemp -d)
openssl rand -hex 32 > "$voice_router/client.key"
chmod 600 "$voice_router/client.key"
soulsteads-voice router-config --key-file "$voice_router/client.key" > "$voice_router/router.json"
soulsteads-router --check-config "$voice_router/router.json"
soulsteads-router "$voice_router/router.json"
```

Use `http://127.0.0.1:14821/v1` with the contents of `client.key` as the bearer key, `local-stt` for transcription and `local-tts` for speech. The export prints JSON accepted by the Router and includes only the key path. It creates a standalone loopback configuration. To use an existing Router, merge the audio routes, aliases and credential into its configuration and validate before restarting.

Use the same `--config` before `router-config` as you used before `serve`. The export pins the current model IDs. Regenerate after changing the pair. Configured forwarding servers and non-catalog adapters are excluded. Set `--port` to change the Router listener and `--voice-port` to change the audio backend port.

## Agent conversations

[examples/voice.toml](examples/voice.toml) configures a local ACP echo process and a sample A2A URL. Try a complete audio turn with the WAV above.

```sh
curl -f http://127.0.0.1:8765/v1/voice/turns \
  -F file=@question.wav -F agent=echo -F stt_model=whisper-tiny.en \
  -F tts_model=piper -F voice=0 -o answer.wav
```

Each HTTP turn starts a new conversation. For **Agent Client Protocol** use a trusted stdio command array and optional absolute `cwd`. The client collects assistant text chunks, excludes thoughts and cancels permission prompts. Run the agent with the minimum permissions needed. For **A2A** configure its JSON-RPC endpoint and `version = "1.0"` or `"0.3"`. The client handles blocking message and task replies, text artifacts and context IDs. Only the transcript goes to the agent.

### Talk to Soulsteads Harness

In **Playground**, upload an audio clip and select a configured agent under **Send transcript to**. Choose **Send to agent** to get a playable reply using the active speech model. The default **No agent** keeps the transcript in the transcription workflow.

To let [Agent Harness](https://github.com/soulsteads/soulsteads-agent-harness) use a [decision routing policy](https://github.com/soulsteads/soulsteads-model-router/blob/main/docs/ROUTING.md#route-generation-with-a-decision-model), configure a Router Chat Completions policy named `smart` or substitute your own chat alias. Give Harness its own credential with the policy, judge, target and route grants. The standalone audio credential above only grants speech and transcription.

1. Copy [the Harness profile](examples/harness-agent.toml) and [the Voice configuration](examples/harness.toml) into a private directory. Edit the absolute paths. Set both workspace paths to the same directory and create the private Harness state directory. The example grants no tools.
2. Set `HARNESS_BASE_URL` to the Router URL including `/v1` and supply `HARNESS_API_KEY` privately in the gateway environment. The ACP process receives only the names listed in `pass_env` in addition to a minimal environment for process startup. A missing value stops startup of that agent.
3. Start `soulsteads-voice --config /absolute/private/harness.toml serve`. Choose **harness** in Playground and send a clip. A decision policy can send the latest transcript to its configured judge even if the chosen generator is local. Review those destinations and the Harness session retention settings before use.

### Live microphone and speaker interruption

Connect a WebSocket to `ws://127.0.0.1:8765/v1/voice/realtime`. Send an initial text frame within ten seconds.

```json
{"agent":"echo","stt_model":"whisper-tiny.en","tts_model":"piper","voice":"0"}
```

After `ready`, send continuous binary mono PCM16 little-endian at 16 kHz, including silence, ideally 640 bytes every 20 ms. Keep recording during playback. Use acoustic echo cancellation or headphones. Earshot implements WebRTC voice detection in Rust. It responds to any speaker. It confirms 100 ms of speech with 200 ms of pre-roll and ends after 500 ms of silence by default. Adjust `[vad]` for live sessions. Continuous speech is split at 60 seconds.

Text events carry a `type` of `speech_started`, `speech_stopped`, `transcript`, `reply`, `interrupted`, `done` or `error`. Play binary output frames as 24 kHz mono PCM16. **Flush client playback immediately on `interrupted`.** The client may also send `{"type":"interrupt"}`. The server cancels the pending turn and drops stale output. Phonon, Pocket TTS and VibeVoice Realtime stop at an audio callback. Buffered engines may finish the current phrase in their worker. Cancelling an A2A HTTP call does not guarantee cancellation of remote work. Recognition happens at the end of each utterance and replies are synthesized in short sections.

### Tune voice activity and interruptions

In **Playground → Voice activity detection**, select an audio file, adjust the settings and choose **Test detection**. The local preview measures the first confirmed onset, when the same recording would interrupt an active reply, the number of turns and the audio retained. It runs the Rust detector without calling ASR or an agent. **Filter this upload** applies the settings to Playground requests. **Server configuration** shows the TOML to save for future sessions. Preview changes are local to this page.

To require stronger, more sustained speech during a reply, try this starting point. Tune RMS for your actual microphone level. Timing settings use multiples of 20 ms.

```toml
[vad]
mode = 2
onset_ms = 100
min_rms = 80
silence_ms = 500
pre_roll_ms = 200
tail_ms = 120
interrupt_ms = 180
interrupt_min_rms = 300
max_speech_ms = 60000
```

| Setting | Default | Effect |
| --- | --- | --- |
| `mode` | 2 | Earshot noise rejection from 0 to 3. Higher settings reject more noise and can miss soft speech. |
| `onset_ms` | 100 | Require 20–500 ms of consecutive voiced frames to start a turn. |
| `min_rms` | 0 | Minimum frame RMS in signed PCM16 amplitude units, 0–32767. Zero disables the extra gate. |
| `silence_ms` | 500 | Wait 100–3000 ms of unvoiced audio to end a turn. |
| `pre_roll_ms` | 200 | Include 0–1000 ms before the confirmed speech sequence. |
| `tail_ms` | Same as silence | Keep 0 to `silence_ms` of trailing silence. Trimming does not shorten the decision time. |
| `interrupt_ms` | Same as onset | Require 20–1000 ms to interrupt a pending reply. Zero disables automatic interruption and ignores incoming speech during a reply. |
| `interrupt_min_rms` | Same as minimum RMS | Separate 0–32767 gate for starting speech during a reply. |
| `max_speech_ms` | 60000 | Cap each turn including pre-roll at 1000–60000 ms. Must cover pre-roll plus either onset. |

The server configuration applies to WebSocket and LiveKit sessions. To override a WebSocket session, include a `vad` object in the initial message. The server returns effective settings in `ready`. Between utterances, send `{"type":"configure_vad","vad":{"interrupt_ms":240}}` to change just one field. An accepted update returns `vad_configured` and clears unconfirmed pre-roll. An invalid or mid-utterance update returns `error` without changing settings. Use JSON null to restore inheritance for optional thresholds and tail duration. Send `{"type":"commit"}` to finish confirmed speech immediately. Manual `interrupt` remains available even with automatic interruption disabled.

For a single HTTP transcription or voice turn, pass `-F vad_filter=true` to use server defaults, or `-F 'vad={"mode":1,"silence_ms":360,"tail_ms":80}'` to enable filtering with overrides. Omitted fields inherit the server settings. Interruption thresholds are only used for live replies. The VAD detects speech from anyone, so use headphones or echo cancellation to prevent speaker feedback.

### LiveKit

Build with `cargo build --release --locked --features livekit`. The Rust SDK downloads WebRTC and requires a recent C++ compiler (tested with Clang 22), pkg-config and GLib development headers on Linux. Set `LIVEKIT_URL` and `LIVEKIT_TOKEN` for a dedicated voice participant with publish and subscribe permission. Give the microphone participant a different identity. Run from the repository root with the example agent or configure your own.

```sh
soulsteads-voice --config examples/voice.toml livekit \
  --caller alice --agent echo --stt-model whisper-tiny.en --tts-model piper
```

The Rust RTC client subscribes only to the named caller's microphone, publishes one speech track to the room, and clears the native queue on interruption. Use one caller per private room. Everyone subscribed to the output can hear the reply.

## Checks

```sh
cargo fmt --all -- --check
cargo test --workspace --locked
node --test assets/web/tests/*.test.mjs
# After installing whisper-tiny.en and piper in the default cache
cargo test --release --locked local_audio_round_trip -- --ignored
cargo test --release --locked explicit_device_round_trip -- --ignored
# Also install wav2vec2-base-960h for these checks
cargo test --release --locked wav2vec_audio_round_trip -- --ignored
# On an NVIDIA GPU with the CUDA toolkit
cargo test --release --locked --features candle-cuda candle_cuda_round_trip -- --ignored
# On Unix with qwen3-asr and piper installed
cargo test --release --locked qwen_audio_round_trip -- --ignored
# With whisper-tiny.en, phonon-31m-en and pocket-tts installed
cargo test --release --locked streaming_speech_round_trip -- --ignored
# With vibevoice-realtime-0.5b installed
cargo test --release --locked --features candle-tts vibevoice_first_chunk -- --ignored
# With local-tts and local-stt set up as in examples/gguf.toml
VOICE_TEST_GGUF_CONFIG=voice.toml cargo test --release --locked registered_gguf_round_trip -- --ignored
# With Nemotron streaming and Piper installed
cargo test --release --locked nemotron_stream_matches -- --ignored
# With the same models on Vulkan, including a software driver
cargo test --release --locked --features vulkan nemotron_stream_vulkan -- --ignored
cargo clippy --locked --all-targets -- -D warnings
# With optional SDK and WebRTC build dependencies
# With the native CUDA and Vulkan build dependencies and CUDA libraries
cargo test --locked --all-features
# On the corresponding driver and device
cargo test --locked --features webgpu webgpu_projection -- --ignored
# With both GGUF Tiny English presets, Turbo Q4_0 and Piper installed
cargo test --release --locked --bin soulsteads-voice -- --ignored whisper_gguf_draft_round_trip whisper_turbo_gguf_round_trip

# With Phonon Q8, converted Pocket Q5_K and Whisper Tiny English installed
cargo test --release --locked streaming_speech_mixed_gguf -- --ignored

# With Phonon Q8, Pocket TTS and Whisper Tiny English installed
cargo test --release --locked --features webgpu streaming_speech_webgpu -- --ignored --nocapture
cargo test --locked --features metal metal_projection -- --ignored
# On Apple Silicon with Whisper Tiny English, Wav2Vec2 Base 960h and Piper
cargo test --release --locked --features metal candle_metal_round_trip -- --ignored
cargo test --locked --features vulkan vulkan_projection -- --ignored
cargo test --locked --features audio-cuda cuda_projection -- --ignored
cargo test --locked --features audio-cuda cuda_q4k_projection -- --ignored
# With Phonon Q4_K, converted Pocket Q4_K and Whisper Tiny English installed
VOICE_TEST_AUDIO_DEVICE=cuda cargo test --release --locked --features audio-cuda \
  --bin soulsteads-voice streaming_speech_q4k -- --ignored --nocapture
```

To require hardware in the two streaming tests, preinstall Nemotron, Piper, Whisper Tiny English, Phonon and Pocket TTS in `VOICE_TEST_MODEL_DIR`, then run:

```sh
VOICE_TEST_AUDIO_DEVICE=vulkan cargo test --release --locked --features vulkan \
  --bin soulsteads-voice -- --ignored --nocapture --test-threads=1 \
  nemotron_stream_matches streaming_speech_round_trip
```

For NVIDIA, use `VOICE_TEST_AUDIO_DEVICE=cuda` and `--features audio-cuda` (see the DGX Spark build flags above). Nemotron runs fragmented PCM transcription over a loopback WebSocket; Phonon and Pocket TTS stream PCM and report time to first audio on the client. Piper generates the ASR fixture and Whisper checks the synthesized speech on CPU. These tests do not use a physical microphone.

The Rust tests use temporary model directories, generated audio and loopback fixtures. To benchmark installed models, run `cargo run --release --locked --example compare -- --runs 5`. Supply multiple base URLs via `--urls` for a comparison. The workspace patch in `rust/tokenizer-regex` adapts the two regex methods used by tokenizers to fancy-regex. This avoids pulling a C implementation through additive dependency features. Run `cargo tree --locked --edges normal,build` to inspect the default graph.

## License

Soulsteads Agent Voice is licensed under the [Apache License, Version 2.0](LICENSE).
See [NOTICE](NOTICE) for attribution. Downloaded model weights and third-party dependencies retain their respective licenses.

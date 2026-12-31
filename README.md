# Soulsteads Voice

`soulsteads-voice` is a Rust service for local transcription, speech synthesis and voice conversations with ACP or A2A agents. It serves the model library, OpenAI-compatible audio routes and interruptible WebSocket sessions on one listener. LiveKit is an optional native build feature. All 48 built-in models run without a Python installation.

**Keep this unauthenticated service on a trusted machine.** Anyone with API access can invoke configured agents. Use authentication, origin controls, TLS and request limits before exposing inference. Keep the library and `/api/` management routes private.

## Build and open the model library

Use Rust 1.92 or newer, a C/C++ toolchain and FFmpeg on PATH for compressed formats (including the default MP3 response) and uncommon WAV inputs. Initialize the pinned [Soulsteads Platform](https://github.com/soulsteads/soulsteads-platform) submodule before building.

```sh
git submodule update --init --recursive
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
soulsteads-voice serve
```

The default CPU build links Sherpa ONNX statically. Its build script fetches a native release. For offline builds prefetch Cargo dependencies and set `SHERPA_ONNX_ARCHIVE_DIR` to the directory containing the matching 1.13.8 release archive. Shared builds (LiveKit, CUDA or CoreML) require the generated native libraries next to the executable or on the system library path.

**Upgrading** — replace the old service command with `soulsteads-voice`. The default port is 8765. Pass `--listen 127.0.0.1:8766` to retain the earlier Rust listener. Existing weights and selections under `~/.cache/agent-voice` stay usable. See [GPU and additional voices](#gpu-and-additional-voices) for optional SDK configuration.

Open **[http://127.0.0.1:8765](http://127.0.0.1:8765)** on the server machine. The library and management API accept only loopback clients and local hostnames. The executable embeds the UI and platform styles. No Node service or CDN is required.

1. Search **Models** for **Moonshine Tiny** and **Piper Lessac**. Download both for a small English setup. The **Downloads** tab tracks the queue, extraction and retries. Downloads run one at a time and continue if you close the tab. Keep the server running.
2. Choose **Use model** or switch the active pair at the top. Selecting a model name shows its API ID, runtime support and archive checksum. **Unload from memory** releases an idle model in the running process. Files stay installed and reload on the next request.
3. In **Playground**, generate and play speech or upload an audio file for transcription. Choose an optional [agent](#talk-to-soulsteads-harness) to hear a spoken reply.

The library offers 26 ASR and 22 TTS downloads. Additional configured adapters appear alongside them. Review server destinations before selecting one, since it will receive your audio or text. The library does not test adapter readiness or install external GPU runtimes.

### How switching works

Selections are saved atomically in `defaults.json` under `model_dir` (normally `~/.cache/agent-voice`). Without a saved selection, the service uses the first installed compatible preset in catalog order for that task. Configured servers require explicit selection. Omit `model` on the audio routes to use the default. Explicit model IDs always take priority.

CLI and UI installations become available on the next request. Use `soulsteads-voice activate piper` to save a default from the command line. A saved model missing from the current configuration causes an error until you select a replacement. HTTP turns also accept omitted `stt_model` and `tts_model`. WebSocket and LiveKit sessions keep the pair chosen at connection time. Omit `--stt-model` and `--tts-model` to use the saved pair when starting LiveKit.

## First round trip from the CLI

From the repository root, stop the server and restart it with the example agents. The basic example downloads roughly 97 MB of model archives. The installer verifies SHA-256 before extraction. Model files stay under `~/.cache/agent-voice` by default.

```sh
cargo build --locked --release --example echo-agent
soulsteads-voice catalog
soulsteads-voice install moonshine-tiny piper
soulsteads-voice --config examples/voice.toml serve
```

In another terminal, generate a WAV and send it back for transcription.

```sh
curl -f http://127.0.0.1:8765/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"piper","input":"The sky is blue and the sun is shining today.","voice":"0","response_format":"wav"}' \
  -o question.wav

curl -f http://127.0.0.1:8765/v1/audio/transcriptions \
  -F file=@question.wav -F model=moonshine-tiny -F vad_filter=true
```

The OpenAI SDK can use `base_url="http://127.0.0.1:8765/v1"` and a placeholder API key. See [the Rust comparison client](rust/examples/compare.rs) for working calls. The service provides offline documentation at `/docs` and an OpenAPI schema at `/openapi.json`.

* **STT** accepts multipart `file`, `model`, optional `language`, `prompt` and `response_format` (`json` or `text`). JSON returns `{"text":"..."}`. Set `vad_filter=true` to skip silence. Upload at most 25 MiB and ten minutes of decodable audio. Built-in recognizers process clips in 25-second windows, which can split words. For longer recordings use faster-whisper. Only adapters with prompt support accept prompts.
* **TTS** accepts JSON with `model`, `input` (1–4096 characters), optional `voice`, `speed` (0.25–4, default 1) and `response_format`. It returns binary MP3 by default. Other formats are WAV, FLAC, Opus in Ogg, AAC and raw 24 kHz mono signed little-endian PCM16. Use lowercase format names. Built-in voices use a numeric string or `default`. Individual models can restrict speed and voice selection.

## OpenAI-compatible audio URLs

Copy URLs for the running gateway from **Endpoints** in the model library. These are the default addresses.

| Client setting | URL |
| --- | --- |
| SDK base URL | `http://127.0.0.1:8765/v1` |
| ASR · POST multipart | `http://127.0.0.1:8765/v1/audio/transcriptions` |
| TTS · POST JSON | `http://127.0.0.1:8765/v1/audio/speech` |

We also accept `/audio/transcriptions`, `/audio/speech` and `/models` for clients that omit `/v1`. Send the installed model ID from `GET /v1/models`. Requests return complete responses. Audio streaming via SSE is unsupported. Local presets accept temperature 0 and return binary speech with `stream_format="audio"`.

### Run a client with fixed model names locally

For clients that require `whisper-1`, `tts-1` and `alloy`, try [the local configuration](examples/openai-local.toml).

```sh
soulsteads-voice install whisper-base piper-en-gb
soulsteads-voice --config examples/openai-local.toml serve
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")
wav = client.audio.speech.create(
    model="tts-1", input="Hello from London.", voice="alloy", response_format="wav"
).content
print(client.audio.transcriptions.create(
    model="whisper-1", file=("speech.wav", wav, "audio/wav"), language="en"
).text)
```

The optional `[openai.models]` aliases point to local catalog IDs. Installed aliases appear in model discovery with an `alias_of` field. The example maps `alloy` to speaker 0 of the local voice through `[openai.voices]`. These names are routing choices and do not reproduce OpenAI voices. Explicit aliases stay pinned when you switch defaults.

### Forward requests to OpenAI or another speech server

The Rust service can send ASR and TTS to separate servers. [examples/openai.toml](examples/openai.toml) uses OpenAI’s full URLs for `gpt-4o-mini-transcribe` and `gpt-4o-mini-tts`. Set `OPENAI_API_KEY` in the server environment and start `soulsteads-voice --config examples/openai.toml serve`. Selecting a hosted model sends audio or text to its provider and may incur charges. Local presets continue to run locally.

For a self-hosted provider, set each server’s `task`, upstream `model` and one of the following in the trusted TOML configuration.

* `url` takes the complete endpoint, such as `http://localhost:9000/v1/audio/speech` or `http://localhost:9001/v1/audio/transcriptions`.
* `base_url` accepts a host (defaults to `/v1`), a base path such as `https://api.openai.com/v1`, or an already complete audio URL. Each route is appended at most once.

Use `token_env` for a bearer token environment variable and `voice` for a default TTS speaker. For compatible servers the gateway forwards ASR language, prompt and temperature, and TTS speed, voice and optional `instructions`. It requests JSON transcription and WAV synthesis, then converts the result to the client's requested format. Request bodies cannot specify the upstream address or credentials.

## Local models

Install any combination by ID with `soulsteads-voice install` from [the preset catalog](assets/models.json). Models load on first use, serialize calls per model and remain resident in each process. Size memory for all models actually used. Check the model publisher's terms before deployment or redistribution.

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

### GPU and additional voices

Choose a configuration file with `soulsteads-voice --config FILE serve`. Copy only the sections you need to `voice.toml`. Relative paths resolve from the working directory. The service lists configured adapters before loading their weights. Listing a model does not verify hardware availability.

For native GPU inference, build with `--features cuda` or `--features coreml` and set top-level `provider = "cuda"` or `provider = "coreml"`. Set `SHERPA_ONNX_LIB_DIR` at build time to a compatible Sherpa ONNX shared library directory with a matching GPU-enabled ONNX Runtime. Provider and operator availability depend on the platform. Verify device use on the target machine.

The additional `[mlx]`, `[qwen_tts]`, `[whisper]` and `neutts` configurations use optional Rust bindings to third-party Python SDKs. Build with `cargo build --release --locked --features python-sdks` using a shared-library build of CPython (set `PYO3_PYTHON` if necessary). Install only the SDKs you use. With a virtual environment, make its packages visible to the embedded interpreter, for example via `export PYTHONPATH="$(python -c 'import site; print(site.getsitepackages()[0])')"` on Unix. There is no separate Python gateway. The `[servers]` HTTP adapter works in the default build.

* **NVIDIA** — [examples/nvidia.toml](examples/nvidia.toml) configures CUDA faster-whisper (`python -m pip install 'faster-whisper>=1.2,<2'`) and [Qwen3-TTS CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) (`python -m pip install 'qwen-tts>=0.1'`, CUDA PyTorch, SoX and a BF16-capable GPU). Choose the 0.6B or 1.7B checkpoint and a supported speaker. Set speed to 1. Match the CUDA and cuDNN libraries to the installed runtimes.
* **Nemotron 3.5 Transcribe 30B** — run the [NVIDIA vLLM deployment](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) separately on a large GPU. Set the served ID and local base URL in the NVIDIA example. The `nemotron` adapter converts the uploaded audio to a WAV data URL for `/v1/chat/completions` with thinking disabled. The client continues using the standard transcription endpoint.
* **Apple Silicon** — install `python -m pip install 'mlx-audio>=0.6.13,<0.7'` and select [examples/apple.toml](examples/apple.toml). Its MLX Audio presets cover Fish Drama 3, Breeze TTS 2, Ming 3.0 TTS Tiny, Qwen3-TTS, Fish S2 Pro, Phonon 31M, OmniVoice and Pocket TTS. These use upstream or community checkpoints. Model-specific generation options, including instructions or authorized reference clips, belong under `options` in the trusted configuration. Use `default` to keep those options. Some checkpoints require additional packages or reference data.
* **NeuTTS Mini 1** — install `python -m pip install 'neutts>=2'`, [accept the model terms](https://huggingface.co/neuphonic/neutts-mini-1) and authenticate with Hugging Face. Set `neutts = true` at the top of the configuration. Use model `neutts-mini-1`, speaker `arthur` or `default`, speed 1. Separate its environment from Qwen if their Hugging Face dependencies conflict.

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
  -F file=@question.wav -F agent=echo -F stt_model=moonshine-tiny \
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
{"agent":"echo","stt_model":"moonshine-tiny","tts_model":"piper","voice":"0"}
```

After `ready`, send continuous binary mono PCM16 little-endian at 16 kHz, including silence, ideally 640 bytes every 20 ms. Keep recording during playback. Use acoustic echo cancellation or headphones. Earshot implements WebRTC voice detection in Rust. It responds to any speaker. It confirms 100 ms of speech with 200 ms of pre-roll and ends after 500 ms of silence by default. Adjust `[vad]` for live sessions. Continuous speech is split at 60 seconds.

Text events carry a `type` of `speech_started`, `speech_stopped`, `transcript`, `reply`, `interrupted`, `done` or `error`. Play binary output frames as 24 kHz mono PCM16. **Flush client playback immediately on `interrupted`.** The client may also send `{"type":"interrupt"}`. The server cancels the pending turn and drops stale output. Native inference already executing may finish in its worker. Cancelling an A2A HTTP call does not guarantee cancellation of remote work. Recognition happens at the end of each utterance and replies are synthesized in short sections.

### LiveKit

Build with `cargo build --release --locked --features livekit`. The Rust SDK downloads WebRTC and requires a recent C++ compiler (tested with Clang 22), pkg-config and GLib development headers on Linux. Set `LIVEKIT_URL` and `LIVEKIT_TOKEN` for a dedicated voice participant with publish and subscribe permission. Give the microphone participant a different identity. Run from the repository root with the example agent or configure your own.

```sh
soulsteads-voice --config examples/voice.toml livekit \
  --caller alice --agent echo --stt-model moonshine-tiny --tts-model piper
```

The Rust RTC client subscribes only to the named caller's microphone, publishes one speech track to the room, and clears the native queue on interruption. Use one caller per private room. Everyone subscribed to the output can hear the reply.

## Checks

```sh
cargo fmt --all -- --check
cargo test --locked
# After installing moonshine-tiny and piper in the default cache
cargo test --locked local_audio_round_trip -- --ignored
cargo clippy --locked --all-targets -- -D warnings
# With optional SDK and WebRTC build dependencies
cargo test --locked --all-features
```

The Rust tests use temporary model directories, generated audio and loopback fixtures. To benchmark installed models, run `cargo run --release --locked --example compare -- --runs 5`. Supply multiple base URLs via `--urls` for a comparison. The previous Python reference is available at Git revision `a9f383f`.

## License

Soulsteads Agent Voice is licensed under the [Apache License, Version 2.0](LICENSE).
See [NOTICE](NOTICE) for attribution. Downloaded model weights and third-party dependencies retain their respective licenses.

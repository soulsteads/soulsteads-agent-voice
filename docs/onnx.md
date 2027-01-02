# Use the optional ONNX catalog

[Soulsteads Voice](../README.md) · [All guides](../README.md#guides)

For an existing installation, [check model IDs and cache compatibility](setup.md#upgrade-an-existing-installation) before switching builds. See [GPU providers](hardware.md#onnx-gpu-providers-and-additional-voices) for CUDA and Core ML.

The following [presets](../assets/models.json) require `--features onnx`. This feature links Sherpa ONNX and ONNX Runtime and requires a C/C++ toolchain. For offline builds, prefetch the crate dependencies and set `SHERPA_ONNX_ARCHIVE_DIR` to the directory containing the matching 1.13.8 release archive. For archive-based offline installations supply the original `<directory>.tar.bz2` files to `install --from`.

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

## Chatterbox speech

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

Choose `chatterbox` for Original or `chatterbox-turbo` for Turbo. Only Turbo supports expressive tags such as `[laugh]` and `[chuckle]`. Both accept speed 1 and produce 24 kHz mono speech. With `response_format: "pcm"`, playback receives each completed text segment as it becomes available. A short prompt returns one segment. Interruptions can stop generation between language model calls. This integration omits the separate PerTh watermarking step.

To enable speculative decoding for either model, add its section to the server configuration.

```toml
[speculative.chatterbox]
lookup_ngram = 2
draft_tokens = 3

[speculative.chatterbox-turbo]
lookup_ngram = 2
draft_tokens = 3
```

Rust matches the last `lookup_ngram` speech token IDs against earlier audio codes in this chunk and the previous chunk of this request. It proposes up to `draft_tokens` following IDs. Both settings accept 1–8, with a default draft length of 3. The ONNX language model verifies the block in one call on the configured provider. Rust applies the repetition penalty in order and retains only the matching prefix and the target’s first correction. A stop token ends generation immediately. A miss runs the regular one-token step.

Speech codes may differ even when words repeat. Check [proposal acceptance and target passes](models.md#speculative-tts-decoding) on your recordings. The short history is discarded after the request. No draft checkpoint is required.

The first request loads all four graphs. Allow a longer client timeout for cold starts, especially with Original on CPU. Voice keeps the model and the most recent reference conditioning in memory until you unload the model or stop the service.

Both bundles include the same `default_voice.wav` from the Original export. To use your own voice, add named references to the server TOML and restart. Use only recordings you have permission to use. Use 6–10 seconds of clear speech from one speaker in a mono 24 kHz PCM16 or float32 WAV. [Turbo requires more than five seconds](https://github.com/resemble-ai/chatterbox/blob/master/src/chatterbox/tts_turbo.py). Original accepts at least one second. Voice reads up to ten seconds. Set `default` here to override the bundled recording.

```toml
[chatterbox_voices]
narrator = "/path/to/authorized.wav"
```

Send `"voice":"narrator"` to select the recording. The library and `GET /v1/models` expose voice names. Clients cannot pass recording paths. For offline installation, place the files listed in [the catalog](../assets/models.json) directly under `chatterbox-onnx-q4/` and `chatterbox-turbo-onnx-q4/` in your mirror. Keep each `.onnx_data` beside its graph. Run `install --from MIRROR chatterbox chatterbox-turbo` to verify and install both bundles.

With both models installed, run `cargo test --locked --features onnx chatterbox_audio -- --ignored` to exercise synthesis and model unloading. Set `VOICE_TEST_MODEL_DIR` if you use a custom cache directory.

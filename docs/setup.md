# Set up the model library

[Soulsteads Voice](../README.md) · [All guides](../README.md#guides)

The [user service](install.md) includes browser downloads. To run Voice manually, clone the source and run the commands in this guide from the repository root.

```sh
git clone --recurse-submodules https://github.com/soulsteads/soulsteads-agent-voice.git
cd soulsteads-agent-voice
cargo run --release --locked --features https -- serve
```

Open [the model library](http://127.0.0.1:8765) to [choose a model pair](#choose-a-model-pair). Stop this server before starting another build on the same port.

Use stable Rust 1.95 or newer and initialize the pinned [Soulsteads Platform](https://github.com/soulsteads/soulsteads-platform) submodule. The default CPU build runs inference in Rust. It decodes, mixes, resamples and encodes audio in process and supports six audio output formats. It requires no Python, FFmpeg, ONNX Runtime or C++ speech SDK.

## Pure Rust runtime

Build the default executable and list the available presets.

```sh
git submodule update --init --recursive
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
soulsteads-voice catalog
```

If you have a mirror, replace `/path/to/model-mirror` with its location. Otherwise, skip the install command and start the server.

```sh
soulsteads-voice install --from /path/to/model-mirror whisper-tiny.en piper
soulsteads-voice serve
```

On an empty machine, start the server and choose **Get files** next to a model. Save the linked files under the shown paths and run the displayed import command. The mirror contains `rust-whisper-tiny.en/` and `rust-piper/` with the files named in [the Rust manifest](../assets/rust-models.json). Another Voice installation's model cache works as a mirror. The importer checks each file against the embedded size limit and SHA-256 and publishes the complete directory atomically.

## Download weights online

For a fresh workstation, use the optional HTTPS build to populate the cache. The same files work with the pure Rust executable. Keep the HTTPS build in its own target directory to avoid overwriting the offline executable.

```sh
cargo build --locked --release --features https --target-dir target/online
target/online/release/soulsteads-voice install whisper-tiny.en piper
target/online/release/soulsteads-voice serve
```

The `https` feature enables in-app downloads and HTTPS calls to configured providers. Rustls uses the native-code ring provider and operating system trust store. The default build can call HTTP endpoints on a trusted local network. It rejects HTTPS configuration and disables web downloads.

The other guides use `soulsteads-voice` by name. In each new terminal, run this command from the repository root to select the online build.

```sh
export PATH="$PWD/target/online/release:$PATH"
```

## Choose a model pair

Open **[http://127.0.0.1:8765](http://127.0.0.1:8765)** on the server machine. The library, HTTP API and WebSocket routes share one listener. The library and management API accept only loopback clients and local hostnames. The executable embeds the UI and platform styles. No Node service or CDN is required.

1. Search **Models** for **Whisper Tiny.En** and **Piper Lessac**. Download both for a small English setup. The **Downloads** tab tracks the queue, extraction and retries. Downloads run one at a time and continue if you close the tab. Keep the server running.
2. Choose **Use model** or switch the active pair at the top. Selecting a model name shows its API ID, runtime support and file checksums. **Unload from memory** releases an idle model in the running process. Files stay installed and reload on the next request.
3. In **Playground**, generate and play speech or upload an audio file for transcription. Choose an optional [agent](agents.md#talk-to-soulsteads-harness) to hear a spoken reply.

The default catalog includes ten Safetensors and five GGUF Whisper checkpoints, English Wav2Vec2 Base 960h, NVIDIA Nemotron 3.5 ASR Streaming 0.6B, Piper, Phonon, Pocket TTS and, on Unix, Qwen3-ASR 0.6B. The optional ONNX build adds 26 ASR and 24 TTS presets. Additional configured adapters appear alongside them. Review server destinations before selecting one, since it will receive your audio or text. The library does not test adapter readiness or install external GPU runtimes.

## How switching works

Selections are saved atomically in `defaults.json` under `model_dir` (normally `~/.cache/agent-voice`). Without a saved selection, the service uses the first installed compatible preset in catalog order for that task. Configured servers require explicit selection. Omit `model` on the audio routes to use the default. Explicit model IDs always take priority.

CLI and UI installations become available on the next request. Use `soulsteads-voice activate piper` to save a default from the command line. A saved model missing from the current configuration causes an error until you select a replacement. HTTP turns also accept omitted `stt_model` and `tts_model`. WebSocket and LiveKit sessions keep the pair chosen at connection time. Omit `--stt-model` and `--tts-model` to use the saved pair when starting LiveKit.

## Upgrade an existing installation

Use `cargo build --locked --release --features https,onnx` to keep the full 50-preset ONNX catalog, existing IDs and cache directories. This build also lists the pure Rust presets with a `rust-` prefix. In an ONNX build, select `rust-piper` and `rust-whisper-tiny.en` to use the corresponding Candle files. When switching builds, activate the desired pair again.

The listener defaults to port 8765. To keep the older port, run `soulsteads-voice serve --port 8766`. The equivalent command with an explicit loopback address is `soulsteads-voice --listen 127.0.0.1:8766 serve`.

## Migrating optional model configurations

The embedded interpreter and `python-sdks` feature have been removed. Legacy sections are rejected at startup. No model is automatically redirected to a server. Add only trusted paths and destinations.

| Former adapter | Rust configuration |
| --- | --- |
| `[whisper]` | Use a built-in Whisper ID or `[local.name]` with `engine = "whisper"` and a local `directory` containing `model.safetensors`, `tokenizer.json` and `config.json`. CTranslate2 weights and prompt settings require a different backend. |
| `[qwen_tts]`, MLX OmniVoice | Build with `--features candle-tts` and edit [the local checkpoints example](../examples/candle.toml). Use compatible upstream checkpoint files and select CPU or CUDA with `candle_device`. The optional tokenizer training dependency uses a C++ build step. MLX quantized weights are not interchangeable. |
| `neutts = true` | Build with `--features neutts` and edit [the NeuTTS configuration](../examples/neutts.toml). This integration loads the operator-provided native 2.0.1 runtime, voice data and model. Use only trusted, verified vendor binaries. |
| Other `[mlx]` models | [Explicit local server mappings](../examples/apple.toml) cover Fish Drama 3, Breeze 2, Ming, Fish S2 Pro, Phonon and other specialist voices. These require a separately running compatible server. Configure its own model-specific generation options there. |
| CUDA services | [NVIDIA example](../examples/nvidia.toml) shows local Whisper Turbo and separately served Qwen3-TTS and Nemotron 3.5 Transcribe 30B. The latter uses WAV input at `/v1/chat/completions`. |

`cuda` and `coreml` apply to ONNX presets. Shared ONNX builds require the accompanying shared libraries on the loader path or beside the executable. LiveKit uses the native WebRTC SDK. These integrations are outside the pure Rust build.

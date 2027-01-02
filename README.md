# Soulsteads Voice

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Rust audio hardware](https://github.com/soulsteads/soulsteads-agent-voice/actions/workflows/hardware.yml/badge.svg?branch=main)](https://github.com/soulsteads/soulsteads-agent-voice/actions/workflows/hardware.yml)
[![Rust 1.95 or later](https://img.shields.io/badge/Rust-1.95%2B-informational?logo=rust)](rust/Cargo.toml)

**Transcribe audio, generate speech and talk to agents on your own machine.**

Voice runs local speech models on your CPU. Try them in the browser, connect an app through the OpenAI-compatible audio API, or have a conversation with an ACP or A2A agent you can interrupt while it speaks.

## Quick start

On Linux or macOS, install Git, curl, a C linker and [Rust 1.95 or newer](https://rustup.rs/). Run this command as your regular user to install or upgrade Voice.

```sh
curl -fsSL https://raw.githubusercontent.com/soulsteads/soulsteads-agent-voice/main/install.sh | bash
```

The [installer](install.sh) builds from source. Answer `y` to start the [user service](docs/install.md), or press Enter to prepare it and run the foreground command it prints. Open [http://127.0.0.1:8765](http://127.0.0.1:8765) on the same machine.

1. In **Models**, download **Piper Lessac** for speech and **Whisper Tiny.En** for English transcription (about 220 MB total).
2. Check the active pair at the top of the page. Choose **Use model** for either model if needed.
3. In **Playground**, choose **Generate speech** and play the sample sentence. To try transcription, upload a short recording and choose **Transcribe**.

> [!WARNING]
> Keep Voice on loopback. It has no built-in authentication, and anyone with API access can invoke configured agents. Before sharing inference endpoints, add authentication, origin controls, TLS and request limits. Keep the model library and `/api/` management routes private.

## Guides

| I want to… | Start here |
| --- | --- |
| Start, stop or upgrade Voice | [Installation and user services](docs/install.md) |
| Install offline, switch models or [migrate an older configuration](docs/setup.md#migrating-optional-model-configurations) | [Model library setup](docs/setup.md) |
| Generate a WAV, transcribe it or connect [Model Router](docs/audio-api.md#connect-soulsteads-model-router) | [Audio API and CLI](docs/audio-api.md) |
| Talk to [Agent Harness](docs/agents.md#talk-to-soulsteads-harness), tune interruptions or use LiveKit | [Agent conversations](docs/agents.md) |
| Export subtitles or configure Nemotron 30B | [Timestamps and subtitles](docs/audio-api.md#timestamps-and-subtitles) · [Nemotron 30B GGUF](docs/gguf.md#nemotron-35-transcribe-30b-gguf) |
| Compare speech models and stream audio | [Local models](docs/models.md) · [ONNX](docs/onnx.md) · [GGUF](docs/gguf.md) |
| Run on a GPU or measure performance | [Hardware setup](docs/hardware.md) · [Tests and benchmarks](docs/testing.md) |

## License

Soulsteads Voice is licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Model weights and third-party dependencies retain their own licenses.

<!-- Soulsteads project concept and direction: Scott Glover (scottgl@gmail.com). -->

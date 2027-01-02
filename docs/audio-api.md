# Use the OpenAI-compatible audio API

[Soulsteads Voice](../README.md) · [All guides](../README.md#guides)

Start Voice on the same machine as your client. The local service has no built-in authentication. Keep the management interface private and [use Model Router](#connect-soulsteads-model-router) if your client needs a scoped bearer key.

## First round trip from the CLI

From the repository root, [build with HTTPS](setup.md#download-weights-online) and put `soulsteads-voice` on your path. Stop any existing Voice server on port 8765. The two English models use about 220 MB under `~/.cache/agent-voice` by default. The installer checks each file against its SHA-256 digest.

```sh
soulsteads-voice catalog
soulsteads-voice install whisper-tiny.en piper
soulsteads-voice serve
```

In another terminal, generate a WAV and send it back for transcription. Use a working directory where you can safely write `question.wav`.

```sh
curl -f http://127.0.0.1:8765/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"piper","input":"The sky is blue and the sun is shining today.","voice":"0","response_format":"wav"}' \
  -o question.wav

curl -f http://127.0.0.1:8765/v1/audio/transcriptions \
  -F file=@question.wav -F model=whisper-tiny.en -F vad_filter=true
```

You should have a playable `question.wav` and a JSON transcript of the sentence. Keep the WAV to [try an agent conversation](agents.md).

## Request and response formats

The OpenAI SDK can use `base_url="http://127.0.0.1:8765/v1"` and a placeholder API key. See [the Rust comparison client](../rust/examples/compare.rs) for working calls. The service provides offline documentation at `/docs` and an OpenAPI schema at `/openapi.json`.

* **STT** accepts multipart `file`, `model`, optional `language`, `prompt` and `response_format` (`json`, `text` or [timed output](#timestamps-and-subtitles) on supported models). JSON returns `{"text":"..."}`. Set `vad_filter=true` to skip silence. Upload at most 25 MiB and ten minutes of decodable audio. Most built-in recognizers process clips in 25-second windows, which can split words. Only compatible upstream servers accept prompts.
* **TTS** accepts JSON with `model`, `input` (1–4096 characters), optional `voice`, `speed` (0.25–4, default 1) and `response_format`. It returns binary MP3 by default. Other formats are WAV, FLAC, Opus in Ogg, AAC and raw 24 kHz mono signed little-endian PCM16. Use lowercase format names. Use `default`, a supported voice name or a numeric speaker ID. Individual models can restrict speed and voice selection.

## Timestamps and subtitles

Select a model with `timestamps: true` in `GET /v1/models`. In **Playground**, choose **Transcript format** to download a plain transcript, timed JSON, SubRip or WebVTT. The file upload API accepts the same formats.

```sh
curl -f http://127.0.0.1:8765/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming-0.6b -F file=@meeting.wav \
  -F response_format=verbose_json -F 'timestamp_granularities[]=word' \
  -F 'timestamp_granularities[]=segment'

curl -f http://127.0.0.1:8765/v1/audio/transcriptions \
  -F model=nemotron-3.5-asr-streaming-0.6b -F file=@meeting.wav \
  -F response_format=vtt -o meeting.vtt
```

* Native Rust Nemotron Streaming and Wav2Vec2 Base 960h report approximate word boundaries from decoder emissions at 80 ms and 20 ms intervals respectively. Several words may share a frame. Tokens without spaces stay together. A pause, sentence boundary or length limit starts a new subtitle cue.
* `verbose_json` includes `text`, `duration` in seconds, `language` and `segments` by default. Request `word`, `segment` or both with repeated `timestamp_granularities[]` fields. Automatic language selection reports `und` when the decoder does not return the language. For subtitles, request `srt` or `vtt` without granularity fields.
* For streaming Nemotron, add `"timestamps":true` to the initial WebSocket message to include both arrays with the final `transcript`. Partial updates remain text only.
* Leave VAD filtering off for timed output. Removing silence would change offsets in the original recording. Timed requests accept temperature zero and no prompt. Speaker labels require a [configured NeMo-Speech server](gguf.md#nemotron-35-transcribe-30b-gguf).

## OpenAI-compatible audio URLs

Copy URLs for the running gateway from **Endpoints** in the model library. These are the default addresses.

| Client setting | URL |
| --- | --- |
| SDK base URL | `http://127.0.0.1:8765/v1` |
| ASR · POST multipart | `http://127.0.0.1:8765/v1/audio/transcriptions` |
| TTS · POST JSON | `http://127.0.0.1:8765/v1/audio/speech` |

We also accept `/audio/transcriptions`, `/audio/speech` and `/models` for clients that omit `/v1`. Send the installed model ID from `GET /v1/models`. For [streaming presets](models.md#streaming-speech-on-cpu), `response_format="pcm"` returns binary audio as it is generated. SSE is unsupported. Local presets accept temperature 0 and return binary speech with `stream_format="audio"`.

## Run a client with fixed model names locally

For clients that require `whisper-1`, `tts-1` and `alloy`, try [the local configuration](../examples/openai-local.toml).

```sh
soulsteads-voice install whisper-base piper
soulsteads-voice --config examples/openai-local.toml serve
```

```sh
cargo run --release --locked --example compare -- --tts tts-1 --stt whisper-1 --runs 3
```

The optional `[openai.models]` aliases point to local catalog IDs. Installed aliases appear in model discovery with an `alias_of` field. The example maps `alloy` to speaker 0 of the local voice through `[openai.voices]`. These names are routing choices and do not reproduce OpenAI voices. Explicit aliases stay pinned when you switch defaults.

## Forward requests to OpenAI or another speech server

The Rust service can send ASR and TTS to separate servers. [examples/openai.toml](../examples/openai.toml) uses OpenAI’s full URLs for `gpt-4o-mini-transcribe` and `gpt-4o-mini-tts`. Set `OPENAI_API_KEY` in the server environment and start `soulsteads-voice --config examples/openai.toml serve`. Selecting a hosted model sends audio or text to its provider and may incur charges. Local presets continue to run locally.

For a self-hosted provider, set each server’s `task`, upstream `model` and one of the following in the trusted TOML configuration.

* `url` takes the complete endpoint, such as `http://localhost:9000/v1/audio/speech` or `http://localhost:9001/v1/audio/transcriptions`.
* `base_url` accepts a host (defaults to `/v1`), a base path such as `https://api.openai.com/v1`, or an already complete audio URL. Each route is appended at most once.

Use `token_env` for a bearer token environment variable and `voice` for a default TTS speaker. For compatible servers the gateway forwards ASR language, prompt and temperature, and TTS speed, voice and optional `instructions`. It requests JSON transcription and WAV synthesis, then converts the result to the client’s requested format. A configured `nemo-speech` server can also produce timed transcripts and subtitles directly. Request bodies cannot specify the upstream address or credentials.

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

# Talk to an agent

[Soulsteads Voice](../README.md) · [All guides](../README.md#guides)

Voice transcribes a recording, passes the transcript to an agent and reads the reply aloud. Anyone with access to the API can invoke configured agents. Keep the service on loopback and give each agent only the permissions it needs.

## Try the echo agent

Follow the [CLI round trip](audio-api.md#first-round-trip-from-the-cli) to install the English models and create `question.wav`. Stop the server. From the repository root, build the echo agent and restart Voice with [the example configuration](../examples/voice.toml). It includes a local ACP echo process and a sample A2A URL.

```sh
cargo build --locked --release --example echo-agent
soulsteads-voice --config examples/voice.toml serve
```

In another terminal, run this command from the same directory. Play `answer.wav` to hear the reply.

```sh
curl -f http://127.0.0.1:8765/v1/voice/turns \
  -F file=@question.wav -F agent=echo -F stt_model=whisper-tiny.en \
  -F tts_model=piper -F voice=0 -o answer.wav
```

Each HTTP turn starts a new conversation. For **Agent Client Protocol** use a trusted stdio command array and optional absolute `cwd`. The client collects assistant text chunks, excludes thoughts and cancels permission prompts. Run the agent with the minimum permissions needed. For **A2A** configure its JSON-RPC endpoint and `version = "1.0"` or `"0.3"`. The client handles blocking message and task replies, text artifacts and context IDs. Only the transcript goes to the agent.

## Talk to Soulsteads Harness

In **Playground**, upload an audio clip and select a configured agent under **Send transcript to**. Choose **Send to agent** to get a playable reply using the active speech model. The default **No agent** keeps the transcript in the transcription workflow.

To let [Agent Harness](https://github.com/soulsteads/soulsteads-agent-harness) use a [decision routing policy](https://github.com/soulsteads/soulsteads-model-router/blob/main/docs/ROUTING.md#route-generation-with-a-decision-model), configure a Router Chat Completions policy named `smart` or substitute your own chat alias. Give Harness its own credential with the policy, judge, target and route grants. The [standalone audio credential](audio-api.md#connect-soulsteads-model-router) only grants speech and transcription.

1. Copy [the Harness profile](../examples/harness-agent.toml) and [the Voice configuration](../examples/harness.toml) into a private directory. Edit the absolute paths. Set both workspace paths to the same directory and create the private Harness state directory. The example grants no tools.
2. Set `HARNESS_BASE_URL` to the Router URL including `/v1` and supply `HARNESS_API_KEY` privately in the gateway environment. The ACP process receives only the names listed in `pass_env` in addition to a minimal environment for process startup. A missing value stops startup of that agent.
3. Start `soulsteads-voice --config /absolute/private/harness.toml serve`. Choose **harness** in Playground and send a clip. A decision policy can send the latest transcript to its configured judge even if the chosen generator is local. Review those destinations and the Harness session retention settings before use.

## Live microphone and speaker interruption

Connect a WebSocket to `ws://127.0.0.1:8765/v1/voice/realtime`. Send an initial text frame within ten seconds.

```json
{"agent":"echo","stt_model":"whisper-tiny.en","tts_model":"piper","voice":"0"}
```

After `ready`, send continuous binary mono PCM16 little-endian at 16 kHz, including silence, ideally 640 bytes every 20 ms. Keep recording during playback. Use acoustic echo cancellation or headphones. Earshot implements WebRTC voice detection in Rust. It responds to any speaker. It confirms 100 ms of speech with 200 ms of pre-roll and ends after 500 ms of silence by default. Adjust `[vad]` for live sessions. Continuous speech is split at 60 seconds.

Text events carry a `type` of `speech_started`, `speech_stopped`, `transcript`, `reply`, `interrupted`, `done` or `error`. Play binary output frames as 24 kHz mono PCM16. **Flush client playback immediately on `interrupted`.** The client may also send `{"type":"interrupt"}`. The server cancels the pending turn and drops stale output. Phonon, Pocket TTS and VibeVoice Realtime stop at an audio callback. Buffered engines may finish the current phrase in their worker. Cancelling an A2A HTTP call does not guarantee cancellation of remote work. Recognition happens at the end of each utterance and replies are synthesized in short sections.

## Tune voice activity and interruptions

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

## LiveKit

Build with `cargo build --release --locked --features livekit`. The Rust SDK downloads WebRTC and requires a recent C++ compiler (tested with Clang 22), pkg-config and GLib development headers on Linux. Set `LIVEKIT_URL` and `LIVEKIT_TOKEN` for a dedicated voice participant with publish and subscribe permission. Give the microphone participant a different identity. Run from the repository root with the example agent or configure your own.

```sh
soulsteads-voice --config examples/voice.toml livekit \
  --caller alice --agent echo --stt-model whisper-tiny.en --tts-model piper
```

The Rust RTC client subscribes only to the named caller's microphone, publishes one speech track to the room, and clears the native queue on interruption. Use one caller per private room. Everyone subscribed to the output can hear the reply.

# Test and benchmark Voice

[Soulsteads Voice](../README.md) · [All guides](../README.md#guides)

Run the core checks from the repository root after [initializing the Platform submodule](setup.md#pure-rust-runtime). The web tests require Node.js. The installer tests use Python 3 and simulate service managers in disposable homes. Run them as a regular user.

```sh
bash -n install.sh
python3 -B tests/test_install.py
cargo fmt --all -- --check
cargo test --workspace --locked
node --test assets/web/tests/*.test.mjs
```

## Check installed models and optional backends

Choose commands that match your installed models and build dependencies. See the [model catalog](models.md), [GGUF setup](gguf.md) and [accelerator requirements](hardware.md).

```sh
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

## Compare speculative and greedy decoding

Install Piper, `whisper-tiny.en-gguf-q80`, `whisper-tiny.en-gguf-q40` and `nemotron-3.5-asr-streaming-0.6b`. These tests compare generated text on a repeated phrase and compare Nemotron words and segments with fragmented PCM. They also require accepted proposals and fewer target passes than committed decisions.

```sh
cargo test --release --locked --bin soulsteads-voice -- --ignored --nocapture --test-threads=1 \
  whisper_gguf_draft_round_trip nemotron_speculative_matches_greedy
```

For Whisper, set `VOICE_TEST_CANDLE_DEVICE=cuda` with `--features candle-cuda` or `VOICE_TEST_CANDLE_DEVICE=metal` with `--features metal`. For Nemotron use the hardware device flags below. Both tests default to CPU. Use the [example configuration](../examples/speculative.toml) to compare warm requests on your own recordings.

### Verify speculative speech

Install Phonon Q8, Pocket TTS and Whisper Tiny English for the native tests. The codec test compares the first frame, duration and relative waveform error against single-frame synthesis using the same flow engine. Set `VOICE_TEST_AUDIO_DEVICE` and enable its [build feature](hardware.md) to check an accelerator. The HTTP test streams PCM, requests WAV and transcribes both voices back through the API.

```sh
cargo test --release --locked --bin soulsteads-voice -- --ignored --nocapture --test-threads=1 \
  speculative_codec_matches_single_frames speculative_tts_http_round_trip
```

With both Chatterbox bundles installed, run the following comparison. Each test seeds the request history with a previously generated phrase and deliberately corrupts one token to exercise rejection and cache rollback. It checks that all speech IDs match ordinary decoding. This tests a high-repetition case. It does not estimate typical lookup acceptance.

```sh
cargo test --locked --features onnx --bin soulsteads-voice speculative_speech_ -- --ignored --nocapture --test-threads=1
```

## Verify streaming on a device

To require hardware in the two streaming tests, preinstall Nemotron, Piper, Whisper Tiny English, Phonon and Pocket TTS in `VOICE_TEST_MODEL_DIR`, then run the following tests.

```sh
VOICE_TEST_AUDIO_DEVICE=vulkan cargo test --release --locked --features vulkan \
  --bin soulsteads-voice -- --ignored --nocapture --test-threads=1 \
  nemotron_stream_matches streaming_speech_round_trip
```

For NVIDIA, use `VOICE_TEST_AUDIO_DEVICE=cuda` and `--features audio-cuda` (see the [DGX Spark build flags](hardware.md#dgx-spark-gb10-linux-aarch64)). Nemotron runs fragmented PCM transcription over a loopback WebSocket. Phonon and Pocket TTS stream PCM and report time to first audio on the client. Piper generates the ASR fixture and Whisper checks the synthesized speech on CPU. These tests do not use a physical microphone.

## Benchmark and inspect dependencies

The Rust tests use temporary model directories, generated audio and loopback fixtures. To benchmark installed models, run `cargo run --release --locked --example compare -- --runs 5`. Supply multiple base URLs via `--urls` for a comparison. The workspace patch in `rust/tokenizer-regex` adapts the two regex methods used by tokenizers to fancy-regex. This avoids pulling a C implementation through additive dependency features. Run `cargo tree --locked --edges normal,build` to inspect the default graph.

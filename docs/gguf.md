# Load local audio GGUF files

[Soulsteads Voice](../README.md) · [All guides](../README.md#guides)

Register trusted files at startup using [examples/gguf.toml](../examples/gguf.toml). Each section name becomes a model ID for the web library, `/v1/models`, the OpenAI audio endpoints and voice sessions. Weights load on first use. Clients choose IDs and cannot submit filesystem paths. Keep the following companion files in the same directory as the weights.

| Checkpoint layout | Companion files | Device behavior |
| --- | --- | --- |
| Whisper with Candle tensor names (`model.encoder.*`, `model.decoder.*`) | `config.json`, `tokenizer.json` | Uses `candle_device` on CPU, CUDA or Metal. Optional [speculative decoding](#speculative-decoding-for-whisper). |
| NVIDIA Nemotron 3.5 ASR Streaming 0.6B | Self-contained GGUF with embedded RNN-T vocabulary and prompts | Q8_0 matrix projections on supported devices. CUDA, Vulkan and WebGPU also run attention and keep its per-stream key/value cache on the device. |
| Gradium Phonon 31M English | `config.json`, `tokenizer.json`, `default-voice.safetensors` | CPU and CUDA keep Q8_0 and Q4_K projections packed. Vulkan, WebGPU and Metal run Q8_0 projections and expand Q4_K at load time. |
| Kyutai Pocket TTS English, six-layer flow LM | `tokenizer.json`, `alba.safetensors`, `marius.safetensors` | Packed Q8_0 on all supported devices and packed Q4_K on CPU and CUDA. Voice caches use FP32. |

GGUF describes the container. The engine still needs matching tensor names, shapes, tokenization and model architecture. Startup rejects unknown layouts, incomplete tensor data and missing companion files. Use verified files from a trusted source. Local registrations bypass the catalog downloader and its checksum verification.

## GGUF tensor formats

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

## Speculative decoding for Whisper

Start with [examples/speculative.toml](../examples/speculative.toml). For repetitive speech, try the lookup method first. It needs only the target weights.

```sh
soulsteads-voice install whisper-tiny.en-gguf-q80
soulsteads-voice --config examples/speculative.toml serve
```

Send `model=whisper-tiny.en-gguf-q80` to `/v1/audio/transcriptions`. Each `[speculative."<model-id>"]` section selects one method for a local Rust model. Use the exact catalog ID, including the `rust-` prefix for built-in models in ONNX builds. Remove a section to disable speculation for that model. The standard audio request stays unchanged.

- **Lookup** uses `lookup_ngram` (1–8) to match the last few tokens against earlier text in this 25-second audio window. The host proposes the continuation from the most recent match. Without a match, the target decodes one token.
- **Draft model** uses `draft_model` to name a second installed Whisper model. Pair GGUF or Safetensors checkpoints with identical tokenizer JSON, vocabulary size and mel bins. The draft needs at least the target’s decoder context. Compatible encoder dimensions allow both decoders to share the target’s audio features. Other pairs run both encoders. For local paths, [whisper-draft.toml](../examples/whisper-draft.toml) still accepts a GGUF `draft` beside the target `path`. Use only one configuration per target.

Both methods accept `draft_tokens` (1–8, default 4). The greedy target checks the proposed sequence together, corrects the first mismatch and narrows the next block after a rejection. Its attention cache reuses accepted positions and overwrites rejected ones. The neural draft and target run on the same `candle_device` (CPU, CUDA or Metal). The decoder reads back token IDs once per block. With CPU Safetensors, enabling speculation selects the Candle decoder in place of Mercury’s default CPU decoder.

## Speculative decoding for streaming Nemotron

For `nemotron-3.5-asr-streaming-0.6b`, set `blank_frames` from 2 to 4. A blank advances time without changing the RNN-T predictor. The joiner checks upcoming frames together until the first label, then discards stale predictions. CPU decoding checks one frame at a time during label bursts. This works for uploaded audio and live PCM with no extra buffering beyond the existing 320 ms chunk. It uses `audio_device` (CPU, CUDA, Vulkan, WebGPU or Metal). GPU decoding returns one ID per frame instead of the full vocabulary. See [hardware build features](hardware.md).

## Measure speculation

The web library shows proposal acceptance and target passes in model details. The `speculative` object in `/v1/models`, `/api/library` and the hardware inventory reports the method and limits. Server counters accumulate per model until restart. Compare changes in `accepted`, `proposed`, `committed` and `target_passes` across identical recordings. Whisper counts generated text tokens and Nemotron counts joiner decisions including blanks. Passes exclude encoding and Whisper’s initial language check.

Measure warm end-to-end latency too. A same-size draft can cost more than the passes it saves, even with high acceptance. Benchmark against the same target with speculation disabled. For speech generation, see [speculative TTS decoding](models.md#speculative-tts-decoding). Nemotron 30B uses its separate server settings below.

## Convert Pocket TTS

To create a Pocket GGUF from the installed English bundle, run this Rust example. The default writes `pocket-tts.q8.gguf`. Pass `--quant` with `q8`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q2k`, `q3k`, `q4k`, `q5k` or `q6k`. All options quantize only the flow transformer projections and preserve the original files. Adjust the directory if you changed `model_dir`.

```sh
cargo run --release --locked --example pocket_gguf -- "$HOME/.cache/agent-voice/rust-pocket-tts" --quant q4k
```

Register the resulting path under `[gguf.pocket-local]` in your TOML. Use `soulsteads-voice --config voice.toml catalog` to check registration. The built-in `pocket-tts` ID continues to use its original Safetensors weights.

## Packed weights and checkpoint loading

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

See [hardware setup](hardware.md) for build features and device selection, and [testing](testing.md) for the model checks.

## Nemotron 3.5 Transcribe 30B GGUF

The Rust CLI prepares a [pinned set of NVIDIA GGUF files](../assets/nemotron-30b.json). This model uses a separate [NeMo-Speech.cpp server](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/main/docs/salm/README.md) for inference. The F16 speech encoder and IQ4_NL or NVFP4 decoder are a pair. They require a different runtime from the in-process streaming 0.6B model. Review [NVIDIA’s model card and license](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF) before downloading.

```sh
# Plan only. Prints file URLs, hashes, byte counts and the server argument list.
soulsteads-voice prepare-nemotron --profile cuda-32 --dflash

# Download with the https build, or replace --download with --from /path/to/files.
soulsteads-voice prepare-nemotron --profile cuda-32 --dflash --download > plan.json
```

The CLI checks free space, verifies SHA-256 and size, and publishes each completed file under `model_dir/nemotron-3.5-transcribe-30b`. Existing files are rechecked and never overwritten. Imports take the original filenames directly inside the supplied folder. The encoder and decoder total about 22.0 GB for IQ4_NL or 24.4 GB for NVFP4. DFlash2 adds 1.15 GB. Check the JSON field `verified` to distinguish a completed install from a plan.

| Profile | Decoder | Runtime settings |
| --- | --- | --- |
| `portable` (default) | IQ4_NL | Unbatched CPU or compatible GPU backend, one sequence, speculation disabled |
| `cuda-8`, `cuda-12`, `cuda-16` | IQ4_NL | Place experts from 53, 40 or 28 layers in system RAM respectively |
| `cuda-24` | IQ4_NL | Four sequences, speculation off by default |
| `cuda-32` | IQ4_NL | Standard batched CUDA settings |
| `blackwell` | NVFP4 | Blackwell with at least 32 GB of GPU memory |

These are starting points based on [NVIDIA’s memory guide](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/main/docs/salm/configuration.md). Smaller GPU profiles also require sufficient system RAM. CUDA uses the built-in MTP head with seven draft tokens by default except on `cuda-24`. Set `--draft-tokens 0` to disable it or choose 1–15. Add `--dflash` to use the separate BF16 draft with a positive token count. Actual memory use depends on the backend and workload.

Start the separately installed `nemo-speech` executable with the generated `argv` array. For example, on Bash with jq, run the following from the directory used to create the plan.

```bash
mapfile -d '' -t cmd < <(jq -j 'select(.verified) | .argv[] | ., "\u0000"' plan.json)
"${cmd[@]}"
```

In another terminal, start Voice with [the local server configuration](../examples/nemotron-30b.toml). The server listens on loopback port 8080. Voice accepts requests on port 8765.

```sh
soulsteads-voice --config examples/nemotron-30b.toml serve
```

Use `model=nemotron-3.5-transcribe-30b` with the [timed transcription examples](audio-api.md#timestamps-and-subtitles). Add `-F diarization=true` to request speaker labels with verbose JSON or subtitles. NVIDIA may return text without word times when alignment fails. Voice preserves the upstream result. This integration uses `api = "nemo-speech"` for multipart audio. The existing `api = "nemotron"` chat adapter remains available for other deployments.

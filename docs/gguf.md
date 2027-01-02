# Load local audio GGUF files

[Soulsteads Voice](../README.md) · [All guides](../README.md#guides)

Register trusted files at startup using [examples/gguf.toml](../examples/gguf.toml). Each section name becomes a model ID for the web library, `/v1/models`, the OpenAI audio endpoints and voice sessions. Weights load on first use. Clients choose IDs and cannot submit filesystem paths. Keep the following companion files in the same directory as the weights.

| Checkpoint layout | Companion files | Device behavior |
| --- | --- | --- |
| NVIDIA Nemotron 3.5 ASR Streaming 0.6B Q8_0 | Self-contained GGUF with embedded RNN-T vocabulary and prompts | Q8_0 matrix projections on supported devices. CUDA, Vulkan and WebGPU also run attention and keep its per-stream key/value cache on the device. |
| Gradium Phonon 31M English Q8_0 or Q4_K | `config.json`, `tokenizer.json`, `default-voice.safetensors` | CPU and CUDA keep Q8_0 and Q4_K projections packed. Vulkan, WebGPU and Metal run Q8_0 projections and expand Q4_K at load time. |
| Kyutai Pocket TTS English, six-layer flow LM | `tokenizer.json`, `alba.safetensors`, `marius.safetensors` | Packed Q8_0 on all supported devices and packed Q4_K on CPU and CUDA. Voice caches use FP32. |

GGUF describes the container. The engine still needs matching tensor names, shapes, tokenization and model architecture. Startup rejects unknown layouts, incomplete tensor data and missing companion files. Use verified files from a trusted source. Local registrations bypass the catalog downloader and its checksum verification.

To create a Pocket GGUF from the installed English bundle, run this Rust example. The default writes `pocket-tts.q8.gguf`. Use `--quant q4k` for `pocket-tts.q4k.gguf`. Both forms quantize only the flow transformer projections and preserve the original files. Adjust the directory if you changed `model_dir`.

```sh
cargo run --release --locked --example pocket_gguf -- "$HOME/.cache/agent-voice/rust-pocket-tts" --quant q4k
```

Register the resulting path under `[gguf.pocket-local]` in your TOML. Use `soulsteads-voice --config voice.toml catalog` to check registration. The built-in `pocket-tts` ID continues to use its original Safetensors weights.

## Packed weights and checkpoint loading

By default, Nemotron, Phonon and Pocket TTS keep eligible Q8_0 linear layers packed on CPU, CUDA, Vulkan, Metal and WebGPU. Nemotron still computes audio features, maintains the convolution and prediction histories and searches the RNN-T vocabulary on CPU. The speech codecs and voice caches remain in floating point.

Phonon and Pocket TTS use packed GGUF weights when all flow transformer projections share a supported quantization and each row holds whole blocks. A mixed flow transformer runs in floating point to preserve dense weights. For packed Phonon Q4_K on CUDA, Phonon Q8 on Vulkan and Metal, Phonon on WebGPU, and Pocket on all GPU backends, Voice caches the speaker prefix, processes the text and first generation token together and reads each PCM frame and its stop signal in a single transfer. CUDA and Metal split long Q8_0 Pocket prompts into groups of at most 16 rows to avoid temporarily expanding weights. The same limit applies to Phonon Q8 on Metal. Phonon Q8 on CUDA keeps the ptts BF16 engine and its separate codec stream.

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

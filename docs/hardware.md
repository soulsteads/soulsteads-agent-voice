# Accelerate Voice on Linux and macOS

[Soulsteads Voice](../README.md) · [All guides](../README.md#guides)

Start with CPU inference and [check the audio round trip](audio-api.md#first-round-trip-from-the-cli). Choose a backend that supports your model, then verify it with `soulsteads-voice hardware --probe`.

## Choose a device

Linux and macOS use CPU by default. Set `audio_device = "auto"` to probe compiled audio backends at startup. Voice tries CUDA, Metal, WebGPU and Vulkan in order, skips known software renderers and uses CPU if no probe succeeds. Explicit devices bypass automatic selection. A probe cannot guarantee a model will fit in memory, and load failures are surfaced to the caller. Choose a build and set the top-level TOML options before any model sections. The `audio_device` and `candle_device` settings are independent.

| Models | Setting | Linux | macOS on Apple Silicon |
| --- | --- | --- | --- |
| Nemotron 3.5 ASR Streaming, Phonon and Pocket TTS | `audio_device` | `cpu`, `cuda`, `vulkan`, `webgpu` | `cpu`, `metal`, `webgpu` |
| Whisper, including custom directories, and Wav2Vec2 | `candle_device` | `cpu`, `cuda` | `cpu`, `metal` |
| VibeVoice Realtime, Qwen3-TTS, Voxtral TTS and OmniVoice | `candle_device` with `candle-tts` | `cpu`, `cuda` | `cpu`, `metal` |

**Linux** — [examples/webgpu.toml](../examples/webgpu.toml) selects the native wgpu adapter. This runs in the server and requires no browser. A Vulkan compute driver is recommended. Software adapters can be very slow.

```sh
cargo build --release --locked --features webgpu
target/release/soulsteads-voice hardware --probe
target/release/soulsteads-voice --config examples/webgpu.toml serve
```

**macOS** — Install the Xcode Command Line Tools. Use [examples/metal.toml](../examples/metal.toml) to select Apple Metal for both settings. Omit `candle-tts` if you only need Whisper, Wav2Vec2, Pocket TTS, Phonon and Nemotron. Phonon uses BF16 Metal kernels and expands quantized GGUF linears on load.

```sh
cargo build --release --locked --features metal,candle-tts
target/release/soulsteads-voice hardware --probe
target/release/soulsteads-voice --config examples/metal.toml serve
```

Run `soulsteads-voice hardware` for a JSON list of compiled backends. Adding `--probe` initializes each compiled backend and checks matrix multiplication. Audio backends with packed Q8_0 also execute a tiny in-memory GGUF at three batch sizes. See `probe.ok` for the result. CPU and CUDA report a separate `q4k_probe.ok` after comparing 1, 4 and 17 rows against a CPU reference. Automatic device selection checks the precision requested by each model. Check the adapter name for software drivers such as llvmpipe. Probing requires no model downloads. Run a speech round trip to check model memory requirements and kernels.

A `device` inside a `[gguf.name]` section overrides `audio_device`. The `webgpu` device supports Phonon Q8_0 and Q4_K, including explicit overrides for registered checkpoints. Set `XN_WEBGPU_DEVICE` to select a raw adapter index. The model library and `GET /v1/models` show the effective backend. Drivers initialize on model load, automatic selection or explicit probe.

Safetensors Whisper uses Mercury on CPU and Candle’s greedy text decoder on CUDA and Metal. GGUF Whisper uses Candle on all three devices. These decoders can produce different transcripts. Piper and Qwen3-ASR remain on CPU. Sherpa uses `provider`.

## Native CUDA and Vulkan audio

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

## DGX Spark (GB10, Linux AArch64)

With CUDA 13.0 and `nvcc` on `PATH`, build for compute capability 12.1. The current `qwen-asr` dependency uses ARM dot-product instructions in its CPU kernels, so a generic AArch64 build can fail with `instruction requires: dotprod`, even when testing other models. Enable the feature for this build only on a CPU that reports `asimddp` (such as GB10):

```sh
CUDA_COMPUTE_CAP=121 RUSTFLAGS='-C target-feature=+dotprod' \
  cargo build --locked --release --features audio-cuda
```

Do not use that binary on an ARM CPU without dot-product support.

## ONNX GPU providers and additional voices

Choose a configuration file with `soulsteads-voice --config FILE serve`. Copy only the sections you need to `voice.toml`. Relative paths resolve from the working directory. The service lists configured adapters before loading their weights. Listing a model does not verify hardware availability.

For ONNX GPU inference with Sherpa, Chatterbox or Cohere, build with `--features cuda` or `--features coreml` and set top-level `provider = "cuda"` or `provider = "coreml"`. Set `SHERPA_ONNX_LIB_DIR` at build time to a compatible Sherpa ONNX shared library directory with a matching GPU-enabled ONNX Runtime. Provider and operator availability depend on the platform. Verify device use on the target machine.

//! Native Rust audio devices are independent of Sherpa's ONNX provider.
pub mod attention;
#[cfg(feature = "audio-cuda")]
pub mod q4k;
#[cfg(any(
    test,
    feature = "audio-cuda",
    all(feature = "metal", target_os = "macos")
))]
pub mod tiled;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum AudioDevice {
    Auto,
    #[default]
    Cpu,
    Cuda,
    Vulkan,
    Webgpu,
    Metal,
}

impl AudioDevice {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self != Self::Cuda || cfg!(feature = "audio-cuda"),
            "Native CUDA audio requires --features audio-cuda"
        );
        ensure!(
            self != Self::Vulkan || cfg!(feature = "vulkan"),
            "Native Vulkan audio requires --features vulkan"
        );
        ensure!(
            self != Self::Webgpu || cfg!(feature = "webgpu"),
            "WebGPU audio requires --features webgpu"
        );
        ensure!(
            self != Self::Metal || cfg!(all(feature = "metal", target_os = "macos")),
            "Metal audio requires macOS and --features metal"
        );
        Ok(())
    }

    pub fn for_model(self, explicit: Option<Self>) -> Result<Self> {
        let selected = explicit.unwrap_or(self);
        selected.validate()?;
        Ok(selected)
    }

    pub fn open(self) -> Result<Hardware> {
        self.validate()?;
        match self {
            Self::Auto => anyhow::bail!("Resolve automatic device selection before loading"),
            Self::Cpu => Ok(Hardware::Cpu),
            #[cfg(feature = "audio-cuda")]
            Self::Cuda => Ok(Hardware::Cuda(xn::CudaDevice::new(0)?)),
            #[cfg(feature = "vulkan")]
            Self::Vulkan => Ok(Hardware::Vulkan(xn::VulkanDevice::new(0)?)),
            #[cfg(feature = "webgpu")]
            Self::Webgpu => Ok(Hardware::Webgpu(xn::WebGpuDevice::new(0)?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal => Ok(Hardware::Metal(voice_metal::MetalDevice::new(0)?)),
            #[cfg(not(all(
                feature = "audio-cuda",
                feature = "vulkan",
                feature = "webgpu",
                feature = "metal",
                target_os = "macos"
            )))]
            _ => anyhow::bail!("Unavailable audio device"),
        }
    }
}

pub enum Hardware {
    Cpu,
    #[cfg(feature = "audio-cuda")]
    Cuda(xn::CudaDevice),
    #[cfg(feature = "vulkan")]
    Vulkan(xn::VulkanDevice),
    #[cfg(any(feature = "vulkan", feature = "webgpu"))]
    Webgpu(xn::WebGpuDevice),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(voice_metal::MetalDevice),
}

#[cfg(feature = "vulkan")]
fn vulkan_q8(native: &xn::VulkanDevice) -> Result<xn::WebGpuDevice> {
    use xn::Backend;
    let packed = xn::WebGpuDevice::new(0)?;
    verify_vulkan_adapter(&native.name(), &packed.name())?;
    Ok(packed)
}

#[cfg(feature = "vulkan")]
fn verify_vulkan_adapter(name: &str, packed: &str) -> Result<()> {
    let adapter = name
        .strip_prefix("Vulkan (")
        .and_then(|s| s.strip_suffix(')'))
        .ok_or_else(|| anyhow::anyhow!("Cannot identify Vulkan adapter {name}"))?;
    ensure!(
        packed == format!("WebGPU ({adapter} (Vulkan))"),
        "Packed Vulkan requires {name}, found {packed}. Align XN_WEBGPU_DEVICE with XN_VULKAN_DEVICE or set packed_q8=false"
    );
    Ok(())
}

// Keep ASR projection weights resident. The RNN-T search, feature extraction
// and convolution history stay on the host. Attention owns its KV cache.
pub enum Matrix {
    DeviceOp(Box<Projection>),
    Cpu(candle_core::Tensor),
    #[cfg(feature = "audio-cuda")]
    Cuda(xn::Tensor<f32, xn::CudaDevice>),
    #[cfg(feature = "vulkan")]
    Vulkan(xn::Tensor<f32, xn::VulkanDevice>),
    #[cfg(any(feature = "vulkan", feature = "webgpu"))]
    Webgpu(xn::Tensor<f32, xn::WebGpuDevice>),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(xn::Tensor<f32, voice_metal::MetalDevice>),
}

impl Hardware {
    // xn's ash backend only accepts dense matrices. Its packed kernels use
    // wgpu. Never satisfy an explicit Vulkan request with a GL/Metal adapter.
    pub fn for_weights(self, packed: bool) -> Result<Self> {
        #[cfg(feature = "vulkan")]
        if let Self::Vulkan(ref native) = self
            && packed
        {
            return Ok(Self::Webgpu(vulkan_q8(native)?));
        }
        let _ = packed;
        Ok(self)
    }

    pub fn upload(&self, weight: candle_core::Tensor) -> Result<Matrix> {
        let weight = weight.flatten_from(1)?;
        match self {
            Self::Cpu => Ok(Matrix::Cpu(weight.t()?)),
            #[cfg(feature = "audio-cuda")]
            Self::Cuda(d) => Ok(Matrix::Cuda(upload(&weight, d)?)),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(d) => Ok(Matrix::Vulkan(upload(&weight, d)?)),
            #[cfg(any(feature = "vulkan", feature = "webgpu"))]
            Self::Webgpu(d) => Ok(Matrix::Webgpu(upload(&weight, d)?)),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(d) => Ok(Matrix::Metal(upload(&weight, d)?)),
        }
    }
}

#[cfg(any(
    feature = "audio-cuda",
    feature = "vulkan",
    feature = "webgpu",
    all(feature = "metal", target_os = "macos")
))]
fn upload<B: xn::Backend>(weight: &candle_core::Tensor, device: &B) -> Result<xn::Tensor<f32, B>> {
    Ok(xn::Tensor::from_vec(
        weight.flatten_all()?.to_vec1::<f32>()?,
        weight.dims2()?,
        device,
    )?)
}

#[cfg(any(
    feature = "audio-cuda",
    feature = "vulkan",
    feature = "webgpu",
    all(feature = "metal", target_os = "macos")
))]
fn project<B: xn::Backend>(weight: &xn::Tensor<f32, B>, x: &[f32]) -> Result<(Vec<f32>, usize)> {
    let (rows, cols) = weight.dims2()?;
    ensure!(
        cols > 0 && x.len().is_multiple_of(cols),
        "Invalid projection dimensions"
    );
    let input = xn::Tensor::from_vec(x.to_vec(), (x.len() / cols, cols), weight.device())?;
    Ok((input.matmul_t(weight)?.to_vec()?, rows))
}

impl Matrix {
    pub fn apply(&self, x: &[f32]) -> Result<(Vec<f32>, usize)> {
        match self {
            Self::DeviceOp(run) => run(x),
            Self::Cpu(w) => {
                let (cols, rows) = w.dims2()?;
                ensure!(
                    cols > 0 && x.len().is_multiple_of(cols),
                    "Invalid projection dimensions"
                );
                let input = candle_core::Tensor::from_slice(x, (x.len() / cols, cols), w.device())?;
                Ok((input.matmul(w)?.flatten_all()?.to_vec1::<f32>()?, rows))
            }
            #[cfg(feature = "audio-cuda")]
            Self::Cuda(w) => project(w, x),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(w) => project(w, x),
            #[cfg(any(feature = "vulkan", feature = "webgpu"))]
            Self::Webgpu(w) => project(w, x),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(w) => project(w, x),
        }
    }
}

// Only the layer and its device outlive loading. Do not retain the file,
// variable builder or host-side copies of GPU weights in the model cache.
type Projection = dyn Fn(&[f32]) -> Result<(Vec<f32>, usize)> + Send + Sync;

// An operation has a single host input and output. Intermediate tensors
// stay on the backend, including bias and activation results.
fn device_op<B: xn::Backend>(
    device: &B,
    cols: usize,
    rows: usize,
    run: impl Fn(&xn::Tensor<f32, B>) -> xn::Result<xn::Tensor<f32, B>> + Send + Sync + 'static,
) -> Matrix {
    let device = device.clone();
    Matrix::DeviceOp(Box::new(move |x| {
        ensure!(
            cols > 0 && !x.is_empty() && x.len().is_multiple_of(cols),
            "Invalid projection dimensions"
        );
        let frames = x.len() / cols;
        let input = xn::Tensor::from_vec(x.to_vec(), (frames, cols), &device)?;
        let result = run(&input)?;
        ensure!(
            result.elem_count() == frames * rows,
            "Invalid projection output"
        );
        Ok((result.to_vec()?, rows))
    }))
}

struct Linear<Q: xn::BackendQ<T = f32>> {
    weight: Q::LinearQ,
    bias: Option<xn::Tensor<f32, Q::B>>,
}

impl<Q: xn::BackendQ<T = f32>> Linear<Q> {
    fn load(path: xn::nn::Path<Q::B>, cols: usize, rows: usize) -> Result<Self> {
        let bias = if path.contains("bias") {
            Some(path.tensor("bias", (rows,))?)
        } else {
            None
        };
        Ok(Self {
            weight: Q::linear_load(path, cols, rows)?,
            bias,
        })
    }

    fn apply(&self, x: &xn::Tensor<f32, Q::B>) -> xn::Result<xn::Tensor<f32, Q::B>> {
        use xn::ModuleT;
        let y = self.weight.forward(x)?;
        match &self.bias {
            None => Ok(y),
            Some(bias) => y.broadcast_add(bias),
        }
    }
}

// A complete RNN-T joiner step. Keep the vocabulary-sized logits on
// the backend, including bias and reduction. Return one ID per frame.
pub type Joiner = Box<dyn Fn(&[f32], &[f32]) -> Result<Vec<usize>> + Send + Sync>;

fn joiner<Q: xn::BackendQ<T = f32>>(
    path: xn::nn::Path<Q::B>,
    width: usize,
    vocab: usize,
) -> Result<Joiner> {
    let projection = Linear::<Q>::load(path.clone(), width, vocab)?;
    let device = path.device().clone();
    Ok(Box::new(move |audio, prediction| {
        ensure!(
            prediction.len() == width && !audio.is_empty() && audio.len().is_multiple_of(width),
            "Invalid joiner inputs"
        );
        let count = audio.len() / width;
        let audio = xn::Tensor::from_vec(audio.to_vec(), (count, width), &device)?;
        let pred = xn::Tensor::from_vec(prediction.to_vec(), (width,), &device)?;
        let states = audio.broadcast_add(&pred)?.relu()?;
        let ids = projection.apply(&states)?.argmax(1)?.to_vec()?;
        ensure!(
            ids.len() == count && ids.iter().all(|&id| (id as usize) < vocab),
            "Invalid joiner prediction"
        );
        Ok(ids.into_iter().map(|id| id as usize).collect())
    }))
}

pub trait Checkpoint {
    fn joiner(&self, name: &str, width: usize, vocab: usize, packed: bool) -> Result<Joiner>;
    fn attention(
        &self,
        name: &str,
        width: usize,
        head: usize,
        positions: &[f32],
    ) -> Result<attention::Attention>;
    fn feed_forward(&self, name: &str, width: usize, hidden: usize) -> Result<Matrix>;
    fn qkv(&self, name: &str, width: usize) -> Result<Matrix>;
    fn dense(&self, key: &str) -> Result<Vec<f32>>;
    fn packed_linear(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix>;
}

struct Weights<Q: xn::BackendQ> {
    root: xn::nn::Path<Q::B>,
}

impl<Q: xn::BackendQ<T = f32>> Checkpoint for Weights<Q> {
    fn joiner(&self, name: &str, width: usize, vocab: usize, packed: bool) -> Result<Joiner> {
        let path = self.root.pp(name);
        if packed {
            joiner::<Q>(path, width, vocab)
        } else {
            joiner::<xn::Unquantized<f32, Q::B>>(path, width, vocab)
        }
    }

    fn attention(
        &self,
        name: &str,
        width: usize,
        head: usize,
        positions: &[f32],
    ) -> Result<attention::Attention> {
        attention::load(self, name, width, head, positions)
    }

    fn dense(&self, key: &str) -> Result<Vec<f32>> {
        Ok(self
            .root
            .qtensor(key)?
            .ok_or_else(|| anyhow::anyhow!("Missing {key}"))?
            .dequantize()?)
    }

    fn packed_linear(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
        use xn::ModuleT;
        ensure!(
            rows > 0 && cols > 0 && cols.is_multiple_of(32),
            "Invalid quantized matrix"
        );
        let linear = Q::linear_load(self.root.pp(name), cols, rows)?;
        Ok(device_op(self.root.device(), cols, rows, move |input| {
            linear.forward(input)
        }))
    }

    fn feed_forward(&self, name: &str, width: usize, hidden: usize) -> Result<Matrix> {
        let path = self.root.pp(name);
        let expand = Linear::<Q>::load(path.pp("linear1"), width, hidden)?;
        let reduce = Linear::<Q>::load(path.pp("linear2"), hidden, width)?;
        Ok(device_op(path.device(), width, width, move |x| {
            let activated = expand.apply(x)?.silu()?;
            reduce.apply(&activated)
        }))
    }

    fn qkv(&self, name: &str, width: usize) -> Result<Matrix> {
        let path = self.root.pp(name);
        let load = |key| Linear::<Q>::load(path.pp(key), width, width);
        let (q, k, v) = (load("linear_q")?, load("linear_k")?, load("linear_v")?);
        Ok(device_op(path.device(), width, 3 * width, move |x| {
            // Concatenate whole planes, preserving frame order within each.
            xn::Tensor::cat(&[&q.apply(x)?, &k.apply(x)?, &v.apply(x)?], 0)
        }))
    }
}

impl Hardware {
    pub fn checkpoint(
        &self,
        packed: bool,
        reader: impl xn::nn::var_builder::Reader + 'static,
    ) -> Result<Box<dyn Checkpoint>> {
        fn load<Q: xn::BackendQ<T = f32>>(
            reader: impl xn::nn::var_builder::Reader + 'static,
            device: Q::B,
        ) -> Result<Box<dyn Checkpoint>> {
            let root = xn::nn::VB::load_gguf(reader, device)?.root();
            Ok(Box::new(Weights::<Q> { root }))
        }
        let _ = packed;
        match self {
            Self::Cpu => load::<xn::quantized::Q80F32>(reader, xn::CPU),
            #[cfg(feature = "audio-cuda")]
            Self::Cuda(d) if !packed => {
                load::<xn::Unquantized<f32, xn::CudaDevice>>(reader, d.clone())
            }
            #[cfg(feature = "audio-cuda")]
            Self::Cuda(d) => {
                load::<tiled::TiledQ8<xn::cuda_backend::q8::Q8<f32>>>(reader, d.clone())
            }
            #[cfg(any(feature = "vulkan", feature = "webgpu"))]
            Self::Webgpu(d) if !packed => {
                load::<xn::Unquantized<f32, xn::WebGpuDevice>>(reader, d.clone())
            }
            #[cfg(any(feature = "webgpu", feature = "vulkan"))]
            Self::Webgpu(d) => load::<xn::webgpu_backend::quantization::Q8F32>(reader, d.clone()),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(d) => {
                load::<tiled::TiledQ8<xn::metal_backend::q8::Q8<f32>>>(reader, d.clone())
            }
            #[cfg(feature = "vulkan")]
            Self::Vulkan(d) => load::<xn::Unquantized<f32, xn::VulkanDevice>>(reader, d.clone()),
        }
    }
}

/// Separate from the xn device so Vulkan and Candle models can coexist.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CandleDevice {
    #[default]
    Cpu,
    Cuda,
    Metal,
}

impl CandleDevice {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self != Self::Cuda || cfg!(feature = "candle-cuda"),
            "Candle CUDA requires --features candle-cuda"
        );
        ensure!(
            self != Self::Metal || cfg!(all(feature = "metal", target_os = "macos")),
            "Candle Metal requires macOS and --features metal"
        );
        Ok(())
    }
    pub fn open(self) -> Result<candle_core::Device> {
        self.validate()?;
        match self {
            Self::Cpu => Ok(candle_core::Device::Cpu),
            Self::Cuda => Ok(candle_core::Device::new_cuda(0)?),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal => Ok(voice_metal::candle()?),
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            Self::Metal => anyhow::bail!("Unavailable Metal device"),
        }
    }
    #[cfg(feature = "candle-tts")]
    pub fn speech(self) -> any_tts::DeviceSelection {
        match self {
            Self::Cpu => any_tts::DeviceSelection::Cpu,
            Self::Cuda => any_tts::DeviceSelection::Cuda(0),
            Self::Metal => any_tts::DeviceSelection::Metal(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "vulkan")]
    #[test]
    fn packed_vulkan_requires_matching_name_and_backend() {
        let native = "Vulkan (GPU (A))";
        assert!(verify_vulkan_adapter(native, "WebGPU (GPU (A) (Vulkan))").is_ok());
        assert!(verify_vulkan_adapter(native, "WebGPU (GPU (A) (Gl))").is_err());
        assert!(verify_vulkan_adapter(native, "WebGPU (GPU (B) (Vulkan))").is_err());
    }

    // Scalar reference for the test GGUF below. Q, position and output
    // have identity weights, K negates the input and V adds 0.5.
    fn check_attention(weights: &dyn Checkpoint) -> Result<()> {
        use crate::nemotron::LEFT;
        const WIDTH: usize = 64;
        const HEAD: usize = 16;
        let signal = |i: usize| (((i * 97 + i * i * 31) % 251) as f32 - 125.) / 150.;
        let pos: Vec<_> = (0..(LEFT + 7) * WIDTH).map(signal).collect();
        let start = weights.attention("attn", WIDTH, HEAD, &pos)?;
        let mut run = start()?;
        let mut other = start()?;
        assert!(run(&[]).is_err());
        assert!(run(&[0.; 5 * WIDTH]).is_err());
        let mut history = Vec::new();
        // Cross the context limit and compact the device storage twice.
        for step in 0..27 {
            let frames = match step {
                0 | 24 => 1,
                1 | 25 => 2,
                2 | 26 => 3,
                _ => 4,
            };
            let input: Vec<_> = (0..frames * WIDTH)
                .map(|i| signal(301 * step + i))
                .collect();
            let previous = history.len() / WIDTH;
            history.extend_from_slice(&input);
            let output = run(&input)?;
            assert_eq!(output.len(), input.len());
            if step == 0 || step == 22 {
                // A second microphone starts empty even after the first
                // rolls over, and a new stream can reproduce its output.
                let reference = if step == 0 {
                    output.clone()
                } else {
                    start()?(&input)?
                };
                assert_eq!(other(&input)?, reference);
                other = start()?;
            }
            for (i, row) in input.as_chunks::<WIDTH>().0.iter().enumerate() {
                for h in (0..WIDTH).step_by(HEAD) {
                    let mut scores = Vec::new();
                    for (j, key) in history.as_chunks::<WIDTH>().0.iter().enumerate() {
                        let offset = (LEFT + 3 + j - previous - i) * WIDTH;
                        let score = (h..h + HEAD)
                            .map(|k| -(row[k] + 0.25) * key[k] + (row[k] - 0.375) * pos[offset + k])
                            .sum::<f32>();
                        scores.push((score / (HEAD as f32).sqrt()).exp());
                    }
                    let total = scores.iter().sum::<f32>();
                    for k in h..h + HEAD {
                        let expected = scores
                            .iter()
                            .enumerate()
                            .map(|(j, p)| p * (history[j * WIDTH + k] + 0.5))
                            .sum::<f32>()
                            / total;
                        let got = output[i * WIDTH + k];
                        assert!(
                            (got - expected).abs() < 0.02,
                            "step {step}, frame {i}, column {k}: {got} vs {expected}"
                        );
                    }
                }
            }
            history.drain(..history.len().saturating_sub(LEFT * WIDTH));
        }
        Ok(())
    }

    // Check both bias placement around SiLU and the order of attention
    // planes. Different frames and signs catch a row/plane mix-up.
    fn check_groups(hw: Hardware, packed: bool) -> Result<()> {
        use candle_core::{
            Device, Tensor,
            quantized::{GgmlDType, QTensor, gguf_file},
        };
        let eye = Tensor::eye(64, candle_core::DType::F32, &Device::Cpu)?;
        let positive = QTensor::quantize(&eye, GgmlDType::Q8_0)?;
        let negative = QTensor::quantize(&eye.neg()?, GgmlDType::Q8_0)?;
        let bias = QTensor::quantize(&Tensor::new(&[0.5f32; 64], &Device::Cpu)?, GgmlDType::F32)?;
        let bias_heads = |value: f32| {
            QTensor::quantize(
                &Tensor::from_vec(vec![value; 64], (4, 16), &Device::Cpu)?,
                GgmlDType::F32,
            )
        };
        let (u, v) = (bias_heads(0.25)?, bias_heads(-0.375)?);
        let mut file = std::io::Cursor::new(Vec::new());
        gguf_file::write(
            &mut file,
            &[],
            &[
                ("ff.linear1.weight", &positive),
                ("ff.linear1.bias", &bias),
                ("ff.linear2.weight", &negative),
                ("ff.linear2.bias", &bias),
                ("attn.linear_q.weight", &positive),
                ("attn.linear_k.weight", &negative),
                ("attn.linear_v.weight", &positive),
                ("attn.linear_v.bias", &bias),
                ("attn.linear_pos.weight", &positive),
                ("attn.linear_out.weight", &positive),
                ("attn.pos_bias_u", &u),
                ("attn.pos_bias_v", &v),
            ],
        )?;
        file.set_position(0);
        let weights = hw.for_weights(packed)?.checkpoint(packed, file)?;
        let joint = weights.joiner("ff.linear1", 64, 64, packed)?;
        for rows in 1..=4 {
            let mut x = vec![-3.; rows * 64];
            let mut pred = vec![0.; 64];
            pred[7] = 5.;
            for i in 0..rows {
                x[i * 64 + i] = if i == 0 { 1. } else { 3. };
            }
            let ids = joint(&x, &pred)?;
            assert_eq!(
                ids,
                (0..rows)
                    .map(|i| if i == 0 { 7 } else { i })
                    .collect::<Vec<_>>()
            );
        }
        check_attention(weights.as_ref())?;
        let ff = weights.feed_forward("ff", 64, 64)?;
        let qkv = weights.qkv("attn", 64)?;
        for frames in [1, 4] {
            let input: Vec<f32> = (0..frames * 64)
                .map(|i| if i % 64 == i / 64 { 1. } else { 0. })
                .collect();
            let (out, width) = ff.apply(&input)?;
            let (planes, all) = qkv.apply(&input)?;
            assert_eq!((width, all), (64, 192));
            let n = input.len();
            for (i, &x) in input.iter().enumerate() {
                let z = x + 0.5;
                assert!((out[i] - (0.5 - z / (1. + (-z).exp()))).abs() < 0.03);
                assert!((planes[i] - x).abs() < 0.02);
                assert!((planes[n + i] + x).abs() < 0.02);
                assert!((planes[2 * n + i] - (x + 0.5)).abs() < 0.02);
            }
        }
        Ok(())
    }

    fn check_projection(device: AudioDevice) -> Result<()> {
        let hardware = device.open()?;
        let w = candle_core::Tensor::from_slice(
            &[1f32, 2., 3., 4., 5., 6.],
            (2, 3),
            &candle_core::Device::Cpu,
        )?;
        crate::hardware::probe_packed(&hardware)?;
        let matrix = hardware.upload(w)?;
        assert_eq!(
            matrix.apply(&[1., 0., -1., 0., 2., 1.])?,
            (vec![-2., -2., 7., 16.], 2)
        );
        assert!(matrix.apply(&[1.]).is_err());
        if device != AudioDevice::Metal {
            check_groups(hardware, true)?;
            if device != AudioDevice::Cpu {
                check_groups(device.open()?, false)?;
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_projection() -> Result<()> {
        check_projection(AudioDevice::Cpu)
    }

    #[test]
    fn device_selection_checks_build_features() {
        assert_eq!(
            AudioDevice::Cuda.validate().is_ok(),
            cfg!(feature = "audio-cuda")
        );
        assert_eq!(
            AudioDevice::Vulkan.validate().is_ok(),
            cfg!(feature = "vulkan")
        );
        assert_eq!(
            CandleDevice::Cuda.validate().is_ok(),
            cfg!(feature = "candle-cuda")
        );
        assert_eq!(
            AudioDevice::Webgpu.validate().is_ok(),
            cfg!(feature = "webgpu")
        );
        for available in [
            CandleDevice::Metal.validate().is_ok(),
            AudioDevice::Metal.validate().is_ok(),
        ] {
            assert_eq!(available, cfg!(all(feature = "metal", target_os = "macos")));
        }
        assert!(CandleDevice::default().open().unwrap().is_cpu());
        assert!(toml::from_str::<crate::Config>("candle_device='vulkan'").is_err());
        assert!(toml::from_str::<crate::Config>("audio_device='unknown'").is_err());
    }

    #[cfg(feature = "webgpu")]
    #[test]
    fn webgpu_model_routing() -> Result<()> {
        let cfg: crate::Config = toml::from_str("audio_device='webgpu'")?;
        let app = crate::Service::new(cfg)?;
        for entry in app.models.values() {
            match entry.bundle.family.as_str() {
                "rust-phonon" | "rust-pocket" | "rust-nemotron" => {
                    assert_eq!(entry.device, AudioDevice::Webgpu)
                }
                _ => {}
            }
        }
        assert_eq!(
            AudioDevice::Cpu.for_model(Some(AudioDevice::Webgpu))?,
            AudioDevice::Webgpu
        );
        assert_eq!(
            AudioDevice::Webgpu.for_model(Some(AudioDevice::Cpu))?,
            AudioDevice::Cpu
        );
        Ok(())
    }

    #[cfg(feature = "webgpu")]
    #[test]
    #[ignore = "requires a WebGPU compute adapter"]
    fn webgpu_projection() -> Result<()> {
        check_projection(AudioDevice::Webgpu)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    #[ignore = "requires an Apple Metal device"]
    fn metal_projection() -> Result<()> {
        check_projection(AudioDevice::Metal)
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan compute driver"]
    fn vulkan_projection() -> Result<()> {
        check_projection(AudioDevice::Vulkan)
    }

    #[cfg(feature = "audio-cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_projection() -> Result<()> {
        check_projection(AudioDevice::Cuda)
    }
}

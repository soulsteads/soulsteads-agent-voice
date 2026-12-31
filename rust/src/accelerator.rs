//! Native Rust audio devices are independent of Sherpa's ONNX provider.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum AudioDevice {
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

    // ptts exposes CPU, CUDA, Metal and Vulkan for Phonon. WebGPU
    // accelerates only the engines with direct access to xn's backend.
    pub fn for_model(self, family: &str, explicit: Option<Self>) -> Result<Self> {
        let selected = explicit.unwrap_or(self);
        selected.validate()?;
        if family == "rust-phonon" && selected == Self::Webgpu {
            ensure!(explicit.is_none(), "Phonon does not support WebGPU");
            return Ok(Self::Cpu);
        }
        Ok(selected)
    }

    pub fn open(self) -> Result<Hardware> {
        self.validate()?;
        match self {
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
    #[cfg(feature = "webgpu")]
    Webgpu(xn::WebGpuDevice),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(voice_metal::MetalDevice),
}

// Keep ASR projection weights resident. The RNN-T search, feature extraction
// and streaming caches stay on the host and remain independent per caller.
pub enum Matrix {
    Cpu(candle_core::Tensor),
    #[cfg(feature = "audio-cuda")]
    Cuda(xn::Tensor<f32, xn::CudaDevice>),
    #[cfg(feature = "vulkan")]
    Vulkan(xn::Tensor<f32, xn::VulkanDevice>),
    #[cfg(feature = "webgpu")]
    Webgpu(xn::Tensor<f32, xn::WebGpuDevice>),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(xn::Tensor<f32, voice_metal::MetalDevice>),
}

impl Hardware {
    pub fn upload(&self, weight: candle_core::Tensor) -> Result<Matrix> {
        let weight = weight.flatten_from(1)?;
        match self {
            Self::Cpu => Ok(Matrix::Cpu(weight.t()?)),
            #[cfg(feature = "audio-cuda")]
            Self::Cuda(d) => Ok(Matrix::Cuda(upload(&weight, d)?)),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(d) => Ok(Matrix::Vulkan(upload(&weight, d)?)),
            #[cfg(feature = "webgpu")]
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
            #[cfg(feature = "webgpu")]
            Self::Webgpu(w) => project(w, x),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(w) => project(w, x),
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

    fn check_projection(device: AudioDevice) -> Result<()> {
        let hardware = device.open()?;
        let w = candle_core::Tensor::from_slice(
            &[1f32, 2., 3., 4., 5., 6.],
            (2, 3),
            &candle_core::Device::Cpu,
        )?;
        let matrix = hardware.upload(w)?;
        assert_eq!(
            matrix.apply(&[1., 0., -1., 0., 2., 1.])?,
            (vec![-2., -2., 7., 16.], 2)
        );
        assert!(matrix.apply(&[1.]).is_err());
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
                "rust-phonon" => assert_eq!(entry.device, AudioDevice::Cpu),
                "rust-pocket" | "rust-nemotron" => assert_eq!(entry.device, AudioDevice::Webgpu),
                _ => {}
            }
        }
        assert!(
            AudioDevice::Cpu
                .for_model("rust-phonon", Some(AudioDevice::Webgpu))
                .is_err()
        );
        assert_eq!(
            AudioDevice::Webgpu.for_model("rust-pocket", Some(AudioDevice::Cpu))?,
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

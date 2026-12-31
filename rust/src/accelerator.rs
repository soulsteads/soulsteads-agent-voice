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
        Ok(())
    }

    pub fn open(self) -> Result<Hardware> {
        self.validate()?;
        match self {
            Self::Cpu => Ok(Hardware::Cpu),
            #[cfg(feature = "audio-cuda")]
            Self::Cuda => Ok(Hardware::Cuda(xn::CudaDevice::new(0)?)),
            #[cfg(feature = "vulkan")]
            Self::Vulkan => Ok(Hardware::Vulkan(xn::VulkanDevice::new(0)?)),
            #[cfg(not(all(feature = "audio-cuda", feature = "vulkan")))]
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
}

// Keep ASR projection weights resident. The RNN-T search, feature extraction
// and streaming caches stay on the host and remain independent per caller.
pub enum Matrix {
    Cpu(candle_core::Tensor),
    #[cfg(feature = "audio-cuda")]
    Cuda(xn::Tensor<f32, xn::CudaDevice>),
    #[cfg(feature = "vulkan")]
    Vulkan(xn::Tensor<f32, xn::VulkanDevice>),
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
        }
    }
}

#[cfg(any(feature = "audio-cuda", feature = "vulkan"))]
fn upload<B: xn::Backend>(weight: &candle_core::Tensor, device: &B) -> Result<xn::Tensor<f32, B>> {
    Ok(xn::Tensor::from_vec(
        weight.flatten_all()?.to_vec1::<f32>()?,
        weight.dims2()?,
        device,
    )?)
}

#[cfg(any(feature = "audio-cuda", feature = "vulkan"))]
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
}

impl CandleDevice {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self != Self::Cuda || cfg!(feature = "candle-cuda"),
            "Candle CUDA requires --features candle-cuda"
        );
        Ok(())
    }
    pub fn open(self) -> Result<candle_core::Device> {
        self.validate()?;
        match self {
            Self::Cpu => Ok(candle_core::Device::Cpu),
            Self::Cuda => Ok(candle_core::Device::new_cuda(0)?),
        }
    }
    #[cfg(feature = "candle-tts")]
    pub fn speech(self) -> any_tts::DeviceSelection {
        match self {
            Self::Cpu => any_tts::DeviceSelection::Cpu,
            Self::Cuda => any_tts::DeviceSelection::Cuda(0),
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
        assert!(CandleDevice::default().open().unwrap().is_cpu());
        assert!(toml::from_str::<crate::Config>("candle_device='vulkan'").is_err());
        assert!(toml::from_str::<crate::Config>("audio_device='unknown'").is_err());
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

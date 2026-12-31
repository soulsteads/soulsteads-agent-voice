//! Local diagnostics without model downloads. Probing is opt-in because it
//! initializes drivers and may compile shaders on first use.
use crate::{AudioDevice, CandleDevice, accelerator::Hardware};
use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};
use serde_json::{Value, json};

fn audio_probe(device: AudioDevice) -> Result<String> {
    let hw = device.open()?;
    let w = Tensor::new(&[[1f32, 2., 3.], [4., 5., 6.]], &Device::Cpu)?;
    let matrix = hw.upload(w)?;
    let (values, rows) = matrix.apply(&[1., 0., -1., 0., 2., 1.])?;
    ensure!(
        rows == 2 && values == [-2., -2., 7., 16.],
        "Audio projection returned incorrect values"
    );
    Ok(match hw {
        Hardware::Cpu => "CPU".into(),
        #[cfg(feature = "audio-cuda")]
        Hardware::Cuda(d) => xn::Backend::name(&d),
        #[cfg(feature = "vulkan")]
        Hardware::Vulkan(d) => xn::Backend::name(&d),
        #[cfg(feature = "webgpu")]
        Hardware::Webgpu(d) => xn::Backend::name(&d),
        #[cfg(all(feature = "metal", target_os = "macos"))]
        Hardware::Metal(d) => xn::Backend::name(&d),
    })
}

fn candle_probe(device: CandleDevice) -> Result<String> {
    let d = device.open()?;
    let t = Tensor::new(&[[1f32, 2.], [3., 4.]], &d)?;
    let result = t.matmul(&t)?.flatten_all()?.to_vec1::<f32>()?;
    ensure!(
        result == [7., 10., 15., 22.],
        "Candle multiplication returned incorrect values"
    );
    Ok(format!("{:?}", d.location()))
}

fn inspect(
    device: impl serde::Serialize,
    enabled: Result<()>,
    probe: bool,
    test: impl FnOnce() -> Result<String> + std::panic::UnwindSafe,
) -> Value {
    let mut entry = json!({"device": device, "compiled": enabled.is_ok()});
    if let Err(error) = enabled {
        entry["reason"] = json!(error.to_string());
    } else if probe {
        // Some driver loaders panic when a library is missing. Keep reporting
        // the remaining devices if one of these initializations fails.
        entry["probe"] = match std::panic::catch_unwind(test) {
            Ok(Ok(name)) => json!({"ok": true, "adapter": name}),
            Ok(Err(error)) => json!({"ok": false, "error": error.to_string()}),
            Err(_) => json!({"ok": false, "error": "Device probe panicked, see stderr"}),
        };
    }
    entry
}

pub fn report(probe: bool) -> Value {
    let audio = [
        AudioDevice::Cpu,
        AudioDevice::Cuda,
        AudioDevice::Vulkan,
        AudioDevice::Webgpu,
        AudioDevice::Metal,
    ]
    .map(|device| inspect(device, device.validate(), probe, || audio_probe(device)));
    let candle = [CandleDevice::Cpu, CandleDevice::Cuda, CandleDevice::Metal]
        .map(|device| inspect(device, device.validate(), probe, || candle_probe(device)));
    json!({"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"audio_device": audio,"candle_device": candle})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_is_lazy_and_reports_failed_probes() {
        let list = report(false);
        for key in ["audio_device", "candle_device"] {
            assert_eq!(list[key][0]["compiled"], true);
            assert!(
                list[key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|row| row.get("probe").is_none())
            );
        }
        let absent = inspect(
            "absent",
            Err(anyhow::anyhow!("missing feature")),
            true,
            || unreachable!(),
        );
        assert_eq!(absent["compiled"], false);
        assert_eq!(absent["reason"], "missing feature");
        let failed = inspect("broken", Ok(()), true, || anyhow::bail!("missing driver"));
        assert_eq!(
            failed["probe"],
            json!({"ok":false, "error":"missing driver"})
        );
    }

    #[test]
    fn cpu_probes_compute_and_read_back() -> Result<()> {
        audio_probe(AudioDevice::Cpu)?;
        candle_probe(CandleDevice::Cpu)?;
        Ok(())
    }
}

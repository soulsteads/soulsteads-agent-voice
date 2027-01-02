//! Local diagnostics without model downloads. Probing is opt-in because it
//! initializes drivers and may compile shaders on first use.
use crate::{AudioDevice, CandleDevice, accelerator::Hardware, gguf::Packing};
use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};
use serde_json::{Value, json};

// Exercise the same packed checkpoint loader as Nemotron, including the
// single-frame and batched kernels. No installed weights are required.
pub fn probe_packed(hw: &Hardware) -> Result<()> {
    #[cfg(feature = "vulkan")]
    if let Hardware::Vulkan(device) = hw {
        return probe_q8(&Hardware::Vulkan(device.clone()).for_weights(true)?);
    }
    probe_q8(hw)
}

fn probe_q8(hw: &Hardware) -> Result<()> {
    use candle_core::quantized::{GgmlDType, QTensor, gguf_file};
    let values: Vec<f32> = (0..8 * 64)
        .map(|i| if (i / 64 + i % 64) % 2 == 0 { 1. } else { -1. })
        .collect();
    let tensor = Tensor::from_vec(values, (8, 64), &Device::Cpu)?;
    let packed = QTensor::quantize(&tensor, GgmlDType::Q8_0)?;
    let mut file = std::io::Cursor::new(Vec::new());
    gguf_file::write(&mut file, &[], &[("projection.weight", &packed)])?;
    file.set_position(0);
    let weight = hw
        .checkpoint(true, file)?
        .packed_linear("projection", 8, 64)?;
    for frames in [1, 4, 17] {
        let x: Vec<f32> = (0..frames * 64)
            .map(|i| if i % 64 == i / 64 { 1. } else { 0. })
            .collect();
        let (out, width) = weight.apply(&x)?;
        ensure!(
            width == 8
                && out.len() == frames * width
                && out.iter().enumerate().all(|(i, v)| {
                    let expected = if (i / width + i % width) % 2 == 0 {
                        1.
                    } else {
                        -1.
                    };
                    (v - expected).abs() < 0.02
                }),
            "Incorrect Q8_0 projection for {frames} frames"
        );
    }
    Ok(())
}

// Check the GGUF loader and the actual projection against Candle's CPU
// dequantization. Vary all eight sub-blocks, exercise a partial column
// tile and cross both the single-row and four-row CUDA dispatch paths.
fn probe_q4k<Q: xn::BackendQ<T = f32>>(device: &Q::B) -> Result<()> {
    use candle_core::quantized::{GgmlDType, QTensor, gguf_file};
    use xn::ModuleT;
    const N: usize = 7;
    const K: usize = 512;
    let data: Vec<_> = (0..N * K)
        .map(|i| ((i * 31 % 101) as f32 - 57.) * (1 + (i / 32) % 11) as f32 / 512.)
        .collect();
    let w = Tensor::from_vec(data, (N, K), &Device::Cpu)?;
    let packed = QTensor::quantize(&w, GgmlDType::Q4K)?;
    let reference = packed
        .dequantize(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut file = std::io::Cursor::new(Vec::new());
    gguf_file::write(&mut file, &[], &[("proj.weight", &packed)])?;
    file.set_position(0);
    let vb = xn::nn::VB::load_gguf(file, device.clone())?;
    let layer = Q::linear_load(vb.root().pp("proj"), K, N)?;
    for rows in [1, 4, 17] {
        // Exactly representable also after the CPU path's Q8_K input scaling.
        let input: Vec<_> = (0..rows * K)
            .map(|i| {
                if i % 256 == 0 {
                    -1.
                } else {
                    ((i * 13 % 251) as f32 - 125.) / 128.
                }
            })
            .collect();
        let x = xn::Tensor::from_vec(input.clone(), (1, rows, K), device)?;
        let output = layer.forward(&x)?;
        ensure!(output.dims() == [1, rows, N], "Incorrect Q4_K output shape");
        for (index, actual) in output.to_vec()?.into_iter().enumerate() {
            let row = index / N * K;
            let col = index % N * K;
            let expected: f32 = (0..K).map(|i| input[row + i] * reference[col + i]).sum();
            ensure!(
                (actual - expected).abs() < 0.0005,
                "Incorrect Q4_K projection for {rows} frames at {index}: {actual} vs {expected}"
            );
        }
    }
    Ok(())
}

fn software_adapter(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    [
        "llvmpipe",
        "lavapipe",
        "swiftshader",
        "softpipe",
        "software rasterizer",
    ]
    .iter()
    .any(|s| name.contains(s))
}

// Try each driver and precision at most once when constructing the service. Explicit device
// requests bypass detection, including deliberate use of software adapters.
#[derive(Default)]
pub struct Selector {
    checked: Vec<(AudioDevice, Packing, bool)>,
}

impl Selector {
    pub fn resolve(&mut self, selected: AudioDevice, family: &str, packed: Packing) -> AudioDevice {
        if selected != AudioDevice::Auto {
            return selected;
        }
        self.choose(family, packed, |device, packed| {
            device.validate().is_ok()
                && std::panic::catch_unwind(|| audio_probe(device, packed))
                    .is_ok_and(|result| result.is_ok_and(|name| !software_adapter(&name)))
        })
    }

    fn choose(
        &mut self,
        family: &str,
        packed: Packing,
        check: impl Fn(AudioDevice, Packing) -> bool,
    ) -> AudioDevice {
        use AudioDevice::*;
        if !matches!(family, "rust-phonon" | "rust-nemotron" | "rust-pocket") {
            return Cpu;
        }
        for device in [Cuda, Metal, Webgpu, Vulkan] {
            let packed = packed.for_device(device);
            let ok = match self
                .checked
                .iter()
                .find(|(d, p, _)| *d == device && *p == packed)
            {
                Some((_, _, ok)) => *ok,
                None => {
                    let ok = check(device, packed);
                    self.checked.push((device, packed, ok));
                    ok
                }
            };
            if ok {
                return device;
            }
        }
        Cpu
    }
}

fn audio_probe(device: AudioDevice, packed: Packing) -> Result<String> {
    let hw = device.open()?;
    let w = Tensor::new(&[[1f32, 2., 3.], [4., 5., 6.]], &Device::Cpu)?;
    let matrix = hw.upload(w)?;
    let (values, rows) = matrix.apply(&[1., 0., -1., 0., 2., 1.])?;
    ensure!(
        rows == 2 && values == [-2., -2., 7., 16.],
        "Audio projection returned incorrect values"
    );
    match packed {
        Packing::Q8 => probe_packed(&hw)?,
        Packing::Q4K => match &hw {
            Hardware::Cpu => probe_q4k::<xn::quantized::Q4kF32>(&xn::CPU)?,
            #[cfg(feature = "audio-cuda")]
            Hardware::Cuda(d) => probe_q4k::<crate::accelerator::q4k::Q4K>(d)?,
            #[allow(unreachable_patterns)]
            _ => anyhow::bail!("Device has no packed Q4_K kernel"),
        },
        Packing::Dense | Packing::CpuBlocks => (),
    }
    Ok(match hw {
        Hardware::Cpu => "CPU".into(),
        #[cfg(feature = "audio-cuda")]
        Hardware::Cuda(d) => xn::Backend::name(&d),
        #[cfg(feature = "vulkan")]
        Hardware::Vulkan(d) => xn::Backend::name(&d),
        #[cfg(any(feature = "webgpu", feature = "vulkan"))]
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

fn probe_result(test: impl FnOnce() -> Result<String> + std::panic::UnwindSafe) -> Value {
    // Driver initialization can panic if a runtime library is missing.
    match std::panic::catch_unwind(test) {
        Ok(Ok(name)) => json!({"ok": true, "adapter": name}),
        Ok(Err(error)) => json!({"ok": false, "error": error.to_string()}),
        Err(_) => json!({"ok": false, "error": "Device probe panicked, see stderr"}),
    }
}

fn mark_software(probe: &mut Value) {
    if let Some(name) = probe["adapter"].as_str() {
        probe["software"] = json!(software_adapter(name));
    }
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
        entry["probe"] = probe_result(test);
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
    .map(|device| {
        let enabled = device.validate();
        let compiled = enabled.is_ok();
        let mut item = inspect(device, enabled, probe, || audio_probe(device, Packing::Q8));
        item["packed_q8_0"] = json!(compiled);
        let q4k = compiled && Packing::Q4K.for_device(device) == Packing::Q4K;
        item["packed_q4k"] = json!(q4k);
        if probe && q4k {
            item["q4k_probe"] = probe_result(|| audio_probe(device, Packing::Q4K));
        }
        if device == AudioDevice::Vulkan && compiled {
            item["packed_runtime"] = json!("wgpu-vulkan");
            if probe {
                // Keep the combined probe result for packed callers; direct Vulkan
                // can still work when wgpu selects a different adapter.
                let mut native = probe_result(|| audio_probe(device, Packing::Dense));
                mark_software(&mut native);
                item["native_probe"] = native;
            }
        }
        if let Some(combined) = item.get_mut("probe") {
            mark_software(combined);
        }
        item
    });
    let candle = [CandleDevice::Cpu, CandleDevice::Cuda, CandleDevice::Metal]
        .map(|device| inspect(device, device.validate(), probe, || candle_probe(device)));
    json!({"gguf_mmap":cfg!(feature="gguf-mmap"),"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"audio_device": audio,"candle_device": candle})
}

// Compare the matrix payload with its expanded equivalent. This is not a
// total memory estimate: activations, workspaces and the codec are separate.
fn gguf_sizes(
    path: &std::path::Path,
    device: AudioDevice,
    packed: bool,
    row: &mut Value,
) -> Result<()> {
    use candle_core::quantized::GgmlDType;
    let mut file = crate::gguf::Reader::open(path)?;
    let (layout, gg) = crate::gguf::Layout::read(&mut file)?;
    row["tensor_types"] = json!(layout.formats);
    row["translated_tensors"] = json!(file.translated_count());
    if layout.family == "rust-whisper" {
        return Ok(());
    }
    if layout.family == "rust-nemotron" {
        let (layers, bytes) = crate::nemotron::attention_memory(&gg, device, packed);
        row["attention"] = json!({"gpu_layers": layers, "gpu_kv_bytes_per_stream": bytes});
    }
    for (dtype, field) in [(GgmlDType::Q8_0, "q8_0"), (GgmlDType::Q4K, "q4_k")] {
        let mut count = 0;
        let mut elements = 0u64;
        for (key, info) in &gg.tensor_infos {
            if info.ggml_dtype == dtype
                && if layout.family == "rust-nemotron" {
                    crate::gguf::is_nemotron_q8_projection(key, info)
                } else {
                    crate::gguf::is_flow_projection(key, info)
                }
            {
                count += 1;
                elements = elements
                    .checked_add(info.shape.elem_count() as u64)
                    .ok_or_else(|| anyhow::anyhow!("Weight size overflow"))?;
            }
        }
        if count == 0 && dtype == GgmlDType::Q4K {
            continue;
        }
        let expanded = elements
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("Weight size overflow"))?;
        let bytes = elements / dtype.block_size() as u64 * dtype.type_size() as u64;
        row[field] = json!({"matrices": count, "gguf_bytes": bytes, "fp32_bytes": expanded});
    }
    Ok(())
}

pub fn inventory(app: &crate::Service, probe: bool) -> Value {
    let mut result = report(probe);
    result["speculative"] = app
        .models
        .iter()
        .filter_map(|(id, m)| {
            let mut value = m.speculation.as_ref()?.report();
            value["device"] = json!(m.compute_device(&app.config));
            Some((id.clone(), value))
        })
        .collect::<serde_json::Map<_, _>>()
        .into();
    let mut models = serde_json::Map::new();
    for (name, entry) in &app.models {
        if !entry.is_gguf() || !app.installed(entry) {
            continue;
        }
        let mut row = json!({"device":entry.compute_device(&app.config)});
        if entry.packing == Packing::CpuBlocks {
            row["packed_runtime"] = json!("xn-cpu");
        }
        if let Some(enabled) = entry.q8_policy() {
            row["packed_q8"] = json!(enabled);
            if let Some(q4k) = entry.q4k_policy() {
                row["packed_q4k"] = json!(q4k);
            }
            if enabled && entry.device == AudioDevice::Vulkan {
                row["packed_runtime"] = json!("wgpu-vulkan");
            }
        }
        if entry.q8_policy().is_some() || entry.bundle.family == "rust-whisper" {
            let root = app.config.model_dir.join(&entry.bundle.directory);
            if let Err(e) = entry.weights(&root).and_then(|p| {
                gguf_sizes(
                    &p,
                    entry.device,
                    entry.q8_policy().unwrap_or(false),
                    &mut row,
                )
            }) {
                row["error"] = json!(e.to_string());
            }
        }
        models.insert(name.clone(), row);
    }
    result["gguf"] = Value::Object(models);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pocket_config(dir: &std::path::Path, device: &str) -> Result<crate::Config> {
        use candle_core::quantized::{GgmlDType, QTensor, gguf_file};
        let weight = Tensor::zeros((4096, 1024), candle_core::DType::F32, &Device::Cpu)?;
        let other = QTensor::quantize(&Tensor::new(&[1f32], &Device::Cpu)?, GgmlDType::F32)?;
        for (name, dtype) in [("dense", GgmlDType::F32), ("packed", GgmlDType::Q8_0)] {
            let matrix = QTensor::quantize(&weight, dtype)?;
            gguf_file::write(
                &mut std::fs::File::create(dir.join(format!("{name}.gguf")))?,
                &[],
                &[
                    ("flow_lm.transformer.layers.0.linear1.weight", &matrix),
                    ("flow_lm.bos_emb", &other),
                    (
                        "mimi.decoder_transformer.transformer.layers.0.linear1.weight",
                        &other,
                    ),
                ],
            )?;
        }
        for file in ["tokenizer.json", "alba.safetensors", "marius.safetensors"] {
            std::fs::File::create(dir.join(file))?;
        }
        Ok(toml::from_str(&format!(
            "audio_device = '{device}'\nmodel_dir = '{}'\n[gguf.dense]\npath = '{}'\n[gguf.packed]\npath = '{}'",
            dir.display(),
            dir.join("dense.gguf").display(),
            dir.join("packed.gguf").display()
        ))?)
    }

    #[test]
    fn phonon_packing_matches_checkpoint_and_configuration() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let id = if cfg!(feature = "onnx") {
            "rust-phonon-31m-en"
        } else {
            "phonon-31m-en"
        };
        for enabled in [true, false] {
            let app = crate::Service::new(crate::Config {
                model_dir: dir.path().into(),
                packed_q8: enabled,
                packed_q4k: !enabled,
                ..Default::default()
            })?;
            assert_eq!(app.models[id].q8_policy(), Some(enabled));
            assert_eq!(app.models[id].q4k_policy(), None);
            assert_eq!(
                app.models[&format!("{id}-q4k")].q4k_policy(),
                Some(!enabled)
            );
            assert_eq!(app.models[&format!("{id}-q4k")].q8_policy(), Some(false));
        }
        Ok(())
    }

    #[test]
    fn dense_pocket_does_not_advertise_packed_q8() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let app = crate::Service::new(pocket_config(dir.path(), "cpu")?)?;
        assert_eq!(app.models["dense"].q8_policy(), Some(false));
        assert_eq!(app.models["packed"].q8_policy(), Some(true));
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires features vulkan (only GPU feature) and mismatched Vulkan/wgpu adapters"]
    fn vulkan_native_survives_packed_adapter_mismatch() -> Result<()> {
        let report = report(true);
        let vulkan = report["audio_device"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["device"] == "vulkan")
            .unwrap();
        assert_eq!(vulkan["probe"]["ok"], false, "{vulkan}");
        assert!(
            vulkan["probe"]["error"]
                .as_str()
                .unwrap()
                .contains("Packed Vulkan requires")
        );
        assert_eq!(vulkan["native_probe"]["ok"], true, "{vulkan}");
        assert_eq!(vulkan["native_probe"]["software"], false, "{vulkan}");
        let dir = tempfile::tempdir()?;
        let app = crate::Service::new(pocket_config(dir.path(), "auto")?)?;
        assert_eq!(app.models["dense"].device, AudioDevice::Vulkan);
        assert_eq!(app.models["packed"].device, AudioDevice::Cpu);
        let app = crate::Service::new(nemotron_config(dir.path(), "auto")?)?;
        assert_eq!(app.models["dense"].device, AudioDevice::Vulkan);
        assert_eq!(app.models["mixed"].device, AudioDevice::Cpu);
        assert_eq!(app.models["expanded"].device, AudioDevice::Vulkan);
        Ok(())
    }

    fn nemotron_config(dir: &std::path::Path, device: &str) -> Result<crate::Config> {
        use candle_core::quantized::{GgmlDType, QTensor, gguf_file};
        let w = Tensor::from_vec(vec![1f32; 64], (2, 32), &Device::Cpu)?;
        let dense = QTensor::quantize(&w, GgmlDType::F32)?;
        let packed = QTensor::quantize(&w, GgmlDType::Q8_0)?;
        let tokens = gguf_file::Value::Array(vec![]);
        let mut config = format!(
            "audio_device = '{device}'\nmodel_dir = '{}'\n",
            dir.display()
        );
        for (name, matrix) in [("dense", &dense), ("mixed", &packed)] {
            let path = dir.join(format!("nemotron-{name}.gguf"));
            gguf_file::write(
                &mut std::fs::File::create(&path)?,
                &[
                    ("asr.rnnt.prompt_dictionary", &tokens),
                    ("asr.tokenizer.vocab", &tokens),
                ],
                &[
                    ("encoder.layers.0.feed_forward1.linear1.weight", &dense),
                    ("encoder.layers.23.feed_forward1.linear1.weight", matrix),
                    ("decoder.prediction.embed.weight", &packed),
                    ("test.bias", &packed),
                ],
            )?;
            config.push_str(&format!("[gguf.{name}]\npath = '{}'\n", path.display()));
            if name == "mixed" {
                config.push_str(&format!(
                    "[gguf.expanded]\npath = '{}'\npacked_q8 = false\n",
                    path.display()
                ));
            }
        }
        Ok(toml::from_str(&config)?)
    }

    #[test]
    fn nemotron_packing_depends_on_projection_tensors() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let app = crate::Service::new(nemotron_config(dir.path(), "cpu")?)?;
        let rows = &inventory(&app, false)["gguf"];
        for (name, packed, matrices) in [
            ("dense", false, 0),
            ("mixed", true, 1),
            ("expanded", false, 1),
        ] {
            assert_eq!(rows[name]["packed_q8"], packed, "{name}");
            assert_eq!(rows[name]["q8_0"]["matrices"], matrices, "{name}");
        }
        Ok(())
    }

    #[test]
    fn q8_inventory_honors_overrides_without_loading_models() -> Result<()> {
        use candle_core::quantized::{GgmlDType, QTensor, gguf_file};
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tiny.gguf");
        let w = Tensor::from_vec(vec![1f32; 64], (2, 32), &Device::Cpu)?;
        let q = QTensor::quantize(&w, GgmlDType::Q8_0)?;
        let tokens = gguf_file::Value::Array(vec![]);
        gguf_file::write(
            &mut std::fs::File::create(&path)?,
            &[
                ("asr.rnnt.prompt_dictionary", &tokens),
                ("asr.tokenizer.vocab", &tokens),
            ],
            &[
                ("encoder.layers.0.feed_forward1.linear1.weight", &q),
                ("encoder.layers.23.feed_forward1.linear1.weight", &q),
                ("decoder.prediction.embed.weight", &q),
            ],
        )?;
        let config = toml::from_str(&format!(
            r#"
            model_dir = '{}'
            packed_q8 = false
            [gguf.dense]
            path = '{}'
            [gguf.packed]
            path = '{}'
            packed_q8 = true
        "#,
            dir.path().display(),
            path.display(),
            path.display()
        ))?;
        let app = crate::Service::new(config)?;
        let info = &inventory(&app, false)["gguf"];
        assert_eq!(info["dense"]["attention"]["gpu_layers"], 0);
        assert_eq!(info["dense"]["packed_q8"], false);
        assert_eq!(info["packed"]["packed_q8"], true);
        assert_eq!(
            info["packed"]["q8_0"],
            json!({"matrices":2,"gguf_bytes":136,"fp32_bytes":512})
        );
        assert!(app.models["packed"].model.lock().unwrap().is_none());
        Ok(())
    }

    #[test]
    fn q4k_selection_uses_independent_probes_and_dense_fallback() {
        use AudioDevice::*;
        let mut selector = Selector::default();
        assert_eq!(
            selector.choose("rust-pocket", Packing::Q8, |d, _| d == Cuda),
            Cuda
        );
        let selected = selector.choose("rust-phonon", Packing::Q4K, |d, packing| {
            if d == Cuda {
                assert_eq!(packing, Packing::Q4K);
                return false;
            }
            assert_eq!(packing, Packing::Dense);
            d == Vulkan
        });
        assert_eq!(selected, Vulkan);
        assert_eq!(Packing::Q4K.for_device(selected), Packing::Dense);
        assert_eq!(Packing::Q4K.for_device(Cpu), Packing::Q4K);
        assert_eq!(Packing::Q4K.for_device(Cuda), Packing::Q4K);
        assert_eq!(
            selector.choose("rust-pocket", Packing::Dense, |d, _| {
                assert_eq!(d, Cuda);
                true
            }),
            Cuda
        );
    }

    #[test]
    fn failed_packed_probe_does_not_disable_dense_vulkan() {
        use AudioDevice::*;
        let mut selector = Selector::default();
        assert_eq!(
            selector.choose("rust-nemotron", Packing::Q8, |_, _| false),
            Cpu
        );
        assert_eq!(
            selector.choose("rust-nemotron", Packing::Dense, |d, _| d == Vulkan),
            Vulkan
        );
    }

    #[test]
    fn auto_selects_per_model_and_checks_each_backend_once() {
        use AudioDevice::*;
        let mut selector = Selector::default();
        assert_eq!(
            selector.choose("rust-pocket", Packing::Q8, |d, _| d == Webgpu),
            Webgpu
        );
        assert_eq!(
            selector.choose("rust-nemotron", Packing::Q8, |_, _| panic!(
                "duplicate probe"
            )),
            Webgpu
        );
        assert_eq!(
            selector.choose("rust-phonon", Packing::Dense, |d, _| d == Vulkan),
            Vulkan
        );
        assert_eq!(selector.resolve(Cpu, "rust-pocket", Packing::Q8), Cpu);
        assert_eq!(
            Selector::default().choose("rust-pocket", Packing::Q8, |_, _| false),
            Cpu
        );
        assert!(software_adapter("WebGPU (llvmpipe)"));
        assert!(!software_adapter("Vulkan (AMD Radeon)"));
    }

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
                    .all(|row| row.get("probe").is_none() && row.get("native_probe").is_none())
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

    #[cfg(feature = "audio-cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_q4k_projection() -> Result<()> {
        audio_probe(AudioDevice::Cuda, Packing::Q4K)?;
        Ok(())
    }

    #[test]
    fn cpu_probes_compute_and_read_back() -> Result<()> {
        audio_probe(AudioDevice::Cpu, Packing::Q8)?;
        audio_probe(AudioDevice::Cpu, Packing::Q4K)?;
        candle_probe(CandleDevice::Cpu)?;
        Ok(())
    }
}

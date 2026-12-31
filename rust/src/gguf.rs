//! GGUF is a container, not an inference architecture. Match known speech
//! layouts before registering operator-provided files as local presets.
use crate::{AudioDevice, Bundle, Config};
use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::{GgmlDType, gguf_file::Content};
use indexmap::IndexMap;
use serde::Deserialize;
use std::{
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub path: PathBuf,
    pub device: Option<AudioDevice>,
}

pub struct Layout {
    pub family: &'static str,
    pub dtype: GgmlDType,
    pub bytes: u64,
}

impl Layout {
    pub fn inspect(path: &Path) -> Result<Self> {
        ensure!(
            path.extension().is_some_and(|s| s == "gguf"),
            "Expected a .gguf file"
        );
        let f = File::open(path)?;
        let bytes = f.metadata()?.len();
        let contents = Content::read(&mut BufReader::new(f)).context("Invalid GGUF header")?;
        for info in contents.tensor_infos.values() {
            let elements = info
                .shape
                .dims()
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d))
                .context("GGUF dimensions overflow")?;
            let block = info.ggml_dtype.block_size();
            ensure!(
                elements > 0 && elements.is_multiple_of(block),
                "Invalid GGUF tensor shape"
            );
            let size = (elements / block)
                .checked_mul(info.ggml_dtype.type_size())
                .context("GGUF tensor size overflow")?;
            ensure!(
                contents
                    .tensor_data_offset
                    .checked_add(info.offset)
                    .and_then(|p| p.checked_add(size as u64))
                    .is_some_and(|end| end <= bytes),
                "Truncated GGUF tensor"
            );
        }
        let t = &contents.tensor_infos;
        if let Some(layer) = t.get("flow_lm.transformer.layers.0.linear1.weight")
            && t.contains_key("flow_lm.bos_emb")
            && t.contains_key("mimi.decoder_transformer.transformer.layers.0.linear1.weight")
        {
            let family = match layer.shape.dims() {
                [2048, 512] => "rust-phonon",
                [4096, 1024] => "rust-pocket",
                _ => bail!("Unsupported flow LM dimensions"),
            };
            return Ok(Self {
                family,
                dtype: layer.ggml_dtype,
                bytes,
            });
        }
        if let Some(layer) = t.get("encoder.layers.0.feed_forward1.linear1.weight")
            && t.contains_key("encoder.layers.23.feed_forward1.linear1.weight")
            && t.contains_key("decoder.prediction.embed.weight")
            && contents.metadata.contains_key("asr.rnnt.prompt_dictionary")
            && contents.metadata.contains_key("asr.tokenizer.vocab")
        {
            return Ok(Self {
                family: "rust-nemotron",
                dtype: layer.ggml_dtype,
                bytes,
            });
        }
        bail!(
            "Unsupported audio GGUF layout. Expected Nemotron 3.5 streaming 0.6B, Phonon 31M or Pocket TTS English"
        )
    }
}

pub fn register(config: &Config, catalog: &mut IndexMap<String, Bundle>) -> Result<()> {
    config.audio_device.validate()?;
    for (name, spec) in &config.gguf {
        ensure!(
            !name.trim().is_empty() && !catalog.contains_key(name),
            "Invalid or duplicate GGUF ID {name}"
        );
        spec.device.unwrap_or(config.audio_device).validate()?;
        let layout =
            Layout::inspect(&spec.path).with_context(|| format!("Invalid GGUF model {name}"))?;
        let files: &[&str] = match layout.family {
            "rust-phonon" => &["config.json", "tokenizer.json", "default-voice.safetensors"],
            "rust-pocket" => &["tokenizer.json", "alba.safetensors", "marius.safetensors"],
            _ => &[],
        };
        for file in files {
            ensure!(
                spec.path.with_file_name(file).is_file(),
                "Missing {file} next to GGUF model {name}"
            );
        }
        let mut b = catalog
            .values()
            .find(|b| b.family == layout.family)
            .context("Unsupported GGUF model")?
            .clone();
        b.title = format!("{name} · GGUF {:?}", layout.dtype);
        b.directory.clear();
        b.archive_size = layout.bytes;
        b.files.clear();
        b.sha256.clear();
        catalog.insert(name.clone(), b);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{
        Device, Tensor,
        quantized::{QTensor, gguf_file},
    };

    #[test]
    fn reject_invalid_truncated_and_unrelated_gguf() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("example.gguf");
        std::fs::write(&path, b"GGUF")?;
        assert!(Layout::inspect(&path).is_err());
        let t = QTensor::quantize(&Tensor::new(&[1f32, 2., 3.], &Device::Cpu)?, GgmlDType::F32)?;
        gguf_file::write(&mut File::create(&path)?, &[], &[("text.weight", &t)])?;
        assert!(
            Layout::inspect(&path)
                .err()
                .unwrap()
                .to_string()
                .contains("Unsupported audio")
        );
        let file = File::options().write(true).open(&path)?;
        file.set_len(file.metadata()?.len() - 31)?;
        assert!(
            Layout::inspect(&path)
                .err()
                .unwrap()
                .to_string()
                .contains("Truncated")
        );
        Ok(())
    }

    #[test]
    fn reject_duplicate_and_missing_paths() {
        for name in ["piper", "custom"] {
            let cfg: Config =
                toml::from_str(&format!("[gguf.{name}]\npath='missing.gguf'")).unwrap();
            assert!(crate::Service::new(cfg).is_err());
        }
    }
}

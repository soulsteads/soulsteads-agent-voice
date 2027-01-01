//! GGUF is a container, not an inference architecture. Match known speech
//! layouts before registering operator-provided files as local presets.
use crate::{AudioDevice, Bundle, Config};
use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::{
    GgmlDType,
    gguf_file::{Content, TensorInfo},
};
use indexmap::IndexMap;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub path: PathBuf,
    pub device: Option<AudioDevice>,
    pub packed_q8: Option<bool>,
    pub packed_q4k: Option<bool>,
}

// The runtime owns its packed matrices after loading. The mapping and lock
// live only as long as the reader, never across inference requests.
pub enum Reader {
    Buffered(BufReader<File>),
    #[cfg(feature = "gguf-mmap")]
    Mapped {
        cursor: std::io::Cursor<memmap2::Mmap>,
        _lock: File,
    },
}

impl Reader {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        #[cfg(feature = "gguf-mmap")]
        {
            // SAFETY: gguf-mmap requires trusted, immutable checkpoint files.
            // Hold a shared lock through unmapping to exclude cooperating writers.
            // Replace checkpoints by rename, never by modifying a mapped inode.
            fs2::FileExt::try_lock_shared(&file).context("Cannot lock GGUF for mapping")?;
            #[allow(unsafe_code)]
            let map = unsafe { memmap2::MmapOptions::new().map_copy_read_only(&file) };
            if let Ok(map) = map {
                return Ok(Self::Mapped {
                    cursor: std::io::Cursor::new(map),
                    _lock: file,
                });
            }
        }
        Ok(Self::Buffered(BufReader::new(file)))
    }
}
impl std::io::Read for Reader {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Buffered(file) => file.read(dst),
            #[cfg(feature = "gguf-mmap")]
            Self::Mapped { cursor, .. } => cursor.read(dst),
        }
    }
}
impl std::io::Seek for Reader {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        match self {
            Self::Buffered(file) => file.seek(pos),
            #[cfg(feature = "gguf-mmap")]
            Self::Mapped { cursor, .. } => cursor.seek(pos),
        }
    }
}
impl xn::nn::var_builder::Reader for Reader {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Packing {
    Dense,
    Q8,
    Q4K,
}

impl Packing {
    pub fn for_device(self, device: AudioDevice) -> Self {
        match (self, device) {
            (Self::Q4K, AudioDevice::Cpu | AudioDevice::Cuda) => Self::Q4K,
            (Self::Q4K, _) => Self::Dense,
            _ => self,
        }
    }

    pub fn for_flow(self, layout: &Layout) -> Self {
        match (self, layout.projection_quant) {
            (Self::Q8, Some(GgmlDType::Q8_0)) | (Self::Q4K, Some(GgmlDType::Q4K)) => self,
            _ => Self::Dense,
        }
    }
}

pub struct Layout {
    pub family: &'static str,
    pub dtype: GgmlDType,
    pub bytes: u64,
    pub projection_quant: Option<GgmlDType>,
}

pub fn is_flow_projection(key: &str, info: &TensorInfo) -> bool {
    info.shape.rank() == 2
        && key.starts_with("flow_lm.transformer.layers.")
        && key.ends_with(".weight")
}

pub fn is_nemotron_q8_projection(key: &str, info: &TensorInfo) -> bool {
    info.ggml_dtype == GgmlDType::Q8_0
        && info.shape.rank() == 2
        && key.ends_with(".weight")
        && key != "decoder.prediction.embed.weight"
}

impl Layout {
    pub fn packed_q8(&self, enabled: bool) -> bool {
        enabled && self.projection_quant == Some(GgmlDType::Q8_0)
    }

    pub fn inspect(path: &Path) -> Result<Self> {
        ensure!(
            path.extension().is_some_and(|s| s == "gguf"),
            "Expected a .gguf file"
        );
        let mut file = BufReader::new(File::open(path)?);
        Ok(Self::read(&mut file)?.0)
    }

    pub fn read(file: &mut (impl std::io::Read + std::io::Seek)) -> Result<(Self, Content)> {
        let bytes = file.seek(std::io::SeekFrom::End(0))?;
        file.rewind()?;
        let contents = Content::read(file).context("Invalid GGUF header")?;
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
            let layout = Self {
                family,
                dtype: layer.ggml_dtype,
                bytes,
                // ptts uses a single backend for the whole flow transformer.
                // Never requantize a dense or Q4_K layer in a mixed checkpoint.
                projection_quant: t
                    .iter()
                    .all(|(key, info)| {
                        !is_flow_projection(key, info)
                            || (info.ggml_dtype == layer.ggml_dtype
                                && info.shape.dims()[1]
                                    .is_multiple_of(info.ggml_dtype.block_size()))
                    })
                    .then_some(layer.ggml_dtype),
            };
            return Ok((layout, contents));
        }
        if let Some(layer) = t.get("encoder.layers.0.feed_forward1.linear1.weight")
            && t.contains_key("encoder.layers.23.feed_forward1.linear1.weight")
            && t.contains_key("decoder.prediction.embed.weight")
            && contents.metadata.contains_key("asr.rnnt.prompt_dictionary")
            && contents.metadata.contains_key("asr.tokenizer.vocab")
        {
            let layout = Self {
                family: "rust-nemotron",
                dtype: layer.ggml_dtype,
                bytes,
                projection_quant: t
                    .iter()
                    .any(|(key, info)| is_nemotron_q8_projection(key, info))
                    .then_some(GgmlDType::Q8_0),
            };
            return Ok((layout, contents));
        }
        bail!(
            "Unsupported audio GGUF layout. Expected Nemotron 3.5 streaming 0.6B, Phonon 31M or Pocket TTS English"
        )
    }
}

pub fn register(
    config: &Config,
    catalog: &mut IndexMap<String, Bundle>,
) -> Result<BTreeMap<String, Layout>> {
    config.audio_device.validate()?;
    let mut layouts = BTreeMap::new();
    for (name, spec) in &config.gguf {
        ensure!(
            !name.trim().is_empty() && !catalog.contains_key(name),
            "Invalid or duplicate GGUF ID {name}"
        );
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
        layouts.insert(name.clone(), layout);
    }
    Ok(layouts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{
        Device, Tensor,
        quantized::{QTensor, gguf_file},
    };

    #[test]
    fn phonon_packing_respects_mixed_precision_and_overrides() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let first = QTensor::quantize(
            &Tensor::zeros((2048, 512), candle_core::DType::F32, &Device::Cpu)?,
            GgmlDType::Q8_0,
        )?;
        let dense = QTensor::quantize(&Tensor::new(&[[1f32; 32]], &Device::Cpu)?, GgmlDType::F32)?;
        for (name, second) in [("q8", &first), ("mixed", &dense)] {
            gguf_file::write(
                &mut File::create(dir.path().join(format!("{name}.gguf")))?,
                &[],
                &[
                    ("flow_lm.transformer.layers.0.linear1.weight", &first),
                    ("flow_lm.transformer.layers.1.linear1.weight", second),
                    ("flow_lm.bos_emb", &dense),
                    (
                        "mimi.decoder_transformer.transformer.layers.0.linear1.weight",
                        &dense,
                    ),
                ],
            )?;
        }
        for file in ["config.json", "tokenizer.json", "default-voice.safetensors"] {
            File::create(dir.path().join(file))?;
        }
        let cfg = toml::from_str(&format!(
            r#"
            model_dir = '{0}'
            packed_q8 = false
            [gguf.ph]
            path = '{0}/q8.gguf'
            packed_q8 = true
            [gguf.mixed]
            path = '{0}/mixed.gguf'
            packed_q8 = true
            [gguf.expanded]
            path = '{0}/q8.gguf'
        "#,
            dir.path().display()
        ))?;
        let app = crate::Service::new(cfg)?;
        assert_eq!(app.models["ph"].q8_policy(), Some(true));
        assert_eq!(app.models["mixed"].q8_policy(), Some(false));
        assert_eq!(app.models["expanded"].q8_policy(), Some(false));
        Ok(())
    }

    #[test]
    fn q4k_policy_and_payload_are_independent_of_q8() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let matrix = Tensor::zeros((2048, 512), candle_core::DType::F32, &Device::Cpu)?;
        let q4k = QTensor::quantize(&matrix, GgmlDType::Q4K)?;
        let f32 = QTensor::quantize(&Tensor::new(&[1f32], &Device::Cpu)?, GgmlDType::F32)?;
        let path = dir.path().join("voice.gguf");
        gguf_file::write(
            &mut File::create(&path)?,
            &[],
            &[
                ("flow_lm.transformer.layers.0.linear1.weight", &q4k),
                ("flow_lm.bos_emb", &f32),
                (
                    "mimi.decoder_transformer.transformer.layers.0.linear1.weight",
                    &f32,
                ),
            ],
        )?;
        for file in ["config.json", "tokenizer.json", "default-voice.safetensors"] {
            File::create(dir.path().join(file))?;
        }
        let config = toml::from_str(&format!(
            r#"
            model_dir = '{}'
            packed_q4k = false
            [gguf.expanded]
            path = '{1}'
            [gguf.packed]
            path = '{1}'
            packed_q4k = true
            packed_q8 = false
            "#,
            dir.path().display(),
            path.display()
        ))?;
        let app = crate::Service::new(config)?;
        let report = crate::hardware::inventory(&app, false);
        let models = &report["gguf"];
        assert_eq!(models["packed"]["packed_q4k"], true);
        assert_eq!(models["expanded"]["packed_q4k"], false);
        assert_eq!(models["packed"]["packed_q8"], false);
        assert_eq!(
            models["packed"]["q4_k"],
            serde_json::json!({
                "matrices": 1, "gguf_bytes": 589824, "fp32_bytes": 4194304
            })
        );
        Ok(())
    }

    #[test]
    fn checkpoint_reader_preserves_random_access() -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("data.gguf");
        std::fs::write(&path, b"abcdefgh")?;
        let mut reader = Reader::open(&path)?;
        #[cfg(feature = "gguf-mmap")]
        {
            assert!(matches!(reader, Reader::Mapped { .. }));
            assert!(fs2::FileExt::try_lock_exclusive(&File::open(&path)?).is_err());
        }
        reader.seek(SeekFrom::End(-3))?;
        let mut data = [0; 3];
        reader.read_exact(&mut data)?;
        assert_eq!(&data, b"fgh");
        reader.rewind()?;
        reader.read_exact(&mut data)?;
        assert_eq!(&data, b"abc");
        drop(reader);
        fs2::FileExt::try_lock_exclusive(&File::open(path)?)?;
        Ok(())
    }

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

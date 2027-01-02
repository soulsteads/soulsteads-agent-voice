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
    pub draft: Option<PathBuf>,
    pub draft_tokens: Option<usize>,
}
impl Spec {
    pub fn draft_config(&self) -> Option<(&Path, usize)> {
        self.draft
            .as_deref()
            .map(|path| (path, self.draft_tokens.unwrap_or(4)))
    }
}

mod encoding;
mod reader;
pub use reader::Reader;

// The runtime owns its packed matrices after loading. The mapping and lock
// live only as long as the reader, never across inference requests.
enum Source {
    Buffered(BufReader<File>),
    #[cfg(feature = "gguf-mmap")]
    Mapped {
        cursor: std::io::Cursor<memmap2::Mmap>,
        _lock: File,
    },
}

impl Source {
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
impl std::io::Read for Source {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Buffered(file) => file.read(dst),
            #[cfg(feature = "gguf-mmap")]
            Self::Mapped { cursor, .. } => cursor.read(dst),
        }
    }
}
impl std::io::Seek for Source {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        match self {
            Self::Buffered(file) => file.seek(pos),
            #[cfg(feature = "gguf-mmap")]
            Self::Mapped { cursor, .. } => cursor.seek(pos),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Packing {
    Dense,
    Q8,
    Q4K,
    // Original ggml blocks dispatched by dtype in xn's CPU QLinear.
    CpuBlocks,
}

impl Packing {
    pub fn for_device(self, device: AudioDevice) -> Self {
        match (self, device) {
            (Self::Q4K, AudioDevice::Cpu | AudioDevice::Cuda) => Self::Q4K,
            (Self::Q4K, _) => Self::Dense,
            (Self::CpuBlocks, AudioDevice::Cpu) => Self::CpuBlocks,
            (Self::CpuBlocks, _) => Self::Dense,
            _ => self,
        }
    }

    pub fn for_flow(self, layout: &Layout) -> Self {
        match (self, layout.projection_quant) {
            (Self::Q8, Some(GgmlDType::Q8_0)) | (Self::Q4K, Some(GgmlDType::Q4K)) => self,
            (Self::CpuBlocks, _) if layout.cpu_blocks => self,
            _ => Self::Dense,
        }
    }
}

pub struct Layout {
    pub family: &'static str,
    pub formats: BTreeMap<String, usize>,
    pub bytes: u64,
    pub projection_quant: Option<GgmlDType>,
    pub cpu_blocks: bool,
}

pub fn is_flow_projection(key: &str, info: &TensorInfo) -> bool {
    info.shape.rank() == 2
        && key.starts_with("flow_lm.transformer.layers.")
        && key.ends_with(".weight")
}

pub fn extra_cpu_format(dtype: GgmlDType) -> bool {
    use GgmlDType::*;
    matches!(dtype, Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q2K | Q3K | Q5K | Q6K)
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
        let mut file = Reader::open(path)?;
        Ok(Self::read(&mut file)?.0)
    }

    pub fn read(file: &mut Reader) -> Result<(Self, Content)> {
        use std::io::Seek;
        let bytes = file.bytes;
        file.rewind()?;
        let contents = Content::read(file).context("Invalid GGUF header")?;
        let t = &contents.tensor_infos;
        if t.contains_key("model.encoder.conv1.weight")
            && t.contains_key("model.encoder.layers.0.self_attn.q_proj.weight")
            && t.contains_key("model.decoder.embed_tokens.weight")
            && t.contains_key("model.decoder.layers.0.encoder_attn.k_proj.weight")
        {
            return Ok((
                Self {
                    family: "rust-whisper",
                    bytes,
                    formats: file.formats.clone(),
                    projection_quant: None,
                    cpu_blocks: false,
                },
                contents,
            ));
        }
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
                formats: file.formats.clone(),
                bytes,
                // Keep heterogeneous CPU blocks only if every flow matrix has
                // a native dot product and there are no Q8/Q4_K overrides.
                cpu_blocks: t.iter().all(|(name, info)| {
                    !is_flow_projection(name, info) || extra_cpu_format(info.ggml_dtype)
                }),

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
        if t.contains_key("encoder.layers.0.feed_forward1.linear1.weight")
            && t.contains_key("encoder.layers.23.feed_forward1.linear1.weight")
            && t.contains_key("decoder.prediction.embed.weight")
            && contents.metadata.contains_key("asr.rnnt.prompt_dictionary")
            && contents.metadata.contains_key("asr.tokenizer.vocab")
        {
            let layout = Self {
                family: "rust-nemotron",
                formats: file.formats.clone(),
                bytes,
                cpu_blocks: false,
                projection_quant: t
                    .iter()
                    .any(|(key, info)| is_nemotron_q8_projection(key, info))
                    .then_some(GgmlDType::Q8_0),
            };
            return Ok((layout, contents));
        }
        bail!(
            "Unsupported audio GGUF layout. Expected Candle Whisper, Nemotron 3.5 streaming 0.6B, Phonon 31M or Pocket TTS English"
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
        ensure!(
            spec.draft_tokens.is_none() || spec.draft.is_some(),
            "draft_tokens requires a Whisper draft"
        );
        ensure!(
            spec.draft.is_none() || layout.family == "rust-whisper",
            "Only Whisper supports draft decoding"
        );
        let files: &[&str] = match layout.family {
            "rust-whisper" => {
                ensure!(
                    spec.device.is_none(),
                    "Whisper GGUF uses the global candle_device setting"
                );
                ensure!(
                    spec.packed_q8.is_none() && spec.packed_q4k.is_none(),
                    "Whisper uses Candle's own quantization policy"
                );
                &["config.json", "tokenizer.json"]
            }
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
        b.title = format!(
            "{name} · GGUF {}",
            layout
                .formats
                .keys()
                .cloned()
                .collect::<Vec<_>>()
                .join(" / ")
        );
        if layout.family == "rust-whisper" {
            let config = crate::whisper::checkpoint_config(&spec.path)?;
            b.language_hints.clear();
            if config.vocab_size < 51865 {
                b.language_hints.push("en".into());
                b.languages = "English".into();
            } else {
                b.languages = "Multilingual".into();
                if config.vocab_size >= 51866 {
                    b.language_hints = include_str!("../../assets/whisper-languages.txt")
                        .split_whitespace()
                        .chain(["yue"])
                        .map(str::to_owned)
                        .collect();
                }
            }
            if let Some((path, width)) = spec.draft_config() {
                ensure!(
                    (1..=8).contains(&width),
                    "draft_tokens must be between 1 and 8"
                );
                ensure!(
                    path.canonicalize()? != spec.path.canonicalize()?,
                    "Draft must differ from target"
                );
                ensure!(
                    Layout::inspect(path)?.family == "rust-whisper",
                    "Expected a Whisper GGUF draft"
                );
                crate::whisper::check_draft(&spec.path, path)?;
            }
        }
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
    fn whisper_draft_requires_compatible_weights_and_settings() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tensor = QTensor::quantize(&Tensor::new(&[[1f32; 32]], &Device::Cpu)?, GgmlDType::F32)?;
        for name in ["target", "draft"] {
            let folder = dir.path().join(name);
            std::fs::create_dir(&folder)?;
            gguf_file::write(
                &mut File::create(folder.join("model.gguf"))?,
                &[],
                &[
                    ("model.encoder.conv1.weight", &tensor),
                    ("model.encoder.layers.0.self_attn.q_proj.weight", &tensor),
                    ("model.decoder.embed_tokens.weight", &tensor),
                    ("model.decoder.layers.0.encoder_attn.k_proj.weight", &tensor),
                ],
            )?;
            std::fs::write(
                folder.join("config.json"),
                serde_json::json!({
                    "vocab_size": 51864, "num_mel_bins": 80, "max_target_positions": 448,
                    "max_source_positions": 1500, "d_model":384, "encoder_attention_heads":6,
                    "decoder_attention_heads":6, "encoder_layers":4, "decoder_layers":4
                })
                .to_string(),
            )?;
            std::fs::write(folder.join("tokenizer.json"), "{}")?;
        }
        let service = |args: &str| {
            crate::Service::new(toml::from_str(&format!(
                "model_dir = '{0}'\n[gguf.assisted]\npath = '{0}/target/model.gguf'\n{args}",
                dir.path().display()
            ))?)
        };
        let draft = format!("draft = '{}/draft/model.gguf'", dir.path().display());
        let app = service(&draft)?;
        assert_eq!(
            app.models["assisted"]
                .speculation
                .as_ref()
                .unwrap()
                .draft_width(),
            Some(4)
        );
        assert!(service("draft_tokens = 1").is_err());
        for count in [0, 9] {
            assert!(service(&format!("{draft}\ndraft_tokens = {count}")).is_err());
        }
        assert!(service(&draft.replace("/draft/", "/target/")).is_err());
        std::fs::write(dir.path().join("draft/tokenizer.json"), r#"{"vocab":1}"#)?;
        assert!(service(&draft).is_err());
        Ok(())
    }

    #[test]
    fn packed_cpu_formats_agree_with_candle() -> Result<()> {
        use GgmlDType::*;
        let values = (0..512 * 8)
            .map(|i| ((i * 71 % 129) as f32 - 64.) / 64.)
            .collect::<Vec<_>>();
        let matrix = Tensor::from_vec(values, (8, 512), &Device::Cpu)?;
        for ty in [Q4_0, Q4_1, Q5_0, Q5_1, Q2K, Q3K, Q5K, Q6K] {
            assert!(extra_cpu_format(ty));
            let qt = QTensor::quantize(&matrix, ty)?;
            let expected = qt.dequantize(&Device::Cpu)?.to_vec2::<f32>()?;
            let mut buf = std::io::Cursor::new(Vec::new());
            gguf_file::write(&mut buf, &[], &[("projection.weight", &qt)])?;
            buf.set_position(0);
            let layer = crate::accelerator::Hardware::Cpu
                .checkpoint(true, buf)?
                .packed_linear("projection", 8, 512)?;
            for pos in [0, 31, 129, 511] {
                let mut x = [0.; 512];
                x[pos] = 1.;
                let (y, width) = layer.apply(&x)?;
                assert_eq!(width, 8);
                for (i, v) in y.iter().enumerate() {
                    assert!(
                        (v - expected[i][pos]).abs() < 0.02,
                        "{ty:?} at {i},{pos}: {v} vs {}",
                        expected[i][pos]
                    );
                }
            }
        }
        Ok(())
    }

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
        let mut reader = Source::open(&path)?;
        #[cfg(feature = "gguf-mmap")]
        {
            assert!(matches!(reader, Source::Mapped { .. }));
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

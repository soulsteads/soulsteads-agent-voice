//! Rust speech engines and model catalog. The optional Sherpa backend
//! keeps existing model directories and never substitutes a different engine.
use crate::{Bundle, Config, Error, bad};
use anyhow::{Result, bail, ensure};
use ffai_mercury::tts::{chunk, lexicon::Lexicon, phonemize::Phonemizer, vits::Vits};
use indexmap::IndexMap;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Mutex,
};

pub fn catalog() -> Result<IndexMap<String, Bundle>> {
    let mut rust: IndexMap<String, Bundle> =
        serde_json::from_str(include_str!("../../assets/rust-models.json"))?;
    #[cfg(not(feature = "candle-tts"))]
    rust.shift_remove("vibevoice-realtime-0.5b");
    #[cfg(not(unix))]
    rust.shift_remove("qwen3-asr");
    #[cfg(unix)]
    {
        rust["qwen3-asr"].language_hints = qwen_asr::config::SUPPORTED_LANGUAGES
            .iter()
            .filter_map(|name| qwen_asr::config::language_to_iso639(name).map(String::from))
            .collect();
    }
    #[cfg(feature = "onnx")]
    {
        let mut all: IndexMap<String, Bundle> =
            serde_json::from_str(include_str!("../../assets/models.json"))?;
        all.extend(rust.into_iter().map(|(id, b)| (format!("rust-{id}"), b)));
        Ok(all)
    }
    #[cfg(not(feature = "onnx"))]
    Ok(rust)
}

pub struct Entry {
    pub speculation: Option<crate::speculative::Plan>,
    pub bundle: Bundle,
    pub checkpoint: Option<PathBuf>,
    pub device: crate::AudioDevice,
    pub packing: crate::gguf::Packing,
    pub q4k: bool,
    pub model: Mutex<Option<(String, Model)>>,
}

pub enum Model {
    #[cfg(feature = "candle-tts")]
    VibeVoice(Box<dyn any_tts::TtsModel>),
    Flow(Box<dyn crate::local_tts::StreamingVoice>),
    Nemotron(std::sync::Arc<crate::nemotron::Engine>),
    Whisper(crate::whisper::Engine),
    Wav2Vec(Box<crate::wav2vec::Engine>),
    #[cfg(unix)]
    Qwen(std::sync::Arc<qwen_asr::context::QwenModel>),
    Piper(Box<(Vits, Phonemizer)>),
    #[cfg(feature = "onnx")]
    Onnx(crate::onnx::Model),
}

impl Entry {
    pub fn compute_device(&self, config: &Config) -> Option<serde_json::Value> {
        match self.bundle.family.as_str() {
            "rust-phonon" | "rust-nemotron" | "rust-pocket" => Some(serde_json::json!(self.device)),
            "rust-whisper" | "rust-wav2vec2" | "rust-vibevoice" => {
                Some(serde_json::json!(config.candle_device))
            }
            "chatterbox" | "chatterbox-turbo" => Some(serde_json::json!(config.provider)),
            _ => None,
        }
    }
    pub fn timestamps(&self) -> bool {
        matches!(
            self.bundle.family.as_str(),
            "rust-nemotron" | "rust-wav2vec2"
        )
    }
    pub fn is_gguf(&self) -> bool {
        self.checkpoint.is_some() || self.bundle.files.iter().any(|f| f.name.ends_with(".gguf"))
    }
    pub fn q8_policy(&self) -> Option<bool> {
        (self.is_gguf()
            && matches!(
                self.bundle.family.as_str(),
                "rust-phonon" | "rust-pocket" | "rust-nemotron"
            ))
        .then_some(self.packing == crate::gguf::Packing::Q8)
    }
    pub fn q4k_policy(&self) -> Option<bool> {
        self.q4k
            .then_some(self.packing == crate::gguf::Packing::Q4K)
    }
    pub fn weights(&self, root: &Path) -> Result<PathBuf> {
        if let Some(path) = &self.checkpoint {
            return Ok(path.clone());
        }
        let file = self
            .bundle
            .files
            .iter()
            .find(|f| f.name.ends_with(".gguf") || f.name == "model.safetensors")
            .ok_or_else(|| anyhow::anyhow!("Missing audio weights"))?;
        Ok(root.join(&file.name))
    }
    pub fn load(&self, name: &str, config: &Config, language: &str) -> Result<Model> {
        let root = config.model_dir.join(&self.bundle.directory);
        match self.bundle.family.as_str() {
            #[cfg(feature = "candle-tts")]
            "rust-vibevoice" => {
                use any_tts::{ModelType, TtsConfig};
                let cfg = TtsConfig::new(ModelType::VibeVoiceRealtime)
                    .with_device(config.candle_device.speech())
                    .with_model_path(root.to_string_lossy());
                let model = any_tts::load_model(cfg)?;
                ensure!(
                    model.sample_rate() == 24000 && model.supports_streaming(),
                    "Expected streaming 24 kHz VibeVoice"
                );
                Ok(Model::VibeVoice(model))
            }
            "rust-phonon" => Ok(Model::Flow(crate::local_tts::phonon(
                &self.weights(&root)?,
                self.device,
                self.packing,
                self.speculation.is_some(),
            )?)),
            "rust-pocket" => Ok(Model::Flow(crate::local_tts::pocket(
                &self.weights(&root)?,
                self.device,
                self.packing,
            )?)),
            "rust-nemotron" => Ok(Model::Nemotron(std::sync::Arc::new(
                crate::nemotron::Engine::load(
                    &self.weights(&root)?,
                    self.device,
                    self.packing == crate::gguf::Packing::Q8,
                    self.speculation.clone(),
                )?,
            ))),
            "rust-whisper" if self.is_gguf() || self.speculation.is_some() => {
                Ok(Model::Whisper(crate::whisper::Engine::native(
                    &self.weights(&root)?,
                    config.candle_device,
                    self.speculation.clone(),
                )?))
            }
            "rust-whisper" => Ok(Model::Whisper(crate::whisper::Engine::load(
                &root,
                name,
                config.candle_device,
            )?)),
            "rust-wav2vec2" => Ok(Model::Wav2Vec(Box::new(crate::wav2vec::Engine::load(
                &root,
                config.candle_device,
            )?))),
            #[cfg(unix)]
            "rust-qwen3-asr" => {
                qwen_asr::kernels::set_threads(config.threads as usize);
                let dir = root
                    .to_str()
                    .ok_or_else(|| anyhow::anyhow!("Expected UTF-8 model path"))?;
                let model = qwen_asr::context::QwenModel::load(dir)
                    .ok_or_else(|| anyhow::anyhow!("Could not load Qwen3-ASR weights"))?;
                ensure!(model.tokenizer.is_some(), "Missing Qwen3-ASR tokenizer");
                Ok(Model::Qwen(model))
            }
            "rust-piper" => {
                let model = Vits::load_onnx(
                    &root.join("en_US-lessac-medium.onnx"),
                    &root.join("en_US-lessac-medium.onnx.json"),
                )?;
                let phonemes = Phonemizer::new(Lexicon::load(&root.join("cmudict.dict"))?);
                Ok(Model::Piper(Box::new((model, phonemes))))
            }
            #[cfg(feature = "onnx")]
            _ => self.load_onnx(name, config, language).map(Model::Onnx),
            #[cfg(not(feature = "onnx"))]
            _ => {
                let _ = language;
                bail!("This preset requires the onnx feature")
            }
        }
    }
}

pub fn pcm16(samples: Vec<f32>) -> Result<Vec<u8>> {
    ensure!(!samples.is_empty(), "Empty speech");
    Ok(samples
        .into_iter()
        .flat_map(|x| ((x.clamp(-1., 1.) * 32767.) as i16).to_le_bytes())
        .collect())
}

pub enum Speech {
    Piper(f32),
    #[cfg(feature = "onnx")]
    Onnx(Box<sherpa_onnx::GenerationConfig>),
}
pub fn speech_settings(
    config: &Config,
    b: &Bundle,
    voice: &str,
    speed: f32,
) -> Result<Speech, Error> {
    if b.family == "rust-piper" {
        if !matches!(voice, "0" | "default") {
            return Err(bad("Use speaker 0"));
        }
        return Ok(Speech::Piper(speed));
    }
    #[cfg(feature = "onnx")]
    return crate::onnx::speech_settings(config, b, voice, speed)
        .map(|s| Speech::Onnx(Box::new(s)));
    #[cfg(not(feature = "onnx"))]
    {
        let _ = config;
        Err(bad("Unsupported voice"))
    }
}

impl Model {
    pub fn transcribe(&mut self, pcm: &[i16], lang: &str) -> Result<String> {
        match self {
            Model::Nemotron(model) => model.transcribe(pcm, lang),
            Model::Whisper(model) => model.transcribe(pcm, lang),
            Model::Wav2Vec(model) => model.transcribe(pcm),
            #[cfg(unix)]
            Model::Qwen(model) => {
                // Keep only immutable weights across requests, never decoder state.
                let mut session = model.new_session();
                session.segment_sec = 25.;
                if !lang.is_empty() {
                    let name = qwen_asr::config::SUPPORTED_LANGUAGES
                        .iter()
                        .find(|name| qwen_asr::config::language_to_iso639(name) == Some(lang))
                        .ok_or_else(|| anyhow::anyhow!("Unsupported Qwen3-ASR language"))?;
                    session
                        .set_force_language(name)
                        .map_err(|_| anyhow::anyhow!("Invalid language"))?;
                }
                let samples: Vec<_> = pcm.iter().map(|&s| s as f32 / 32768.).collect();
                qwen_asr::transcribe::transcribe_audio(&mut session, &samples)
                    .ok_or_else(|| anyhow::anyhow!("Qwen3-ASR failed to transcribe audio"))
            }
            #[cfg(feature = "onnx")]
            Model::Onnx(m) => m.transcribe(pcm, lang),
            _ => bail!("Expected ASR model"),
        }
    }
    pub fn speak(&self, text: &str, settings: &Speech) -> Result<(Vec<u8>, i32)> {
        match (self, settings) {
            (Model::Piper(pair), Speech::Piper(speed)) => {
                let (vits, phones) = pair.as_ref();
                let mut opts = vits.defaults;
                opts.length_scale /= f64::from(*speed);
                let mut samples = vec![];
                for sentence in chunk::sentences(text) {
                    let ipa = phones.phonemize(&sentence)?;
                    let (ids, _) = vits.id_map.sentence_to_ids(&ipa);
                    if !samples.is_empty() {
                        samples.resize(samples.len() + vits.sample_rate as usize / 5, 0.)
                    }
                    samples.extend(vits.synthesize_ids(&ids, &opts)?);
                }
                Ok((pcm16(samples)?, vits.sample_rate as i32))
            }
            #[cfg(feature = "onnx")]
            (Model::Onnx(m), Speech::Onnx(s)) => m.speak(text, s),
            _ => bail!("Expected matching speech model"),
        }
    }
}
pub fn pocket_voices(config: &Config, bundle: &Bundle) -> BTreeMap<String, PathBuf> {
    let root = config.model_dir.join(&bundle.directory).join("test_wavs");
    let mut paths = BTreeMap::from([
        ("bria".into(), root.join("bria.wav")),
        ("loona".into(), root.join("loona.wav")),
    ]);
    paths.extend(config.pocket_voices.clone());
    paths
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalog_accounts_for_every_file() -> Result<()> {
        let entries = catalog()?;
        assert_eq!(
            entries.len(),
            21 + usize::from(cfg!(unix))
                + usize::from(cfg!(feature = "candle-tts"))
                + if cfg!(feature = "onnx") { 50 } else { 0 }
        );
        #[cfg(unix)]
        {
            let id = if cfg!(feature = "onnx") {
                "rust-qwen3-asr"
            } else {
                "qwen3-asr"
            };
            let hints = &entries[id].language_hints;
            assert!(hints.iter().any(|hint| hint == "en"));
            assert!(hints.iter().any(|hint| hint == "yue"));
        }
        let mut dirs = std::collections::HashSet::new();
        for b in entries.values() {
            assert!(dirs.insert(&b.directory));
            if b.files.is_empty() {
                assert_eq!(b.sha256.len(), 64);
                continue;
            }
            assert_eq!(b.archive_size, b.files.iter().map(|f| f.size).sum::<u64>());
            for f in &b.files {
                assert_eq!(
                    Path::new(f.name.strip_prefix("voices/").unwrap_or(&f.name))
                        .file_name()
                        .and_then(|v| v.to_str()),
                    Some(f.name.strip_prefix("voices/").unwrap_or(&f.name))
                );
                assert!(f.url.starts_with("https://"));
                assert_eq!(f.sha256.len(), 64);
                assert!(f.sha256.bytes().all(|c| c.is_ascii_hexdigit()));
            }
        }
        Ok(())
    }
}

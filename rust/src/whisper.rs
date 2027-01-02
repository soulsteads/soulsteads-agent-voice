//! Mercury's optimized CPU kernels borrow CPU storage directly. For other
//! devices use Candle's Whisper transformer with the same mel and tokenizer.
use crate::accelerator::CandleDevice;
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::whisper::{
    Config, NO_SPEECH_THRESHOLD, model::Whisper, quantized_model,
};
use ffai_core::{
    engine::{AsrEngine, AsrOptions},
    types::AudioBuffer,
};
use ffai_mercury::asr::{
    WhisperCandle,
    mel::{MelSpectrogram, N_SAMPLES},
    model::WhisperBytes,
    text_decoder::Precision,
    tokenizer::WhisperTokenizer,
};
use std::{fs, path::Path};

pub enum Engine {
    Cpu(Box<WhisperCandle>),
    Explicit(Box<OnDevice>),
}

fn read(dir: &Path, name: &str) -> Result<WhisperBytes> {
    Ok(WhisperBytes {
        name: name.into(),
        config: fs::read_to_string(dir.join("config.json"))?,
        tokenizer: fs::read(dir.join("tokenizer.json"))?,
        weights: fs::read(dir.join("model.safetensors"))?,
    })
}

impl Engine {
    pub fn load(dir: &Path, name: &str, device: CandleDevice) -> Result<Self> {
        match device {
            CandleDevice::Cpu => Ok(Self::Cpu(Box::new(WhisperCandle::from_bytes(
                read(dir, name)?,
                Precision::F32,
            )?))),
            CandleDevice::Cuda | CandleDevice::Metal => {
                let gpu = device.open()?;
                Self::on_device(read(dir, name)?, gpu)
            }
        }
    }

    pub fn gguf(path: &Path, device: CandleDevice, draft: Option<(&Path, usize)>) -> Result<Self> {
        let device = device.open()?;
        let cfg = gguf_config(path)?;
        let model = Network::gguf(path, cfg.clone(), &device)?;
        let tokenizer = fs::read(path.with_file_name("tokenizer.json"))?;
        let mut state = OnDevice::new(model, cfg, &tokenizer, device)?;
        if let Some((draft, tokens)) = draft {
            check_draft(path, draft)?;
            state.draft = Some(Draft {
                network: Network::gguf(draft, gguf_config(draft)?, &state.device)?,
                tokens,
            });
        }
        Ok(Self::Explicit(Box::new(state)))
    }

    fn on_device(files: WhisperBytes, device: Device) -> Result<Self> {
        Ok(Self::Explicit(Box::new(OnDevice::load(files, device)?)))
    }

    pub fn transcribe(&mut self, pcm: &[i16], lang: &str) -> Result<String> {
        let mut texts = Vec::new();
        for chunk in pcm.chunks(16000 * 25) {
            let samples: Vec<_> = chunk.iter().map(|&s| s as f32 / 32768.).collect();
            match self {
                Self::Cpu(model) => {
                    let options = AsrOptions {
                        language: (!lang.is_empty()).then(|| lang.into()),
                        vad: false,
                        ..Default::default()
                    };
                    let transcript = model.transcribe(
                        &AudioBuffer {
                            sample_rate: 16000,
                            channels: 1,
                            samples,
                        },
                        &options,
                    )?;
                    texts.extend(transcript.segments.into_iter().map(|s| s.value));
                }
                Self::Explicit(state) => texts.push(state.decode(&samples, lang)?),
            }
        }
        Ok(texts.join(" ").trim().to_string())
    }
}

// GGUF checkpoints use Candle's Hugging Face Whisper names. The tokenizer
// and mel configuration are external, just as for Safetensors checkpoints.
pub fn gguf_config(path: &Path) -> Result<Config> {
    let config: Config = serde_json::from_slice(&fs::read(path.with_file_name("config.json"))?)?;
    ensure!(
        matches!(config.num_mel_bins, 80 | 128)
            && config.max_source_positions == 1500
            && (4..=448).contains(&config.max_target_positions)
            && config.d_model > 0
            && config.encoder_attention_heads > 0
            && config.decoder_attention_heads > 0
            && config
                .d_model
                .is_multiple_of(config.encoder_attention_heads)
            && config
                .d_model
                .is_multiple_of(config.decoder_attention_heads)
            && config.encoder_layers > 0
            && config.decoder_layers > 0,
        "Unsupported Whisper configuration"
    );
    Ok(config)
}

pub fn check_draft(target: &Path, draft: &Path) -> Result<()> {
    let a = gguf_config(target)?;
    let b = gguf_config(draft)?;
    ensure!(
        a.vocab_size == b.vocab_size
            && a.num_mel_bins == b.num_mel_bins
            && b.max_target_positions >= a.max_target_positions,
        "Whisper draft requires matching vocabulary, mel bins and sufficient context"
    );
    let tokenizer = |path: &Path| -> Result<serde_json::Value> {
        Ok(serde_json::from_slice(&fs::read(
            path.with_file_name("tokenizer.json"),
        )?)?)
    };
    ensure!(
        tokenizer(target)? == tokenizer(draft)?,
        "Whisper draft tokenizer differs from target"
    );
    Ok(())
}

enum Network {
    Dense(Whisper),
    Quantized(quantized_model::Whisper),
}

impl Network {
    fn gguf(path: &Path, cfg: Config, device: &Device) -> Result<Self> {
        let mut reader = crate::gguf::Reader::open(path)?;
        let (layout, content) = crate::gguf::Layout::read(&mut reader)?;
        ensure!(layout.family == "rust-whisper", "Expected a Whisper GGUF");
        if !reader.translated() {
            let vb =
                candle_transformers::quantized_var_builder::VarBuilder::from_gguf(path, device)?;
            return Ok(Self::Quantized(quantized_model::Whisper::load(&vb, cfg)?));
        }
        // Candle's packed builder takes only a filesystem path. For extended
        // formats, read through the translating view and materialize on device.
        let mut tensors = std::collections::HashMap::new();
        for (key, info) in content.tensor_infos {
            let weight = info.read(&mut reader, content.tensor_data_offset, &Device::Cpu)?;
            tensors.insert(key, weight.dequantize(&Device::Cpu)?.to_device(device)?);
        }
        let vb = candle_nn::VarBuilder::from_tensors(tensors, DType::F32, device);
        Ok(Self::Dense(Whisper::load(&vb, cfg)?))
    }

    fn encode(&mut self, input: &Tensor) -> Result<Tensor> {
        Ok(match self {
            Self::Dense(m) => {
                m.reset_kv_cache();
                m.encoder.forward(input, true)?
            }
            Self::Quantized(m) => {
                m.reset_kv_cache();
                m.encoder.forward(input, true)?
            }
        })
    }

    // Causal self-attention verifies every proposal in one forward pass.
    // Only project the suffix needed for verification onto the vocabulary.
    fn logits(&mut self, tokens: &[u32], audio: &Tensor, start: usize) -> Result<Tensor> {
        let input = Tensor::new(tokens, audio.device())?.unsqueeze(0)?;
        let suffix = |hidden: Tensor| hidden.narrow(1, start, tokens.len() - start)?.contiguous();
        let logits = match self {
            Self::Dense(m) => {
                let hidden = m.decoder.forward(&input, audio, false)?;
                m.decoder.final_linear(&suffix(hidden)?)?
            }
            Self::Quantized(m) => {
                let hidden = m.decoder.forward(&input, audio, false)?;
                m.decoder.final_linear(&suffix(hidden)?)?
            }
        };
        Ok(logits.squeeze(0)?)
    }
}

struct Draft {
    network: Network,
    tokens: usize,
}

// Include the target's correction at the first mismatch, or one additional
// target token after a fully accepted draft. Stop before emitting EOT.
fn accept(tokens: &mut Vec<u32>, proposed: &[u32], verified: &[u32], eot: u32) -> bool {
    for (i, &next) in verified.iter().enumerate() {
        if next == eot {
            return true;
        }
        tokens.push(next);
        if proposed.get(i) != Some(&next) {
            break;
        }
    }
    false
}

pub struct OnDevice {
    model: Network,
    draft: Option<Draft>,
    context: usize,
    english: bool,
    tokenizer: WhisperTokenizer,
    mel: MelSpectrogram,
    mask: Tensor,
    initial_mask: Tensor,
    device: Device,
}

impl OnDevice {
    fn load(files: WhisperBytes, device: Device) -> Result<Self> {
        let cfg: Config = serde_json::from_str(&files.config)?;
        let vb =
            candle_nn::VarBuilder::from_buffered_safetensors(files.weights, DType::F32, &device)?;
        let model = Network::Dense(Whisper::load(&vb, cfg.clone())?);
        Self::new(model, cfg, &files.tokenizer, device)
    }

    fn new(model: Network, cfg: Config, bytes: &[u8], device: Device) -> Result<Self> {
        let tokenizer = WhisperTokenizer::from_bytes(bytes, "tokenizer.json")?;
        let mel = MelSpectrogram::new(cfg.num_mel_bins);
        let vocab = cfg.vocab_size;
        ensure!(
            (tokenizer.no_speech as usize) < vocab && tokenizer.eot < tokenizer.no_speech,
            "Invalid Whisper vocabulary"
        );
        // Greedy text-only output. Allow EOT and suppress control, timestamp
        // and non-speech tokens. Keep both masks on the inference device.
        let mut bias = vec![0f32; vocab];
        bias[tokenizer.eot as usize + 1..].fill(f32::NEG_INFINITY);
        for id in cfg
            .suppress_tokens
            .iter()
            .copied()
            .chain(tokenizer.non_speech_tokens())
        {
            if id < tokenizer.eot {
                bias[id as usize] = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::from_slice(&bias, vocab, &device)?;
        bias[tokenizer.eot as usize] = f32::NEG_INFINITY;
        if let Some(space) = tokenizer.space.filter(|&id| id < tokenizer.eot) {
            bias[space as usize] = f32::NEG_INFINITY;
        }
        let initial_mask = Tensor::from_vec(bias, vocab, &device)?;
        Ok(Self {
            model,
            draft: None,
            context: cfg.max_target_positions,
            english: vocab < 51865,
            tokenizer,
            mel,
            mask,
            initial_mask,
            device,
        })
    }

    fn decode(&mut self, samples: &[f32], lang: &str) -> Result<String> {
        let t = &self.tokenizer;
        let english = self.english;
        ensure!(
            !english || lang.is_empty() || lang == "en",
            "English-only checkpoint"
        );
        let mut language = if english || lang.is_empty() {
            None
        } else {
            Some(t.language(lang).context("Unsupported Whisper language")?)
        };
        let features = self.mel.compute_window(samples, N_SAMPLES);
        let input = Tensor::from_vec(
            features.data,
            (1, features.n_mels, features.n_frames),
            &self.device,
        )?;
        let audio = self.model.encode(&input)?;
        let logits = self.model.logits(&[t.sot], &audio, 0)?.flatten_all()?;
        let probs = candle_nn::ops::softmax_last_dim(&logits)?.to_vec1::<f32>()?;
        if f64::from(probs[t.no_speech as usize]) > NO_SPEECH_THRESHOLD {
            return Ok(String::new());
        }
        if !english && language.is_none() {
            language = include_str!("../../assets/whisper-languages.txt")
                .split_whitespace()
                .chain(["yue"])
                .filter_map(|code| t.language(code))
                .filter(|&id| (id as usize) < probs.len())
                .max_by(|&a, &b| probs[a as usize].total_cmp(&probs[b as usize]));
        }
        let mut tokens = t.initial_tokens(language, false, false, english);
        let prefix = tokens.len();
        let draft_audio = self
            .draft
            .as_mut()
            .map(|d| d.network.encode(&input))
            .transpose()?;
        let mut proposed = Vec::new();
        while tokens.len() < self.context {
            let start = tokens.len() - 1;
            let first = tokens.len() == prefix;
            proposed.clear();
            if let (Some(draft), Some(features)) = (&mut self.draft, &draft_audio) {
                // Leave a position for the target's bonus or correction.
                let count = draft.tokens.min(self.context - tokens.len() - 1);
                for i in 0..count {
                    let mask = if first && i == 0 {
                        &self.initial_mask
                    } else {
                        &self.mask
                    };
                    let logits = draft
                        .network
                        .logits(&tokens, features, start + i)?
                        .squeeze(0)?;
                    let next = (&logits + mask)?.argmax(0)?.to_scalar::<u32>()?;
                    proposed.push(next);
                    tokens.push(next);
                    if next == t.eot {
                        break;
                    }
                }
            }
            let logits = self.model.logits(&tokens, &audio, start)?;
            tokens.truncate(start + 1);
            let mut verified = logits
                .broadcast_add(&self.mask)?
                .argmax(1)?
                .to_vec1::<u32>()?;
            if first {
                verified[0] = (logits.get(0)? + &self.initial_mask)?
                    .argmax(0)?
                    .to_scalar::<u32>()?;
            }
            if accept(&mut tokens, &proposed, &verified, t.eot) {
                break;
            }
        }
        Ok(t.decode(&tokens[prefix..])?)
    }
}

#[cfg(test)]
fn fixture_config() -> crate::Config {
    use crate::Config;
    let mut config = Config::default();
    if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
        config.model_dir = dir.into();
    }
    config
}

#[cfg(test)]
fn test_pcm(app: &crate::Service) -> Result<Vec<i16>> {
    use crate::{audio, native::Speech};
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    let id = format!("{prefix}piper");
    let piper = app.models[&id].load(&id, &app.config, "")?;
    let (bytes, rate) = piper.speak(
        "The sky is blue and the sun is shining today.",
        &Speech::Piper(1.),
    )?;
    audio::decode(audio::encode(bytes, rate, "wav")?, None)
}

#[test]
#[ignore = "requires installed Whisper Tiny English and Piper weights"]
fn explicit_device_round_trip() -> Result<()> {
    use crate::Service;
    let config = fixture_config();
    let app = Service::new(config)?;
    let pcm = test_pcm(&app)?;

    // Exercise the accelerated decoder in CPU-only CI with a real checkpoint.
    let root = app.config.model_dir.join("rust-whisper-tiny.en");
    let mut engine = Engine::on_device(read(&root, "whisper-tiny.en")?, candle_core::Device::Cpu)?;
    assert!(engine.transcribe(&pcm, "fr").is_err());
    let text = engine.transcribe(&pcm, "en")?;
    assert!(text.to_lowercase().contains("sun is shining"), "{text}");
    Ok(())
}

#[test]
fn speculative_verification_obeys_target_and_eot() {
    let mut output = vec![1];
    assert!(!accept(&mut output, &[2, 3], &[2, 3, 4], 99));
    assert_eq!(output, [1, 2, 3, 4]);
    assert!(!accept(&mut output, &[5, 6, 7], &[5, 8, 9, 10], 99));
    assert_eq!(output, [1, 2, 3, 4, 5, 8]);
    assert!(!accept(&mut output, &[99], &[9, 99], 99));
    assert!(accept(&mut output, &[10, 11], &[10, 99, 12], 99));
    assert_eq!(output, [1, 2, 3, 4, 5, 8, 9, 10]);
}

#[tokio::test]
#[ignore = "requires both Whisper Tiny English GGUF presets and Piper"]
async fn whisper_gguf_draft_round_trip() -> Result<()> {
    use crate::Service;
    let mut config = fixture_config();
    let path = |ty: &str| {
        config
            .model_dir
            .join(format!("rust-whisper-tiny.en-gguf-{ty}/model.gguf"))
    };
    config.gguf.insert(
        "assisted".into(),
        crate::gguf::Spec {
            path: path("q80"),
            draft: Some(path("q40")),
            draft_tokens: Some(3),
            device: None,
            packed_q4k: None,
            packed_q8: None,
        },
    );
    let app = Service::new(config)?;
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    let pcm = test_pcm(&app)?;
    let run = |name: &str| -> Result<String> {
        let crate::native::Model::Whisper(mut model) =
            app.models[name].load(name, &app.config, "en")?
        else {
            unreachable!()
        };
        let start = std::time::Instant::now();
        let text = model.transcribe(&pcm, "en")?;
        eprintln!("{name} {:?}: {text}", start.elapsed());
        Ok(text)
    };
    let target = run(&format!("{prefix}whisper-tiny.en-gguf-q80"))?;
    assert!(target.to_ascii_lowercase().contains("sun is shining"));
    assert_eq!(run("assisted")?, target);
    Ok(())
}

#[tokio::test]
#[ignore = "requires Whisper Turbo Q4_0 and Piper"]
async fn whisper_turbo_gguf_round_trip() -> Result<()> {
    use crate::Service;
    let config = fixture_config();
    let app = Service::new(config)?;
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    let pcm = test_pcm(&app)?;
    let name = format!("{prefix}whisper-large-v3-turbo-gguf-q40");
    let crate::native::Model::Whisper(mut model) =
        app.models[&name].load(&name, &app.config, "en")?
    else {
        unreachable!()
    };
    let text = model.transcribe(&pcm, "en")?;
    eprintln!("Turbo Q4_0: {text}");
    assert!(text.to_lowercase().contains("sun is shining"), "{text}");
    Ok(())
}

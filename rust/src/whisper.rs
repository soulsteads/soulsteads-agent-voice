//! Mercury's optimized CPU kernels borrow CPU storage directly. For other
//! devices use Candle's Whisper transformer with the same mel and tokenizer.
mod cached;
use crate::accelerator::CandleDevice;
use crate::speculative::{Mode, Plan};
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

    pub fn native(path: &Path, device: CandleDevice, plan: Option<Plan>) -> Result<Self> {
        let device = device.open()?;
        let cfg = checkpoint_config(path)?;
        let mut draft = None;
        if let Some(plan) = plan {
            let tokens = plan.draft_width().context("Expected Whisper draft")?;
            let mut network = None;
            if let Mode::Whisper {
                path: ref other, ..
            } = plan.mode
            {
                check_draft(path, other)?;
                let c = checkpoint_config(other)?;
                // Only draft predictions use this shortcut. The full target
                // still verifies each token against its own audio features.
                let shared = cfg.d_model == c.d_model
                    && cfg.encoder_layers == c.encoder_layers
                    && cfg.encoder_attention_heads == c.encoder_attention_heads;
                network = Some(Network::load(other, &c, &device, shared)?);
            }
            draft = Some(Draft {
                network,
                tokens,
                plan,
            });
        }
        let model = Network::load(path, &cfg, &device, false)?;
        let tokenizer = fs::read(path.with_file_name("tokenizer.json"))?;
        let mut state = OnDevice::new(model, cfg, &tokenizer, device)?;
        state.draft = draft;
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
pub fn checkpoint_config(path: &Path) -> Result<Config> {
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
    ensure!(
        target.canonicalize()? != draft.canonicalize()?,
        "Draft must differ from target"
    );
    let a = checkpoint_config(target)?;
    let b = checkpoint_config(draft)?;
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

enum Encoder {
    Dense(candle_transformers::models::whisper::model::AudioEncoder),
    Quantized(quantized_model::AudioEncoder),
}

struct Network {
    encoder: Option<Encoder>,
    decoder: cached::Decoder,
}

impl Network {
    fn dense(vb: candle_nn::VarBuilder<'_>, cfg: &Config, shared: bool) -> Result<Self> {
        let encoder = if shared {
            None
        } else {
            Some(Encoder::Dense(Whisper::load(&vb, cfg.clone())?.encoder))
        };
        let decoder = cached::Decoder::load(cached::Weights::Dense(vb.pp("model.decoder")), cfg)?;
        Ok(Self { encoder, decoder })
    }

    fn load(path: &Path, cfg: &Config, device: &Device, shared: bool) -> Result<Self> {
        if path.extension().is_some_and(|x| x == "safetensors") {
            let vb = candle_nn::VarBuilder::from_buffered_safetensors(
                fs::read(path)?,
                DType::F32,
                device,
            )?;
            return Self::dense(vb, cfg, shared);
        }
        let mut reader = crate::gguf::Reader::open(path)?;
        let (layout, content) = crate::gguf::Layout::read(&mut reader)?;
        ensure!(layout.family == "rust-whisper", "Expected a Whisper GGUF");
        if !reader.translated() {
            // A same-architecture draft consumes the target's encoder output.
            // Read only its decoder tensors, including during initial GPU upload.
            if shared {
                let weights = cached::Weights::Quantized(Box::new(|shape, key| {
                    let w = content.tensor(&mut reader, &format!("model.decoder.{key}"), device)?;
                    if w.shape() != &shape {
                        candle_core::bail!("Invalid Whisper draft dimensions for {key}")
                    }
                    Ok(std::sync::Arc::new(w))
                }));
                return Ok(Self {
                    encoder: None,
                    decoder: cached::Decoder::load(weights, cfg)?,
                });
            }
            let vb =
                candle_transformers::quantized_var_builder::VarBuilder::from_gguf(path, device)?;
            let encoder = Some(Encoder::Quantized(
                quantized_model::Whisper::load(&vb, cfg.clone())?.encoder,
            ));
            let vb = vb.pp("model.decoder");
            let weights = cached::Weights::Quantized(Box::new(|shape, key| vb.get(shape, key)));
            let decoder = cached::Decoder::load(weights, cfg)?;
            return Ok(Self { encoder, decoder });
        }
        let mut tensors = std::collections::HashMap::new();
        for (key, info) in content.tensor_infos {
            if shared && key.starts_with("model.encoder.") {
                continue;
            }
            let weight = info.read(&mut reader, content.tensor_data_offset, &Device::Cpu)?;
            tensors.insert(key, weight.dequantize(&Device::Cpu)?.to_device(device)?);
        }
        Self::dense(
            candle_nn::VarBuilder::from_tensors(tensors, DType::F32, device),
            cfg,
            shared,
        )
    }

    fn encode(&mut self, input: &Tensor) -> Result<Tensor> {
        self.decoder.reset();
        Ok(
            match self.encoder.as_mut().context("Missing Whisper encoder")? {
                Encoder::Dense(m) => m.forward(input, true)?,
                Encoder::Quantized(m) => m.forward(input, true)?,
            },
        )
    }
}

struct Draft {
    network: Option<Network>,
    tokens: usize,
    plan: Plan,
}

// Find the most recent matching suffix with a continuation. Only the
// current audio window is searched. No model weights or prior users' text.
fn lookup(tokens: &[u32], ngram: usize, limit: usize) -> &[u32] {
    if tokens.len() <= ngram || limit == 0 {
        return &[];
    }
    let pattern = &tokens[tokens.len() - ngram..];
    let Some(at) = tokens[..tokens.len() - 1]
        .windows(ngram)
        .rposition(|p| p == pattern)
    else {
        return &[];
    };
    let start = at + ngram;
    &tokens[start..(start + limit).min(tokens.len())]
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
    language_ids: Vec<u32>,
    detection_ids: Tensor,
    device: Device,
}

impl OnDevice {
    fn load(files: WhisperBytes, device: Device) -> Result<Self> {
        let cfg: Config = serde_json::from_str(&files.config)?;
        let vb =
            candle_nn::VarBuilder::from_buffered_safetensors(files.weights, DType::F32, &device)?;
        let model = Network::dense(vb, &cfg, false)?;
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
        let language_ids: Vec<_> = include_str!("../../assets/whisper-languages.txt")
            .split_whitespace()
            .chain(["yue"])
            .filter_map(|code| tokenizer.language(code))
            .filter(|&id| (id as usize) < vocab)
            .collect();
        let mut detection = vec![tokenizer.no_speech];
        detection.extend_from_slice(&language_ids);
        let detection_ids = Tensor::new(detection.as_slice(), &device)?;
        Ok(Self {
            model,
            draft: None,
            context: cfg.max_target_positions,
            english: vocab < 51865,
            tokenizer,
            mel,
            mask,
            initial_mask,
            language_ids,
            detection_ids,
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
        let logits = self
            .model
            .decoder
            .logits(&Tensor::new(&[t.sot], &self.device)?, &audio, 0)?
            .flatten_all()?;
        // Transfer only the silence score and, for autodetection, language scores.
        let detect = !english && language.is_none();
        let selected = self.detection_ids.narrow(
            0,
            0,
            if detect {
                self.language_ids.len() + 1
            } else {
                1
            },
        )?;
        let probs = candle_nn::ops::softmax_last_dim(&logits)?
            .index_select(&selected, 0)?
            .to_vec1::<f32>()?;
        if f64::from(probs[0]) > NO_SPEECH_THRESHOLD {
            return Ok(String::new());
        }
        if detect {
            language = self
                .language_ids
                .iter()
                .copied()
                .zip(&probs[1..])
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(id, _)| id);
        }
        let mut tokens = t.initial_tokens(language, false, false, english);
        let prefix = tokens.len();
        let draft_audio = self
            .draft
            .as_mut()
            .and_then(|d| d.network.as_mut())
            .map(|network| -> Result<Tensor> {
                if network.encoder.is_none() {
                    network.decoder.reset();
                    Ok(audio.clone())
                } else {
                    network.encode(&input)
                }
            })
            .transpose()?;
        let ids = Tensor::zeros(self.context, DType::U32, &self.device)?;
        ids.slice_set(&Tensor::new(tokens.as_slice(), &self.device)?, 0, 0)?;
        let mut width = self.draft.as_ref().map_or(0, |d| d.tokens);
        while tokens.len() < self.context {
            let start = tokens.len() - 1;
            let first = tokens.len() == prefix;
            let mut count = width.min(self.context - tokens.len() - 1);
            // The draft stays on the same device as the target. Even EOS is
            // checked at the block boundary rather than syncing every step.
            if let Some(Mode::Lookup { ngram, .. }) = self.draft.as_ref().map(|d| &d.plan.mode) {
                let continuation = lookup(&tokens[prefix..], *ngram, count);
                count = continuation.len();
                if count > 0 {
                    ids.slice_set(&Tensor::new(continuation, &self.device)?, 0, start + 1)?;
                }
            } else if let (Some(network), Some(features)) = (
                self.draft.as_mut().and_then(|d| d.network.as_mut()),
                &draft_audio,
            ) {
                for i in 0..count {
                    let at = start + i;
                    let mask = if first && i == 0 {
                        &self.initial_mask
                    } else {
                        &self.mask
                    };
                    let logits =
                        network
                            .decoder
                            .logits(&ids.narrow(0, 0, at + 1)?, features, at)?;
                    let next = logits.broadcast_add(mask)?.argmax(1)?;
                    ids.slice_set(&next, 0, at + 1)?;
                }
            }
            let logits = self.model.decoder.logits(
                &ids.narrow(0, 0, tokens.len() + count)?,
                &audio,
                start,
            )?;
            let masked = if first && count > 0 {
                Tensor::cat(
                    &[
                        logits.narrow(0, 0, 1)?.broadcast_add(&self.initial_mask)?,
                        logits.narrow(0, 1, count)?.broadcast_add(&self.mask)?,
                    ],
                    0,
                )?
            } else {
                logits.broadcast_add(if first {
                    &self.initial_mask
                } else {
                    &self.mask
                })?
            };
            let predicted = masked.argmax(1)?;
            let decisions = if count == 0 {
                predicted
            } else {
                Tensor::cat(&[ids.narrow(0, start + 1, count)?, predicted], 0)?
            }
            .to_vec1::<u32>()?;
            let (proposed, verified) = decisions.split_at(count);
            let before = tokens.len();
            let done = accept(&mut tokens, proposed, verified, t.eot);
            if let Some(draft) = &self.draft {
                let committed = tokens.len() - before;
                let accepted = proposed
                    .iter()
                    .zip(verified)
                    .take(committed)
                    .take_while(|(a, b)| a == b)
                    .count();
                draft.plan.record(count, accepted, committed);
                // Reduce wasted draft work when the networks diverge.
                width = if accepted == count {
                    (width + 1).min(draft.tokens)
                } else {
                    (accepted + 1).min(width)
                };
            }
            if done {
                break;
            }
            let last = tokens.len() - 1;
            ids.slice_set(&Tensor::new(&tokens[last..], &self.device)?, 0, last)?;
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
pub(crate) fn test_pcm(app: &crate::Service) -> Result<Vec<i16>> {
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
    config.gguf.insert(
        "lookup".into(),
        crate::gguf::Spec {
            path: path("q80"),
            draft: None,
            draft_tokens: None,
            device: None,
            packed_q4k: None,
            packed_q8: None,
        },
    );
    config.speculative.insert(
        "lookup".into(),
        toml::from_str("lookup_ngram=2\ndraft_tokens=4")?,
    );
    if let Ok(device) = std::env::var("VOICE_TEST_CANDLE_DEVICE") {
        config.candle_device = serde_json::from_value(serde_json::json!(device))?;
    }
    let app = Service::new(config)?;
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    let pcm = test_pcm(&app)?.repeat(3);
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
    for id in ["assisted", "lookup"] {
        assert_eq!(run(id)?, target);
        let counts = app.models[id].speculation.as_ref().unwrap().report();
        eprintln!("{id}: {counts}");
        assert!(counts["accepted"].as_u64().unwrap() > 0);
        assert!(counts["target_passes"].as_u64() < counts["committed"].as_u64());
    }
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

#[test]
fn lookup_limits_suffix_and_never_reads_a_missing_continuation() {
    assert!(lookup(&[1, 2, 3], 2, 4).is_empty());
    assert!(lookup(&[], 2, 4).is_empty());
    assert_eq!(lookup(&[1, 2, 9, 3, 1, 2, 7, 8, 1, 2], 2, 2), [7, 8]);
    assert_eq!(lookup(&[1, 2, 1], 1, 1), [2]);
    assert_eq!(lookup(&[5, 5, 5], 2, 4), [5]);
}

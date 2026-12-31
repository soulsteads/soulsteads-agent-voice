//! Mercury's optimized CPU kernels borrow CPU storage directly. For other
//! devices use Candle's Whisper transformer with the same mel and tokenizer.
use crate::accelerator::CandleDevice;
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::whisper::{Config, NO_SPEECH_THRESHOLD, model::Whisper};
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

pub struct OnDevice {
    model: Whisper,
    tokenizer: WhisperTokenizer,
    mel: MelSpectrogram,
    mask: Tensor,
    initial_mask: Tensor,
    device: Device,
}

impl OnDevice {
    fn load(files: WhisperBytes, device: Device) -> Result<Self> {
        let cfg: Config = serde_json::from_str(&files.config)?;
        let tokenizer = WhisperTokenizer::from_bytes(&files.tokenizer, "tokenizer.json")?;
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
        let vb =
            candle_nn::VarBuilder::from_buffered_safetensors(files.weights, DType::F32, &device)?;
        let model = Whisper::load(&vb, cfg)?;
        Ok(Self {
            model,
            tokenizer,
            mel,
            mask,
            initial_mask,
            device,
        })
    }

    fn decode(&mut self, samples: &[f32], lang: &str) -> Result<String> {
        let t = &self.tokenizer;
        let english = self.model.config.vocab_size < 51865;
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
        self.model.reset_kv_cache();
        let audio = self.model.encoder.forward(&input, true)?;
        let decoder = &mut self.model.decoder;
        // SOT gives a silence probability and the language distribution.
        let start = Tensor::new(&[[t.sot]], &self.device)?;
        let hidden = decoder.forward(&start, &audio, true)?;
        let logits = decoder.final_linear(&hidden)?.flatten_all()?;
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
        while tokens.len() < self.model.config.max_target_positions {
            let input = Tensor::new(tokens.as_slice(), &self.device)?.unsqueeze(0)?;
            let hidden = decoder.forward(&input, &audio, false)?;
            let last = hidden.narrow(1, tokens.len() - 1, 1)?.contiguous()?;
            let logits = decoder.final_linear(&last)?.flatten_all()?;
            let mask = if tokens.len() == prefix {
                &self.initial_mask
            } else {
                &self.mask
            };
            let next = (&logits + mask)?.argmax(0)?.to_scalar::<u32>()?;
            if next == t.eot {
                break;
            }
            tokens.push(next);
        }
        Ok(t.decode(&tokens[prefix..])?)
    }
}

#[test]
#[ignore = "requires installed Whisper Tiny English and Piper weights"]
fn explicit_device_round_trip() -> Result<()> {
    use crate::{Config, Service, audio, native::Speech};
    let mut config = Config::default();
    if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
        config.model_dir = dir.into();
    }
    let app = Service::new(config)?;
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    let id = format!("{prefix}piper");
    let piper = app.models[&id].load(&id, &app.config, "")?;
    let (bytes, rate) = piper.speak(
        "The sky is blue and the sun is shining today.",
        &Speech::Piper(1.),
    )?;
    let pcm = audio::decode(audio::encode(bytes, rate, "wav")?, None)?;

    // Exercise the accelerated decoder in CPU-only CI with a real checkpoint.
    let root = app.config.model_dir.join("rust-whisper-tiny.en");
    let mut engine = Engine::on_device(read(&root, "whisper-tiny.en")?, candle_core::Device::Cpu)?;
    assert!(engine.transcribe(&pcm, "fr").is_err());
    let text = engine.transcribe(&pcm, "en")?;
    assert!(text.to_lowercase().contains("sun is shining"), "{text}");
    Ok(())
}

//! Operator-provided local checkpoints. Only paths from the startup TOML are used.
use super::*;
use ffai_mercury::asr::WhisperCandle;

#[derive(Clone, Deserialize)]
#[serde(tag = "engine", deny_unknown_fields)]
pub enum Spec {
    #[serde(rename = "whisper")]
    Whisper { directory: PathBuf },
    #[cfg(feature = "candle-tts")]
    #[serde(rename = "qwen3-tts")]
    Qwen {
        directory: PathBuf,
        voice: Option<String>,
    },
    #[cfg(feature = "candle-tts")]
    #[serde(rename = "omnivoice")]
    Omni {
        directory: PathBuf,
        instructions: Option<String>,
    },
    #[cfg(feature = "neutts")]
    #[serde(rename = "neutts-mini-1")]
    Neu {
        directory: PathBuf,
        runtime: PathBuf,
        voice: Option<String>,
    },
}

enum Loaded {
    Whisper(Box<WhisperCandle>),
    #[cfg(feature = "candle-tts")]
    Speech(Box<dyn any_tts::TtsModel>),
}

pub struct Adapter {
    spec: Spec,
    model: Mutex<Option<Loaded>>,
}

pub fn registry(specs: &BTreeMap<String, Spec>) -> Result<BTreeMap<String, Adapter>> {
    let mut adapters = BTreeMap::new();
    for (name, spec) in specs {
        ensure!(!name.trim().is_empty(), "Empty local model ID");
        #[cfg(feature = "neutts")]
        if let Spec::Neu { runtime, .. } = spec {
            ensure!(
                runtime.is_absolute(),
                "Use an absolute trusted NeuTTS runtime directory"
            );
        }
        adapters.insert(
            name.clone(),
            Adapter {
                spec: spec.clone(),
                model: Mutex::default(),
            },
        );
    }
    Ok(adapters)
}

impl Adapter {
    pub fn task(&self) -> &'static str {
        if matches!(self.spec, Spec::Whisper { .. }) {
            "stt"
        } else {
            "tts"
        }
    }
    pub fn loaded(&self) -> bool {
        self.model.try_lock().map(|m| m.is_some()).unwrap_or(true)
    }
    pub fn unload(&self) -> Result<(), Error> {
        self.model
            .try_lock()
            .map_err(|_| Error(StatusCode::CONFLICT, "Model in use".into()))?
            .take();
        Ok(())
    }
    fn load(&self) -> Result<Loaded> {
        match &self.spec {
            Spec::Whisper { directory } => {
                native::load_whisper(directory, "whisper").map(Loaded::Whisper)
            }
            #[cfg(feature = "candle-tts")]
            Spec::Omni { directory, .. } | Spec::Qwen { directory, .. } => {
                use any_tts::{DeviceSelection, ModelType, TtsConfig};
                let kind = if matches!(self.spec, Spec::Qwen { .. }) {
                    ModelType::Qwen3Tts
                } else {
                    ModelType::OmniVoice
                };
                let config = TtsConfig::new(kind)
                    .with_device(DeviceSelection::Cpu)
                    .with_model_path(directory.to_string_lossy());
                Ok(Loaded::Speech(any_tts::load_model(config)?))
            }
            #[cfg(feature = "neutts")]
            Spec::Neu { .. } => anyhow::bail!("NeuTTS requires a thread-local runtime"),
        }
    }
    fn run<T>(&self, f: impl FnOnce(&Loaded) -> Result<T>) -> Result<T, Error> {
        let mut guard = self.model.lock().map_err(|_| upstream())?;
        if guard.is_none() {
            *guard = Some(self.load().map_err(|_| {
                Error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Cannot load local checkpoint".into(),
                )
            })?);
        }
        f(guard.as_ref().unwrap()).map_err(|_| {
            Error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Local inference failed".into(),
            )
        })
    }
    pub fn recognize(
        &self,
        pcm: &[i16],
        lang: &str,
        prompt: Option<String>,
    ) -> Result<String, Error> {
        if prompt.is_some() {
            return Err(bad("Whisper does not accept prompts"));
        }
        self.run(|model| match model {
            Loaded::Whisper(m) => native::transcribe(m, pcm, lang),
            #[cfg(feature = "candle-tts")]
            _ => anyhow::bail!("Expected recognizer"),
        })
    }
    pub fn speak(&self, text: &str, voice: &str, speed: f32) -> Result<(Vec<u8>, i32), Error> {
        if !voice
            .chars()
            .all(|v| v.is_alphanumeric() || matches!(v, '_' | ' ' | '-'))
        {
            return Err(bad("Use a speaker name or ID"));
        }
        #[cfg(feature = "neutts")]
        if let Spec::Neu {
            directory,
            runtime,
            voice: default,
        } = &self.spec
        {
            if speed != 1. {
                return Err(bad("NeuTTS requires speed 1"));
            }
            let speaker = if voice == "default" {
                default.as_deref().unwrap_or("arthur")
            } else {
                voice
            };
            // The vendor SDK requires loading, synthesis and destruction on one thread.
            let _guard = self.model.lock().map_err(|_| upstream())?;
            // SAFETY: only the operator may supply the trusted ABI 2.0.1 library path.
            let runtime = unsafe { neutts_mini_1::Runtime::load(runtime) }.map_err(|_| {
                Error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Cannot load NeuTTS runtime".into(),
                )
            })?;
            let mut model = runtime.open(directory).map_err(|_| {
                Error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Cannot load NeuTTS weights".into(),
                )
            })?;
            let mut chosen = model
                .stock_voice(speaker)
                .map_err(|_| bad("Unknown voice"))?;
            let audio = chosen.synthesize_long(text).map_err(|_| upstream())?;
            return Ok((native::pcm16(audio.samples).map_err(|_| upstream())?, 24000));
        }
        #[cfg(feature = "candle-tts")]
        {
            let mut request = any_tts::SynthesisRequest::new(text).with_speed(speed.into());
            match &self.spec {
                Spec::Qwen { voice: default, .. } => {
                    if speed != 1. {
                        return Err(bad("Qwen3-TTS requires speed 1"));
                    }
                    let speaker = if voice == "default" {
                        default.as_deref().unwrap_or("Vivian")
                    } else {
                        voice
                    };
                    request = request.with_voice(speaker);
                }
                Spec::Omni { instructions, .. } => {
                    if voice != "default" {
                        return Err(bad("OmniVoice requires the default voice"));
                    }
                    if let Some(hint) = instructions {
                        request = request.with_instruct(hint)
                    }
                }
                _ => return Err(bad("Expected speech model")),
            }
            self.run(|model| {
                let Loaded::Speech(m) = model else {
                    anyhow::bail!("Expected speech model")
                };
                let audio = m.synthesize(&request)?;
                Ok((native::pcm16(audio.samples)?, audio.sample_rate as i32))
            })
        }
        #[cfg(not(feature = "candle-tts"))]
        {
            let _ = (text, speed);
            Err(bad("Expected speech model"))
        }
    }
}

//! Operator-provided local checkpoints. Only paths from the startup TOML are used.
use super::*;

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
    #[serde(rename = "voxtral-tts")]
    Voxtral {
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
    Whisper(whisper::Engine),
    #[cfg(feature = "candle-tts")]
    Speech(Box<dyn any_tts::TtsModel>),
}

pub struct Adapter {
    spec: Spec,
    device: CandleDevice,
    model: Mutex<Option<Loaded>>,
}

pub fn registry(
    specs: &BTreeMap<String, Spec>,
    device: CandleDevice,
) -> Result<BTreeMap<String, Adapter>> {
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
                device,
                model: Mutex::default(),
            },
        );
    }
    Ok(adapters)
}

impl Adapter {
    pub fn device(&self) -> Option<CandleDevice> {
        #[cfg(feature = "neutts")]
        if matches!(self.spec, Spec::Neu { .. }) {
            return None;
        }
        Some(self.device)
    }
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
                whisper::Engine::load(directory, "whisper", self.device).map(Loaded::Whisper)
            }
            #[cfg(feature = "candle-tts")]
            Spec::Omni { directory, .. } => {
                self.load_speech(directory, any_tts::ModelType::OmniVoice)
            }
            #[cfg(feature = "candle-tts")]
            Spec::Qwen { directory, .. } => {
                self.load_speech(directory, any_tts::ModelType::Qwen3Tts)
            }
            #[cfg(feature = "candle-tts")]
            Spec::Voxtral { directory, .. } => {
                self.load_speech(directory, any_tts::ModelType::Voxtral)
            }
            #[cfg(feature = "neutts")]
            Spec::Neu { .. } => anyhow::bail!("NeuTTS requires a thread-local runtime"),
        }
    }
    #[cfg(feature = "candle-tts")]
    fn load_speech(&self, directory: &std::path::Path, kind: any_tts::ModelType) -> Result<Loaded> {
        let config = any_tts::TtsConfig::new(kind)
            .with_device(self.device.speech())
            .with_model_path(directory.to_string_lossy());
        Ok(Loaded::Speech(any_tts::load_model(config)?))
    }
    fn run<T>(&self, f: impl FnOnce(&mut Loaded) -> Result<T>) -> Result<T, Error> {
        let mut guard = self.model.lock().map_err(|_| upstream())?;
        if guard.is_none() {
            *guard = Some(self.load().map_err(|_| {
                Error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Cannot load local checkpoint".into(),
                )
            })?);
        }
        f(guard.as_mut().unwrap()).map_err(|_| {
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
            Loaded::Whisper(m) => m.transcribe(pcm, lang),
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
            let request = self.spec.speech_request(text, voice, speed)?;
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

#[cfg(feature = "candle-tts")]
impl Spec {
    fn speech_request(
        &self,
        text: &str,
        voice: &str,
        speed: f32,
    ) -> Result<any_tts::SynthesisRequest, Error> {
        // All three backends reject even Some(1.0) as an explicit speed.
        if speed != 1. {
            return Err(bad("This speech model requires speed 1"));
        }
        let request = any_tts::SynthesisRequest::new(text);
        match self {
            Self::Qwen { voice: default, .. } | Self::Voxtral { voice: default, .. } => {
                let speaker = if voice != "default" {
                    Some(voice)
                } else if matches!(self, Self::Qwen { .. }) {
                    Some(default.as_deref().unwrap_or("Vivian"))
                } else {
                    default.as_deref()
                };
                Ok(match speaker {
                    Some(name) => request.with_voice(name),
                    None => request,
                })
            }
            Self::Omni { instructions, .. } => {
                if voice != "default" {
                    return Err(bad("OmniVoice requires the default voice"));
                }
                Ok(match instructions {
                    Some(hint) => request.with_instruct(hint),
                    None => request,
                })
            }
            _ => Err(bad("Expected speech model")),
        }
    }
}

#[cfg(all(test, feature = "candle-tts"))]
#[test]
fn speech_adapters_omit_speed_and_use_configured_voices() -> Result<()> {
    let config: Config = toml::from_str(include_str!("../../examples/candle.toml"))?;
    for (name, expected) in [
        ("qwen3-tts", Some("Vivian")),
        ("voxtral-tts", Some("neutral_male")),
        ("omnivoice", None),
    ] {
        let spec = &config.local[name];
        let request = spec.speech_request("hello", "default", 1.).unwrap();
        assert_eq!(request.voice.as_deref(), expected);
        assert!(request.speed.is_none());
        assert!(spec.speech_request("hello", "default", 0.9).is_err());
        let named = spec.speech_request("hello", "different", 1.);
        if expected.is_some() {
            assert_eq!(named.unwrap().voice.as_deref(), Some("different"));
        } else {
            assert!(named.is_err());
        }
    }
    Ok(())
}

//! Sherpa ONNX models. Each cached model has its own lock.
use crate::native::{Entry, pocket_voices};
use crate::{Bundle, Config, Error, bad};
use anyhow::{Context, Result, bail, ensure};
use axum::http::StatusCode;
use sherpa_onnx::{
    GenerationConfig, OfflineRecognizer, OfflineRecognizerConfig, OfflineTts, OfflineTtsConfig,
};
#[cfg(test)]
use std::{collections::BTreeMap, path::PathBuf};

pub fn session(path: &std::path::Path, config: &Config) -> Result<ort::session::Session> {
    use ort::session::Session;
    // ort permits a single environment per process, even after unloading a model.
    static ENV: std::sync::LazyLock<ort::Result<ort::environment::Environment>> =
        std::sync::LazyLock::new(|| ort::init().build());
    let env = ENV.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;

    let mut b = Session::builder(env)?
        .with_intra_threads(config.threads as usize)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let ep: Option<ort::ep::ExecutionProviderDispatch> = match config.provider.as_str() {
        #[cfg(feature = "cuda")]
        "cuda" => Some(ort::ep::CUDA::default().build()),
        #[cfg(feature = "coreml")]
        "coreml" => Some(ort::ep::CoreML::default().build()),
        "cpu" => None,
        _ => anyhow::bail!("Build with the matching CUDA or CoreML feature"),
    };
    if let Some(ep) = ep {
        b = b
            .with_execution_providers([ep.error_on_failure()])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    Ok(b.commit_from_file(path)?)
}

pub enum Model {
    Chatterbox(Box<crate::chatterbox::Engine>),
    Asr(OfflineRecognizer),
    Nano(Box<crate::cohere::Nano>),
    Tts(OfflineTts),
}

impl Entry {
    pub fn load_onnx(&self, name: &str, config: &Config, language: &str) -> Result<Model> {
        // Sherpa can fall back to CPU if its runtime lacks a requested provider.
        // Check the linked runtime before constructing any model.
        #[cfg(any(feature = "cuda", feature = "coreml"))]
        use ort::ep::ExecutionProvider;
        let available = match config.provider.as_str() {
            "cpu" => true,
            #[cfg(feature = "cuda")]
            "cuda" => ort::ep::CUDA::is_available()?,
            #[cfg(feature = "coreml")]
            "coreml" => ort::ep::CoreML::is_available()?,
            _ => bail!("Rebuild with --features {}", config.provider),
        };
        ensure!(
            available,
            "ONNX Runtime lacks the requested {} provider",
            config.provider
        );
        let root = config.model_dir.join(&self.bundle.directory);
        let family = self.bundle.family.as_str();
        if crate::chatterbox::supports(family) {
            return Ok(Model::Chatterbox(Box::new(
                crate::chatterbox::Engine::load(&root, family, config)?,
            )));
        }
        let file = |key: &str| Some(root.join(key).to_string_lossy().into_owned());
        if self.bundle.task == "stt" {
            if family == "cohere-transcribe-2-nano" {
                return Ok(Model::Nano(Box::new(crate::cohere::Nano::load(
                    &root, config,
                )?)));
            }
            let mut cfg = OfflineRecognizerConfig::default();
            let m = &mut cfg.model_config;
            m.num_threads = config.threads;
            m.provider = Some(config.provider.clone());
            m.tokens = file("tokens.txt");
            match family {
                "whisper" => {
                    let base = self
                        .bundle
                        .directory
                        .trim_start_matches("sherpa-onnx-whisper-");
                    m.tokens = file(&format!("{base}-tokens.txt"));
                    m.whisper.encoder = file(&format!("{base}-encoder.int8.onnx"));
                    m.whisper.decoder = file(&format!("{base}-decoder.int8.onnx"));
                    m.whisper.language = Some(language.into());
                    m.whisper.task = Some("transcribe".into());
                    m.whisper.tail_paddings = -1;
                }
                "dolphin" => m.dolphin.model = file(&self.bundle.model_file),
                "paraformer" => m.paraformer.model = file(&self.bundle.model_file),
                "moonshine" => {
                    m.moonshine.encoder = file("encoder_model.ort");
                    m.moonshine.merged_decoder = file("decoder_model_merged.ort");
                }
                "canary-flash" => {
                    cfg.feat_config.feature_dim = 128;
                    m.canary.encoder = file("encoder.int8.onnx");
                    m.canary.decoder = file("decoder.int8.onnx");
                    m.canary.src_lang = Some(language.to_owned());
                    m.canary.tgt_lang = Some(language.to_owned());
                    m.canary.use_pnc = true;
                }
                "fastconformer" => {
                    m.nemo_ctc.model = file("model.int8.onnx");
                    m.model_type = Some("nemo_ctc".into());
                }
                "omnilingual-300m" => m.omnilingual.model = file("model.int8.onnx"),
                "parakeet" | "zipformer-tiny" => {
                    m.transducer.encoder = file("encoder.int8.onnx");
                    m.transducer.decoder = file("decoder.int8.onnx");
                    m.transducer.joiner = file("joiner.int8.onnx");
                    m.model_type = Some(
                        if family == "parakeet" {
                            "nemo_transducer"
                        } else {
                            "transducer"
                        }
                        .into(),
                    );
                }
                "sensevoice" => {
                    m.sense_voice.model = file("model.int8.onnx");
                    m.sense_voice.use_itn = true;
                }
                "qwen3-asr" => {
                    cfg.feat_config.feature_dim = 128;
                    m.tokens = None;
                    let q = &mut m.qwen3_asr;
                    q.conv_frontend = file("conv_frontend.onnx");
                    q.encoder = file("encoder.int8.onnx");
                    q.decoder = file("decoder.int8.onnx");
                    q.tokenizer = file("tokenizer");
                    q.max_total_len = 512;
                    q.max_new_tokens = 256;
                    q.temperature = 1e-6;
                    q.top_p = 0.8;
                    q.seed = 42;
                }
                _ => bail!("Unsupported recognizer"),
            }
            return Ok(Model::Asr(
                OfflineRecognizer::create(&cfg).context("Recognizer initialization failed")?,
            ));
        }
        let mut cfg = OfflineTtsConfig::default();
        let m = &mut cfg.model;
        m.num_threads = config.threads;
        m.provider = Some(config.provider.clone());
        match family {
            "melo" => {
                m.vits.model = file(&self.bundle.model_file);
                m.vits.tokens = file("tokens.txt");
                m.vits.lexicon = file("lexicon.txt");
                if name == "melo-zh-en" {
                    cfg.rule_fsts = Some(
                        ["phone", "date", "number", "new_heteronym"]
                            .map(|k| root.join(format!("{k}.fst")).to_string_lossy().into_owned())
                            .join(","),
                    );
                }
            }
            "piper" => {
                m.vits.model = file(&self.bundle.model_file);
                m.vits.tokens = file("tokens.txt");
                m.vits.data_dir = file("espeak-ng-data");
            }
            "kitten" => {
                m.kitten.model = file(&self.bundle.model_file);
                m.kitten.voices = file("voices.bin");
                m.kitten.tokens = file("tokens.txt");
                m.kitten.data_dir = file("espeak-ng-data");
            }
            "kokoro" => {
                m.kokoro.model = file(&self.bundle.model_file);
                if name == "kokoro-multi" {
                    m.kokoro.lexicon = Some(format!(
                        "{},{}",
                        root.join("lexicon-us-en.txt").display(),
                        root.join("lexicon-zh.txt").display()
                    ));
                }
                m.kokoro.voices = file("voices.bin");
                m.kokoro.tokens = file("tokens.txt");
                m.kokoro.data_dir = file("espeak-ng-data");
            }
            "pocket-tts-int8" => {
                let p = &mut m.pocket;
                p.lm_flow = file("lm_flow.int8.onnx");
                p.lm_main = file("lm_main.int8.onnx");
                p.encoder = file("encoder.onnx");
                p.decoder = file("decoder.int8.onnx");
                p.text_conditioner = file("text_conditioner.onnx");
                p.vocab_json = file("vocab.json");
                p.token_scores_json = file("token_scores.json");
            }
            "supertonic" => {
                let s = &mut m.supertonic;
                s.duration_predictor = file("duration_predictor.int8.onnx");
                s.text_encoder = file("text_encoder.int8.onnx");
                s.vector_estimator = file("vector_estimator.int8.onnx");
                s.vocoder = file("vocoder.int8.onnx");
                s.tts_json = file("tts.json");
                s.unicode_indexer = file("unicode_indexer.bin");
                s.voice_style = file("voice.bin");
            }
            _ => bail!("Unsupported synthesizer"),
        }
        Ok(Model::Tts(
            OfflineTts::create(&cfg).context("Synthesizer initialization failed")?,
        ))
    }
}

impl Model {
    pub fn transcribe(&mut self, pcm: &[i16], language: &str) -> Result<String> {
        let mut text = Vec::new();
        for chunk in pcm.chunks(16000 * 25) {
            let mut audio: Vec<_> = chunk.iter().map(|&v| v as f32 / 32768.).collect();
            audio.resize(audio.len().max(16000), 0.);
            let asr = match self {
                Self::Nano(nano) => {
                    text.push(nano.transcribe(&audio, language)?);
                    continue;
                }
                Self::Asr(asr) => asr,
                _ => bail!("Expected STT model"),
            };
            let stream = asr.create_stream();
            stream.accept_waveform(16000, &audio);
            asr.decode(&stream);
            text.push(
                stream
                    .get_result()
                    .context("No recognition result")?
                    .text
                    .trim()
                    .trim_start_matches('▁')
                    .to_owned(),
            );
        }
        Ok(text.join(" "))
    }

    pub fn speak(&self, text: &str, settings: &GenerationConfig) -> Result<(Vec<u8>, i32)> {
        let Self::Tts(tts) = self else {
            bail!("Expected TTS model")
        };
        ensure!(
            (0..tts.num_speakers().max(1)).contains(&settings.sid),
            "Unknown speaker ID"
        );
        let result = tts
            .generate_with_config::<fn(&[f32], f32) -> bool>(text, settings, None)
            .context("Speech synthesis failed")?;
        ensure!(!result.samples().is_empty(), "Empty speech");
        let pcm = result
            .samples()
            .iter()
            .flat_map(|v| ((v.clamp(-1., 1.) * 32767.) as i16).to_le_bytes())
            .collect();
        Ok((pcm, result.sample_rate()))
    }
}

pub fn speech_settings(
    config: &Config,
    bundle: &Bundle,
    voice: &str,
    speed: f32,
) -> Result<GenerationConfig, Error> {
    let mut options = GenerationConfig {
        speed,
        ..Default::default()
    };
    if bundle.family != "pocket-tts-int8" {
        if voice != "default" {
            options.sid = voice.parse().map_err(|_| bad("Use a numeric speaker ID"))?;
        }
        return Ok(options);
    }
    if speed != 1.0 {
        return Err(bad("Pocket TTS requires speed=1"));
    }
    let voices = pocket_voices(config, bundle);
    let key = if matches!(voice, "0" | "default") {
        "bria"
    } else {
        voice
    };
    let path = voices
        .get(key)
        .ok_or_else(|| bad("Unknown Pocket TTS voice"))?;
    let invalid = || {
        Error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Pocket voices require at least one second of 24 kHz mono PCM16 WAV".into(),
        )
    };
    let mut wav = hound::WavReader::open(path).map_err(|_| invalid())?;
    let spec = wav.spec();
    if spec.channels != 1
        || spec.sample_format != hound::SampleFormat::Int
        || spec.sample_rate != 24000
        || spec.bits_per_sample != 16
    {
        return Err(invalid());
    }
    let audio: Vec<f32> = wav
        .samples::<i16>()
        .take(240000)
        .map(|s| s.map(|v| v as f32 / 32768.))
        .collect::<Result<_, _>>()
        .map_err(|_| invalid())?;
    if audio.len() < 24000 {
        return Err(invalid());
    }
    options.reference_audio = Some(audio);
    options.reference_sample_rate = 24000;
    Ok(options)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn presets() -> BTreeMap<String, Bundle> {
        serde_json::from_str(include_str!("../../assets/models.json")).unwrap()
    }

    #[test]
    fn catalog_families_and_languages() {
        let models = presets();
        for b in models.values() {
            if matches!(
                b.family.as_str(),
                "piper" | "kokoro" | "kitten" | "melo" | "dolphin" | "paraformer"
            ) {
                assert!(b.model_file.ends_with(".onnx"));
            }
        }
        assert_eq!(
            models["canary-flash"].language_hints,
            ["en", "es", "fr", "de"]
        );
        assert_eq!(models["moonshine-tiny-ja"].language_hints, ["ja"]);
    }

    #[test]
    fn voice_selection_uses_configured_names_only() {
        let mut config = Config::default();
        config
            .pocket_voices
            .insert("narrator".into(), "ref.wav".into());
        let models = presets();
        let pocket = &models["pocket-tts-int8"];
        assert_eq!(
            pocket_voices(&config, pocket)["narrator"],
            PathBuf::from("ref.wav")
        );
        assert!(matches!(
            speech_settings(&config, pocket, "ref.wav", 1.),
            Err(Error(StatusCode::BAD_REQUEST, _))
        ));
        assert!(matches!(
            speech_settings(&config, pocket, "bria", 1.5),
            Err(Error(StatusCode::BAD_REQUEST, _))
        ));
        assert!(speech_settings(&config, &models["piper"], "0", 1.).is_ok());
    }
}

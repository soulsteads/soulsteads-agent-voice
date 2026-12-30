//! Sherpa ONNX models shared with the Python runtime. Each cached model has its own lock.
use crate::Config;
use anyhow::{Context, Result, bail, ensure};
use sherpa_onnx::{
    GenerationConfig, OfflineRecognizer, OfflineRecognizerConfig, OfflineTts, OfflineTtsConfig,
};
use std::{path::Path, sync::Mutex};

pub enum Model {
    Asr(OfflineRecognizer),
    Tts(OfflineTts),
}

pub struct Entry {
    pub task: String,
    pub directory: String,
    pub model: Mutex<Option<Model>>,
}

impl Entry {
    pub fn load(&self, name: &str, config: &Config) -> Result<Model> {
        let root = Path::new(&config.model_dir).join(&self.directory);
        let file = |key: &str| Some(root.join(key).to_string_lossy().into_owned());
        if self.task == "stt" {
            let mut cfg = OfflineRecognizerConfig::default();
            let m = &mut cfg.model_config;
            m.num_threads = config.threads;
            m.provider = Some(config.provider.clone());
            m.tokens = file("tokens.txt");
            match name {
                "whisper-tiny.en" | "whisper-large-v3-turbo" => {
                    let tiny = name == "whisper-tiny.en";
                    let base = if tiny { "tiny.en" } else { "turbo" };
                    m.tokens = file(&format!("{base}-tokens.txt"));
                    m.whisper.encoder = file(&format!("{base}-encoder.int8.onnx"));
                    m.whisper.decoder = file(&format!("{base}-decoder.int8.onnx"));
                    m.whisper.language = Some("en".into());
                    m.whisper.task = Some("transcribe".into());
                    m.whisper.tail_paddings = -1;
                }
                "moonshine-tiny" => {
                    m.moonshine.encoder = file("encoder_model.ort");
                    m.moonshine.merged_decoder = file("decoder_model_merged.ort");
                }
                "parakeet-v3" => {
                    m.transducer.encoder = file("encoder.int8.onnx");
                    m.transducer.decoder = file("decoder.int8.onnx");
                    m.transducer.joiner = file("joiner.int8.onnx");
                    m.model_type = Some("nemo_transducer".into());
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
        match name {
            "piper" => {
                m.vits.model = file("en_US-lessac-medium.onnx");
                m.vits.tokens = file("tokens.txt");
                m.vits.data_dir = file("espeak-ng-data");
            }
            "kitten" => {
                m.kitten.model = file("model.int8.onnx");
                m.kitten.voices = file("voices.bin");
                m.kitten.tokens = file("tokens.txt");
                m.kitten.data_dir = file("espeak-ng-data");
            }
            "kokoro" => {
                m.kokoro.model = file("model.onnx");
                m.kokoro.voices = file("voices.bin");
                m.kokoro.tokens = file("tokens.txt");
                m.kokoro.data_dir = file("espeak-ng-data");
            }
            "supertonic-3" => {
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
    pub fn transcribe(&self, pcm: &[i16], language: &str) -> Result<String> {
        let Self::Asr(asr) = self else {
            bail!("Expected STT model")
        };
        let mut text = Vec::new();
        for chunk in pcm.chunks(16000 * 25) {
            let stream = asr.create_stream();
            if !language.is_empty() {
                stream.set_option("language", language);
            }
            let mut audio: Vec<_> = chunk.iter().map(|&v| v as f32 / 32768.).collect();
            audio.resize(audio.len().max(16000), 0.);
            stream.accept_waveform(16000, &audio);
            asr.decode(&stream);
            text.push(
                stream
                    .get_result()
                    .context("No recognition result")?
                    .text
                    .trim()
                    .to_owned(),
            );
        }
        Ok(text.join(" "))
    }

    pub fn speak(&self, text: &str, sid: i32, speed: f32) -> Result<(Vec<u8>, i32)> {
        let Self::Tts(tts) = self else {
            bail!("Expected TTS model")
        };
        ensure!(
            (0..tts.num_speakers().max(1)).contains(&sid),
            "Unknown speaker ID"
        );
        let settings = GenerationConfig {
            sid,
            speed,
            ..Default::default()
        };
        let result = tts
            .generate_with_config::<fn(&[f32], f32) -> bool>(text, &settings, None)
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

//! Resolve operator-selected decoding policies after the local catalog is built.
//! Only aggregate counts are shared between requests, never tokens or caches.
use crate::{Config, native::Entry};
use anyhow::{Context, Result, ensure};
use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    draft_model: Option<String>,
    draft_tokens: Option<usize>,
    blank_frames: Option<usize>,
    codec_frames: Option<usize>,
    lookup_ngram: Option<usize>,
}

#[derive(Clone)]
pub enum Mode {
    Whisper {
        path: PathBuf,
        tokens: usize,
    },
    Blank {
        frames: usize,
    },
    Codec {
        frames: usize,
    },
    #[cfg(feature = "onnx")]
    SpeechLookup {
        ngram: usize,
        tokens: usize,
    },
    Lookup {
        ngram: usize,
        tokens: usize,
    },
}

#[derive(Default, Clone, Copy)]
struct Totals {
    steps: u64,
    proposed: u64,
    accepted: u64,
    committed: u64,
}

#[derive(Clone)]
pub struct Plan {
    pub mode: Mode,
    totals: Arc<Mutex<Totals>>,
}

impl Plan {
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            totals: Default::default(),
        }
    }
    pub fn record(&self, proposed: usize, accepted: usize, committed: usize) {
        let mut t = self.totals.lock().unwrap();
        t.steps += 1;
        t.proposed += proposed as u64;
        t.accepted += accepted as u64;
        t.committed += committed as u64;
    }
    pub fn draft_width(&self) -> Option<usize> {
        match self.mode {
            Mode::Whisper { tokens, .. } | Mode::Lookup { tokens, .. } => Some(tokens),
            #[cfg(feature = "onnx")]
            Mode::SpeechLookup { tokens, .. } => Some(tokens),
            Mode::Blank { .. } | Mode::Codec { .. } => None,
        }
    }
    pub fn report(&self) -> Value {
        // Do not hold the inference counter lock during filesystem or JSON work.
        let t = *self.totals.lock().unwrap();
        let mut v = match self.mode {
            Mode::Codec { frames } => {
                json!({"method":"codec_continuation","codec_frames":frames, "codec_passes": t.steps})
            }
            #[cfg(feature = "onnx")]
            Mode::SpeechLookup { ngram, tokens } => {
                json!({"method":"speech_lookup","lookup_ngram":ngram,"draft_tokens":tokens})
            }
            Mode::Blank { frames } => json!({"method":"rnnt_blank","blank_frames":frames}),
            Mode::Whisper { tokens, ref path } => {
                json!({"method":"whisper_draft","draft_tokens":tokens,"draft_ready":path.is_file()})
            }
            Mode::Lookup { ngram, tokens } => {
                json!({"method":"whisper_lookup","draft_tokens":tokens,"lookup_ngram":ngram})
            }
        };
        // A codec pass shares one PCM readback, while each latent still
        // needs its own flow LM step, including any discarded tail.
        v["target_passes"] = json!(if matches!(self.mode, Mode::Codec { .. }) {
            t.steps + t.proposed
        } else {
            t.steps
        });
        v["proposed"] = json!(t.proposed);
        v["accepted"] = json!(t.accepted);
        v["committed"] = json!(t.committed);
        v
    }
}

// Find the most recent matching suffix with a continuation. Only the
// current sequence is searched. No model weights or prior users' text.
pub fn lookup<T: PartialEq>(tokens: &[T], ngram: usize, limit: usize) -> &[T] {
    if ngram == 0 || tokens.len() <= ngram || limit == 0 {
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

pub fn configure(config: &Config, models: &mut IndexMap<String, Entry>) -> Result<()> {
    for (id, spec) in &config.gguf {
        if let Some((path, tokens)) = spec.draft_config() {
            models[id].speculation = Some(Plan::new(Mode::Whisper {
                path: path.to_owned(),
                tokens,
            }));
        }
    }
    for (id, s) in &config.speculative {
        let entry = models
            .get(id)
            .with_context(|| format!("Unknown local speculative model {id}"))?;
        ensure!(
            entry.speculation.is_none(),
            "Duplicate draft settings for {id}"
        );
        let family = entry.bundle.family.as_str();
        ensure!(
            s.codec_frames.is_none() || matches!(family, "rust-phonon" | "rust-pocket"),
            "codec_frames requires Phonon or Pocket TTS"
        );
        let mode = match family {
            "rust-phonon" | "rust-pocket" => {
                ensure!(
                    s.draft_model.is_none()
                        && s.draft_tokens.is_none()
                        && s.lookup_ngram.is_none()
                        && s.blank_frames.is_none(),
                    "Flow TTS uses codec_frames only"
                );
                let frames = s.codec_frames.context("Set codec_frames for flow TTS")?;
                ensure!(
                    (2..=4).contains(&frames),
                    "codec_frames must be between 2 and 4"
                );
                Mode::Codec { frames }
            }
            #[cfg(feature = "onnx")]
            "chatterbox" | "chatterbox-turbo" => {
                ensure!(
                    s.draft_model.is_none() && s.blank_frames.is_none(),
                    "Chatterbox uses lookup_ngram and draft_tokens"
                );
                let ngram = s.lookup_ngram.context("Set lookup_ngram for Chatterbox")?;
                let tokens = s.draft_tokens.unwrap_or(3);
                ensure!(
                    (1..=8).contains(&ngram) && (1..=8).contains(&tokens),
                    "lookup_ngram and draft_tokens must be between 1 and 8"
                );
                Mode::SpeechLookup { ngram, tokens }
            }
            "rust-nemotron" => {
                ensure!(
                    s.draft_model.is_none() && s.draft_tokens.is_none() && s.lookup_ngram.is_none(),
                    "Nemotron streaming uses blank_frames only"
                );
                let frames = s
                    .blank_frames
                    .context("Set blank_frames for Nemotron streaming")?;
                ensure!(
                    (2..=crate::nemotron::CHUNK_FRAMES).contains(&frames),
                    "blank_frames must be between 2 and 4"
                );
                Mode::Blank { frames }
            }
            "rust-whisper" => {
                ensure!(
                    s.blank_frames.is_none(),
                    "Whisper does not support blank_frames"
                );
                let tokens = s.draft_tokens.unwrap_or(4);
                ensure!(
                    (1..=8).contains(&tokens),
                    "draft_tokens must be between 1 and 8"
                );
                if let Some(ngram) = s.lookup_ngram {
                    ensure!(
                        s.draft_model.is_none() && (1..=8).contains(&ngram),
                        "Set lookup_ngram between 1 and 8 without a draft_model"
                    );
                    Mode::Lookup { ngram, tokens }
                } else {
                    let name = s
                        .draft_model
                        .as_ref()
                        .context("Set draft_model for Whisper")?;
                    let other = models.get(name).context("Unknown Whisper draft model")?;
                    ensure!(
                        id != name && other.bundle.family == "rust-whisper",
                        "Use a different local Whisper model as the draft"
                    );
                    let weights =
                        |e: &Entry| e.weights(&config.model_dir.join(&e.bundle.directory));
                    let path = weights(other)?;
                    let target = weights(entry)?;
                    // Allow the library to start before the user installs the pair.
                    if target.is_file() && path.is_file() {
                        crate::whisper::check_draft(&target, &path)?;
                    }
                    Mode::Whisper { path, tokens }
                }
            }
            _ => anyhow::bail!("No native speculative decoder for {id}"),
        };
        models[id].speculation = Some(Plan::new(mode));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{Config, Service};
    #[cfg(not(feature = "onnx"))]
    #[test]
    fn example_reports_independent_live_counts_without_weights() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cfg: Config = toml::from_str(include_str!("../../examples/speculative.toml"))?;
        cfg.model_dir = dir.path().into();
        let app = Service::new(cfg)?;
        let id = "whisper-tiny.en-gguf-q80";
        let plan = app.models[id].speculation.clone().unwrap();
        plan.record(3, 2, 3);
        let report = crate::hardware::inventory(&app, false);
        let models = &report["speculative"];
        assert_eq!(models[id]["method"], "whisper_lookup");
        assert_eq!(models[id]["accepted"], 2);
        assert_eq!(models[id]["target_passes"], 1);
        assert_eq!(models["whisper-tiny.en"]["draft_ready"], false);
        assert_eq!(
            models["nemotron-3.5-asr-streaming-0.6b"]["target_passes"],
            0
        );
        Ok(())
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn speech_lookup_is_restricted_to_supported_models() {
        let load = |id: &str, settings: &str| {
            let cfg: Config = toml::from_str(&format!("[speculative.{id}]\n{settings}")).unwrap();
            Service::new(cfg)
        };
        for id in ["chatterbox", "chatterbox-turbo"] {
            assert!(load(id, "lookup_ngram=2\ndraft_tokens=3").is_ok());
            for invalid in [
                "lookup_ngram=9",
                "lookup_ngram=0",
                "draft_tokens=2",
                "lookup_ngram=1\ndraft_tokens=0",
                "lookup_ngram=1\ncodec_frames=2",
                "lookup_ngram=1\ndraft_model='chatterbox'",
            ] {
                assert!(load(id, invalid).is_err());
            }
        }
        assert!(load("piper", "lookup_ngram=2").is_err());
    }

    #[test]
    fn validate_policies_before_loading_weights() {
        let p = if cfg!(feature = "onnx") { "rust-" } else { "" };
        let test = |id: &str, settings: &str| {
            let cfg: Config =
                toml::from_str(&format!("[speculative.\"{p}{id}\"]\n{settings}")).unwrap();
            Service::new(cfg)
        };
        let n = "nemotron-3.5-asr-streaming-0.6b";
        assert!(test(n, "blank_frames=4").is_ok());
        assert!(test(n, "blank_frames=4\ncodec_frames=2").is_err());
        for id in ["phonon-31m-en", "pocket-tts"] {
            assert!(test(id, "codec_frames=4").is_ok());
            assert!(test(id, "codec_frames=1").is_err());
            assert!(test(id, "codec_frames=5").is_err());
            assert!(test(id, "codec_frames=3\nlookup_ngram=2").is_err());
        }
        assert!(test(n, "blank_frames=5").is_err());
        assert!(test(n, "draft_tokens=3").is_err());
        assert!(test("whisper-large-v3-turbo", "lookup_ngram=2").is_ok());
        assert!(test("whisper-base", "lookup_ngram=0").is_err());
        assert!(test("whisper-base", "lookup_ngram=2\ndraft_model='whisper-tiny'").is_err());
        assert!(test("piper", "blank_frames=3").is_err());
        assert!(test("whisper-tiny", &format!("draft_model='{p}whisper-tiny'")).is_err());
        assert!(test("whisper-base", &format!("draft_model='{p}whisper-tiny'")).is_ok());
        assert!(
            test(
                "whisper-base",
                &format!("draft_model='{p}whisper-tiny'\ndraft_tokens=0")
            )
            .is_err()
        );
    }
}

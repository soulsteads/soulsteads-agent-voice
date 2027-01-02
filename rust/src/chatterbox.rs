//! English Chatterbox and Chatterbox Turbo, using the four exported ONNX
//! graphs. Only reference conditioning survives between synthesis requests.
use crate::{
    Bundle, Config, Error, bad, onnx,
    speculative::{Mode, Plan, lookup},
};
use anyhow::{Context, Result, ensure};
use ort::{
    session::Session,
    value::{DynValue, Tensor},
};
use std::path::Path;
use tokenizers::Tokenizer;

const START: i64 = 6561;
const STOP: i64 = 6562;
const WIDTH: usize = 1024;
const RATE: usize = 24000;
const MAX_TOKENS: usize = 900;

pub fn supports(family: &str) -> bool {
    matches!(family, "chatterbox" | "chatterbox-turbo")
}

pub fn reference(config: &Config, bundle: &Bundle, name: &str) -> Result<Vec<f32>, Error> {
    let default = config
        .model_dir
        .join(&bundle.directory)
        .join("default_voice.wav");
    let path = match config.chatterbox_voices.get(name) {
        Some(path) => path,
        None if name == "default" => &default,
        None => return Err(bad("Unknown Chatterbox voice")),
    };
    let samples = read_voice(path).map_err(|_| {
        Error(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "Chatterbox requires at least one second of mono 24 kHz PCM16 or float32 WAV".into(),
        )
    })?;
    // Match Resemble AI's Turbo conditioning requirement. Shorter clips
    // can yield repeated or unintelligible speech even when encoding succeeds.
    if bundle.family == "chatterbox-turbo" && samples.len() <= 5 * RATE {
        return Err(Error(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "Chatterbox Turbo requires a voice recording longer than five seconds".into(),
        ));
    }
    Ok(samples)
}

fn read_voice(path: &Path) -> Result<Vec<f32>> {
    use hound::SampleFormat;
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    ensure!(
        spec.channels == 1 && spec.sample_rate == RATE as u32,
        "Unsupported reference format"
    );
    let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .take(10 * RATE)
            .map(|v| v.map(|s| f32::from(s) / 32768.))
            .collect::<Result<_, _>>()?,
        (SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .take(10 * RATE)
            .collect::<Result<_, _>>()?,
        _ => anyhow::bail!("Unsupported reference encoding"),
    };
    ensure!(
        samples.len() >= RATE
            && samples.iter().all(|s| s.is_finite())
            && samples.iter().any(|s| s.abs() > 0.0001),
        "Invalid reference audio"
    );
    Ok(samples)
}

struct Voice {
    source: Vec<f32>,
    prefix: Vec<f32>,
    tokens: Vec<i64>,
    speaker: DynValue,
    features: DynValue,
}

impl Voice {
    fn encode(encoder: &mut Session, samples: &[f32]) -> Result<Self> {
        let mut out = encoder.run(ort::inputs![
            "audio_values" => Tensor::from_array(([1, samples.len()], samples.to_vec()))?
        ])?;
        let (_, prefix) = out
            .get("audio_features")
            .context("Missing audio features")?
            .try_extract_tensor::<f32>()?;
        ensure!(
            !prefix.is_empty() && prefix.len().is_multiple_of(WIDTH),
            "Invalid reference embeddings"
        );
        let (_, tokens) = out
            .get("audio_tokens")
            .context("Missing reference tokens")?
            .try_extract_tensor::<i64>()?;
        Ok(Self {
            source: samples.to_vec(),
            prefix: prefix.to_vec(),
            tokens: tokens.to_vec(),
            speaker: out
                .remove("speaker_embeddings")
                .context("Missing speaker embedding")?,
            features: out
                .remove("speaker_features")
                .context("Missing speaker features")?,
        })
    }
}

pub struct Engine {
    encoder: Session,
    embed: Session,
    language: Session,
    decoder: Session,
    tokenizer: Tokenizer,
    turbo: bool,
    voice: Option<Voice>,
}

impl Engine {
    pub fn load(root: &Path, family: &str, config: &Config) -> Result<Self> {
        let load = |file: &str| {
            onnx::session(&root.join(file), config)
                .with_context(|| format!("Unable to load Chatterbox {file}"))
        };
        let tokenizer = Tokenizer::from_file(root.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("Chatterbox tokenizer: {e}"))?;
        Ok(Self {
            tokenizer,
            turbo: family == "chatterbox-turbo",
            encoder: load("speech_encoder.onnx")?,
            embed: load("embed_tokens.onnx")?,
            language: load("language_model_q4.onnx")?,
            decoder: load("conditional_decoder.onnx")?,
            voice: None,
        })
    }

    pub fn synthesize(
        &mut self,
        text: &str,
        samples: &[f32],
        spec: Option<&Plan>,
        cancelled: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        if self.voice.as_ref().is_none_or(|v| v.source != samples) {
            self.voice = Some(Voice::encode(&mut self.encoder, samples)?);
        }
        let voice = self.voice.as_ref().context("Missing voice")?;

        let mut draft = SpeechDraft::new(spec)?;
        for chunk in chunks(text) {
            let encoded = self
                .tokenizer
                .encode(chunk, true)
                .map_err(|e| anyhow::anyhow!("Chatterbox tokenization: {e}"))?;
            let ids: Vec<i64> = encoded.get_ids().iter().map(|&v| i64::from(v)).collect();
            ensure!(
                !ids.is_empty() && ids.len() <= 256,
                "Chatterbox text chunk exceeds token limit"
            );
            let generated = generate(
                &mut self.embed,
                &mut self.language,
                self.turbo,
                ids,
                &voice.prefix,
                &mut draft,
                cancelled,
            )?;
            ensure!(!cancelled(), "Speech cancelled");
            let mut tokens = voice.tokens.clone();
            tokens.extend(generated);
            if self.turbo {
                tokens.extend([4299; 3]); // trailing silence required by the Turbo vocoder
            }
            let out = self.decoder.run(ort::inputs![
                "speech_tokens" => Tensor::from_array(([1, tokens.len()], tokens))?,
                "speaker_embeddings" => &voice.speaker,
                "speaker_features" => &voice.features,
            ])?;
            let (_, wav) = out
                .get("waveform")
                .context("Missing waveform")?
                .try_extract_tensor::<f32>()?;
            ensure!(
                !wav.is_empty() && wav.iter().all(|v| v.is_finite()),
                "Invalid Chatterbox waveform"
            );
            emit(wav.to_vec())?;
        }
        Ok(())
    }
}

// Keep prompt lengths bounded and prefer sentence breaks, then whole words.
fn chunks(mut text: &str) -> Vec<&str> {
    let mut result = Vec::new();
    text = text.trim();
    while text.len() > 180 {
        let head = &text[..text.floor_char_boundary(180)];
        let end = head
            .rfind(['.', '!', '?'])
            .map(|i| i + 1)
            .or_else(|| head.rfind(char::is_whitespace))
            .unwrap_or(head.len());
        result.push(text[..end].trim());
        text = text[end..].trim_start();
    }
    if !text.is_empty() {
        result.push(text);
    }
    result
}

fn next_token(scores: &[f32], seen: &[bool]) -> Result<i64> {
    // Apply the checkpoint's repetition penalty once per previously seen ID.
    let mut best = None;
    for (id, (&score, &repeat)) in scores.iter().zip(seen).enumerate() {
        let value = if !repeat {
            score
        } else if score < 0. {
            score * 1.2
        } else {
            score / 1.2
        };
        if value.is_finite() && best.is_none_or(|(_, v)| value > v) {
            best = Some((id as i64, value));
        }
    }
    Ok(best.context("No valid speech logits")?.0)
}

// Limit prompt lookup to this request. A chunk can borrow a continuation
// from the last chunk, but the target starts with fresh KV and penalties.
struct SpeechDraft<'a> {
    plan: Option<&'a Plan>,
    history: Vec<i64>,
    ngram: usize,
    limit: usize,
}

impl<'a> SpeechDraft<'a> {
    fn new(plan: Option<&'a Plan>) -> Result<Self> {
        let (ngram, limit) = match plan.map(|p| &p.mode) {
            Some(Mode::SpeechLookup { ngram, tokens }) => (*ngram, *tokens),
            None => (0, 0),
            _ => anyhow::bail!("Expected Chatterbox token lookup"),
        };
        Ok(Self {
            plan,
            history: Vec::new(),
            ngram,
            limit,
        })
    }

    fn propose(&self, step: usize) -> &[i64] {
        if step < self.ngram {
            return &[];
        }
        lookup(
            &self.history,
            self.ngram,
            self.limit.min(MAX_TOKENS - step - 1),
        )
    }
}

// Original's embedding graph uses the input length to distinguish
// text prefill from speech. Embed speech IDs individually at their true
// positions, then verify the entire block in one language-model call.
fn embed_step(
    embed: &mut Session,
    turbo: bool,
    ids: &[i64],
    step: usize,
    values: &mut Vec<f32>,
) -> Result<()> {
    let n = ids.len();
    let mut inputs = ort::inputs!["input_ids" => Tensor::from_array(([1,n], ids.to_vec()))?];
    if !turbo {
        let positions = if step == 0 {
            ids.iter()
                .enumerate()
                .map(|(i, &id)| if id >= START { 0 } else { i as i64 - 1 })
                .collect()
        } else {
            vec![step as i64]
        };
        inputs.push((
            "position_ids".into(),
            Tensor::from_array(([1, n], positions))?.into(),
        ));
        inputs.push((
            "exaggeration".into(),
            Tensor::from_array(([1], vec![0.5_f32]))?.into(),
        ));
    }
    let embedded = embed.run(inputs)?;
    let (_, embeddings) = embedded
        .get("inputs_embeds")
        .context("Missing token embeddings")?
        .try_extract_tensor::<f32>()?;
    ensure!(embeddings.len() == n * WIDTH, "Invalid token embeddings");
    values.extend_from_slice(embeddings);
    Ok(())
}

// The ONNX present tensors are [batch, heads, time, width]. A flat
// truncation would leave rejected positions at the end of every head.
fn keep_prefix(value: DynValue, total: usize, keep: usize) -> Result<DynValue> {
    if keep == total {
        return Ok(value);
    }
    let (dims, data) = value.try_extract_tensor::<f32>()?;
    ensure!(
        keep < total && dims[..] == [1, 16, total as i64, 64],
        "Unexpected Chatterbox KV shape"
    );
    let mut out = Vec::with_capacity(16 * keep * 64);
    for head in data.chunks_exact(total * 64) {
        out.extend_from_slice(&head[..keep * 64]);
    }
    Ok(Tensor::from_array(([1, 16, keep, 64], out))?.into_dyn())
}

// Update the repetition penalty after each accepted token, including
// inside a block. The correction or bonus is input to the next pass.
fn verify(
    logits: &[f32],
    proposed: &[i64],
    seen: &mut [bool],
    generated: &mut Vec<i64>,
) -> Result<(usize, bool)> {
    let rows = proposed.len() + 1;
    let start = logits
        .len()
        .checked_sub(rows * seen.len())
        .context("Missing Chatterbox verification rows")?;
    for (i, row) in logits[start..].chunks_exact(seen.len()).enumerate() {
        let token = next_token(row, seen)?;
        if token == STOP {
            return Ok((i, true));
        }
        seen[token as usize] = true;
        generated.push(token);
        if proposed.get(i) != Some(&token) {
            return Ok((i, false));
        }
    }
    unreachable!("last row always ends verification")
}

fn generate(
    embed: &mut Session,
    language: &mut Session,
    turbo: bool,
    ids: Vec<i64>,
    prefix: &[f32],
    draft: &mut SpeechDraft<'_>,
    cancelled: &dyn Fn() -> bool,
) -> Result<Vec<i64>> {
    let mut cache = Vec::new();
    for layer in 0..if turbo { 24 } else { 30 } {
        for kind in ["key", "value"] {
            let empty = Tensor::from_array(([1, 16, 0, 64], Vec::<f32>::new()))?;
            cache.push((
                format!("past_key_values.{layer}.{kind}"),
                format!("present.{layer}.{kind}"),
                empty.into_dyn(),
            ));
        }
    }
    let mut seen = vec![false; if turbo { 6563 } else { 8194 }];
    seen[START as usize] = true;
    let mut generated = Vec::new();
    let mut offset = 0;
    while generated.len() < MAX_TOKENS {
        ensure!(!cancelled(), "Speech cancelled");
        let step = generated.len();
        let proposed = draft.propose(step);
        let count = proposed.len();
        let mut values = Vec::new();
        if step == 0 {
            values.extend_from_slice(prefix);
            embed_step(embed, turbo, &ids, 0, &mut values)?;
        } else {
            values.reserve((1 + count) * WIDTH);
            for (i, token) in generated[step - 1..].iter().chain(proposed).enumerate() {
                embed_step(
                    embed,
                    turbo,
                    std::slice::from_ref(token),
                    step + i,
                    &mut values,
                )?;
            }
        }
        let seq = values.len() / WIDTH;
        let total = offset + seq;
        let mut inputs = ort::inputs![
            "inputs_embeds" => Tensor::from_array(([1,seq,WIDTH], values))?,
            "attention_mask" => Tensor::from_array(([1,total],vec![1_i64;total]))?,
        ];
        if turbo {
            let positions: Vec<_> = (offset as i64..total as i64).collect();
            inputs.push((
                "position_ids".into(),
                Tensor::from_array(([1, seq], positions))?.into(),
            ));
        }
        for (name, _, value) in &cache {
            inputs.push((name.as_str().into(), value.into()));
        }
        let mut out = language.run(inputs)?;
        let (shape, logits) = out
            .get("logits")
            .context("Missing speech logits")?
            .try_extract_tensor::<f32>()?;
        ensure!(
            shape.last() == Some(&(seen.len() as i64)) && logits.len() >= seen.len(),
            "Invalid speech logits"
        );
        let (accepted, done) = verify(logits, proposed, &mut seen, &mut generated)?;
        if let Some(plan) = draft.plan {
            plan.record(count, accepted, generated.len() - step);
            draft.history.extend_from_slice(&generated[step..]);
        }
        if done {
            ensure!(!generated.is_empty(), "No Chatterbox speech tokens");
            if draft.plan.is_some() {
                draft.history.clone_from(&generated);
            }
            return Ok(generated);
        }
        offset = total - (count - accepted);
        for (_, name, value) in &mut cache {
            let present = out
                .remove(name.as_str())
                .context("Missing Chatterbox decoder state")?;
            *value = keep_prefix(present, total, offset)?;
        }
    }
    anyhow::bail!("Chatterbox generation exceeded its token budget")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_penalizes_repeats_and_discards_untrusted_rows() -> Result<()> {
        let mut seen = [false; 3];
        let mut generated = Vec::new();
        let logits = [0., 1., 0., 0., 1., 0.9, 5., 0., 0.];
        assert_eq!(
            verify(&logits, &[1, 1], &mut seen, &mut generated)?,
            (1, false)
        );
        assert_eq!(generated, [1, 2]);
        assert_eq!(seen, [false, true, true]);
        assert!(verify(&logits[..3], &[1], &mut seen, &mut generated).is_err());
        Ok(())
    }

    #[test]
    fn speech_lookup_is_local_and_leaves_room_for_correction() -> Result<()> {
        let plan = Plan::new(Mode::SpeechLookup {
            ngram: 2,
            tokens: 4,
        });
        let mut d = SpeechDraft::new(Some(&plan))?;
        d.history = vec![1, 2, 3, 4, 5, 6, 1, 2];
        assert!(d.propose(1).is_empty());
        assert_eq!(d.propose(2), [3, 4, 5, 6]);
        assert_eq!(d.propose(MAX_TOKENS - 2), [3]);
        assert!(d.propose(MAX_TOKENS - 1).is_empty());
        assert!(SpeechDraft::new(Some(&plan))?.propose(2).is_empty());
        Ok(())
    }

    #[test]
    fn verification_stops_before_vocoder_eos() -> Result<()> {
        let width = STOP as usize + 1;
        let mut logits = vec![-1.; width * 3];
        logits[3] = 10.;
        logits[width + STOP as usize] = 20.;
        logits[2 * width + 1] = 3.;
        let mut tokens = vec![];
        assert_eq!(
            verify(&logits, &[3, 1], &mut vec![false; width], &mut tokens)?,
            (1, true)
        );
        assert_eq!(tokens, [3]);
        Ok(())
    }

    // Repeated chunks exercise a fully matching draft. Force one incorrect
    // continuation to also exercise rollback of each layer's attention heads.
    fn compare_speech_tokens(name: &str) -> Result<()> {
        let mut cfg = Config::default();
        if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
            cfg.model_dir = dir.into();
        }
        cfg.speculative.insert(
            name.into(),
            toml::from_str("lookup_ngram=2\ndraft_tokens=3")?,
        );
        let app = crate::Service::new(cfg)?;
        let entry = &app.models[name];
        let crate::native::Model::Onnx(onnx::Model::Chatterbox(mut model)) =
            entry.load(name, &app.config, "en")?
        else {
            unreachable!()
        };
        let samples = reference(&app.config, &entry.bundle, "default")?;
        let voice = Voice::encode(&mut model.encoder, &samples)?;
        let ids = model
            .tokenizer
            .encode("The sky is blue.", true)
            .unwrap()
            .get_ids()
            .iter()
            .copied()
            .map(i64::from)
            .collect::<Vec<_>>();
        let mut run = |draft: &mut SpeechDraft<'_>| {
            let start = std::time::Instant::now();
            let tokens = generate(
                &mut model.embed,
                &mut model.language,
                model.turbo,
                ids.clone(),
                &voice.prefix,
                draft,
                &|| false,
            )?;
            eprintln!("{name}: {} tokens in {:?}", tokens.len(), start.elapsed());
            Ok::<_, anyhow::Error>(tokens)
        };
        let expected = run(&mut SpeechDraft::new(None)?)?;
        assert!(expected.len() > 8);
        let mut draft = SpeechDraft::new(entry.speculation.as_ref())?;
        draft.history = expected.clone();
        draft.history[3] = (expected[3] + 1) % START;
        let actual = run(&mut draft)?;
        let counts = entry.speculation.as_ref().unwrap().report();
        eprintln!("{counts}");
        assert_eq!(actual, expected);
        assert!(counts["accepted"].as_u64().unwrap() > 0);
        assert!(counts["proposed"].as_u64() > counts["accepted"].as_u64());
        assert!(counts["target_passes"].as_u64().unwrap() < expected.len() as u64);
        Ok(())
    }

    #[test]
    #[ignore = "requires installed Chatterbox Original"]
    fn speculative_speech_original() -> Result<()> {
        compare_speech_tokens("chatterbox")
    }

    #[test]
    #[ignore = "requires installed Chatterbox Turbo"]
    fn speculative_speech_turbo() -> Result<()> {
        compare_speech_tokens("chatterbox-turbo")
    }

    #[test]
    fn chunks_prefer_sentences_and_preserve_utf8() {
        let long = "文".repeat(130);
        let prompt = format!("  Ready?  Next word {long}");
        let parts = chunks(&prompt);
        assert_eq!(parts[..2], ["Ready?", "Next word"]);
        assert_eq!(parts[2..].concat(), long);
        assert!(parts.iter().all(|p| !p.is_empty() && p.len() <= 180));
        assert!(chunks("  ").is_empty());
    }

    #[test]
    fn penalizes_positive_and_negative_repeated_logits() -> Result<()> {
        let seen = [true, false];
        assert_eq!(next_token(&[1., 0.9], &seen)?, 1);
        assert_eq!(next_token(&[-1., -1.1], &seen)?, 1);
        assert_eq!(next_token(&[1., 0.5], &seen)?, 0);
        assert!(next_token(&[f32::NAN, f32::NEG_INFINITY], &seen).is_err());
        Ok(())
    }

    #[test]
    fn reference_is_named_bounded_and_validated() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("sample.wav");
        let config = Config {
            model_dir: dir.path().into(),
            chatterbox_voices: std::collections::BTreeMap::from([("example".into(), path.clone())]),
            ..Default::default()
        };
        let catalog = crate::native::catalog()?;
        let bundle = &catalog["chatterbox"];
        let turbo = &catalog["chatterbox-turbo"];
        let write = |sample, count, rate| {
            std::fs::write(
                &path,
                crate::audio::wav(&vec![sample; count], rate).unwrap(),
            )
        };
        write(4000, 11 * RATE, 24000)?;
        assert_eq!(reference(&config, bundle, "example")?.len(), 10 * RATE);
        assert!(reference(&config, bundle, path.to_str().unwrap()).is_err());
        write(4000, 5 * RATE, 24000)?;
        assert!(reference(&config, bundle, "example").is_ok());
        assert!(reference(&config, turbo, "example").is_err());
        write(4000, 5 * RATE + 1, 24000)?;
        assert!(reference(&config, turbo, "example").is_ok());
        write(4000, RATE - 1, 24000)?;
        assert!(read_voice(&path).is_err());
        write(4000, RATE, 16000)?;
        assert!(read_voice(&path).is_err());
        write(0, RATE, 24000)?;
        assert!(read_voice(&path).is_err());
        Ok(())
    }
}

//! Greedy CTC transcription for Meta's English Wav2Vec2 Base 960h.
use crate::timeline::Timeline;
use anyhow::{Result, ensure};
use candle_core::DType;
use ffai_mercury::asr::wav2vec2::{Config, Wav2Vec2Ctc};
use std::{collections::HashMap, fs, ops::Range, path::Path};

// The seven convolutional layers have a 400-sample receptive field and
// advance by 320 samples. Partition the output frames, including a possible
// short tail, before expanding the input regions for transformer context.
fn windows(samples: usize) -> impl Iterator<Item = (Range<usize>, Range<usize>)> {
    const STRIDE: usize = 320;
    const CHUNK: usize = 16 * 16_000 / STRIDE;
    const CONTEXT: usize = 2 * 16_000;
    let frames = Config::base_960h().output_frames(samples);
    (0..frames).step_by(CHUNK).map(move |start| {
        let end = (start + CHUNK).min(frames);
        let left = (start * STRIDE).saturating_sub(CONTEXT);
        let right = (end * STRIDE + CONTEXT).min(samples);
        let first = start - left / STRIDE;
        (left..right, first..first + (end - start))
    })
}

pub struct Engine {
    model: Wav2Vec2Ctc,
    tokens: Vec<String>,
}

impl Engine {
    pub fn load(dir: &Path, device: crate::accelerator::CandleDevice) -> Result<Self> {
        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
        let cfg = Config::base_960h();
        ensure!(
            config["model_type"] == "wav2vec2"
                && config["vocab_size"] == cfg.vocab
                && config["num_hidden_layers"] == cfg.layers
                && config["hidden_size"] == cfg.hidden
                && config["pad_token_id"] == 0,
            "Expected Wav2Vec2 Base 960h"
        );
        let vocab: HashMap<String, usize> =
            serde_json::from_slice(&fs::read(dir.join("vocab.json"))?)?;
        ensure!(
            vocab.len() == cfg.vocab && vocab.get("<pad>") == Some(&0),
            "Invalid CTC vocabulary"
        );
        let mut tokens = vec![String::new(); cfg.vocab];
        for (symbol, id) in vocab {
            ensure!(
                id < tokens.len() && !symbol.is_empty() && tokens[id].is_empty(),
                "Invalid CTC token"
            );
            tokens[id] = symbol;
        }
        let device = device.open()?;
        let weights = candle_nn::VarBuilder::from_buffered_safetensors(
            fs::read(dir.join("model.safetensors"))?,
            DType::F32,
            &device,
        )?;
        Ok(Self {
            model: Wav2Vec2Ctc::load(cfg, weights, device)?,
            tokens,
        })
    }

    pub fn transcribe(&self, pcm: &[i16]) -> Result<String> {
        Ok(self.timed(pcm)?.text().to_owned())
    }

    pub fn timed(&self, pcm: &[i16]) -> Result<Timeline> {
        // Overlap the acoustic context, then retain only the center of each
        // window. Carry the CTC previous label across windows for repeats.
        let mut text = Timeline::default();
        let mut previous = 0;
        for (samples, frames) in windows(pcm.len()) {
            let offset = samples.start + frames.start * 320;
            let input = normalize(&pcm[samples]);
            let logits = self.model.logits(&input)?;
            let ids = logits.argmax(1)?.to_vec1::<u32>()?;
            let center = ids
                .get(frames)
                .ok_or_else(|| anyhow::anyhow!("Short CTC output"))?;
            append(&mut text, &mut previous, &self.tokens, center, offset)?;
        }
        Ok(text)
    }
}

fn normalize(pcm: &[i16]) -> Vec<f32> {
    let mut x: Vec<f32> = pcm.iter().map(|&s| s as f32 / 32768.).collect();
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / x.len() as f32;
    let inv = (var + 1e-7).sqrt().recip();
    for v in &mut x {
        *v = (*v - mean) * inv;
    }
    x
}

fn append(
    text: &mut Timeline,
    previous: &mut u32,
    tokens: &[String],
    ids: &[u32],
    offset: usize,
) -> Result<()> {
    for (i, &id) in ids.iter().enumerate() {
        let start = offset + i * 320;
        if id != 0 && id != *previous {
            let token = tokens
                .get(id as usize)
                .ok_or_else(|| anyhow::anyhow!("Invalid CTC output"))?;
            match token.as_str() {
                "|" => text.emit(" ", start, start + 320),
                "<s>" | "</s>" | "<unk>" => {}
                other => text.emit(other, start, start + 320),
            }
        }
        if id != 0 && id == *previous && !tokens[id as usize].starts_with('<') {
            text.extend(start + 320);
        }
        *previous = id;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn windows_cover_each_frame_once() {
        let cfg = Config::base_960h();
        for len in [
            0, 399, 400, 719, 720, 256000, 256001, 256079, 256080, 256400, 514000, 9_600_000,
        ] {
            let mut next = 0;
            for (samples, frames) in windows(len) {
                assert_eq!(samples.start % 320, 0);
                assert!(samples.end <= len && samples.len() <= 20 * 16000);
                assert!(frames.end <= cfg.output_frames(samples.len()));
                assert_eq!(samples.start / 320 + frames.start, next);
                next += frames.len();
            }
            assert_eq!(next, cfg.output_frames(len));
        }
    }

    #[test]
    fn ctc_blank_separates_repeated_letters_across_windows() -> Result<()> {
        let tokens = ["<pad>", "L", "|", "A", "<unk>"].map(String::from);
        let mut text = Timeline::default();
        let mut last = 0;
        append(&mut text, &mut last, &tokens, &[3, 1, 1], 0)?;
        append(&mut text, &mut last, &tokens, &[1, 0, 1, 2, 2, 3, 4], 960)?;
        assert_eq!(text.text(), "ALL A");
        let result = text.verbose(3200, "en", true, true);
        assert_eq!(result["words"][0]["end"], 0.12);
        assert_eq!(result["words"][1]["start"], 0.16);
        assert!(append(&mut text, &mut last, &tokens, &[55], 0).is_err());
        assert_eq!(normalize(&[100; 400]), vec![0.; 400]);
        Ok(())
    }
}

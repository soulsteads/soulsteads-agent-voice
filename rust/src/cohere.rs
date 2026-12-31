//! Cohere Transcribe 2 Nano uses a grouped-query decoder cache distinct from v1.
use anyhow::{Context, Result};
use ort::{session::Session, value::Tensor};
use rustfft::{FftPlanner, num_complex::Complex};
use std::{collections::HashMap, path::Path};

pub const LANGUAGES: &str = "ar de el en es fr it ja ko nl pl pt vi zh auto";

fn features(audio: &[f32]) -> Result<Tensor<f32>> {
    // Slaney triangular filters, linear below 1 kHz and logarithmic above.
    let scale = 6.4_f64.ln() / 27.;
    let edges: Vec<f64> = (0..130)
        .map(|i| {
            let mel = i as f64 * (15. + 8_f64.ln() / scale) / 129.;
            if mel < 15. {
                mel * 1000. / 15.
            } else {
                1000. * ((mel - 15.) * scale).exp()
            }
        })
        .collect();
    let filters: Vec<Vec<(usize, f64)>> = edges
        .windows(3)
        .map(|e| {
            (0..=256)
                .filter_map(|i| {
                    let f = i as f64 * 16000. / 512.;
                    let weight = ((f - e[0]) / (e[1] - e[0])).min((e[2] - f) / (e[2] - e[1])) * 2.
                        / (e[2] - e[0]);
                    (weight > 0.).then_some((i, weight))
                })
                .collect()
        })
        .collect();
    let window: Vec<_> = (0..400)
        .map(|n| 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / 399.).cos())
        .collect();
    let mut signal = vec![0.; audio.len() + 400];
    for (i, &v) in audio.iter().enumerate() {
        signal[i + 200] = if i == 0 { v } else { v - 0.97 * audio[i - 1] };
    }
    let fft = FftPlanner::<f64>::new().plan_fft_forward(512);
    let frames = 1 + audio.len() / 160;
    let mut mel = vec![0_f64; 128 * frames];
    let mut bins = vec![Complex::default(); 512];
    let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
    for (t, frame) in signal.windows(400).step_by(160).enumerate() {
        bins.fill(Complex::default());
        for i in 0..400 {
            bins[i].re = frame[i] as f64 * window[i];
        }
        fft.process_with_scratch(&mut bins, &mut scratch);
        for (b, filter) in filters.iter().enumerate() {
            let energy = filter
                .iter()
                .map(|&(k, w)| bins[k].norm_sqr() * w)
                .sum::<f64>();
            mel[b * frames + t] = (energy + 2_f64.powi(-24)).ln();
        }
    }
    for row in mel.chunks_mut(frames) {
        let mean = row.iter().sum::<f64>() / frames as f64;
        let sd = (row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (frames - 1).max(1) as f64)
            .sqrt();
        for v in row {
            *v = (*v - mean) / (sd + 1e-5);
        }
    }
    Ok(Tensor::from_array((
        [1, 128, frames],
        mel.into_iter().map(|v| v as f32).collect::<Vec<_>>(),
    ))?)
}

pub struct Nano {
    encoder: Session,
    decoder: Session,
    pieces: HashMap<i64, String>,
}
impl Nano {
    pub fn load(root: &Path, config: &crate::Config) -> Result<Self> {
        let env = ort::init().build()?;
        let load = |name: &str| -> Result<Session> {
            let mut b = Session::builder(&env)?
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
            Ok(b.commit_from_file(root.join(format!("cohere-{name}.int8.onnx")))?)
        };
        let mut pieces = HashMap::new();
        for line in std::fs::read_to_string(root.join("tokens.txt"))?.lines() {
            let (piece, id) = line.rsplit_once(' ').context("Invalid token table")?;
            pieces.insert(id.parse()?, piece.to_owned());
        }
        Ok(Self {
            encoder: load("encoder")?,
            decoder: load("decoder")?,
            pieces,
        })
    }

    pub fn transcribe(&mut self, audio: &[f32], language: &str) -> Result<String> {
        let lang = if matches!(language, "" | "auto") {
            "unklang"
        } else {
            language
        };
        let prefix = [
            "▁",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|verbatim|>",
            &format!("<|{lang}|>"),
        ];
        let mut tokens = prefix
            .iter()
            .map(|s| {
                self.pieces
                    .iter()
                    .find(|(_, v)| v == s)
                    .map(|(&id, _)| id)
                    .context("Missing Cohere prefix")
            })
            .collect::<Result<Vec<i64>>>()?;
        let cross = self.encoder.run(ort::inputs!["mel"=>features(audio)?])?;
        let empty = || Tensor::from_array(([4, 1, 4, 1024, 128], vec![0_f32; 4 * 4 * 1024 * 128]));
        let (mut k, mut v) = (empty()?.into_dyn(), empty()?.into_dyn());
        let mut offset = 0usize;
        let mut text = String::new();
        while offset + tokens.len() <= 1024 {
            let n = tokens.len();
            let positions: Vec<usize> = vec![];
            let mut out = self.decoder.run(ort::inputs![
                "tokens"=>Tensor::from_array(([1,n],tokens))?,
                "offset"=>Tensor::from_array((positions,vec![offset as i64]))?,
                "in_n_layer_self_k_cache"=>k,"in_n_layer_self_v_cache"=>v,
                "n_layer_cross_k"=>&cross[0],"n_layer_cross_v"=>&cross[1]
            ])?;
            let (shape, logits) = out[0].try_extract_tensor::<f32>()?;
            let width = *shape.last().context("Missing logits")? as usize;
            let id = logits[logits.len() - width..]
                .iter()
                .enumerate()
                .max_by(|(_, x), (_, y)| x.total_cmp(y))
                .context("No tokens")?
                .0 as i64;
            if matches!(id, 1 | 3) {
                break;
            }
            text.push_str(self.pieces.get(&id).context("Missing token")?);
            k = out
                .remove("out_n_layer_self_k_cache")
                .context("Missing key cache")?;
            v = out
                .remove("out_n_layer_self_v_cache")
                .context("Missing value cache")?;
            tokens = vec![id];
            offset += n;
        }
        Ok(text.replace('▁', " ").trim().to_owned())
    }
}

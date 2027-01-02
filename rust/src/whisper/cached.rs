//! Incremental, single-stream Whisper text decoder. The accepted prefix is
//! immutable. A verification pass overwrites KV slots from the first untrusted
//! position onwards, so rejecting a draft never requires copying the prefix.
use super::Config;
use candle_core::{DType, Module, Result, Tensor};
use candle_core::{Shape, quantized::QTensor};
use candle_nn::{Embedding, LayerNorm};
use candle_transformers::quantized_nn;
use std::sync::Arc;

type GetWeight<'a> = Box<dyn FnMut(Shape, &str) -> Result<Arc<QTensor>> + 'a>;

pub(super) enum Weights<'a> {
    Dense(candle_nn::VarBuilder<'a>),
    Quantized(GetWeight<'a>),
}

type Projection = Box<dyn Module + Send + Sync>;
impl Weights<'_> {
    fn linear(
        &mut self,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Projection> {
        Ok(match self {
            Self::Dense(v) => Box::new(candle_nn::linear_b(input, output, bias, v.pp(name))?),
            Self::Quantized(get) => {
                let weight = get((output, input).into(), &format!("{name}.weight"))?;
                let bias = if bias {
                    let b = get(output.into(), &format!("{name}.bias"))?;
                    Some(b.dequantize(&b.device())?)
                } else {
                    None
                };
                Box::new(quantized_nn::Linear::from_arc(weight, bias)?)
            }
        })
    }
    fn table(&mut self, name: &str, rows: usize, width: usize) -> Result<Tensor> {
        match self {
            Self::Dense(v) => v.get((rows, width), name),
            Self::Quantized(get) => {
                let w = get((rows, width).into(), name)?;
                w.dequantize(&w.device())
            }
        }
    }
    fn norm(&mut self, name: &str, width: usize) -> Result<LayerNorm> {
        match self {
            Self::Dense(v) => candle_nn::layer_norm(width, 1e-5, v.pp(name)),
            Self::Quantized(get) => {
                let w = get(width.into(), &format!("{name}.weight"))?;
                let b = get(width.into(), &format!("{name}.bias"))?;
                Ok(LayerNorm::new(
                    w.dequantize(&w.device())?,
                    b.dequantize(&b.device())?,
                    1e-5,
                ))
            }
        }
    }
}

struct Attention {
    norm: LayerNorm,
    q: Projection,
    k: Projection,
    v: Projection,
    out: Projection,
    heads: usize,
    scale: f64,
}

impl Attention {
    fn load(weights: &mut Weights<'_>, name: &str, cfg: &Config) -> Result<Self> {
        let width = cfg.d_model;
        let heads = cfg.decoder_attention_heads;
        let norm = weights.norm(&format!("{name}_layer_norm"), width)?;
        let mut load =
            |kind: &str| weights.linear(&format!("{name}.{kind}_proj"), width, width, kind != "k");
        Ok(Self {
            norm,
            q: load("q")?,
            k: load("k")?,
            v: load("v")?,
            out: load("out")?,
            heads,
            scale: ((width / heads) as f64).powf(-0.25),
        })
    }

    fn split(&self, x: Tensor) -> Result<Tensor> {
        let (_, steps, width) = x.dims3()?;
        x.reshape((steps, self.heads, width / self.heads))?
            .transpose(0, 1)?
            .contiguous()
    }

    fn project(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        Ok((
            (self.split(self.k.forward(x)?)? * self.scale)?,
            self.split(self.v.forward(x)?)?,
        ))
    }

    fn attend(
        &self,
        query: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (_, steps, width) = query.dims3()?;
        let q = (self.split(self.q.forward(query)?)? * self.scale)?;
        let mut scores = q.matmul(&k.t()?)?;
        if let Some(mask) = mask {
            scores = scores.broadcast_add(mask)?;
        }
        let context = candle_nn::ops::softmax_last_dim(&scores)?.matmul(v)?;
        self.out
            .forward(&context.transpose(0, 1)?.reshape((1, steps, width))?)
    }
}

struct Layer {
    text: Attention,
    audio: Attention,
    keys: Tensor,
    values: Tensor,
    audio_kv: Option<(Tensor, Tensor)>,
    norm: LayerNorm,
    up: Projection,
    down: Projection,
}

impl Layer {
    fn forward(
        &mut self,
        x: &Tensor,
        audio: &Tensor,
        mask: Option<&Tensor>,
        offset: usize,
        end: usize,
    ) -> Result<Tensor> {
        let h = x.apply(&self.text.norm)?;
        let (k, v) = self.text.project(&h)?;
        self.keys.slice_set(&k, 1, offset)?;
        self.values.slice_set(&v, 1, offset)?;
        let keys = self.keys.narrow(1, 0, end)?;
        let values = self.values.narrow(1, 0, end)?;
        let x = (x + self.text.attend(&h, &keys, &values, mask)?)?;
        if self.audio_kv.is_none() {
            self.audio_kv = Some(self.audio.project(audio)?);
        }
        let (k, v) = self.audio_kv.as_ref().unwrap();
        let x = (&x + self.audio.attend(&x.apply(&self.audio.norm)?, k, v, None)?)?;
        let hidden = self.up.forward(&x.apply(&self.norm)?)?.gelu()?;
        x + self.down.forward(&hidden)?
    }
}

pub(super) struct Decoder {
    embedding: Embedding,
    positions: Tensor,
    layers: Vec<Layer>,
    norm: LayerNorm,
    causal: Tensor,
    cached: usize,
}

impl Decoder {
    pub(super) fn load(mut w: Weights<'_>, cfg: &Config) -> Result<Self> {
        let d = cfg.d_model;
        let len = cfg.max_target_positions;
        let positions = w.table("embed_positions.weight", len, d)?;
        let device = positions.device();
        let embedding = Embedding::new(w.table("embed_tokens.weight", cfg.vocab_size, d)?, d);
        let heads = cfg.decoder_attention_heads;
        let kv = || Tensor::zeros((heads, len, d / heads), DType::F32, device);
        let mut layers = Vec::with_capacity(cfg.decoder_layers);
        for i in 0..cfg.decoder_layers {
            layers.push(Layer {
                text: Attention::load(&mut w, &format!("layers.{i}.self_attn"), cfg)?,
                audio: Attention::load(&mut w, &format!("layers.{i}.encoder_attn"), cfg)?,
                keys: kv()?,
                values: kv()?,
                audio_kv: None,
                norm: w.norm(&format!("layers.{i}.final_layer_norm"), d)?,
                up: w.linear(&format!("layers.{i}.fc1"), d, d * 4, true)?,
                down: w.linear(&format!("layers.{i}.fc2"), d * 4, d, true)?,
            });
        }
        let mask = (0..len * len)
            .map(|i| {
                if i % len > i / len {
                    f32::NEG_INFINITY
                } else {
                    0.
                }
            })
            .collect();
        let causal = Tensor::from_vec(mask, (len, len), device)?;
        Ok(Self {
            embedding,
            positions,
            layers,
            norm: w.norm("layer_norm", d)?,
            causal,
            cached: 0,
        })
    }

    pub(super) fn reset(&mut self) {
        self.cached = 0;
        for layer in &mut self.layers {
            layer.audio_kv = None;
        }
    }

    // `start` is the last confirmed input token. Draft and verifier can
    // have different amounts cached after a correction or bonus token.
    pub(super) fn logits(&mut self, ids: &Tensor, audio: &Tensor, start: usize) -> Result<Tensor> {
        let end = ids.dim(0)?;
        if start >= end {
            candle_core::bail!("empty Whisper suffix");
        }
        let offset = self.cached.min(start);
        let n = end - offset;
        let suffix = ids.narrow(0, offset, n)?.unsqueeze(0)?;
        let mut x = self
            .embedding
            .forward(&suffix)?
            .broadcast_add(&self.positions.narrow(0, offset, n)?)?;
        let mask = if n > 1 {
            Some(
                self.causal
                    .narrow(0, offset, n)?
                    .narrow(1, 0, end)?
                    .contiguous()?,
            )
        } else {
            None
        };
        for layer in &mut self.layers {
            x = layer.forward(&x, audio, mask.as_ref(), offset, end)?;
        }
        self.cached = end;
        let out = x
            .narrow(1, start - offset, end - start)?
            .contiguous()?
            .apply(&self.norm)?
            .squeeze(0)?;
        out.matmul(&self.embedding.embeddings().t()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_transformers::models::whisper::model::Whisper;

    #[test]
    fn prefix_reuse_rejection_and_window_reset_match_full_decoder() -> Result<()> {
        let device = &Device::Cpu;
        let cfg = Config {
            num_mel_bins: 80,
            max_source_positions: 8,
            max_target_positions: 16,
            d_model: 32,
            encoder_attention_heads: 4,
            encoder_layers: 1,
            vocab_size: 24,
            decoder_attention_heads: 4,
            decoder_layers: 2,
            suppress_tokens: vec![],
        };
        let vars = candle_nn::VarMap::new();
        let vb = candle_nn::VarBuilder::from_varmap(&vars, DType::F32, device);
        let mut full = Whisper::load(&vb, cfg.clone())?.decoder;
        let mut cached = Decoder::load(Weights::Dense(vb.pp("model.decoder")), &cfg)?;
        // Use nonzero layer norm scales and deterministic projections, even
        // when a VarBuilder supplies zeros for parameters loaded with get().
        for (key, var) in vars.data().lock().unwrap().iter() {
            let data = (0..var.elem_count())
                .map(|i| {
                    if key.ends_with("norm.weight") {
                        1.
                    } else {
                        ((i * 71 % 137) as f32 - 68.) / 640.
                    }
                })
                .collect::<Vec<_>>();
            var.set(&Tensor::from_vec(data, var.shape(), device)?)?;
        }
        for shift in [0, 11] {
            cached.reset();
            full.reset_kv_cache();
            let audio = Tensor::from_vec(
                (0..256)
                    .map(|i| ((i * 19 + shift) % 71) as f32 / 64.)
                    .collect(),
                (1, 8, 32),
                device,
            )?;
            for (tokens, start) in [
                (&[1u32, 2, 3][..], 0),
                (&[1, 2, 3, 4, 5, 6][..], 2),
                // Accept 4 and overwrite both rejected slots.
                (&[1, 2, 3, 4, 8, 9, 10][..], 4),
                // A draft can lag behind the accepted bonus token.
                (&[1, 2, 3, 4, 8, 9, 10, 11, 12][..], 8),
            ] {
                let ids = Tensor::new(tokens, device)?;
                let hidden = full.forward(&ids.unsqueeze(0)?, &audio, false)?;
                let expected = full.final_linear(&hidden)?.squeeze(0)?.narrow(
                    0,
                    start,
                    tokens.len() - start,
                )?;
                let got = cached.logits(&ids, &audio, start)?;
                let error = (&got - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(error < 1e-4, "{tokens:?}: {error}");
                assert!(expected.abs()?.max_all()?.to_scalar::<f32>()? > 0.1);
            }
        }
        Ok(())
    }
}

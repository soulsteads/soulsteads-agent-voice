//! NVIDIA Nemotron 3.5 ASR Streaming 0.6B, FastConformer + RNN-T.
//! Only immutable weights are shared. Each microphone has independent feature,
//! attention, depthwise convolution and prediction-network history.
use crate::accelerator::{AudioDevice, attention};
use crate::speculative::{Mode, Plan};
use crate::timeline::Timeline;
use anyhow::{Context, Result, ensure};
use candle_core::{
    Device,
    quantized::{GgmlDType, gguf_file::Content},
};
use rustfft::{Fft, FftPlanner, num_complex::Complex32};
use std::{
    collections::{HashMap, HashSet},
    io::Seek,
    path::Path,
    sync::Arc,
};

const WIDTH: usize = 1024;
const HIDDEN: usize = 640;
const HEAD: usize = 128;
pub(crate) const LEFT: usize = 56;
pub(crate) const CHUNK_FRAMES: usize = 4;
const STEP: usize = 1280; // one encoded frame per 80 ms
pub const CHUNK: usize = STEP * CHUNK_FRAMES;
const BLANK: usize = 13087;
const LAYERS: usize = 24;
const HISTORY: usize = 16 * 160 + 201;

const ATTENTION_PARTS: [&str; 5] = [
    "linear_q",
    "linear_k",
    "linear_v",
    "linear_pos",
    "linear_out",
];

fn device_groups(device: AudioDevice) -> bool {
    matches!(
        device,
        AudioDevice::Cuda | AudioDevice::Vulkan | AudioDevice::Webgpu
    )
}

fn full_attention(gg: &Content, prefix: &str, packed: bool) -> bool {
    ATTENTION_PARTS.iter().all(|part| {
        gg.tensor_infos
            .get(&format!("{prefix}.{part}.weight"))
            .is_some_and(|info| {
                info.shape.dims() == [WIDTH, WIDTH]
                    && (!packed || info.ggml_dtype == GgmlDType::Q8_0)
            })
    }) && ["pos_bias_u", "pos_bias_v"].iter().all(|part| {
        gg.tensor_infos
            .get(&format!("{prefix}.{part}"))
            .is_some_and(|info| info.shape.dims() == [WIDTH / HEAD, HEAD])
    })
}

// Keep the hardware report in sync with layer selection without opening a driver.
pub fn attention_memory(gg: &Content, device: AudioDevice, packed: bool) -> (usize, usize) {
    if !device_groups(device) {
        return (0, 0);
    }
    let count = (0..LAYERS)
        .filter(|i| full_attention(gg, &format!("encoder.layers.{i}.self_attn"), packed))
        .count();
    (count, count * attention::cache_bytes(WIDTH))
}

#[derive(Default)]
struct Weights {
    attention: Option<attention::Attention>,
    matrices: HashMap<String, crate::accelerator::Matrix>,
    vectors: HashMap<String, Vec<f32>>,
}

impl Weights {
    // Load grouped projections once. Leave mixed-precision groups on the
    // individual path so a packed loader never requantizes a dense matrix.
    fn load_groups(
        &mut self,
        index: usize,
        gg: &Content,
        checkpoint: &dyn crate::accelerator::Checkpoint,
        packed: bool,
        loaded: &mut HashSet<String>,
        positions: &[f32],
    ) -> Result<()> {
        for (name, components) in [
            ("feed_forward1", &["linear1", "linear2"][..]),
            ("feed_forward2", &["linear1", "linear2"][..]),
            ("self_attn", &["linear_q", "linear_k", "linear_v"][..]),
        ] {
            let prefix = format!("encoder.layers.{index}.{name}");
            let key = |part: &str| format!("{prefix}.{part}.weight");
            let components = if name == "self_attn" && full_attention(gg, &prefix, packed) {
                self.attention = Some(checkpoint.attention(&prefix, WIDTH, HEAD, positions)?);
                loaded.insert(format!("{prefix}.pos_bias_u"));
                loaded.insert(format!("{prefix}.pos_bias_v"));
                &ATTENTION_PARTS[..]
            } else {
                if !components.iter().all(|part| {
                    gg.tensor_infos.get(&key(part)).is_some_and(|info| {
                        info.shape.rank() == 2 && (!packed || info.ggml_dtype == GgmlDType::Q8_0)
                    })
                }) {
                    continue;
                }
                let op = if name == "self_attn" {
                    checkpoint.qkv(&prefix, WIDTH)?
                } else {
                    let hidden = gg.tensor_infos[&key("linear1")].shape.dims()[0];
                    checkpoint.feed_forward(&prefix, WIDTH, hidden)?
                };
                self.matrices.insert(name.into(), op);
                components
            };
            for part in components {
                loaded.insert(key(part));
                loaded.insert(format!("{prefix}.{part}.bias"));
            }
        }
        Ok(())
    }

    fn get(&self, key: &str) -> Result<&[f32]> {
        Ok(self
            .vectors
            .get(key)
            .with_context(|| format!("Missing {key}"))?)
    }

    fn linear(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let w = self
            .matrices
            .get(name)
            .with_context(|| format!("Missing matrix {name}"))?;
        let (mut y, rows) = w.apply(x)?;
        if let Some(b) = self.vectors.get(&format!("{name}.bias")) {
            ensure!(b.len() == rows, "Invalid bias {name}");
            for row in y.chunks_exact_mut(rows) {
                for (v, &bias) in row.iter_mut().zip(b) {
                    *v += bias;
                }
            }
        }
        Ok(y)
    }

    fn norm(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let w = self.get(&format!("{name}.weight"))?;
        let b = self.get(&format!("{name}.bias"))?;
        ensure!(w.len() == WIDTH && b.len() == WIDTH, "Invalid layer norm");
        let mut y = Vec::with_capacity(x.len());
        for row in x.as_chunks::<WIDTH>().0 {
            let mean = row.iter().sum::<f32>() / WIDTH as f32;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / WIDTH as f32;
            let scale = (var + 1e-5).sqrt().recip();
            y.extend((0..WIDTH).map(|i| (row[i] - mean) * scale * w[i] + b[i]));
        }
        Ok(y)
    }
}

pub struct Engine {
    speculation: Option<Plan>,
    joiner: Option<crate::accelerator::Joiner>,
    weights: Weights,
    layers: Vec<Weights>,
    prompts: HashMap<String, usize>,
    vocab: Vec<String>,
    fft: Arc<dyn Fft<f32>>,
    hann: Vec<f32>,
}

impl Engine {
    pub fn load(
        path: &Path,
        device: AudioDevice,
        packed_q8: bool,
        plan: Option<Plan>,
    ) -> Result<Self> {
        let mut file = crate::gguf::Reader::open(path)?;
        let (layout, gg) = crate::gguf::Layout::read(&mut file)?;
        ensure!(layout.family == "rust-nemotron", "Expected Nemotron GGUF");
        let packed_q8 = layout.packed_q8(packed_q8);
        let hardware = device.open()?.for_weights(packed_q8)?;
        file.rewind()?;
        let checkpoint = hardware.checkpoint(packed_q8, file)?;
        let strings = |name: &str| -> Result<Vec<String>> {
            gg.metadata
                .get(name)
                .context("Missing GGUF metadata")?
                .to_vec()?
                .iter()
                .map(|v| Ok(v.to_string()?.clone()))
                .collect()
        };
        let vocab = strings("asr.tokenizer.vocab")?;
        ensure!(vocab.len() == BLANK, "Wrong Nemotron vocabulary");
        let mut prompts = HashMap::new();
        for p in strings("asr.rnnt.prompt_dictionary")? {
            let (lang, n) = p.split_once(':').context("Invalid prompt dictionary")?;
            let id: usize = n.parse()?;
            ensure!(id < 128, "Invalid language ID");
            prompts.insert(lang.into(), id);
        }
        let mut weights = Weights::default();
        let mut layers: Vec<_> = (0..LAYERS).map(|_| Weights::default()).collect();
        // Relative positions from +59 through -3 for a four-frame chunk.
        let positions = checkpoint.dense("encoder.pos_enc.pe")?;
        let pos = positions
            .get((4999 - LEFT - CHUNK_FRAMES + 1) * WIDTH..(4999 + CHUNK_FRAMES) * WIDTH)
            .context("Invalid positions")?;
        let mut loaded = HashSet::from(["encoder.pos_enc.pe".to_owned()]);
        ensure!(
            plan.as_ref()
                .is_none_or(|p| matches!(p.mode, Mode::Blank { .. })),
            "Expected blank speculation"
        );
        // Even single-frame GPU decoding benefits from reducing logits on device.
        let joiner = if device != AudioDevice::Cpu {
            let key = "joint.joint_net.2.weight";
            let info = gg.tensor_infos.get(key).context("Missing joiner")?;
            ensure!(
                info.shape.dims() == [BLANK + 1, HIDDEN],
                "Invalid joiner dimensions"
            );
            let packed = packed_q8 && info.ggml_dtype == GgmlDType::Q8_0;
            let step = checkpoint.joiner("joint.joint_net.2", HIDDEN, BLANK + 1, packed)?;
            loaded.insert(key.to_owned());
            loaded.insert("joint.joint_net.2.bias".to_owned());
            Some(step)
        } else {
            None
        };
        if device_groups(device) {
            for (index, layer) in layers.iter_mut().enumerate() {
                layer.load_groups(index, &gg, checkpoint.as_ref(), packed_q8, &mut loaded, pos)?;
            }
        }
        let mut keys: Vec<_> = gg
            .tensor_infos
            .keys()
            .filter(|k| !loaded.contains(*k))
            .collect();
        keys.sort_by_key(|k| gg.tensor_infos[*k].offset);
        for key in keys {
            let info = &gg.tensor_infos[key];
            let (group, name) = if let Some(s) = key.strip_prefix("encoder.layers.") {
                let (num, s) = s.split_once('.').context("Invalid layer")?;
                (
                    layers
                        .get_mut(num.parse::<usize>()?)
                        .context("Wrong layer count")?,
                    s,
                )
            } else {
                (&mut weights, key.as_str())
            };
            if let Some(name) = name.strip_suffix(".weight")
                && (info.shape.rank() == 2
                    || matches!(
                        name,
                        "encoder.pre_encode.conv.3" | "encoder.pre_encode.conv.6"
                    ))
                && name != "decoder.prediction.embed"
            {
                let matrix = match info.shape.dims() {
                    &[rows, cols]
                        if (packed_q8 && crate::gguf::is_nemotron_q8_projection(key, info))
                            || (device == AudioDevice::Cpu
                                && crate::gguf::extra_cpu_format(info.ggml_dtype)) =>
                    {
                        checkpoint.packed_linear(key.trim_end_matches(".weight"), rows, cols)?
                    }
                    _ => hardware.upload(candle_core::Tensor::from_vec(
                        checkpoint.dense(key)?,
                        info.shape.clone(),
                        &Device::Cpu,
                    )?)?,
                };
                group.matrices.insert(name.into(), matrix);
            } else {
                group.vectors.insert(name.into(), checkpoint.dense(key)?);
            }
        }
        for layer in layers.iter_mut().filter(|l| l.attention.is_none()) {
            let rel = layer.linear("self_attn.linear_pos", pos)?;
            layer.vectors.insert("relative".into(), rel);
            layer.matrices.remove("self_attn.linear_pos");
        }
        let hann = (0..400)
            .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / 399.).cos())
            .collect();
        Ok(Self {
            speculation: plan,
            joiner,
            weights,
            layers,
            vocab,
            prompts,
            fft: FftPlanner::new().plan_fft_forward(512),
            hann,
        })
    }

    pub fn stream(self: &Arc<Self>, language: &str) -> Result<Stream> {
        let lang = match language {
            "" => "auto",
            "ja" => "ja-JP",
            "vi" => "vi-VN",
            "zh" => "zh-CN",
            "he" => "he-IL",
            "th" => "th-TH",
            "mt" => "mt-MT",
            "sl" => "sl-SI",
            s => s,
        };
        let prompt = *self
            .prompts
            .get(lang)
            .or_else(|| self.prompts.get(lang.split('-').next()?))
            .context("Unsupported language prompt")?;
        let mut state = Stream {
            engine: self.clone(),
            prompt,
            history: vec![],
            pending: vec![],
            caches: self
                .layers
                .iter()
                .map(|layer| {
                    Ok(Cache {
                        device: layer.attention.as_ref().map(|start| start()).transpose()?,
                        ..Cache::default()
                    })
                })
                .collect::<Result<_>>()?,
            predictor: Predictor::default(),
            timeline: Timeline::default(),
            samples: 0,
        };
        state.predictor.advance(&self.weights, BLANK)?;
        Ok(state)
    }
    pub fn transcribe(self: &Arc<Self>, pcm: &[i16], language: &str) -> Result<String> {
        let mut stream = self.stream(language)?;
        stream.push(pcm)?;
        Ok(stream.finish()?.text().to_owned())
    }

    // No global normalization. The GGUF contains the training-time mel bank.
    fn features(&self, pcm: &[i16], frames: usize, offset: usize) -> Result<Vec<f32>> {
        let mut spec = vec![Complex32::default(); 512];
        let mut power = [0.; 257];
        let fb = self.weights.get("preprocessor.fb")?;
        let mut mel = Vec::with_capacity(frames * 128);
        let sample = |i: isize| pcm.get(i as usize).copied().unwrap_or(0) as f32 / 32768.;
        for i in 0..frames {
            spec.fill(Complex32::default());
            for (j, &window) in self.hann.iter().enumerate() {
                let t = (offset + i * 160 + j) as isize - 200;
                spec[j + 56].re = (sample(t) - 0.97 * sample(t - 1)) * window;
            }
            self.fft.process(&mut spec);
            for (p, x) in power.iter_mut().zip(&spec) {
                *p = x.norm_sqr();
            }
            for row in fb.as_chunks::<257>().0 {
                let energy: f32 = row.iter().zip(&power).map(|(w, v)| w * v).sum();
                mel.push((energy + 1. / 16777216.).ln());
            }
        }
        Ok(mel)
    }

    fn subsample(&self, mut x: Vec<f32>, mut time: usize, count: usize) -> Result<Vec<f32>> {
        // Time-major, then frequency, then channel. Each stride-two stage
        // pads two positions on the left of both axes.
        let mut bins = 128;
        for (index, point) in [(0, None), (2, Some(3)), (5, Some(6))] {
            let name = format!("encoder.pre_encode.conv.{index}");
            let w = self.weights.get(&format!("{name}.weight"))?;
            let b = self.weights.get(&format!("{name}.bias"))?;
            let next_t = time.div_ceil(2);
            let next_f = bins / 2 + 1;
            let mut y = Vec::with_capacity(next_t * next_f * 256);
            for t in 0..next_t {
                for f in 0..next_f {
                    let mut out: [f32; 256] = b.try_into()?;
                    for kt in 0..3 {
                        for kf in 0..3 {
                            let it = (2 * t + kt).wrapping_sub(2);
                            let jf = (2 * f + kf).wrapping_sub(2);
                            if it >= time || jf >= bins {
                                continue;
                            }
                            let ix = it * bins + jf;
                            for c in 0..256 {
                                out[c] += w[9 * c + kt * 3 + kf]
                                    * x[if index == 0 { ix } else { ix * 256 + c }];
                            }
                        }
                    }
                    y.extend(out);
                }
            }
            x = if let Some(p) = point {
                self.weights
                    .linear(&format!("encoder.pre_encode.conv.{p}"), &y)?
            } else {
                y
            };
            relu(&mut x);
            time = next_t;
            bins = next_f;
        }
        let mut flat = Vec::with_capacity(count * 4352);
        for frame in x[(time - count) * bins * 256..].chunks_exact(bins * 256) {
            for c in 0..256 {
                flat.extend((0..bins).map(|b| frame[b * 256 + c]));
            }
        }
        self.weights.linear("encoder.pre_encode.out", &flat)
    }
}

fn relu(x: &mut [f32]) {
    for v in x {
        *v = v.max(0.);
    }
}
fn sigmoid(v: f32) -> f32 {
    (1. + (-v).exp()).recip()
}
fn silu(x: &mut [f32]) {
    for v in x {
        *v *= sigmoid(*v);
    }
}
fn add(x: &mut [f32], y: &[f32], scale: f32) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += scale * b;
    }
}

#[derive(Default)]
struct Cache {
    device: Option<attention::Stream>,
    keys: Vec<f32>,
    values: Vec<f32>,
    convolution: Vec<f32>,
}

impl Cache {
    fn attention(&mut self, w: &Weights, x: &[f32]) -> Result<Vec<f32>> {
        if let Some(run) = &mut self.device {
            return run(x);
        }
        let previous = self.keys.len() / WIDTH;
        let q = if let Some(qkv) = w.matrices.get("self_attn") {
            let (mut planes, _) = qkv.apply(x)?;
            ensure!(planes.len() == 3 * x.len(), "Invalid attention projection");
            self.keys.extend_from_slice(&planes[x.len()..2 * x.len()]);
            self.values.extend_from_slice(&planes[2 * x.len()..]);
            planes.truncate(x.len());
            planes
        } else {
            let q = w.linear("self_attn.linear_q", x)?;
            self.keys.extend(w.linear("self_attn.linear_k", x)?);
            self.values.extend(w.linear("self_attn.linear_v", x)?);
            q
        };
        let len = self.keys.len() / WIDTH;
        let pos = w.get("relative")?;
        let u = w.get("self_attn.pos_bias_u")?;
        let v = w.get("self_attn.pos_bias_v")?;
        let mut output = vec![0.; x.len()];
        let mut scores = vec![0.; len];
        // All queries in a 320 ms chunk can see each other and 56 earlier frames.
        for (i, row) in q.as_chunks::<WIDTH>().0.iter().enumerate() {
            for h in (0..WIDTH).step_by(HEAD) {
                for (j, score) in scores.iter_mut().enumerate() {
                    let offset = (LEFT + CHUNK_FRAMES - 1 + j - previous - i) * WIDTH;
                    let mut sum = 0.;
                    for k in h..h + HEAD {
                        sum += (row[k] + u[k]) * self.keys[j * WIDTH + k]
                            + (row[k] + v[k]) * pos[offset + k];
                    }
                    *score = sum / (HEAD as f32).sqrt();
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.;
                for s in &mut scores {
                    *s = (*s - max).exp();
                    total += *s;
                }
                for (j, s) in scores.iter().enumerate() {
                    let scale = s / total;
                    for k in h..h + HEAD {
                        output[i * WIDTH + k] += scale * self.values[j * WIDTH + k];
                    }
                }
            }
        }
        let expired = len.saturating_sub(LEFT) * WIDTH;
        self.keys.drain(..expired);
        self.values.drain(..expired);
        w.linear("self_attn.linear_out", &output)
    }

    fn convolution(&mut self, w: &Weights, x: &[f32]) -> Result<Vec<f32>> {
        let expanded = w.linear("conv.pointwise_conv1", x)?;
        if self.convolution.is_empty() {
            self.convolution.resize(8 * WIDTH, 0.);
        }
        for row in expanded.as_chunks::<{ 2 * WIDTH }>().0 {
            self.convolution
                .extend((0..WIDTH).map(|k| row[k] * sigmoid(row[k + WIDTH])));
        }
        let kernel = w.get("conv.depthwise_conv.weight")?;
        let mut y = vec![0.; x.len()];
        for (i, value) in y.iter_mut().enumerate() {
            for j in 0..9 {
                *value += self.convolution[i + j * WIDTH] * kernel[(i % WIDTH) * 9 + j];
            }
        }
        self.convolution.drain(..x.len());
        let mut norm = w.norm("conv.batch_norm", &y)?;
        silu(&mut norm);
        w.linear("conv.pointwise_conv2", &norm)
    }

    fn block(&mut self, w: &Weights, mut x: Vec<f32>) -> Result<Vec<f32>> {
        let ff = |n: u8, x: &[f32]| -> Result<Vec<f32>> {
            let norm = w.norm(&format!("norm_feed_forward{n}"), x)?;
            if let Some(ff) = w.matrices.get(&format!("feed_forward{n}")) {
                return Ok(ff.apply(&norm)?.0);
            }
            let mut hidden = w.linear(&format!("feed_forward{n}.linear1"), &norm)?;
            silu(&mut hidden);
            w.linear(&format!("feed_forward{n}.linear2"), &hidden)
        };
        let first = ff(1, &x)?;
        add(&mut x, &first, 0.5);
        let att = self.attention(w, &w.norm("norm_self_att", &x)?)?;
        add(&mut x, &att, 1.);
        let conv = self.convolution(w, &w.norm("norm_conv", &x)?)?;
        add(&mut x, &conv, 1.);
        let second = ff(2, &x)?;
        add(&mut x, &second, 0.5);
        w.norm("norm_out", &x)
    }
}

#[derive(Default)]
struct Predictor {
    hidden: [Vec<f32>; 2],
    cell: [Vec<f32>; 2],
    projected: Vec<f32>,
}
impl Predictor {
    fn advance(&mut self, w: &Weights, token: usize) -> Result<()> {
        let embed = w.get("decoder.prediction.embed.weight")?;
        let mut x = if token == BLANK {
            vec![0.; HIDDEN]
        } else {
            embed[token * HIDDEN..(token + 1) * HIDDEN].to_vec()
        };
        for layer in 0..2 {
            let h = &mut self.hidden[layer];
            let c = &mut self.cell[layer];
            h.resize(HIDDEN, 0.);
            c.resize(HIDDEN, 0.);
            let mut g = w.linear(&format!("decoder.prediction.dec_rnn.lstm.ih_l{layer}"), &x)?;
            let recurrent = w.linear(&format!("decoder.prediction.dec_rnn.lstm.hh_l{layer}"), h)?;
            add(&mut g, &recurrent, 1.);
            for j in 0..HIDDEN {
                c[j] = sigmoid(g[j + HIDDEN]) * c[j] + sigmoid(g[j]) * g[j + HIDDEN * 2].tanh();
                h[j] = sigmoid(g[j + 3 * HIDDEN]) * c[j].tanh();
            }
            x.clone_from(h);
        }
        self.projected = w.linear("joint.pred", &x)?;
        Ok(())
    }
}

pub struct Stream {
    engine: Arc<Engine>,
    prompt: usize,
    history: Vec<i16>,
    pending: Vec<i16>,
    caches: Vec<Cache>,
    predictor: Predictor,
    timeline: Timeline,
    samples: usize,
}
impl Stream {
    pub fn push(&mut self, mut samples: &[i16]) -> Result<&str> {
        while !samples.is_empty() {
            let n = (CHUNK - self.pending.len()).min(samples.len());
            self.pending.extend_from_slice(&samples[..n]);
            samples = &samples[n..];
            if self.pending.len() == CHUNK {
                self.decode()?;
            }
        }
        Ok(self.timeline.text())
    }
    pub fn finish(mut self) -> Result<Timeline> {
        if !self.pending.is_empty() {
            self.decode()?;
        }
        Ok(self.timeline)
    }
    fn decode(&mut self) -> Result<()> {
        let e = &self.engine;
        let count = self.pending.len().div_ceil(STEP);
        let offset_samples = self.samples;
        self.samples += self.pending.len();
        // The three stride-two convolutions need 14 preceding mel frames.
        // Round up to 16 to preserve stride alignment, then discard two rows.
        let (prefix, offset) = if self.history.is_empty() {
            (0, 0)
        } else {
            (16, 201)
        };
        let frames = prefix + (count - 1) * 8 + 1;
        self.history.append(&mut self.pending);
        let features = e.features(&self.history, frames, offset)?;
        self.history
            .drain(..self.history.len().saturating_sub(HISTORY));
        let mut x = e.subsample(features, frames, count)?;
        for (cache, w) in self.caches.iter_mut().zip(&e.layers) {
            x = cache.block(w, x)?;
        }
        let mut fused = Vec::with_capacity(count * (WIDTH + 128));
        for frame in x.as_chunks::<WIDTH>().0 {
            fused.extend_from_slice(frame);
            fused.resize(fused.len() + 128, 0.);
            let index = fused.len() - 128 + self.prompt;
            fused[index] = 1.;
        }
        let w = &e.weights;
        let mut prompt = w.linear("prompt_kernel.0", &fused)?;
        relu(&mut prompt);
        let projected = w.linear("prompt_kernel.2", &prompt)?;
        let encoded = w.linear("joint.enc", &projected)?;
        let mut cursor = Cursor::default();
        ensure!(
            encoded.len() == count * HIDDEN,
            "Invalid joiner frame count"
        );
        let limit = match e.speculation.as_ref().map(|p| &p.mode) {
            Some(Mode::Blank { frames }) => *frames,
            _ => 1,
        };
        while cursor.frame < count {
            let index = cursor.frame;
            // CPU quantized kernels may scan the whole head once per row.
            // During label bursts, wait for a blank before looking ahead again.
            let width = if e.joiner.is_none() && cursor.symbols > 0 {
                1
            } else {
                limit
            };
            let end = count.min(index + width);
            let audio = &encoded[index * HIDDEN..end * HIDDEN];
            let ids = if let Some(step) = &e.joiner {
                step(audio, &self.predictor.projected)?
            } else {
                let mut joint = audio.to_vec();
                for row in joint.as_chunks_mut::<HIDDEN>().0 {
                    add(row, &self.predictor.projected, 1.);
                }
                relu(&mut joint);
                let logits = w.linear("joint.joint_net.2", &joint)?;
                ensure!(
                    logits.len() == (end - index) * (BLANK + 1),
                    "Invalid joiner output"
                );
                logits
                    .as_chunks::<{ BLANK + 1 }>()
                    .0
                    .iter()
                    .map(|row| {
                        row.iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .unwrap()
                            .0
                    })
                    .collect()
            };
            let emitted = cursor.commit(&ids);
            if let Some(plan) = &e.speculation {
                let blanks = ids.iter().take_while(|&&id| id == BLANK).count();
                plan.record(
                    ids.len() - 1,
                    blanks.min(ids.len() - 1),
                    blanks + usize::from(emitted.is_some()),
                );
            }
            if let Some((frame, id)) = emitted {
                let start = offset_samples + frame * STEP;
                let piece = e.vocab.get(id).context("Invalid token")?;
                if !piece.starts_with('<') {
                    self.timeline.emit(
                        &piece.replace('▁', " "),
                        start,
                        (start + STEP).min(self.samples),
                    );
                }
                self.predictor.advance(w, id)?;
            }
        }
        Ok(())
    }
}

// Blank leaves the predictor unchanged, so one projection can verify
// up to three proposed blanks plus the next target decision. The first
// emitted label invalidates every subsequent prediction in this batch.
#[derive(Default)]
struct Cursor {
    frame: usize,
    symbols: usize,
}

impl Cursor {
    fn commit(&mut self, ids: &[usize]) -> Option<(usize, usize)> {
        for &id in ids {
            if id == BLANK {
                self.frame += 1;
                self.symbols = 0;
            } else {
                let at = self.frame;
                self.symbols += 1;
                if self.symbols == 10 {
                    self.frame += 1;
                    self.symbols = 0;
                }
                return Some((at, id));
            }
        }
        None
    }
}

#[cfg(test)]
mod speculative_tests {
    use super::*;
    #[test]
    fn stale_suffix_never_advances_a_predictor() {
        let mut c = Cursor::default();
        assert_eq!(c.commit(&[BLANK, BLANK, 4, 9]), Some((2, 4)));
        assert_eq!(c.frame, 2);
        for _ in 0..9 {
            assert_eq!(c.commit(&[3, 8]), Some((2, 3)));
        }
        assert_eq!((c.frame, c.symbols), (3, 0));
        assert_eq!(c.commit(&[BLANK]), None);
        assert_eq!(c.frame, 4);
    }
}

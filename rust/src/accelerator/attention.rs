//! FastConformer attention. A model shares immutable device tensors, while
//! each invocation of the factory owns a separate history for one microphone.
use super::{Linear, Weights, tiled_q8};
use crate::nemotron::{CHUNK_FRAMES, LEFT};
use anyhow::{Result, ensure};
use std::sync::Arc;
use xn::{Backend, BackendQ, Tensor};

pub type Stream = Box<dyn FnMut(&[f32]) -> Result<Vec<f32>> + Send + Sync>;
pub type Attention = Box<dyn Fn() -> Result<Stream> + Send + Sync>;

const WINDOW: usize = LEFT + CHUNK_FRAMES;
const OFFSETS: usize = WINDOW + CHUNK_FRAMES - 1;
// Reserve a few chunks of slack to avoid shifting the history on each step.
const CAPACITY: usize = LEFT + 4 * CHUNK_FRAMES;

pub const fn cache_bytes(width: usize) -> usize {
    2 * CAPACITY * width * size_of::<f32>()
}

struct Layer<Q: BackendQ<T = f32>> {
    query: Linear<Q>,
    key: Linear<Q>,
    value: Linear<Q>,
    output: Linear<Q>,
    relative: Tensor<f32, Q::B>,
    u: Tensor<f32, Q::B>,
    v: Tensor<f32, Q::B>,
}

struct History<B: Backend> {
    keys: Tensor<f32, B>,
    values: Tensor<f32, B>,
    end: usize,
}

pub(super) fn load<Q: BackendQ<T = f32>>(
    weights: &Weights<Q>,
    name: &str,
    width: usize,
    head: usize,
    positions: &[f32],
) -> Result<Attention> {
    ensure!(
        head > 0 && width > 0 && width.is_multiple_of(head),
        "Invalid attention dimensions"
    );
    let heads = width / head;
    let path = weights.root.pp(name);
    let linear = |key| Linear::<Q>::load(path.pp(key), width, width);
    let pos = Tensor::from_vec(positions.to_vec(), (OFFSETS, width), path.device())?;
    let projection = linear("linear_pos")?;
    let relative = if weights.tile_q8 {
        tiled_q8(&pos, |x| projection.apply(x))?
    } else {
        projection.apply(&pos)?
    };
    let layer = Arc::new(Layer::<Q> {
        query: linear("linear_q")?,
        key: linear("linear_k")?,
        value: linear("linear_v")?,
        output: linear("linear_out")?,
        relative: relative.reshape((OFFSETS, heads, head))?,
        u: path.tensor("pos_bias_u", (heads, head))?,
        v: path.tensor("pos_bias_v", (heads, head))?,
    });
    Ok(Box::new(move || {
        let layer = layer.clone();
        let buffer = || Tensor::zeros((CAPACITY, heads, head), layer.u.device());
        let mut history = History {
            keys: buffer()?,
            values: buffer()?,
            end: 0,
        };
        Ok(Box::new(move |input| layer.forward(&mut history, input)))
    }))
}

impl<Q: BackendQ<T = f32>> Layer<Q> {
    fn forward(&self, history: &mut History<Q::B>, input: &[f32]) -> Result<Vec<f32>> {
        let (heads, head) = self.u.dims2()?;
        let width = heads * head;
        let frames = input.len() / width;
        ensure!(
            input.len().is_multiple_of(width) && (1..=CHUNK_FRAMES).contains(&frames),
            "Invalid Nemotron attention chunk"
        );
        let x = Tensor::from_vec(input.to_vec(), (frames, width), self.u.device())?;
        let project = |linear: &Linear<Q>| linear.apply(&x)?.reshape((frames, heads, head));
        let q = project(&self.query)?;
        let k = project(&self.key)?;
        let v = project(&self.value)?;

        let previous = history.end.min(LEFT);
        if history.end + frames > CAPACITY {
            // Materialize both slices before replacing their overlapping storage.
            let tail = |t: &Tensor<f32, Q::B>| {
                t.narrow(0, history.end - previous..history.end)?
                    .contiguous()
            };
            let keys = tail(&history.keys)?;
            let values = tail(&history.values)?;
            history.keys.slice_set(&keys, 0, 0)?;
            history.values.slice_set(&values, 0, 0)?;
            history.end = previous;
        }
        let end = history.end + frames;
        history.keys.slice_set(&k, 0, history.end)?;
        history.values.slice_set(&v, 0, history.end)?;
        let window = history.end - previous..end;
        let keys = history.keys.narrow(0, window.clone())?.transpose(0, 1)?;
        let values = history.values.narrow(0, window)?.transpose(0, 1)?;

        // Batched over heads. Every query can see the entire current chunk.
        let content = q.broadcast_add(&self.u)?.transpose(0, 1)?.matmul_t(&keys)?;
        let relative = q
            .broadcast_add(&self.v)?
            .transpose(0, 1)?
            .matmul_t(&self.relative.transpose(0, 1)?)?;
        let shifted = relative_shift(&relative, previous + frames)?;
        let probabilities = content
            .add(&shifted)?
            .scale((head as f32).sqrt().recip())?
            .softmax()?;
        let attended = probabilities
            .matmul(&values)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((frames, width))?;
        let output = self.output.apply(&attended)?.to_vec()?;
        history.end = end;
        Ok(output)
    }
}

// Query i, key j needs column WINDOW - 1 - previous - i + j. Dropping
// one column from the row stride implements the -i shift for all heads.
// Only the middle window is read, so the wrapped columns are discarded.
fn relative_shift<B: Backend>(scores: &Tensor<f32, B>, len: usize) -> xn::Result<Tensor<f32, B>> {
    let (heads, frames, _) = scores.dims3()?;
    scores
        .reshape((heads, frames * OFFSETS))?
        .narrow(1, frames - 1..frames * OFFSETS - 1)?
        .contiguous()?
        .reshape((heads, frames, OFFSETS - 1))?
        .narrow(2, WINDOW - len..WINDOW)?
        .contiguous()
}

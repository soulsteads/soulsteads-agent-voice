//! xn 0.2.17 can expand Q8_0 weights to a temporary dense matrix above
//! 16 rows on CUDA and Metal. Keep long voice, text and position prompts
//! on the packed kernels by splitting their input on the device.
use std::borrow::Borrow;
use xn::{Backend, BackendQ, ModuleT, Result, Tensor, nn};

#[derive(Clone)]
pub struct TiledQ8<Q>(std::marker::PhantomData<Q>);

pub struct Projection<L>(L);

impl<Q: BackendQ<T = f32>> BackendQ for TiledQ8<Q> {
    type T = f32;
    type B = Q::B;
    type LinearQ = Projection<Q::LinearQ>;

    fn linear_load<V: Borrow<nn::Path<Self::B>>>(
        path: V,
        input: usize,
        output: usize,
    ) -> Result<Self::LinearQ> {
        // Delegate to the packed GGUF loader, avoiding a dense load and requantization.
        Q::linear_load(path, input, output).map(Projection)
    }

    fn from_linear(linear: nn::Linear<f32, Q::B>) -> Result<Self::LinearQ> {
        Q::from_linear(linear).map(Projection)
    }
}

impl<L: ModuleT<T = f32>> ModuleT for Projection<L> {
    type T = f32;
    type B = L::B;

    fn forward(&self, input: &Tensor<f32, L::B>) -> Result<Tensor<f32, L::B>> {
        tiled_q8(input, |tile| self.0.forward(tile))
    }
}

fn tiled_q8<B: Backend>(
    input: &Tensor<f32, B>,
    project: impl Fn(&Tensor<f32, B>) -> Result<Tensor<f32, B>>,
) -> Result<Tensor<f32, B>> {
    const ROWS: usize = 16;
    let columns = input.dim(xn::D::Minus1)?;
    if columns == 0 || input.elem_count() / columns <= ROWS {
        return project(input);
    }
    // ASR uses [frames, channels], TTS uses [batch, frames, channels].
    // A linear layer acts independently on every row, including across batches.
    let frames = input.elem_count() / columns;
    let flat = input.reshape((frames, columns))?;
    let mut tiles = Vec::with_capacity(frames.div_ceil(ROWS));
    for start in (0..frames).step_by(ROWS) {
        let slice = flat
            .narrow(0, start..(start + ROWS).min(frames))?
            .contiguous()?;
        tiles.push(project(&slice)?);
    }
    let output = Tensor::cat(&tiles.iter().collect::<Vec<_>>(), 0)?;
    let mut dims = input.dims().to_vec();
    *dims.last_mut().unwrap() = output.dims2()?.1;
    output.reshape(dims)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_bound_rows_and_preserve_order() -> Result<()> {
        for frames in [1, 16, 17, 60] {
            let data: Vec<_> = (0..frames * 32).map(|i| i as f32).collect();
            let x = Tensor::from_vec(data.clone(), (frames, 32), &xn::CPU)?;
            let result = tiled_q8(&x, |tile| {
                assert!((1..=16).contains(&tile.dims()[0]));
                Ok(tile.clone())
            })?;
            assert_eq!(result.to_vec()?, data);
        }
        Ok(())
    }

    #[test]
    fn batched_voice_projection_restores_output_shape() -> Result<()> {
        let x = Tensor::from_vec(
            (0..2 * 19 * 32).map(|i| (i % 43) as f32).collect(),
            (2, 19, 32),
            &xn::CPU,
        )?;
        let weight = Tensor::from_vec(
            (0..8 * 32).map(|i| (i % 13) as f32).collect(),
            (8, 32),
            &xn::CPU,
        )?;
        let layer = TiledQ8::<xn::Unquantized<f32, xn::CpuDevice>>::from_linear(nn::Linear::new(
            weight.clone(),
        ))?;
        let y = layer.forward(&x)?;
        assert_eq!(y.dims(), &[2, 19, 8]);
        assert_eq!(y.to_vec()?, x.matmul_t(&weight)?.to_vec()?);
        Ok(())
    }
}

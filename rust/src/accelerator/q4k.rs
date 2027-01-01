//! Packed GGUF flow projections for the xn CUDA backend. Keep the original
//! 144-byte blocks on the device and run on the same stream as the codec.
use cudarc::{
    driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::{borrow::Borrow, sync::Arc};
use xn::{BackendQ, CudaDevice, ModuleT, Result, Tensor, nn, quantized::GgmlDType};

#[derive(Clone, Copy)]
pub struct Q4K;

pub struct Projection {
    blocks: CudaSlice<u8>,
    kernel: CudaFunction,
    device: CudaDevice,
    n: u32,
    k: u32,
}

impl BackendQ for Q4K {
    type T = f32;
    type B = CudaDevice;
    type LinearQ = Projection;

    fn linear_load<V: Borrow<nn::Path<CudaDevice>>>(
        path: V,
        k: usize,
        n: usize,
    ) -> Result<Projection> {
        let path = path.borrow();
        let Some(weight) = path.qtensor("weight")? else {
            xn::bail!("Expected a packed Q4_K weight")
        };
        if weight.dtype() != GgmlDType::Q4K
            || weight.shape().dims2()? != (n, k)
            || !k.is_multiple_of(256)
            || k == 0
            || n == 0
            || n.checked_mul(k).is_none_or(|v| v > u32::MAX as usize)
        {
            xn::bail!("Expected a row-aligned Q4_K matrix of shape [{n}, {k}]")
        }
        let bytes = weight.data()?;
        if bytes.len() != n * k / 256 * 144 {
            xn::bail!("Invalid Q4_K matrix payload")
        }
        let device = path.device().clone();
        let stream = device.stream();
        let blocks = stream.clone_htod(bytes.as_ref())?;
        let ptx = Ptx::from_src(include_str!(concat!(env!("OUT_DIR"), "/q4k.ptx")));
        let kernel = stream.context().load_module(ptx)?.load_function("q4k")?;
        Ok(Projection {
            blocks,
            kernel,
            device,
            n: n as u32,
            k: k as u32,
        })
    }

    fn from_linear(_: nn::Linear<f32, CudaDevice>) -> Result<Projection> {
        xn::bail!("CUDA Q4_K requires GGUF weights, refusing to requantize a dense layer")
    }
}

impl ModuleT for Projection {
    type T = f32;
    type B = CudaDevice;

    #[allow(unsafe_code)]
    fn forward(&self, x: &Tensor<f32, CudaDevice>) -> Result<Tensor<f32, CudaDevice>> {
        let stream = self.device.stream();
        if !Arc::ptr_eq(stream, x.device().stream()) || x.dim(xn::D::Minus1)? != self.k as usize {
            xn::bail!("CUDA Q4_K input device or width mismatch")
        }
        let src = x.storage()?;
        if src.len() != x.elem_count() || !Arc::ptr_eq(stream, src.data.stream()) {
            xn::bail!("CUDA Q4_K input storage mismatch")
        }
        let rows = x.elem_count() / self.k as usize;
        if rows == 0
            || rows > 4 * 65535
            || x.elem_count() > u32::MAX as usize
            || rows > (u32::MAX / self.n) as usize
        {
            xn::bail!("CUDA Q4_K projection exceeds kernel dimensions")
        }
        let m = rows as u32;
        let mut shape = x.dims().to_vec();
        *shape.last_mut().unwrap() = self.n as usize;
        let config = LaunchConfig {
            grid_dim: (self.n.div_ceil(4), m.div_ceil(4), 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: four complete warps cover four output columns. Every
        // valid (row, column) is written before any use on this stream.
        let out = unsafe { Tensor::<f32, _>::alloc_uninit(xn::Shape::from(shape), &self.device)? };
        {
            let mut dst = out.storage_mut()?;
            let mut launch = stream.launch_builder(&self.kernel);
            launch
                .arg(&src.data)
                .arg(&self.blocks)
                .arg(&mut dst.data)
                .arg(&m)
                .arg(&self.n)
                .arg(&self.k);
            // SAFETY: argument order matches q4k.cu. Matrix lengths, row
            // alignment and u32 index bounds are checked above. The device
            // allocations are retained by cudarc through the launch.
            unsafe { launch.launch(config) }?;
        }
        Ok(out)
    }
}

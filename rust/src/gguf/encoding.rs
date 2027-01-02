//! GGML on-disk types. Some numeric tags have a different meaning in
//! third-party forks. Follow upstream GGML for Q2_0, F8_E4M3 and PTQ1_0.
use anyhow::{Result, ensure};
use rlx_gguf::{GgmlType as Ty, bytes_for_public, dequant_typed};

#[derive(Clone, Copy, Debug)]
pub enum Encoding {
    Block(Ty),
    F8,
}

impl Encoding {
    pub fn new(tag: u32) -> Result<Self> {
        Ok(match tag {
            43 => Self::F8,
            143 => Self::Block(Ty::PTQ1_0),
            0..=3 | 6..=30 | 34..=35 | 39..=42 => Self::Block(Ty::from_u32(tag)?),
            _ => anyhow::bail!("Unsupported or retired GGML tensor type {tag}"),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F8 => "F8_E4M3",
            Self::Block(t) => t.name(),
        }
    }

    pub fn dimensions(self) -> (usize, usize) {
        let Self::Block(ty) = self else { return (1, 1) };
        match ty {
            Ty::Q8_1 => (32, 36),
            Ty::Q2_0 => (64, 18),
            Ty::NVFP4 => (64, 36),
            _ => [1, 32, 128, 256]
                .into_iter()
                .find_map(|n| bytes_for_public(ty, n).map(|size| (n, size)))
                .expect("validated GGML type"),
        }
    }

    pub fn decode(self, bytes: &[u8], n: usize) -> Result<Vec<f32>> {
        let (block, size) = self.dimensions();
        ensure!(
            n.is_multiple_of(block) && bytes.len() == n / block * size,
            "Invalid {} payload",
            self.name()
        );
        let mut out = Vec::with_capacity(n);
        match self {
            Self::Block(Ty::I64) => out.extend(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&v| i64::from_le_bytes(v) as f32),
            ),
            Self::Block(Ty::F64) => out.extend(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&v| f64::from_le_bytes(v) as f32),
            ),
            Self::F8 => {
                for &v in bytes {
                    ensure!(v & 127 != 127, "Invalid E4M3 weight");
                    out.push(rlx_gguf::mx_dequant::e4m3_scale_to_f32(v));
                }
            }
            Self::Block(Ty::Q8_1 | Ty::Q2_0) => {
                for chunk in bytes.chunks_exact(size) {
                    let scale = half::f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                    if block == 32 {
                        // Skip the stored scaled sum, used only for dot products.
                        out.extend(chunk[4..].iter().map(|&q| scale * q as i8 as f32));
                    } else {
                        for &q in &chunk[2..] {
                            out.extend(
                                [0, 2, 4, 6]
                                    .map(|shift| scale * (((q >> shift) & 3u8) as f32 - 1.)),
                            );
                        }
                    }
                }
            }
            Self::Block(Ty::MXFP4 | Ty::NVFP4) => {
                // GGML stores all scales first, and low nibbles precede the
                // high ones within each group of 32 (MX) or 16 (NV).
                const FP4: [f32; 16] = [
                    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
                ];
                let groups = if block == 32 { 1 } else { 4 };
                for chunk in bytes.chunks_exact(size) {
                    let (scales, qs) = chunk.split_at(groups);
                    for (&e, values) in scales.iter().zip(qs.chunks_exact(block / groups / 2)) {
                        let scale = if groups == 1 {
                            if e < 2 {
                                f32::from_bits((1 << 22) << e)
                            } else {
                                // E8M0, including the largest finite exponent.
                                f32::from_bits((e as u32 - 1) << 23) * 2.
                            }
                        } else {
                            rlx_gguf::mx_dequant::e4m3_scale_to_f32(e & 127)
                        };
                        for shift in [0, 4] {
                            out.extend(
                                values
                                    .iter()
                                    .map(|&q| scale * FP4[((q >> shift) & 15u8) as usize]),
                            );
                        }
                    }
                }
            }
            Self::Block(t) => return dequant_typed(t, bytes, n, "speech GGUF"),
        }
        Ok(out)
    }
}

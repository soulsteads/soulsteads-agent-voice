//! A seekable GGUF view for Candle and xn. Native tensors keep their original
//! offsets. For additional formats only, point the directory entry at a virtual
//! FP32 region after EOF, decoding that tensor on demand. No temporary model
//! file, changes to the original checkpoint, or whole-model expansion.
use super::Source;
use super::encoding::Encoding;
use anyhow::{Context, Result, bail, ensure};
use byteorder::{LittleEndian as LE, ReadBytesExt};
use std::{
    collections::BTreeMap,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

struct Region {
    dtype: Encoding,
    physical: u64,
    size: usize,
    elements: usize,
}

pub struct Reader {
    source: Source,
    pub bytes: u64,
    pub formats: BTreeMap<String, usize>,
    header: Vec<u8>,
    regions: BTreeMap<u64, Region>,
    pos: u64,
    end: u64,
}

// Locate the dtype and offset fields without interpreting or re-encoding
// metadata. In GGUF v1 lengths and dimensions are 32 bits.
struct Directory {
    source: Source,
    v1: bool,
    bytes: u64,
}
impl Directory {
    fn length(&mut self) -> Result<u64> {
        Ok(if self.v1 {
            self.source.read_u32::<LE>()? as u64
        } else {
            self.source.read_u64::<LE>()?
        })
    }
    fn skip(&mut self, n: u64) -> Result<()> {
        ensure!(
            self.source
                .stream_position()?
                .checked_add(n)
                .is_some_and(|end| end <= self.bytes),
            "Truncated GGUF header"
        );
        self.source.seek(SeekFrom::Current(n.try_into()?))?;
        Ok(())
    }
    fn skip_value(&mut self, ty: u32, count: u64, depth: u32) -> Result<()> {
        ensure!(
            depth <= 8 && count <= self.bytes,
            "Invalid GGUF metadata array"
        );
        let width = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 | 9 => {
                for _ in 0..count {
                    if ty == 8 {
                        let n = self.length()?;
                        self.skip(n)?;
                    } else {
                        let element = self.source.read_u32::<LE>()?;
                        let n = self.length()?;
                        self.skip_value(element, n, depth + 1)?;
                    }
                }
                return Ok(());
            }
            _ => bail!("Unsupported GGUF metadata type {ty}"),
        };
        self.skip(count.checked_mul(width).context("Metadata overflow")?)
    }
}

impl Reader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut source = Source::open(path)?;
        let bytes = source.seek(SeekFrom::End(0))?;
        source.rewind()?;
        let magic = source.read_u32::<LE>()?;
        ensure!(
            magic != 0x67676d6c,
            "This is legacy GGML, even if the filename ends in .gguf. Use a Candle-compatible GGUF checkpoint"
        );
        ensure!(magic == 0x46554747, "Expected little-endian GGUF");
        let version = source.read_u32::<LE>()?;
        ensure!(
            (1..=3).contains(&version),
            "Unsupported GGUF version {version}"
        );
        let mut d = Directory {
            source,
            v1: version == 1,
            bytes,
        };
        let tensors = d.length()?;
        let metadata = d.length()?;
        let mut alignment = 32u64;
        for _ in 0..metadata {
            let n = d.length()?;
            ensure!(n <= 65536, "Invalid GGUF metadata key");
            let mut key = vec![0; n as usize];
            d.source.read_exact(&mut key)?;
            let ty = d.source.read_u32::<LE>()?;
            if key == b"general.alignment" {
                alignment = match ty {
                    0 | 1 => d.source.read_u8()? as u64,
                    2 | 3 => d.source.read_u16::<LE>()? as u64,
                    4 | 5 => d.source.read_u32::<LE>()? as u64,
                    _ => bail!("Invalid GGUF alignment type"),
                };
                ensure!(
                    alignment.is_power_of_two() && alignment <= 1 << 20,
                    "Invalid GGUF alignment"
                );
            } else {
                d.skip_value(ty, 1, 0)?;
            }
        }
        let mut formats = BTreeMap::new();
        let mut entries = Vec::new();
        for _ in 0..tensors {
            let len = d.length()?;
            d.skip(len)?;
            let rank = d.source.read_u32::<LE>()?;
            ensure!(rank <= 8, "Invalid GGUF tensor rank");
            let mut elements = 1usize;
            let mut width = 1;
            for i in 0..rank {
                let dim = usize::try_from(d.length()?)?;
                if i == 0 {
                    width = dim;
                }
                elements = elements
                    .checked_mul(dim)
                    .context("GGUF dimensions overflow")?;
            }
            let at = d.source.stream_position()?;
            let tag = d.source.read_u32::<LE>()?;
            let dtype = Encoding::new(tag)?;
            let offset = d.source.read_u64::<LE>()?;
            let (block, block_bytes) = dtype.dimensions();
            ensure!(
                elements > 0 && elements <= isize::MAX as usize / 8 && width.is_multiple_of(block),
                "Invalid {} tensor shape",
                dtype.name()
            );
            let size = elements / block * block_bytes;
            *formats.entry(dtype.name().to_owned()).or_default() += 1;
            entries.push((
                at,
                tag,
                Region {
                    dtype,
                    physical: offset,
                    size,
                    elements,
                },
            ));
        }
        let header_len = d.source.stream_position()?;
        let base = header_len.next_multiple_of(alignment);
        let mut header = Vec::new();
        let mut regions = BTreeMap::new();
        let mut end = bytes;
        for (at, tag, mut region) in entries {
            region.physical = base
                .checked_add(region.physical)
                .context("GGUF offset overflow")?;
            ensure!(
                region
                    .physical
                    .checked_add(region.size as u64)
                    .is_some_and(|v| v <= bytes),
                "Truncated GGUF tensor"
            );
            if matches!(tag, 0..=3 | 6..=8 | 10..=14 | 30) {
                continue;
            }
            if header.is_empty() {
                header.resize(header_len.try_into()?, 0);
                d.source.rewind()?;
                d.source.read_exact(&mut header)?;
            }
            let start = end
                .checked_next_multiple_of(alignment)
                .context("GGUF offset overflow")?;
            end = start
                .checked_add(region.elements as u64 * 4)
                .context("GGUF offset overflow")?;
            regions.insert(start, region);
            let at = at as usize;
            header[at..at + 4].fill(0); // GGML_TYPE_F32
            header[at + 4..at + 12].copy_from_slice(&(start - base).to_le_bytes());
        }
        d.source.rewind()?;
        Ok(Self {
            source: d.source,
            bytes,
            formats,
            header,
            regions,
            pos: 0,
            end,
        })
    }

    pub fn translated_count(&self) -> usize {
        self.regions.len()
    }

    pub fn translated(&self) -> bool {
        !self.regions.is_empty()
    }
}

impl Region {
    fn decode(&self, source: &mut Source, offset: usize, dst: &mut [u8]) -> Result<usize> {
        // Work in complete blocks, including for unaligned or partial reads.
        let (block, bytes_per_block) = self.dtype.dimensions();
        let from = offset / (4 * block);
        let limit = (self.elements * 4 - offset).min(dst.len()).min(4 << 20);
        let to = (offset + limit).div_ceil(4 * block);

        source.seek(SeekFrom::Start(
            self.physical + (from * bytes_per_block) as u64,
        ))?;
        let mut bytes = vec![0; (to - from) * bytes_per_block];
        source.read_exact(&mut bytes)?;
        let n = (to - from) * block;
        let values = self.dtype.decode(&bytes, n)?;
        ensure!(values.len() == n, "Invalid decoded GGUF tensor");
        let skip = offset % (4 * block);
        #[cfg(target_endian = "little")]
        dst[..limit].copy_from_slice(&bytemuck::cast_slice::<f32, u8>(&values)[skip..skip + limit]);
        #[cfg(target_endian = "big")]
        for (d, v) in dst[..limit]
            .iter_mut()
            .zip(values.into_iter().flat_map(f32::to_le_bytes).skip(skip))
        {
            *d = v;
        }
        Ok(limit)
    }
}

impl Read for Reader {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if !self.translated() {
            return self.source.read(dst);
        }
        if self.pos >= self.end || dst.is_empty() {
            return Ok(0);
        }
        let n = if self.pos < self.header.len() as u64 {
            (&self.header[self.pos as usize..]).read(dst)?
        } else if self.pos < self.bytes {
            if self.source.stream_position()? != self.pos {
                self.source.seek(SeekFrom::Start(self.pos))?;
            }
            self.source.read(dst)?
        } else if let Some((&start, region)) = self.regions.range(..=self.pos).next_back()
            && self.pos - start < (region.elements * 4) as u64
        {
            region
                .decode(&mut self.source, (self.pos - start) as usize, dst)
                .map_err(io::Error::other)?
        } else {
            let next = self
                .regions
                .range(self.pos..)
                .next()
                .map_or(self.end, |(&start, _)| start);
            let gap = dst.len().min((next - self.pos) as usize);
            dst[..gap].fill(0);
            gap
        };
        self.pos += n as u64;
        Ok(n)
    }
}
impl Seek for Reader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        if !self.translated() {
            return self.source.seek(pos);
        }
        self.pos = match pos {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::End(n) => self.end.checked_add_signed(n),
            SeekFrom::Current(n) => self.pos.checked_add_signed(n),
        }
        .ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.pos)
    }
}
impl xn::nn::var_builder::Reader for Reader {}

#[cfg(test)]
mod tests {
    use super::*;
    use byteorder::WriteBytesExt;
    use candle_core::{Device, quantized::gguf_file::Content};
    use std::{fs::File, io::Write};

    // Independent block sizes from ggml-common.h, including types that
    // neither Candle nor xn can serialize. Storage order is GGML order.
    const TYPES: &[(u32, usize, usize)] = &[
        (0, 1, 4),
        (1, 1, 2),
        (2, 32, 18),
        (3, 32, 20),
        (6, 32, 22),
        (7, 32, 24),
        (8, 32, 34),
        (9, 32, 36),
        (10, 256, 84),
        (11, 256, 110),
        (12, 256, 144),
        (13, 256, 176),
        (14, 256, 210),
        (15, 256, 292),
        (16, 256, 66),
        (17, 256, 74),
        (18, 256, 98),
        (19, 256, 50),
        (20, 32, 18),
        (21, 256, 110),
        (22, 256, 82),
        (23, 256, 136),
        (24, 1, 1),
        (25, 1, 2),
        (26, 1, 4),
        (27, 1, 8),
        (28, 1, 8),
        (29, 256, 56),
        (30, 1, 2),
        (34, 256, 54),
        (35, 256, 66),
        (39, 32, 17),
        (40, 64, 36),
        (41, 128, 18),
        (42, 64, 18),
        (43, 1, 1),
        (143, 128, 28),
    ];

    fn fixture(path: &Path, entries: &[(u32, usize, Vec<u8>)]) -> Result<()> {
        let mut file = File::create(path)?;
        file.write_all(b"GGUF")?;
        file.write_u32::<LE>(3)?;
        file.write_u64::<LE>(entries.len() as u64)?;
        file.write_u64::<LE>(0)?;
        let mut payload = Vec::new();
        for (tag, n, bytes) in entries {
            let name = format!("tensor_{tag}");
            file.write_u64::<LE>(name.len() as u64)?;
            file.write_all(name.as_bytes())?;
            file.write_u32::<LE>(1)?;
            file.write_u64::<LE>(*n as u64)?;
            file.write_u32::<LE>(*tag)?;
            file.write_u64::<LE>(payload.len() as u64)?;
            payload.extend_from_slice(bytes);
            payload.resize(payload.len().next_multiple_of(32), 0);
        }
        let base = file.stream_position()?.next_multiple_of(32);
        file.seek(SeekFrom::Start(base))?;
        file.write_all(&payload)?;
        Ok(())
    }

    #[test]
    fn every_standard_type_reaches_both_tensor_loaders() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("weights.gguf");
        let entries: Vec<_> = TYPES
            .iter()
            .map(|&(tag, n, size)| (tag, n, vec![0; size]))
            .collect();
        fixture(&path, &entries)?;
        let mut file = Reader::open(&path)?;
        assert_eq!(file.formats.len(), TYPES.len());
        let content = Content::read(&mut file)?;
        let vb = xn::nn::VB::load_gguf(Reader::open(&path)?, xn::CPU)?;
        for &(tag, n, size) in TYPES.iter().rev() {
            assert_eq!(Encoding::new(tag)?.dimensions(), (n, size), "{tag}");
            let name = format!("tensor_{tag}");
            let data = content
                .tensor(&mut file, &name, &Device::Cpu)?
                .dequantize(&Device::Cpu)?
                .to_vec1::<f32>()?;
            let other = vb.qtensor(&name)?.unwrap().dequantize()?;
            assert_eq!(data.len(), n);
            assert_eq!(data, other, "{name}");
            assert!(data.iter().all(|v| v.is_finite()));
        }
        Ok(())
    }

    #[test]
    fn translated_view_keeps_partial_reads_and_mixed_offsets() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("weights.gguf");
        let mut q8 = vec![0, 60, 0, 0];
        q8.extend(0..32u8);
        let entries = [
            (9, 32, q8),
            (0, 1, 1.5f32.to_le_bytes().to_vec()),
            (43, 2, vec![0x38, 0xc0]),
        ];
        fixture(&path, &entries)?;
        let mut file = Reader::open(&path)?;
        let content = Content::read(&mut file)?;
        let start = content.tensor_data_offset + content.tensor_infos["tensor_9"].offset;
        file.seek(SeekFrom::Start(start + 5))?;
        let mut result = [0; 13];
        file.read_exact(&mut result)?;
        let floats: Vec<_> = (0..32).flat_map(|v| (v as f32).to_le_bytes()).collect();
        assert_eq!(&result, &floats[5..18]);
        for (name, expected) in [("tensor_43", vec![1., -2.]), ("tensor_0", vec![1.5])] {
            let data = content
                .tensor(&mut file, name, &Device::Cpu)?
                .dequantize(&Device::Cpu)?
                .to_vec1::<f32>()?;
            assert_eq!(data, expected);
        }
        Ok(())
    }

    #[test]
    fn fp4_groups_and_q2_codes_follow_ggml_order() -> Result<()> {
        let mut mx = vec![127];
        mx.extend([0xa1; 16]);
        let values = Encoding::new(39)?.decode(&mx, 32)?;
        assert_eq!(values[..16], [0.5; 16]);
        assert_eq!(values[16..], [-1.; 16]);
        let mut nv = vec![56, 64, 72, 80];
        nv.extend([0x43; 32]);
        let values = Encoding::new(40)?.decode(&nv, 64)?;
        for (group, scale) in values.as_chunks::<16>().0.iter().zip([1., 2., 4., 8.]) {
            assert_eq!(group[..8], [1.5 * scale; 8]);
            assert_eq!(group[8..], [2. * scale; 8]);
        }
        let mut q2 = vec![0, 60];
        q2.extend([0xe4; 16]);
        assert_eq!(
            Encoding::new(42)?.decode(&q2, 64)?,
            [-1., 0., 1., 2.].repeat(16)
        );
        Ok(())
    }

    #[test]
    fn rejects_retired_tags_partial_blocks_and_truncation() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("bad.gguf");
        for (tag, n) in [(31, 256), (36, 256), (23, 255), (20, 64), (0, usize::MAX)] {
            fixture(&path, &[(tag, n, vec![0; 16])])?;
            assert!(Reader::open(&path).is_err(), "{tag}");
        }
        Ok(())
    }
}

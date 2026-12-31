//! In-process Rust codecs. Uploads are byte buffers, never filenames or playlists.
use crate::vad::{Detector, Settings};
use anyhow::{Context, Result, bail, ensure};
use rubato::{FftFixedInOut, Resampler};
use std::io::Cursor;
use symphonia::core::{
    audio::SampleBuffer,
    codecs::{CODEC_TYPE_OPUS, DecoderOptions},
    errors::Error as DecodeError,
    formats::FormatOptions,
    io::MediaSourceStream,
    meta::MetadataOptions,
    probe::Hint,
};

const RATE: usize = 24_000;
const SECONDS: usize = 600;

fn resample(pcm: Vec<i16>, rate: usize, target: usize) -> Result<Vec<i16>> {
    ensure!(
        (4000..=192000).contains(&rate) && matches!(target, 16000 | 24000),
        "Invalid rate"
    );
    ensure!(
        !pcm.is_empty() && pcm.len() <= rate * SECONDS,
        "Invalid duration"
    );
    if rate == target {
        return Ok(pcm);
    }
    let mut filter = FftFixedInOut::<f32>::new(rate, target, 1024, 1)?;
    let mut block = vec![0.; filter.input_frames_next()];
    let mut result = filter.output_buffer_allocate(true);
    let len = (pcm.len() * target).div_ceil(rate);
    let mut out = Vec::with_capacity(len);
    let mut skip = filter.output_delay();
    // Zero-pad the last block and drain the filter's overlap once.
    for chunk in pcm.chunks(block.len()).chain(std::iter::once(&[][..])) {
        block.fill(0.);
        for (s, &x) in block.iter_mut().zip(chunk) {
            *s = x as f32;
        }
        let (_, n) = filter.process_into_buffer(&[&block], &mut result, None)?;
        out.extend(
            result[0][skip..n]
                .iter()
                .take(len - out.len())
                .map(|x| x.round() as i16),
        );
        skip = 0;
    }
    ensure!(out.len() == len, "Short resample");
    Ok(out)
}

fn append_mono(out: &mut Vec<i16>, samples: &[f32], channels: usize, rate: usize) -> Result<()> {
    ensure!(
        (1..=32).contains(&channels) && (4000..=192000).contains(&rate),
        "Invalid audio layout"
    );
    ensure!(
        out.len() + samples.len() / channels <= SECONDS * rate,
        "Audio exceeds ten minutes"
    );
    out.extend(
        samples
            .chunks_exact(channels)
            .map(|frame| (frame.iter().sum::<f32>() * (32768. / channels as f32)).round() as i16),
    );
    Ok(())
}

fn ogg_opus(bytes: &[u8], rate: i32) -> Result<Vec<i16>> {
    use opus_pure::{MAX_PACKET_SAMPLES, OggOpusReader, Trim};
    let mut reader = OggOpusReader::new_strict(Cursor::new(bytes))?;
    let channels = reader.head().channel_count as usize;
    let mut decoder = reader.head().decoder(rate)?;
    let mut trim = Trim::new(reader.head(), rate, channels)?;
    let mut block = vec![0.; MAX_PACKET_SAMPLES * channels];
    let mut out = Vec::new();
    for packet in reader.packets() {
        let packet = packet?;
        let n = decoder.decode(&packet.data, MAX_PACKET_SAMPLES, &mut block)?;
        append_mono(
            &mut out,
            trim.keep(&packet, &block[..n * channels]),
            channels,
            rate as usize,
        )?;
    }
    ensure!(!out.is_empty(), "Empty Opus stream");
    Ok(out)
}

pub fn read_pcm(bytes: Vec<u8>, target: i32) -> Result<Vec<i16>> {
    if bytes.starts_with(b"OggS")
        && bytes[..bytes.len().min(512)]
            .windows(8)
            .any(|w| w == b"OpusHead")
    {
        return ogg_opus(&bytes, target);
    }
    let stream = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut format = symphonia::default::get_probe()
        .format(
            &Hint::new(),
            stream,
            &FormatOptions {
                enable_gapless: true,
                ..Default::default()
            },
            &MetadataOptions::default(),
        )?
        .format;
    let track = format
        .tracks()
        .iter()
        .find(|t| {
            t.codec_params.codec == CODEC_TYPE_OPUS
                || symphonia::default::get_codecs()
                    .get_codec(t.codec_params.codec)
                    .is_some()
        })
        .context("Missing audio track")?;
    let id = track.id;
    let info = &track.codec_params;
    let mut pcm = vec![];
    if info.codec == CODEC_TYPE_OPUS {
        // WebM microphone uploads carry raw Opus packets.
        let channels = info.channels.context("Missing Opus layout")?.count();
        let mut decoder = opus_pure::OpusDecoder::new(target, channels)?;
        let mut block = vec![0.; opus_pure::MAX_PACKET_SAMPLES * channels];
        while let Some(packet) = next_packet(format.as_mut())? {
            if packet.track_id() != id {
                continue;
            }
            let n = decoder.decode(&packet.data, opus_pure::MAX_PACKET_SAMPLES, &mut block)?;
            append_mono(&mut pcm, &block[..n * channels], channels, target as usize)?;
        }
        ensure!(!pcm.is_empty(), "Empty WebM stream");
        return Ok(pcm);
    }
    let mut decoder = symphonia::default::get_codecs().make(info, &DecoderOptions::default())?;
    let mut rate = None;
    while let Some(packet) = next_packet(format.as_mut())? {
        if packet.track_id() != id {
            continue;
        }
        let decoded = decoder.decode(&packet)?;
        let spec = *decoded.spec();
        ensure!(
            *rate.get_or_insert(spec.rate) == spec.rate,
            "Sample rate changed"
        );
        let mut samples = SampleBuffer::<f32>::new(decoded.frames() as u64, spec);
        samples.copy_interleaved_ref(decoded);
        append_mono(
            &mut pcm,
            samples.samples(),
            spec.channels.count(),
            spec.rate as usize,
        )?;
    }
    resample(pcm, rate.context("No audio")? as usize, target as usize)
}

fn next_packet(
    reader: &mut dyn symphonia::core::formats::FormatReader,
) -> Result<Option<symphonia::core::formats::Packet>> {
    match reader.next_packet() {
        Ok(p) => Ok(Some(p)),
        Err(DecodeError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(e.into()),
    }
}
pub fn decode(bytes: Vec<u8>, filter: Option<Settings>) -> Result<Vec<i16>> {
    let pcm = read_pcm(bytes, 16000)?;
    ensure!(
        !pcm.is_empty() && pcm.len() <= 600 * 16000,
        "Invalid audio duration"
    );
    Ok(match filter {
        Some(settings) => Detector::new(settings).filter(&pcm),
        None => pcm,
    })
}

pub fn format(name: &str) -> Result<(&'static str, &'static str)> {
    Ok(match name {
        "wav" => ("wav", "audio/wav"),
        "pcm" => ("s16le", "audio/pcm"),
        "mp3" => ("mp3", "audio/mpeg"),
        "opus" => ("opus", "audio/ogg"),
        "aac" => ("adts", "audio/aac"),
        "flac" => ("flac", "audio/flac"),
        _ => bail!("Unknown format"),
    })
}

pub fn encode(bytes: Vec<u8>, rate: i32, fmt: &str) -> Result<Vec<u8>> {
    ensure!(bytes.len().is_multiple_of(2), "Truncated PCM");
    let pcm = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    let samples = resample(pcm, rate as usize, RATE)?;
    let floats = || {
        samples
            .iter()
            .map(|&v| v as f32 / 32768.)
            .collect::<Vec<_>>()
    };
    let mut output = Vec::new();
    match fmt {
        "wav" => return wav(&samples, RATE as u32),
        "s16le" => return Ok(samples.into_iter().flat_map(i16::to_le_bytes).collect()),
        "mp3" => {
            use rusty_mp3::{Mp3Encoder, Mp3EncoderConfig};
            let mut enc = Mp3Encoder::new(Mp3EncoderConfig {
                bitrate_kbps: 96,
                vbr_quality: None,
            });
            enc.push_pcm_f32(&floats(), 1, RATE as u32)?;
            enc.finish();
            while let Ok(packet) = enc.next_packet() {
                output.extend_from_slice(&packet)
            }
        }
        "adts" => {
            use rusty_aac::{AacEncoder, AacEncoderConfig, AdtsHeader, write_adts_header};
            let mut enc = AacEncoder::new(AacEncoderConfig {
                bitrate_bps: 64000,
                ..Default::default()
            });
            enc.push_pcm(&floats(), 1, RATE as u32)?;
            enc.finish();
            while let Ok(packet) = enc.next_packet() {
                output.extend(write_adts_header(&AdtsHeader {
                    object_type: 2,
                    sample_rate: RATE as u32,
                    channels: 1,
                    frame_length: 7 + packet.data.len(),
                    header_len: 7,
                }));
                output.extend(packet.data);
            }
        }
        "opus" => {
            let mut enc =
                opus_pure::OpusEncoder::new(RATE as i32, 1, opus_pure::Application::Audio)?;
            enc.bitrate_bps = 48000;
            output = enc.encode_ogg(&floats(), Vec::new())?;
        }
        "flac" => {
            use flacenc::{component::BitRepr, error::Verify};
            let config = flacenc::config::Encoder::default()
                .into_verified()
                .map_err(|_| anyhow::anyhow!("Invalid FLAC encoder configuration"))?;
            let signal: Vec<_> = samples.into_iter().map(i32::from).collect();
            let source = flacenc::source::MemSource::from_samples(&signal, 1, 16, RATE);
            let mut stream =
                flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            // flacenc includes the short final frame in the minimum. RFC 9639
            // excludes it, and readers use min == max to identify fixed blocking.
            stream
                .stream_info_mut()
                .set_block_sizes(config.block_size, config.block_size)?;
            let mut sink = flacenc::bitsink::ByteSink::new();
            stream.write(&mut sink)?;
            output.extend_from_slice(sink.as_slice());
        }
        _ => bail!("Unknown codec"),
    }
    ensure!(!output.is_empty(), "Encoder produced no packets");
    Ok(output)
}
pub fn wav(samples: &[i16], rate: u32) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    let mut wav = hound::WavWriter::new(
        &mut out,
        hound::WavSpec {
            channels: 1,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for sample in samples {
        wav.write_sample(*sample)?;
    }
    wav.finalize()?;
    Ok(out.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wav_round_trip_and_silence() {
        let wav = encode(vec![0; 44100], 22050, "wav").unwrap();
        assert_eq!(decode(wav.clone(), None).unwrap().len(), 16000);
        assert!(decode(wav, Some(Settings::default())).unwrap().is_empty());
    }
    #[test]
    fn raw_and_invalid_format() {
        assert_eq!(encode(vec![0; 32000], 16000, "s16le").unwrap().len(), 48000);
        assert!(format("xyz").is_err());
    }
}

#[cfg(test)]
mod codecs {
    use super::*;

    #[test]
    fn every_output_format_round_trips_without_a_subprocess() -> Result<()> {
        let input: Vec<u8> = (0..24000)
            .flat_map(|i| (((i as f32 * 0.0864).sin() * 8000.) as i16).to_le_bytes())
            .collect();
        for name in ["wav", "mp3", "opus", "flac", "aac"] {
            let (codec, _) = format(name)?;
            let data = encode(input.clone(), 24000, codec)?;
            let samples = read_pcm(data, 16000).with_context(|| format!("Decoding {name}"))?;
            assert!(
                (15000..=18500).contains(&samples.len()),
                "{name} duration {}",
                samples.len()
            );
            assert!(samples.iter().any(|&s| s > 1000), "{name} was silent");
        }
        Ok(())
    }

    #[test]
    fn reject_invalid_inputs_and_resample_short_clips() -> Result<()> {
        assert!(read_pcm(vec![1, 2, 3], 16000).is_err());
        assert!(encode(vec![1], 24000, "wav").is_err());
        assert!(resample(vec![0; 16], 0, 24000).is_err());
        assert_eq!(resample(vec![1; 2205], 22050, 24000)?.len(), 2400);
        Ok(())
    }
}

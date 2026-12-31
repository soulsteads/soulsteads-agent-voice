use crate::vad::{Detector, Settings};
use anyhow::{Result, bail, ensure};
use sherpa_onnx::LinearResampler;
use std::{
    io::{Cursor, Write},
    process::{Command, Stdio},
};

// Keep codecs in FFmpeg. Never open a filename or URL from a request.
fn convert(data: Vec<u8>, input: &[&str], output: &[&str]) -> Result<Vec<u8>> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "pipe",
            "-threads",
            "1",
        ])
        .args(input)
        .args(["-i", "pipe:0", "-vn", "-ac", "1"])
        .args(output)
        .arg("pipe:1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(&data));
    let output = child.wait_with_output()?;
    let _ = writer.join();
    ensure!(
        output.status.success() && !output.stdout.is_empty(),
        "Invalid audio"
    );
    Ok(output.stdout)
}

fn resample(pcm: Vec<i16>, rate: i32, target: i32) -> Result<Vec<i16>> {
    if rate == target {
        return Ok(pcm);
    }
    let resampler =
        LinearResampler::create(rate, target).ok_or_else(|| anyhow::anyhow!("Invalid rate"))?;
    let floats: Vec<_> = pcm.into_iter().map(|s| s as f32).collect();
    Ok(resampler
        .resample(&floats, true)
        .into_iter()
        .map(|s| s.round() as i16)
        .collect())
}

pub fn read_pcm(bytes: Vec<u8>, target: i32) -> Result<Vec<i16>> {
    if let Ok(mut wav) = hound::WavReader::new(Cursor::new(&bytes)) {
        let spec = wav.spec();
        if spec.channels == 1
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int
            && matches!(
                spec.sample_rate,
                8000 | 16000 | 22050 | 24000 | 32000 | 44100 | 48000
            )
        {
            ensure!(
                wav.duration() <= 600 * spec.sample_rate
                    && wav.duration() as usize <= bytes.len() / 2,
                "Invalid duration"
            );
            let samples = wav.samples::<i16>().collect::<Result<Vec<_>, _>>()?;
            return resample(samples, spec.sample_rate as i32, target);
        }
    }
    let raw = convert(
        bytes,
        &[],
        &["-t", "601", "-ar", &target.to_string(), "-f", "s16le"],
    )?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes([b[0], b[1]]))
        .collect())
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
    if matches!(fmt, "s16le" | "wav") {
        let samples = resample(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes([b[0], b[1]]))
                .collect(),
            rate,
            24000,
        )?;
        if fmt == "s16le" {
            return Ok(samples.into_iter().flat_map(i16::to_le_bytes).collect());
        }
        return wav(&samples, 24000);
    }
    convert(
        bytes,
        &["-f", "s16le", "-ar", &rate.to_string(), "-ac", "1"],
        &["-ar", "24000", "-f", fmt],
    )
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

//! Compare warm OpenAI audio endpoints with a single shared input clip.
use anyhow::{Result, ensure};
use clap::Parser;
use reqwest::blocking::{
    Client,
    multipart::{Form, Part},
};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

#[derive(Parser)]
struct Args {
    #[arg(long,num_args=1..,default_value="http://127.0.0.1:8765/v1")]
    urls: Vec<String>,
    #[arg(long, default_value = "whisper-tiny.en")]
    stt: String,
    #[arg(long, default_value = "piper")]
    tts: String,
    #[arg(long, default_value_t = 3)]
    runs: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.runs > 0, "Set --runs to a positive number");
    let client = Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(300))
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let synthesize = |url: &str| -> Result<Vec<u8>> {
        let body = json!({"model":args.tts,"voice":"0","response_format":"wav",
            "input":"The sky is blue and the sun is shining today."});
        let wav = client
            .post(format!("{}/audio/speech", url.trim_end_matches('/')))
            .json(&body)
            .send()?
            .error_for_status()?
            .bytes()?;
        let data = hound::WavReader::new(wav.as_ref())?;
        ensure!(
            data.spec().sample_rate == 24000 && data.duration() > 0,
            "Invalid WAV"
        );
        Ok(wav.to_vec())
    };
    let sample = synthesize(&args.urls[0])?;
    let transcribe = |url: &str| -> Result<String> {
        let file = Part::bytes(sample.clone())
            .file_name("sample.wav")
            .mime_str("audio/wav")?;
        let form = Form::new()
            .text("model", args.stt.clone())
            .part("file", file);
        let v: Value = client
            .post(format!(
                "{}/audio/transcriptions",
                url.trim_end_matches('/')
            ))
            .multipart(form)
            .send()?
            .error_for_status()?
            .json()?;
        let text = v["text"].as_str().unwrap_or_default().trim();
        ensure!(!text.is_empty(), "Empty transcription");
        Ok(text.into())
    };
    for url in &args.urls {
        synthesize(url)?;
        println!("{url} {}", transcribe(url)?);
    }
    for task in ["tts", "stt"] {
        let mut times = vec![Vec::new(); args.urls.len()];
        let mut order: Vec<_> = (0..args.urls.len()).collect();
        for _ in 0..args.runs {
            for &i in &order {
                let start = Instant::now();
                if task == "tts" {
                    synthesize(&args.urls[i])?;
                } else {
                    transcribe(&args.urls[i])?;
                }
                times[i].push(start.elapsed().as_secs_f64() * 1000.);
            }
            order.reverse();
        }
        for (url, mut samples) in args.urls.iter().zip(times) {
            samples.sort_by(f64::total_cmp);
            let median = (samples[(args.runs - 1) / 2] + samples[args.runs / 2]) / 2.;
            println!("{url} {task} median {median:.1} ms");
        }
    }
    Ok(())
}

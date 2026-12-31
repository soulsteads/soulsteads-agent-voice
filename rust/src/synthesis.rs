//! Bounded handoff from blocking inference to HTTP or conversational playback.
use super::*;
use tokio::{sync::mpsc, task::JoinHandle};

pub enum Chunks {
    Buffered(Option<Vec<u8>>),
    Streaming {
        rx: mpsc::Receiver<Vec<u8>>,
        worker: Option<JoinHandle<Result<(), Error>>>,
    },
}

impl Chunks {
    pub fn once(audio: Vec<u8>) -> Self {
        Self::Buffered(Some(audio))
    }

    fn run(
        generate: impl FnOnce(
            &dyn Fn() -> bool,
            &mut dyn FnMut(Vec<f32>) -> Result<()>,
        ) -> Result<(), Error>
        + Send
        + 'static,
    ) -> Self {
        let (tx, rx) = mpsc::channel(1);
        let worker = spawn_blocking(move || {
            let mut samples = 0;
            generate(&|| tx.is_closed(), &mut |frame| {
                samples += frame.len();
                ensure!(samples <= 24000 * 600, "Speech exceeds ten minutes");
                tx.blocking_send(native::pcm16(frame)?)
                    .map_err(|_| anyhow::anyhow!("Speech cancelled"))
            })?;
            if samples == 0 {
                return Err(upstream());
            }
            Ok(())
        });
        Self::Streaming {
            rx,
            worker: Some(worker),
        }
    }

    pub async fn next(&mut self) -> Result<Option<Vec<u8>>, Error> {
        let (rx, worker) = match self {
            Self::Buffered(data) => return Ok(data.take()),
            Self::Streaming { rx, worker } => (rx, worker),
        };
        if let Some(data) = rx.recv().await {
            return Ok(Some(data));
        }
        if let Some(worker) = worker.take() {
            worker.await.map_err(internal)??;
        }
        Ok(None)
    }

    pub async fn collect(mut self) -> Result<Vec<u8>, Error> {
        let mut data = self.next().await?.ok_or_else(upstream)?;
        while let Some(frame) = self.next().await? {
            data.extend(frame);
        }
        Ok(data)
    }

    pub async fn body(mut self) -> Result<axum::body::Body, Error> {
        // Report validation and load failures with their original HTTP status.
        let first = self.next().await?.ok_or_else(upstream)?;
        if matches!(self, Self::Buffered(_)) {
            return Ok(first.into());
        }
        let stream =
            futures_util::stream::unfold((Some(first), self), |(first, mut chunks)| async move {
                let item = match first {
                    Some(data) => Ok(data),
                    None => chunks.next().await.transpose()?,
                };
                Some((item, (None, chunks)))
            });
        Ok(axum::body::Body::from_stream(stream))
    }
}

pub fn start(
    app: &App,
    name: &str,
    input: &str,
    voice: &str,
    speed: f32,
) -> Result<Option<Chunks>, Error> {
    let Some(voices) = app
        .models
        .get(name)
        .and_then(|entry| local_tts::voices(&entry.bundle.family, &app.config))
    else {
        return Ok(None);
    };
    let requested = app
        .config
        .openai
        .voices
        .get(voice)
        .map_or(voice, String::as_str);
    let voice = match requested {
        "default" | "0" => voices[0],
        v if voices.contains(&v) => v,
        _ => {
            return Err(bad(&format!(
                "Available voices for {name} include {}",
                voices.join(", ")
            )));
        }
    };
    if speed != 1. {
        return Err(bad("This speech model requires speed 1"));
    }
    let (app, name, text, voice) = (
        app.clone(),
        name.to_owned(),
        input.to_owned(),
        voice.to_owned(),
    );
    Ok(Some(Chunks::run(move |cancelled, emit| {
        #[cfg(feature = "onnx")]
        let reference = {
            let bundle = &app.require(&name, "tts")?.bundle;
            if crate::chatterbox::supports(&bundle.family) {
                Some(crate::chatterbox::reference(&app.config, bundle, &voice)?)
            } else {
                None
            }
        };
        app.infer(&name, "tts", "", |model| {
            ensure!(!cancelled(), "Speech cancelled");
            match model {
                #[cfg(feature = "onnx")]
                native::Model::Onnx(onnx::Model::Chatterbox(engine)) => {
                    let samples = reference
                        .as_deref()
                        .ok_or_else(|| anyhow::anyhow!("Missing reference audio"))?;
                    engine.synthesize(&text, samples, cancelled, emit)
                }
                #[cfg(feature = "candle-tts")]
                native::Model::VibeVoice(m) => {
                    let request = any_tts::SynthesisRequest::new(&text).with_voice(&voice);
                    m.synthesize_stream(&request, &mut |chunk| {
                        emit(chunk.samples)
                            .map_err(|e| any_tts::TtsError::RuntimeError(e.to_string()))
                    })?;
                    Ok(())
                }
                native::Model::Phonon(m) => {
                    for frame in m.stream(&text)? {
                        emit(frame?)?;
                    }
                    Ok(())
                }
                native::Model::Pocket(m) => m.stream(&text, &voice, emit),
                _ => anyhow::bail!("Expected a streaming speech model"),
            }
        })
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dropping_playback_unblocks_a_backpressured_producer() -> Result<()> {
        let (done, stopped) = tokio::sync::oneshot::channel();
        let mut speech = Chunks::run(move |_, emit| {
            for i in 0..100 {
                if emit(vec![0.5; 480]).is_err() {
                    done.send(i).unwrap();
                    return Ok(());
                }
            }
            panic!("unexpected unbounded generation")
        });
        assert_eq!(speech.next().await?.unwrap().len(), 960);
        drop(speech);
        let count = tokio::time::timeout(std::time::Duration::from_secs(2), stopped).await??;
        assert!(count <= 2);
        Ok(())
    }

    #[tokio::test]
    async fn errors_reach_the_client_before_and_after_audio_starts() -> Result<()> {
        let error = Chunks::run(|_, _| Err(bad("voice")))
            .body()
            .await
            .unwrap_err();
        assert_eq!(error.0, StatusCode::BAD_REQUEST);
        let body = Chunks::run(|_, emit| {
            emit(vec![0.5; 480]).unwrap();
            Err(upstream())
        })
        .body()
        .await?;
        assert!(axum::body::to_bytes(body, 4096).await.is_err());
        Ok(())
    }
}

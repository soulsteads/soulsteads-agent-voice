//! Transport-independent, interruptible speech turns.
use super::*;
use agents::Conversation;
use axum::extract::{
    WebSocketUpgrade,
    ws::{Message, WebSocket},
};
use tokio::{
    sync::{Mutex as AsyncMutex, mpsc},
    time::{Duration, timeout},
};

#[derive(Clone, clap::Args, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    #[arg(long)]
    agent: String,
    #[arg(long)]
    stt_model: Option<String>,
    #[arg(long)]
    tts_model: Option<String>,
    #[arg(long)]
    language: Option<String>,
    #[arg(long)]
    voice: Option<String>,
    #[arg(long)]
    speed: Option<f32>,
    #[arg(skip)]
    vad: Option<Value>,
}

#[derive(Clone)]
struct Pipeline {
    app: App,
    agent: String,
    stt: String,
    tts: String,
    language: String,
    voice: String,
    speed: f32,
    conversation: Arc<AsyncMutex<Conversation>>,
}
impl Pipeline {
    fn new(app: App, t: Turn) -> Result<Self, Error> {
        if !app.config.agents.contains_key(&t.agent) {
            return Err(Error(StatusCode::NOT_FOUND, "Unknown agent".into()));
        }
        let stt = app.resolve(t.stt_model, "stt")?;
        let tts = app.resolve(t.tts_model, "tts")?;
        app.check(&stt, "stt")?;
        app.check(&tts, "tts")?;
        let language = t.language.unwrap_or_default();
        let voice = t.voice.unwrap_or_else(|| "default".into());
        let speed = t.speed.unwrap_or(1.);
        if language.len() > 32
            || voice.is_empty()
            || voice.len() > 128
            || !(0.25..=4.).contains(&speed)
        {
            return Err(bad("Invalid turn settings"));
        }
        Ok(Self {
            app,
            agent: t.agent,
            stt,
            tts,
            language,
            voice,
            speed,
            conversation: Default::default(),
        })
    }
    async fn recognize(&self, pcm: Vec<i16>) -> Result<String, Error> {
        remote::recognize(
            self.app.clone(),
            self.stt.clone(),
            pcm,
            self.language.clone(),
            None,
            None,
        )
        .await
    }
    async fn reply(&self, text: &str) -> Result<String, Error> {
        self.conversation
            .lock()
            .await
            .ask(&self.app, &self.agent, text)
            .await
    }
    async fn speak(&self, text: String, format: &'static str) -> Result<synthesis::Chunks, Error> {
        remote::synthesize(
            self.app.clone(),
            self.tts.clone(),
            text,
            self.voice.clone(),
            self.speed,
            format,
            None,
        )
        .await
    }
    async fn respond(&self, pcm: Vec<i16>, tx: &mpsc::Sender<Output>) -> Result<(), Error> {
        let text = self.recognize(pcm).await?;
        tx.send(Output::Event(json!({"type":"transcript","text":text})))
            .await
            .map_err(|_| upstream())?;
        if !text.is_empty() {
            let reply = self.reply(&text).await?;
            tx.send(Output::Event(json!({"type":"reply","text":reply})))
                .await
                .map_err(|_| upstream())?;
            for part in phrases(&reply) {
                play(self.speak(part, "s16le").await?, tx).await?;
            }
        }
        Ok(())
    }
}

// Inference chunks need not coincide with the 20 ms frames used by LiveKit.
// Carry partial frames across callbacks and let the transport pad only the tail.
async fn play(mut audio: synthesis::Chunks, tx: &mpsc::Sender<Output>) -> Result<(), Error> {
    const FRAME: usize = 960;
    let mut frame = Vec::with_capacity(FRAME);
    let mut clock = tokio::time::interval(Duration::from_millis(20));
    clock.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    while let Some(chunk) = audio.next().await? {
        let mut remaining = chunk.as_slice();
        while !remaining.is_empty() {
            let n = (FRAME - frame.len()).min(remaining.len());
            frame.extend_from_slice(&remaining[..n]);
            remaining = &remaining[n..];
            if frame.len() == FRAME {
                clock.tick().await;
                tx.send(Output::Audio(frame))
                    .await
                    .map_err(|_| upstream())?;
                frame = Vec::with_capacity(FRAME);
            }
        }
    }
    if !frame.is_empty() {
        clock.tick().await;
        tx.send(Output::Audio(frame))
            .await
            .map_err(|_| upstream())?;
    }
    clock.tick().await;
    Ok(())
}

fn phrases(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut length = 0;
    for ch in text.chars() {
        if length == 240
            || (ch.is_whitespace() && current.ends_with(['.', '!', '?', '。', '！', '？']))
        {
            if !current.trim().is_empty() {
                parts.push(current.trim().to_owned());
            }
            current.clear();
            length = 0;
        }
        current.push(ch);
        length += 1;
    }
    if !current.trim().is_empty() {
        parts.push(current.trim().to_owned());
    }
    parts
}

pub async fn turn(State(app): State<App>, form: Multipart) -> Result<Response, Error> {
    let (bytes, mut fields) = remote::upload(form).await?;
    let (format, mime) =
        audio::format(fields.remove("response_format").as_deref().unwrap_or("wav"))
            .map_err(|_| bad("Invalid audio format"))?;
    let speed = fields
        .remove("speed")
        .map(|s| s.parse())
        .transpose()
        .map_err(|_| bad("Invalid speed"))?;
    let vad = remote::vad_settings(app.config.vad, &fields)?;
    let pipeline = Pipeline::new(
        app,
        Turn {
            agent: fields.remove("agent").ok_or_else(|| bad("Missing agent"))?,
            stt_model: fields.remove("stt_model"),
            tts_model: fields.remove("tts_model"),
            language: fields.remove("language"),
            voice: fields.remove("voice"),
            speed,
            vad: None,
        },
    )?;
    let text = pipeline
        .recognize(remote::decode(bytes, vad).await?)
        .await?;
    if text.is_empty() {
        return Err(bad("No speech detected"));
    }
    let reply = pipeline.reply(&text).await?;
    let data = pipeline.speak(reply, format).await?.collect().await?;
    Ok(([(header::CONTENT_TYPE, mime)], data).into_response())
}

pub enum Output {
    Event(Value),
    Audio(Vec<u8>),
    Clear,
}
struct ResponseTask {
    handle: tokio::task::JoinHandle<()>,
    rx: mpsc::Receiver<Output>,
}
impl Drop for ResponseTask {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

pub struct Session {
    pipeline: Pipeline,
    detector: vad::Detector,
    current: Option<ResponseTask>,
}
impl Session {
    pub fn new(app: App, turn: Turn) -> Result<Self, Error> {
        let settings = match &turn.vad {
            Some(v) => app.config.vad.overlay(v).map_err(|e| bad(&e.to_string()))?,
            None => app.config.vad,
        };
        Ok(Self {
            detector: vad::Detector::new(settings),
            pipeline: Pipeline::new(app, turn)?,
            current: None,
        })
    }
    fn interrupt(&mut self) -> Option<Output> {
        self.current.take().map(|_| Output::Clear)
    }
    pub fn feed(&mut self, pcm: &[i16]) -> Vec<Output> {
        let input = self.detector.feed(pcm, self.current.is_some());
        self.handle(input)
    }
    fn control(&mut self, value: Value) -> Result<Vec<Output>, Error> {
        match value["type"].as_str() {
            Some("interrupt") => Ok(self.interrupt().into_iter().collect()),
            Some("commit") => {
                let end = self.detector.finish();
                Ok(self.handle(end))
            }
            Some("configure_vad") => {
                if self.detector.speaking() {
                    return Err(bad("Finish the current utterance first"));
                }
                let settings = self
                    .detector
                    .settings
                    .overlay(&value["vad"])
                    .map_err(|e| bad(&e.to_string()))?;
                self.detector = vad::Detector::new(settings);
                Ok(vec![Output::Event(
                    json!({"type":"vad_configured","vad":settings}),
                )])
            }
            _ => Err(bad("Invalid control message")),
        }
    }
    fn handle(&mut self, input: impl IntoIterator<Item = vad::Event>) -> Vec<Output> {
        let mut events = Vec::new();
        for event in input {
            match event {
                vad::Event::Started => {
                    events.extend(self.interrupt());
                    events.push(Output::Event(json!({"type":"speech_started"})));
                }
                vad::Event::Stopped(audio) => {
                    events.push(Output::Event(json!({"type":"speech_stopped"})));
                    let pipeline = self.pipeline.clone();
                    // Dropping this per-turn receiver discards queued audio and stale events.
                    let (tx, rx) = mpsc::channel(1);
                    let handle = tokio::spawn(async move {
                        let end = match pipeline.respond(audio, &tx).await {
                            Ok(()) => json!({"type":"done"}),
                            Err(e) => json!({"type":"error","message":e.1}),
                        };
                        let _ = tx.send(Output::Event(end)).await;
                    });
                    self.current = Some(ResponseTask { rx, handle });
                }
            }
        }
        events
    }
    pub async fn next(&mut self) -> Output {
        let Some(task) = &mut self.current else {
            return std::future::pending().await;
        };
        let out = task
            .rx
            .recv()
            .await
            .unwrap_or_else(|| Output::Event(json!({"type":"error","message":"Turn failed"})));
        if matches!(&out,Output::Event(e) if e["type"]=="done"||e["type"]=="error") {
            self.current = None;
        }
        out
    }
}

impl Output {
    fn message(self) -> Message {
        match self {
            Self::Event(v) => Message::Text(v.to_string().into()),
            Self::Audio(p) => Message::Binary(p.into()),
            Self::Clear => Message::Text(r#"{"type":"interrupted"}"#.into()),
        }
    }
}

pub async fn websocket(State(app): State<App>, ws: WebSocketUpgrade) -> Response {
    ws.max_message_size(65536)
        .on_upgrade(move |mut socket| async move {
            if let Err(err) = run(app, &mut socket).await {
                let _ = socket
                    .send(Output::Event(json!({"type":"error","message":err.1})).message())
                    .await;
                let _ = socket
                    .send(Message::Close(Some(axum::extract::ws::CloseFrame {
                        code: 1008,
                        reason: "Invalid session".into(),
                    })))
                    .await;
            }
        })
}
async fn run(app: App, socket: &mut WebSocket) -> Result<(), Error> {
    let Ok(Some(Ok(Message::Text(start)))) = timeout(Duration::from_secs(10), socket.recv()).await
    else {
        return Err(bad("Expected session settings"));
    };
    let mut session = Session::new(
        app,
        serde_json::from_str(&start).map_err(|_| bad("Invalid session"))?,
    )?;
    socket
        .send(
            Output::Event(json!({"type":"ready","input_rate":16000,"output_rate":24000,"vad":session.detector.settings})).message(),
        )
        .await
        .map_err(|_| upstream())?;
    loop {
        let events = tokio::select! {
            input = socket.recv() => match input {
                Some(Ok(Message::Binary(data))) => {
                    if data.len() > 32000 || data.len() % 2 != 0 {
                        return Err(bad("Expected up to one second of PCM16"));
                    }
                    let samples: Vec<_> = data.as_chunks::<2>().0.iter()
                        .copied().map(i16::from_le_bytes).collect();
                    session.feed(&samples)
                }
                Some(Ok(Message::Text(s))) => {
                    match session.control(serde_json::from_str(&s).map_err(|_|bad("Invalid control message"))?) {
                        Ok(events)=>events,
                        Err(e)=>vec![Output::Event(json!({"type":"error","message":e.1}))],
                    }
                }
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
                _ => return Ok(()),
            },
            output = session.next() => vec![output],
        };
        for out in events {
            if socket.send(out.message()).await.is_err() {
                return Ok(());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn playback_preserves_samples_across_chunk_boundaries() -> Result<()> {
        let (tx, rx) = mpsc::channel(2);
        tx.send(vec![1; 640]).await.unwrap();
        tx.send(vec![2; 1280 + 22]).await.unwrap();
        drop(tx);
        let (out, mut frames) = mpsc::channel(3);
        play(synthesis::Chunks::Streaming { rx, worker: None }, &out).await?;
        for expected in [
            [vec![1; 640], vec![2; 320]].concat(),
            vec![2; 960],
            vec![2; 22],
        ] {
            assert!(matches!(frames.try_recv(),Ok(Output::Audio(frame)) if frame==expected));
        }
        assert!(frames.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn chunks_bound_unicode_without_dropping_text() {
        let text = "海".repeat(481);
        let chunks = phrases(&text);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks.concat(), text);
        assert_eq!(phrases("Hi! One more."), ["Hi!", "One more."]);
    }

    #[tokio::test]
    async fn onset_aborts_pending_output_and_keeps_fragmented_audio() -> Result<()> {
        let mut cfg: Config = toml::from_str(
            r#"
          [agents.chat]
          protocol="a2a"
          url="http://localhost/agent"
          [vad]
          mode=0
          onset_ms=20
          silence_ms=100
        "#,
        )?;
        let tmp = tempfile::tempdir()?;
        cfg.model_dir = tmp.path().into();
        let app = Arc::new(Service::new(cfg)?);
        for id in ["whisper-tiny.en", "piper"] {
            std::fs::create_dir(tmp.path().join(&app.models[id].bundle.directory))?;
        }
        let turn = serde_json::from_value(json!({"agent":"chat"}))?;
        let mut session = Session::new(app, turn)?;
        assert!(session.feed(&[0; 1600]).is_empty());
        let (tx, rx) = mpsc::channel(1);
        tx.try_send(Output::Audio(vec![1; 960])).unwrap();
        let handle = tokio::spawn(std::future::pending());
        session.current = Some(ResponseTask { rx, handle });
        let tone: Vec<_> = (0..320)
            .map(|i| ((i as f32 * 0.18).sin() * 13000.) as i16)
            .collect();
        let events: Vec<_> = tone
            .chunks(37)
            .flat_map(|part| session.feed(part))
            .collect();
        assert!(
            matches!(&events[..],[Output::Clear,Output::Event(v)] if v["type"]=="speech_started")
        );
        assert!(tx.is_closed());
        assert!(
            session
                .control(json!({"type":"configure_vad","vad":{"mode":1}}))
                .is_err()
        );
        assert!(session.interrupt().is_none());
        assert!(
            matches!(&session.feed(&[0;16000])[..],[Output::Event(v)] if v["type"]=="speech_stopped")
        );
        assert!(matches!(session.interrupt(), Some(Output::Clear)));
        session.control(json!({"type":"configure_vad","vad":{"interrupt_ms":0}}))?;
        session.feed(&tone);
        let end = session.control(json!({"type":"commit"}))?;
        assert!(matches!(&end[..],[Output::Event(v)] if v["type"]=="speech_stopped"));
        assert!(session.feed(&tone).is_empty());
        assert!(matches!(
            session.control(json!({"type":"interrupt"}))?.as_slice(),
            [Output::Clear]
        ));
        Ok(())
    }
}

//! Incremental local recognition. A single bounded PCM stream per connection.
use crate::{App, Error, bad, internal, native, nemotron, upstream};
use axum::{
    extract::{
        State, WebSocketUpgrade,
        ws::{Message, WebSocket},
    },
    response::Response,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{
    task::spawn_blocking,
    time::{Duration, timeout},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Start {
    model: Option<String>,
    #[serde(default)]
    language: String,
    #[serde(default)]
    timestamps: bool,
}

pub async fn websocket(State(app): State<App>, ws: WebSocketUpgrade) -> Response {
    ws.max_message_size(32000)
        .on_upgrade(move |mut socket| async move {
            if let Err(err) = run(app, &mut socket).await {
                let _ = send(&mut socket, json!({"type":"error","message":err.1})).await;
            }
            let _ = socket.send(Message::Close(None)).await;
        })
}

async fn send(socket: &mut WebSocket, value: Value) -> Result<(), Error> {
    socket
        .send(Message::Text(value.to_string().into()))
        .await
        .map_err(|_| upstream())
}

async fn run(app: App, socket: &mut WebSocket) -> Result<(), Error> {
    let Ok(Some(Ok(Message::Text(start)))) = timeout(Duration::from_secs(10), socket.recv()).await
    else {
        return Err(bad("Expected stream settings"));
    };
    let start: Start = serde_json::from_str(&start).map_err(|_| bad("Invalid stream settings"))?;
    let timestamps = start.timestamps;
    let language = start.language.clone();
    let name = app.resolve(start.model, "stt")?;
    let b = &app.require(&name, "stt")?.bundle;
    if b.family != "rust-nemotron" {
        return Err(bad("Select a streaming Nemotron preset"));
    }
    if !start.language.is_empty() && !b.language_hints.contains(&start.language) {
        return Err(bad("Unsupported language hint"));
    }
    let mut stream = spawn_blocking(move || {
        app.infer(&name, "stt", &start.language, |m| match m {
            native::Model::Nemotron(engine) => engine.stream(&start.language),
            _ => anyhow::bail!("Expected streaming recognizer"),
        })
    })
    .await
    .map_err(internal)??;
    send(
        socket,
        json!({"type":"ready","input_rate":16000,"chunk_ms":320}),
    )
    .await?;
    let mut total = 0;
    let mut pending = Vec::new();
    let mut previous = String::new();
    loop {
        let message = timeout(Duration::from_secs(60), socket.recv())
            .await
            .map_err(|_| bad("Audio stream timed out"))?;
        match message {
            Some(Ok(Message::Binary(bytes))) => {
                if bytes.len() % 2 != 0 {
                    return Err(bad("Expected PCM16 samples"));
                }
                total += bytes.len() / 2;
                if total > 600 * 16000 {
                    return Err(bad("Maximum stream duration is ten minutes"));
                }
                pending.extend(
                    bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .copied()
                        .map(i16::from_le_bytes),
                );
                while pending.len() >= nemotron::CHUNK {
                    let pcm = pending.drain(..nemotron::CHUNK).collect::<Vec<_>>();
                    let (next, text) = spawn_blocking(move || {
                        let text = stream.push(&pcm).map_err(|_| upstream())?.to_string();
                        Ok::<_, Error>((stream, text))
                    })
                    .await
                    .map_err(internal)??;
                    stream = next;
                    if text != previous {
                        send(socket, json!({"type":"partial","text":text})).await?;
                        previous = text;
                    }
                }
            }
            Some(Ok(Message::Text(s)))
                if serde_json::from_str::<Value>(&s).ok() == Some(json!({"type":"commit"})) =>
            {
                let timeline = spawn_blocking(move || {
                    stream.push(&pending)?;
                    stream.finish()
                })
                .await
                .map_err(internal)?
                .map_err(|_| upstream())?;
                let mut event = if timestamps {
                    timeline.verbose(total, &language, true, true)
                } else {
                    json!({"text":timeline.text()})
                };
                event["type"] = json!("transcript");
                return send(socket, event).await;
            }
            Some(Ok(Message::Text(_))) => return Err(bad("Expected commit")),
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
            _ => return Ok(()),
        }
    }
}

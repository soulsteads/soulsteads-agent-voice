//! Wire tests run entirely against ephemeral loopback listeners.
use super::*;
use axum::http::HeaderMap;
use reqwest::multipart::{Form, Part};
use std::fs;

async fn listen(router: Router) -> Result<String> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}", listener.local_addr()?);
    tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
        .unwrap()
    });
    Ok(url)
}

fn clip() -> Form {
    let wav = audio::wav(&[200; 1600], 16000).unwrap();
    Form::new().part("file", Part::bytes(wav).file_name("input.wav"))
}

#[test]
fn config_examples_and_model_boundaries() -> Result<()> {
    for config in [
        include_str!("../../examples/harness.toml"),
        include_str!("../../examples/voice.toml"),
        #[cfg(feature = "https")]
        include_str!("../../examples/openai.toml"),
        #[cfg(feature = "candle-tts")]
        include_str!("../../examples/candle.toml"),
        #[cfg(feature = "neutts")]
        include_str!("../../examples/neutts.toml"),
        include_str!("../../examples/apple.toml"),
        #[cfg(feature = "cuda")]
        include_str!("../../examples/nvidia.toml"),
    ] {
        Service::new(toml::from_str(config)?)?;
    }
    for url in [
        "http://user@localhost",
        "http://localhost/v1/audio/speech",
        "https://host/?key=one",
        "file:///foo",
    ] {
        let config = toml::from_str(&format!(
            "[servers.asr]\ntask='stt'\nmodel='test'\nbase_url='{url}'"
        ))?;
        assert!(Service::new(config).is_err());
    }
    let config = toml::from_str("[vad]\nonset_ms=21")?;
    assert!(Service::new(config).is_err());
    Ok(())
}

#[tokio::test]
async fn candle_presets_report_device_and_reject_unsupported_language() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let config = Config {
        model_dir: dir.path().into(),
        candle_device: if cfg!(feature = "candle-cuda") {
            CandleDevice::Cuda
        } else {
            CandleDevice::Cpu
        },
        ..Default::default()
    };
    let device = json!(config.candle_device);
    let app = Arc::new(Service::new(config)?);
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    let id = format!("{prefix}wav2vec2-base-960h");
    fs::create_dir(dir.path().join(&app.models[&id].bundle.directory))?;
    let base = listen(api(app.clone())).await?;
    for (path, key) in [("/v1/models", "data"), ("/api/library", "models")] {
        let list: Value = app
            .http
            .get(format!("{base}{path}"))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let model = list[key]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == id)
            .unwrap();
        assert_eq!(model["audio_device"], device);
    }
    let status = app
        .http
        .post(format!("{base}/v1/audio/transcriptions"))
        .multipart(clip().text("model", id.clone()).text("language", "fr"))
        .send()
        .await?
        .status();
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(app.models[&id].model.lock().unwrap().is_none());
    Ok(())
}

#[tokio::test]
async fn library_selection_guards_persistence_and_router_export() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let make = || {
        Service::new(Config {
            model_dir: dir.path().into(),
            ..Default::default()
        })
    };
    let app = Arc::new(make()?);
    for id in ["whisper-tiny.en", "piper", "whisper-base"] {
        fs::create_dir(dir.path().join(&app.models[id].bundle.directory))?;
    }
    let base = listen(api(app.clone())).await?;
    let client = &app.http;
    for path in [
        "/",
        "/docs",
        "/assets/app.js",
        "/assets/theme.css",
        "/openapi.json",
        "/models",
        "/v1/models",
    ] {
        client
            .get(format!("{base}{path}"))
            .send()
            .await?
            .error_for_status()?;
    }
    let list: Value = client
        .get(format!("{base}/api/library"))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(list["models"].as_array().unwrap().len(), app.models.len());
    let post = || {
        client
            .post(format!("{base}/api/activate"))
            .json(&json!({"model":"whisper-base"}))
    };
    assert_eq!(post().send().await?.status(), 403);
    let select = || post().header("x-agent-voice", "library");
    for (k, v) in [
        ("origin", "https://untrusted.example"),
        ("host", "untrusted.example"),
    ] {
        assert_eq!(select().header(k, v).send().await?.status(), 403);
    }
    select().send().await?.error_for_status()?;
    let restarted = make()?;
    assert_eq!(restarted.resolve(None, "stt")?, "whisper-base");
    let key = dir.path().join("client.key");
    let export = library::router_config(&restarted, key.clone(), 14821, 8765)?;
    assert_eq!(export["routes"][1]["model"], "whisper-base");
    assert_eq!(export["aliases"]["local-stt"]["endpoint"], "transcriptions");
    assert!(!key.exists());
    assert!(library::router_config(&restarted, key, 8765, 8765).is_err());
    Ok(())
}

async fn mock_asr(headers: HeaderMap, form: Multipart) -> Json<Value> {
    assert!(!headers.contains_key("authorization"));
    let (file, fields) = remote::upload(form).await.unwrap();
    assert!(file.starts_with(b"RIFF"));
    assert_eq!(fields["model"], "recognizer");
    assert_eq!(fields["response_format"], "json");
    Json(json!({"text":"hello"}))
}
async fn mock_speech(Json(req): Json<Value>) -> Vec<u8> {
    assert_eq!(req["model"], "speaker");
    assert_eq!(req["voice"], "voice1");
    assert_eq!(req["input"], "welcome");
    assert_eq!(req["response_format"], "wav");
    audio::wav(&[1000; 2400], 24000).unwrap()
}
async fn mock_agent(headers: HeaderMap, Json(req): Json<Value>) -> Json<Value> {
    let msg = &req["params"]["message"];
    let text = msg["parts"][0]["text"].as_str().unwrap();
    if text == "again" {
        assert_eq!(msg["contextId"], "ctx")
    }
    let item = json!({"contextId":"ctx","parts":[{"text":"welcome"}]});
    let result = if req["method"] == "message/send" {
        assert_eq!(msg["role"], "user");
        assert_eq!(req["params"]["configuration"]["blocking"], true);
        item
    } else {
        assert_eq!(headers["a2a-version"], "1.0");
        assert_eq!(req["method"], "SendMessage");
        assert_eq!(req["params"]["configuration"]["returnImmediately"], false);
        assert_eq!(msg["role"], "ROLE_USER");
        json!({"task":{"contextId":"ctx","status":{"state":"TASK_STATE_COMPLETED"},"artifacts":[item]}})
    };
    Json(json!({"jsonrpc":"2.0","id":req["id"],"result":result}))
}

#[tokio::test]
async fn openai_forwarding_and_a2a_context() -> Result<()> {
    let server = listen(
        Router::new()
            .route("/v1/audio/transcriptions", post(mock_asr))
            .route("/v1/audio/speech", post(mock_speech))
            .route("/agent", post(mock_agent))
            .route(
                "/v1/chat/completions",
                post(async |Json(v): Json<Value>| {
                    assert!(
                        v["messages"][0]["content"][1]["audio_url"]["url"]
                            .as_str()
                            .unwrap()
                            .starts_with("data:audio/wav;base64,")
                    );
                    Json(json!({"choices":[{"message":{"content":"hello"}}]}))
                }),
            ),
    )
    .await?;
    let dir = tempfile::tempdir()?;
    let mut cfg: Config = toml::from_str(&format!(
        r#"
        [servers.asr]
        task="stt"
        model="recognizer"
        base_url="{server}"
        [servers.nemo]
        task="stt"
        model="nemotron"
        api="nemotron"
        base_url="{server}/v1/"
        [servers.tts]
        task="tts"
        model="speaker"
        voice="voice1"
        url="{server}/v1/audio/speech"
        [agents.new]
        protocol="a2a"
        url="{server}/agent"
        [agents.old]
        protocol="a2a"
        version="0.3"
        url="{server}/agent"
    "#
    ))?;
    cfg.model_dir = dir.path().into();
    let app = Arc::new(Service::new(cfg)?);
    assert!(app.resolve(None, "stt").is_err());
    library::activate(&app, "asr")?;
    library::activate(&app, "tts")?;
    assert!(library::router_config(&app, dir.path().join("key"), 14821, 8765).is_err());
    let base = listen(api(app.clone())).await?;
    let client = &app.http;
    for (route, model) in [
        ("/audio/transcriptions", "asr"),
        ("/v1/audio/transcriptions", "nemo"),
    ] {
        let res = client
            .post(format!("{base}{route}"))
            .bearer_auth("unrelated")
            .multipart(clip().text("model", model).text("response_format", "text"))
            .send()
            .await?;
        assert_eq!(res.error_for_status()?.text().await?, "hello");
    }
    for route in ["/audio/speech", "/v1/audio/speech"] {
        let res = client
            .post(format!("{base}{route}"))
            .json(&json!({"input":"welcome","response_format":"pcm"}))
            .send()
            .await?;
        assert_eq!(res.error_for_status()?.bytes().await?.len(), 4800);
    }
    for agent in ["new", "old"] {
        let mut conversation = agents::Conversation::default();
        for prompt in ["hello", "again"] {
            assert_eq!(conversation.ask(&app, agent, prompt).await?, "welcome");
        }
        let res = client
            .post(format!("{base}/v1/voice/turns"))
            .multipart(clip().text("agent", agent))
            .send()
            .await?;
        assert!(res.error_for_status()?.bytes().await?.starts_with(b"RIFF"));
    }
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn acp_reuses_a_session_and_excludes_thoughts_and_permission_requests() -> Result<()> {
    // Fixed ACP transcript. The peer exits if permission isn't denied or a new
    // session is opened for a second prompt.
    let peer = r#"
        set -e
        read -r init
        echo '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1}}'
        read -r session
        echo '{"jsonrpc":"2.0","id":2,"result":{"sessionId":"test"}}'
        for id in 3 4; do
            read -r prompt
            case "$prompt" in *session/prompt*) ;; *) exit 1;; esac
            echo '{"jsonrpc":"2.0","method":"session/request_permission","id":90}'
            read -r answer
            case "$answer" in *cancelled*) ;; *) exit 1;; esac
            echo '{"method":"session/update","params":{"sessionId":"test","update":{"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"private"}}}}'
            echo '{"method":"session/update","params":{"sessionId":"test","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"spoken"}}}}'
            echo '{"id":'"$id"',"result":{"stopReason":"end_turn"}}'
        done
    "#;
    let mut cfg = Config::default();
    cfg.agents.insert(
        "local".into(),
        agents::Agent::Acp {
            command: vec!["/bin/sh".into(), "-c".into(), peer.into()],
            cwd: None,
            pass_env: vec![],
        },
    );
    let service = Service::new(cfg)?;
    let mut conversation = agents::Conversation::default();
    for _ in 0..2 {
        assert_eq!(conversation.ask(&service, "local", "hi").await?, "spoken");
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires installed Whisper Tiny English and Piper weights"]
async fn local_audio_round_trip() -> Result<()> {
    round_trip("whisper-tiny.en").await
}

#[cfg(unix)]
#[tokio::test]
#[ignore = "requires installed Rust Qwen3-ASR and Piper weights"]
async fn qwen_audio_round_trip() -> Result<()> {
    round_trip("qwen3-asr").await
}

#[tokio::test]
#[ignore = "requires installed Wav2Vec2 Base 960h and Piper weights"]
async fn wav2vec_audio_round_trip() -> Result<()> {
    round_trip("wav2vec2-base-960h").await
}

#[cfg(feature = "candle-cuda")]
#[tokio::test]
#[ignore = "requires CUDA, Whisper Tiny English, Wav2Vec2 Base 960h and Piper"]
async fn candle_cuda_round_trip() -> Result<()> {
    for id in ["whisper-tiny.en", "wav2vec2-base-960h"] {
        round_trip_on(id, CandleDevice::Cuda).await?;
    }
    Ok(())
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[tokio::test]
#[ignore = "requires Apple Metal, Whisper Tiny English, Wav2Vec2 Base 960h and Piper"]
async fn candle_metal_round_trip() -> Result<()> {
    for id in ["whisper-tiny.en", "wav2vec2-base-960h"] {
        round_trip_on(id, CandleDevice::Metal).await?;
    }
    Ok(())
}

async fn round_trip(recognizer: &str) -> Result<()> {
    round_trip_on(recognizer, CandleDevice::Cpu).await
}

async fn round_trip_on(recognizer: &str, candle_device: CandleDevice) -> Result<()> {
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    let mut config = Config {
        candle_device,
        ..Default::default()
    };
    if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
        config.model_dir = dir.into();
    }
    let app = Arc::new(Service::new(config)?);
    let base = listen(api(app.clone())).await?;
    let bytes=app.http.post(format!("{base}/v1/audio/speech"))
        .json(&json!({"input":"The sky is blue and the sun is shining today.","model":format!("{prefix}piper"),"response_format":"wav"}))
        .send().await?.error_for_status()?.bytes().await?;
    assert!(bytes.starts_with(b"RIFF"));
    let form = Form::new()
        .part(
            "file",
            Part::bytes(bytes.to_vec()).file_name("sentence.wav"),
        )
        .text("model", format!("{prefix}{recognizer}"))
        .text("vad_filter", "true");
    let result: Value = app
        .http
        .post(format!("{base}/v1/audio/transcriptions"))
        .multipart(form)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert!(
        result["text"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains("sun is shining"),
        "{result}"
    );
    Ok(())
}

#[tokio::test]
async fn vad_is_configurable_per_request_and_per_connection() -> Result<()> {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    let tmp = tempfile::tempdir()?;
    let mut cfg: Config = toml::from_str(
        r#"
    [vad]
    onset_ms=60
    [agents.chat]
    protocol="a2a"
    url="http://localhost/agent"
    "#,
    )?;
    cfg.model_dir = tmp.path().into();
    let app = Arc::new(Service::new(cfg)?);
    for id in ["whisper-tiny.en", "piper"] {
        fs::create_dir(tmp.path().join(&app.models[id].bundle.directory))?;
    }
    let base = listen(api(app.clone())).await?;
    let post = |settings: &'static str| {
        app.http
            .post(format!("{base}/v1/audio/transcriptions"))
            .multipart(
                clip()
                    .text("model", "whisper-tiny.en")
                    .text("vad", settings),
            )
            .send()
    };
    assert_eq!(post(r#"{"onset_ms":51}"#).await?.status(), 400);
    let filtered: Value = post(r#"{"min_rms":500}"#)
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(filtered["text"], "");
    let report: Value = app
        .http
        .post(format!("{base}/api/vad/preview"))
        .header("x-agent-voice", "library")
        .multipart(clip().text("vad", r#"{"min_rms":500,"interrupt_ms":0}"#))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(report["turns"], 0);
    assert_eq!(report["vad"]["onset_ms"], 60);
    assert!(report["interruption_ms"].is_null());
    let url = format!("{}/v1/voice/realtime", base.replace("http:", "ws:"));
    let (mut ws, _) = connect_async(&url).await?;
    let send = |v: Value| Message::Text(v.to_string().into());
    ws.send(send(json!({"agent":"chat","vad":{"interrupt_ms":200}})))
        .await?;
    let ready: Value = serde_json::from_str(ws.next().await.unwrap()?.to_text()?)?;
    assert_eq!(ready["vad"]["onset_ms"], 60);
    assert_eq!(ready["vad"]["interrupt_ms"], 200);
    for (ms, expected) in [(21, "error"), (120, "vad_configured")] {
        ws.send(send(json!({"type":"configure_vad","vad":{"onset_ms":ms}})))
            .await?;
        let event: Value = serde_json::from_str(ws.next().await.unwrap()?.to_text()?)?;
        assert_eq!(event["type"], expected);
        if ms == 120 {
            assert_eq!(event["vad"]["interrupt_ms"], 200);
        }
    }
    assert_eq!(serde_json::to_value(app.config.vad)?["onset_ms"], 60);
    Ok(())
}

fn streaming_test_service(gpu_models: &[&str], cpu_fixtures: &[&str]) -> Result<Arc<Service>> {
    use crate::AudioDevice;
    let mut config = Config::default();
    if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
        config.model_dir = dir.into();
    }
    let requested = match std::env::var("VOICE_TEST_AUDIO_DEVICE") {
        Ok(value) => match value.as_str() {
            "vulkan" => Some(AudioDevice::Vulkan),
            "cuda" => Some(AudioDevice::Cuda),
            _ => anyhow::bail!("VOICE_TEST_AUDIO_DEVICE must be vulkan or cuda"),
        },
        Err(std::env::VarError::NotPresent) => None,
        Err(err) => return Err(err.into()),
    };
    if let Some(device) = requested {
        let report = crate::hardware::report(true);
        let probe = report["audio_device"]
            .as_array()
            .and_then(|devices| devices.iter().find(|row| row["device"] == json!(device)))
            .map(|row| &row["probe"])
            .expect("Requested audio device missing from probe report");
        assert_eq!(probe["ok"], true, "{device:?}: {probe}");
        assert_eq!(probe["software"], false, "{device:?}: {probe}");
        config.audio_device = device;
    }
    let app = Arc::new(Service::new(config)?);
    if let Some(device) = requested {
        let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
        for model in gpu_models.iter().chain(cpu_fixtures) {
            let entry = &app.models[&format!("{prefix}{model}")];
            assert!(app.installed(entry), "Stage the {model} test fixture first");
            if gpu_models.contains(model) {
                assert_eq!(
                    entry.compute_device(&app.config),
                    Some(json!(device)),
                    "{model}"
                );
            }
        }
        eprintln!("Streaming test uses {device:?} for {gpu_models:?}");
    }
    Ok(app)
}

#[tokio::test]
#[ignore = "requires the Nemotron streaming and Piper Rust presets"]
async fn nemotron_stream_matches_upload_with_fragmented_pcm() -> Result<()> {
    let app = streaming_test_service(&["nemotron-3.5-asr-streaming-0.6b"], &["piper"])?;
    check_nemotron_stream(app).await
}

#[tokio::test]
#[ignore = "requires the Nemotron streaming and Piper Rust presets"]
async fn nemotron_speculative_matches_greedy() -> Result<()> {
    let mut app = streaming_test_service(&["nemotron-3.5-asr-streaming-0.6b"], &["piper"])?;
    let pcm = crate::whisper::test_pcm(&app)?;
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    let id = format!("{prefix}nemotron-3.5-asr-streaming-0.6b");
    let decode = |app: &Service| -> Result<Value> {
        let crate::native::Model::Nemotron(model) = app.models[&id].load(&id, &app.config, "en")?
        else {
            unreachable!()
        };
        let mut stream = model.stream("en")?;
        for part in pcm.chunks(1423) {
            stream.push(part)?;
        }
        Ok(stream.finish()?.verbose(pcm.len(), "en", true, true))
    };
    let original = decode(&app)?;
    assert!(
        original["text"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains("sun is shining")
    );
    let app = Arc::get_mut(&mut app).unwrap();
    app.config
        .speculative
        .insert(id.clone(), toml::from_str("blank_frames=4")?);
    crate::speculative::configure(&app.config, &mut app.models)?;
    assert_eq!(decode(app)?, original);
    let counts = app.models[&id].speculation.as_ref().unwrap().report();
    eprintln!("{id}: {counts}");
    assert!(counts["accepted"].as_u64().unwrap() > 0);
    assert!(counts["target_passes"].as_u64() < counts["committed"].as_u64());
    Ok(())
}

// The hardware test above intentionally rejects software adapters. Keep a
// separate path for verifying cache rollover on a headless Vulkan driver.
#[cfg(feature = "vulkan")]
#[tokio::test]
#[ignore = "requires a Vulkan driver, Nemotron streaming and Piper"]
async fn nemotron_stream_vulkan() -> Result<()> {
    let mut config = Config {
        audio_device: AudioDevice::Vulkan,
        ..Config::default()
    };
    if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
        config.model_dir = dir.into();
    }
    check_nemotron_stream(Arc::new(Service::new(config)?)).await
}

async fn check_nemotron_stream(app: Arc<Service>) -> Result<()> {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    let base = listen(api(app.clone())).await?;
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    let model = format!("{prefix}nemotron-3.5-asr-streaming-0.6b");
    let report = hardware::inventory(&app, false);
    let planned = &report["gguf"][&model]["attention"];
    let expected_layers = if app.models[&model].device == AudioDevice::Cpu {
        0
    } else {
        24
    };
    assert_eq!(planned["gpu_layers"], expected_layers);
    assert_eq!(
        planned["gpu_kv_bytes_per_stream"],
        expected_layers * 2 * 72 * 1024 * 4
    );
    let wav=app.http.post(format!("{base}/v1/audio/speech"))
        .json(&json!({"model":format!("{prefix}piper"),"input":"The sky is blue and the sun is shining today.","response_format":"wav"}))
        .send().await?.error_for_status()?.bytes().await?;
    // Force the 56-frame attention cache to roll over before speech arrives.
    let mut pcm = vec![0; 5 * 16000];
    pcm.extend(audio::decode(wav.to_vec(), None)?);
    let form = Form::new()
        .part(
            "file",
            Part::bytes(audio::wav(&pcm, 16000)?).file_name("voice.wav"),
        )
        .text("model", model.clone())
        .text("response_format", "verbose_json")
        .text("timestamp_granularities[]", "word")
        .text("timestamp_granularities[]", "segment")
        .text("language", "en");
    let upload: Value = app
        .http
        .post(format!("{base}/v1/audio/transcriptions"))
        .multipart(form)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert!(
        upload["text"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains("sun is shining"),
        "{upload}"
    );
    let (mut ws, _) = connect_async(format!(
        "{}/v1/audio/transcriptions/stream",
        base.replace("http:", "ws:")
    ))
    .await?;
    ws.send(Message::Text(
        json!({"model":model,"language":"en","timestamps":true})
            .to_string()
            .into(),
    ))
    .await?;
    let ready: Value = serde_json::from_str(ws.next().await.unwrap()?.to_text()?)?;
    assert_eq!(ready["type"], "ready");
    assert_eq!(
        app.http
            .post(format!("{base}/api/unload"))
            .header("x-agent-voice", "library")
            .json(&json!({"model":model}))
            .send()
            .await?
            .status(),
        409
    );
    for part in pcm.chunks(317) {
        let bytes = part
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        ws.send(Message::Binary(bytes.into())).await?;
    }
    let mut partial = String::new();
    let mut committed = false;
    loop {
        let event = tokio::time::timeout(std::time::Duration::from_secs(90), ws.next())
            .await?
            .unwrap()?;
        let v: Value = serde_json::from_str(event.to_text()?)?;
        let text = v["text"].as_str().unwrap_or("");
        assert!(text.starts_with(&partial), "{v}");
        match v["type"].as_str() {
            Some("partial") => {
                partial = text.to_string();
                if !committed {
                    ws.send(Message::Text(r#"{"type":"commit"}"#.into()))
                        .await?;
                    committed = true;
                }
            }
            Some("transcript") => {
                assert!(committed);
                assert_eq!(upload["text"], text);
                assert_eq!(upload["words"], v["words"]);
                assert_eq!(upload["segments"], v["segments"]);
                let words = v["words"].as_array().unwrap();
                assert!(words.len() >= 5 && words[0]["start"].as_f64().unwrap() >= 4.);
                assert!(
                    words.last().unwrap()["end"].as_f64().unwrap() <= pcm.len() as f64 / 16000.
                );
                assert!(!v["segments"].as_array().unwrap().is_empty());
                break;
            }
            _ => anyhow::bail!("Unexpected event {v}"),
        }
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires Rust Phonon, Pocket TTS and Whisper Tiny English weights"]
async fn streaming_speech_round_trip() -> Result<()> {
    let app = streaming_test_service(&["phonon-31m-en", "pocket-tts"], &["whisper-tiny.en"])?;
    check_streaming_speech(app, "phonon-31m-en", "pocket-tts").await
}

#[tokio::test]
#[ignore = "requires installed Phonon, Pocket and Whisper Tiny English"]
async fn speculative_tts_http_round_trip() -> Result<()> {
    let mut config = Config::default();
    if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
        config.model_dir = dir.into();
    }
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    for id in ["phonon-31m-en", "pocket-tts"] {
        config
            .speculative
            .insert(format!("{prefix}{id}"), toml::from_str("codec_frames=3")?);
    }
    let app = Arc::new(Service::new(config)?);
    check_streaming_speech(app.clone(), "phonon-31m-en", "pocket-tts").await?;
    let models = models(State(app)).await.0;
    for id in ["phonon-31m-en", "pocket-tts"] {
        let id = format!("{prefix}{id}");
        let item = models["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == id)
            .unwrap();
        let spec = &item["speculative"];
        assert_eq!(spec["method"], "codec_continuation");
        assert!(spec["accepted"].as_u64().unwrap() > 0);
        assert!(spec["codec_passes"].as_u64() < spec["target_passes"].as_u64());
    }
    Ok(())
}

#[cfg(feature = "webgpu")]
#[tokio::test]
#[ignore = "requires a wgpu adapter, Phonon Q8, Pocket TTS and Whisper Tiny English"]
async fn streaming_speech_webgpu() -> Result<()> {
    let mut config = Config {
        audio_device: AudioDevice::Webgpu,
        ..Default::default()
    };
    if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
        config.model_dir = dir.into();
    }
    let app = Arc::new(Service::new(config)?);
    let id = if cfg!(feature = "onnx") {
        "rust-phonon-31m-en"
    } else {
        "phonon-31m-en"
    };
    let row = &hardware::inventory(&app, false)["gguf"][id];
    assert_eq!(row["device"], "webgpu");
    assert_eq!(row["packed_q8"], true);
    assert_eq!(row["q8_0"]["matrices"], 24);
    check_streaming_speech(app, "phonon-31m-en", "pocket-tts").await
}

#[tokio::test]
#[ignore = "requires Phonon Q4_K, converted Pocket Q4_K and Whisper Tiny English"]
async fn streaming_speech_q4k() -> Result<()> {
    let mut config = Config::default();
    if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
        config.model_dir = dir.into();
    }
    if let Ok(device) = std::env::var("VOICE_TEST_AUDIO_DEVICE") {
        assert_eq!(device, "cuda", "Packed Q4_K requires CPU or CUDA");
        config.audio_device = AudioDevice::Cuda;
    }
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    config.gguf.insert(
        format!("{prefix}pocket-q4k"),
        gguf::Spec {
            path: config.model_dir.join("rust-pocket-tts/pocket-tts.q4k.gguf"),
            device: None,
            packed_q8: None,
            packed_q4k: None,
            draft: None,
            draft_tokens: None,
        },
    );
    let app = Arc::new(Service::new(config)?);
    let inventory = hardware::inventory(&app, false);
    for model in ["phonon-31m-en-q4k", "pocket-q4k"] {
        let row = &inventory["gguf"][format!("{prefix}{model}")];
        assert_eq!(row["packed_q4k"], true, "{row}");
        assert_eq!(row["q4_k"]["matrices"], 24);
        eprintln!("{model}: {row}");
    }
    check_streaming_speech(app, "phonon-31m-en-q4k", "pocket-q4k").await
}

#[tokio::test]
#[ignore = "requires Phonon Q8, converted Pocket Q5_K and Whisper Tiny English"]
async fn streaming_speech_mixed_gguf() -> Result<()> {
    use rlx_gguf::{GgmlType, GgufFile, GgufWriter};
    let mut config = Config::default();
    if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
        config.model_dir = dir.into();
    }
    let root = config.model_dir.join("rust-phonon-31m-en");
    let temp = tempfile::tempdir()?;
    for file in ["config.json", "tokenizer.json", "default-voice.safetensors"] {
        fs::copy(root.join(file), temp.path().join(file))?;
    }
    // Replace one real matrix with IQ4_NL while keeping the Q8_0, BF16
    // and other original tensors byte-for-byte.
    let source = GgufFile::from_path(root.join("model.q8.gguf"))?;
    let dest = temp.path().join("mixed.gguf");
    let mut writer = GgufWriter::new();
    for (key, t) in &source.tensors {
        let (ty, data) = if key == "flow_lm.transformer.layers.0.linear1.weight" {
            let (values, _) = source.dequant_f32(key)?;
            (
                GgmlType::IQ4NL,
                rlx_gguf::quantize(&values, GgmlType::IQ4NL)?,
            )
        } else {
            (t.dtype, source.tensor_bytes(t)?.to_vec())
        };
        writer.add_tensor_bytes(key, t.shape.clone(), ty, data)?;
    }
    writer.write_to_path(&dest)?;
    drop((source, writer));
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    for (name, path) in [
        ("mixed", dest),
        (
            "pocket-q5",
            config.model_dir.join("rust-pocket-tts/pocket-tts.q5k.gguf"),
        ),
    ] {
        config.gguf.insert(
            format!("{prefix}{name}"),
            gguf::Spec {
                path,
                device: None,
                packed_q8: None,
                packed_q4k: None,
                draft: None,
                draft_tokens: None,
            },
        );
    }
    let app = Arc::new(Service::new(config)?);
    let info = hardware::inventory(&app, false);
    assert_eq!(
        info["gguf"][format!("{prefix}mixed")]["translated_tensors"],
        1
    );
    assert_eq!(
        app.models[&format!("{prefix}pocket-q5")].packing,
        gguf::Packing::CpuBlocks
    );
    check_streaming_speech(app, "mixed", "pocket-q5").await
}

async fn check_streaming_speech(app: Arc<Service>, phonon: &str, pocket: &str) -> Result<()> {
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    let base = listen(api(app.clone())).await?;
    for (model, voice, format) in [
        (phonon, "default", "pcm"),
        (pocket, "alba", "pcm"),
        (pocket, "marius", "wav"),
    ] {
        let started = std::time::Instant::now();
        let mut response=app.http.post(format!("{base}/v1/audio/speech"))
            .json(&json!({"input":"The sky is blue and the sun is shining today.", "model":format!("{prefix}{model}"),"voice":voice,"response_format":format}))
            .send().await?.error_for_status()?;
        let wav = if format == "pcm" {
            assert_eq!(response.headers()["content-type"], "audio/pcm");
            let first = response.chunk().await?.unwrap();
            let first_ms = started.elapsed().as_millis();
            let rest = response.bytes().await?;
            eprintln!(
                "{model} {voice} first PCM: {first_ms} ms; total: {} ms",
                started.elapsed().as_millis()
            );
            assert!(!first.is_empty() && !rest.is_empty());
            let bytes = [first, rest].concat();
            assert_eq!(bytes.len() % 2, 0);
            let samples: Vec<_> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes)
                .collect();
            audio::wav(&samples, 24000)?
        } else {
            response.bytes().await?.to_vec()
        };
        assert!(wav.starts_with(b"RIFF"));
        let form = Form::new()
            .part("file", Part::bytes(wav).file_name("sample.wav"))
            .text("model", format!("{prefix}whisper-tiny.en"));
        let result: Value = app
            .http
            .post(format!("{base}/v1/audio/transcriptions"))
            .multipart(form)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        eprintln!("{model} {voice}: {result}");
        assert!(
            result["text"]
                .as_str()
                .unwrap()
                .to_lowercase()
                .contains("sun is shining")
        );
    }
    Ok(())
}

#[cfg(feature = "candle-tts")]
#[tokio::test]
#[ignore = "requires installed VibeVoice Realtime weights"]
async fn vibevoice_first_chunk() -> Result<()> {
    let mut config = Config::default();
    if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
        config.model_dir = dir.into();
    }
    let name = if cfg!(feature = "onnx") {
        "rust-vibevoice-realtime-0.5b"
    } else {
        "vibevoice-realtime-0.5b"
    };
    let app = Arc::new(Service::new(config)?);
    for voice in ["default", "en-Davis_man"] {
        let mut audio = remote::synthesize(
            app.clone(),
            name.into(),
            "Hello, how are you today?".into(),
            voice.into(),
            1.,
            "s16le",
            None,
        )
        .await?;
        let chunk = audio.next().await?.unwrap();
        assert!(!chunk.is_empty() && chunk.len().is_multiple_of(2));
        drop(audio);
        tokio::time::timeout(std::time::Duration::from_secs(60), async {
            while app.models[name].model.try_lock().is_err() {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        })
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn streaming_voice_choices_and_validation() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let app = Arc::new(Service::new(Config {
        model_dir: tmp.path().into(),
        ..Default::default()
    })?);
    let base = listen(api(app.clone())).await?;
    let library: Value = app
        .http
        .get(format!("{base}/api/library"))
        .send()
        .await?
        .json()
        .await?;
    for (family, voices) in [
        ("rust-phonon", vec!["default"]),
        ("rust-pocket", vec!["alba", "marius"]),
        #[cfg(feature = "candle-tts")]
        ("rust-vibevoice", vec!["en-Emma_woman", "en-Davis_man"]),
    ] {
        let (id, entry) = app
            .models
            .iter()
            .find(|(_, m)| m.bundle.family == family)
            .unwrap();
        let preset = library["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == *id)
            .unwrap();
        assert_eq!(preset["voices"], json!(voices));
        assert_eq!(preset["streaming_pcm"], true);
        fs::create_dir(tmp.path().join(&entry.bundle.directory))?;
        let models: Value = app
            .http
            .get(format!("{base}/v1/models"))
            .send()
            .await?
            .json()
            .await?;
        let installed = models["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|model| model["id"] == *id)
            .unwrap();
        assert_eq!(installed["voices"], preset["voices"]);
        assert_eq!(installed["streaming_pcm"], true);
        for (voice, speed) in [("../other", 1.), ("default", 1.5)] {
            let response=app.http.post(format!("{base}/v1/audio/speech"))
                .json(&json!({"model":id,"input":"Hello","voice":voice,"speed":speed,"response_format":"pcm"}))
                .send().await?;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        assert!(entry.model.lock().unwrap().is_none());
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires VOICE_TEST_GGUF_CONFIG with local-tts and local-stt model aliases"]
async fn registered_gguf_round_trip() -> Result<()> {
    let config: Config = toml::from_str(&fs::read_to_string(std::env::var(
        "VOICE_TEST_GGUF_CONFIG",
    )?)?)?;
    let app = Arc::new(Service::new(config)?);
    let base = listen(api(app.clone())).await?;
    let list: Value = app
        .http
        .get(format!("{base}/v1/models"))
        .send()
        .await?
        .json()
        .await?;
    for id in ["local-tts", "local-stt"] {
        let model = list["data"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["id"] == id)
            .unwrap();
        assert_eq!(model["format"], "gguf");
        assert!(model["audio_device"].is_string());
        assert!(model.get("path").is_none());
    }
    let bytes=app.http.post(format!("{base}/v1/audio/speech"))
        .json(&json!({"input":"The sky is blue and the sun is shining today.","model":"local-tts","response_format":"wav"}))
        .send().await?.error_for_status()?.bytes().await?;
    assert!(bytes.starts_with(b"RIFF"));
    let form = Form::new()
        .part("file", Part::bytes(bytes.to_vec()).file_name("test.wav"))
        .text("model", "local-stt")
        .text("language", "en");
    let result: Value = app
        .http
        .post(format!("{base}/v1/audio/transcriptions"))
        .multipart(form)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert!(
        result["text"]
            .as_str()
            .unwrap()
            .to_lowercase()
            .contains("sun is shining"),
        "{result}"
    );
    Ok(())
}

#[cfg(feature = "onnx")]
#[tokio::test]
async fn chatterbox_voice_discovery_and_validation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let app = Arc::new(Service::new(Config {
        model_dir: dir.path().into(),
        chatterbox_voices: BTreeMap::from([
            ("default".into(), dir.path().join("override.wav")),
            ("narrator".into(), dir.path().join("private.wav")),
        ]),
        ..Default::default()
    })?);
    let ids = ["chatterbox", "chatterbox-turbo"];
    for id in ids {
        fs::create_dir(dir.path().join(&app.models[id].bundle.directory))?;
    }
    let base = listen(api(app.clone())).await?;
    for (path, key) in [("/v1/models", "data"), ("/api/library", "models")] {
        let list: Value = app
            .http
            .get(format!("{base}{path}"))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        for id in ids {
            let model = list[key]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["id"] == id)
                .unwrap();
            assert_eq!(model["voices"], json!(["default", "narrator"]));
            assert_eq!(model["streaming_pcm"], true);
            assert_eq!(model["audio_device"], "cpu");
            assert!(!model.to_string().contains("private.wav"));
        }
    }
    for id in ids {
        for (voice, speed) in [("private.wav", 1.0), ("narrator", 1.5)] {
            let response = app
                .http
                .post(format!("{base}/v1/audio/speech"))
                .json(&json!({"model":id, "voice":voice, "speed":speed, "input":"Hello."}))
                .send()
                .await?;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        assert!(app.models[id].model.lock().unwrap().is_none());
    }
    Ok(())
}

#[cfg(feature = "onnx")]
#[tokio::test]
#[ignore = "requires the Chatterbox Original and Turbo bundles"]
async fn chatterbox_audio() -> Result<()> {
    let mut config = Config::default();
    if let Some(dir) = std::env::var_os("VOICE_TEST_MODEL_DIR") {
        config.model_dir = dir.into();
    }
    let app = Arc::new(Service::new(config)?);
    let base = listen(api(app.clone())).await?;
    for model in ["chatterbox", "chatterbox-turbo"] {
        let response = app.http.post(format!("{base}/v1/audio/speech"))
            .timeout(std::time::Duration::from_secs(420))
            .json(&json!({"input":"The sky is blue and the sun is shining today.", "model":model,"response_format":"wav"}))
            .send().await?.error_for_status()?;
        let bytes = response.bytes().await?;
        let mut wav = hound::WavReader::new(bytes.as_ref())?;
        assert_eq!(wav.spec().sample_rate, 24000);
        assert_eq!(wav.spec().channels, 1);
        assert!(wav.duration() > 24000);
        assert!(
            wav.samples::<i16>()
                .any(|s| s.unwrap().unsigned_abs() > 512)
        );
        app.http
            .post(format!("{base}/api/unload"))
            .header("x-agent-voice", "library")
            .json(&json!({"model":model}))
            .send()
            .await?
            .error_for_status()?;
        assert!(app.models[model].model.lock().unwrap().is_none());
    }
    Ok(())
}

#[tokio::test]
async fn nemo_speech_formats_and_speaker_labels() -> Result<()> {
    let upstream = listen(Router::new().route(
        "/v1/audio/transcriptions",
        post(async |form: Multipart| {
            let (wav, fields) = remote::upload(form).await.unwrap();
            assert!(wav.starts_with(b"RIFF"));
            assert_eq!(fields["model"], "salm");
            assert_eq!(fields["language"], "fr");
            assert_eq!(fields["diarization"], "true");
            assert!(!fields.contains_key("timestamp_granularities[]"));
            match fields["response_format"].as_str() {
                "verbose_json" => Json(json!({"text":"Bonjour","duration":0.1,
                    "words":[{"word":"Bonjour","start":0.0,"end":0.1,"speaker":1}],
                    "segments":[{"id":0,"text":"Bonjour","start":0.0,"end":0.1}]
                }))
                .into_response(),
                "srt" => "1\n00:00:00,000 --> 00:00:00,100\nBonjour\n".into_response(),
                "vtt" => "WEBVTT\n\n00:00:00.000 --> 00:00:00.100\nBonjour\n".into_response(),
                _ => panic!("Unexpected format"),
            }
        }),
    ))
    .await?;
    let dir = tempfile::tempdir()?;
    let mut cfg: Config = toml::from_str(
        &include_str!("../../examples/nemotron-30b.toml")
            .replace("http://127.0.0.1:8080", &upstream),
    )?;
    cfg.model_dir = dir.path().into();
    let app = Arc::new(Service::new(cfg)?);
    let model = "nemotron-3.5-transcribe-30b";
    library::activate(&app, model)?;
    let base = listen(api(app.clone())).await?;
    let list: Value = app
        .http
        .get(format!("{base}/v1/models"))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(list["data"][0]["diarization"], true);
    assert_eq!(list["data"][0]["timestamps"], true);
    let run = |format: &str| {
        clip()
            .text("language", "fr")
            .text("model", model)
            .text("response_format", format.to_owned())
            .text("diarization", "true")
    };
    let post = |form| {
        app.http
            .post(format!("{base}/v1/audio/transcriptions"))
            .multipart(form)
            .send()
    };
    let resp: Value = post(
        run("verbose_json")
            .text("timestamp_granularities[]", "word")
            .text("timestamp_granularities[]", "segment"),
    )
    .await?
    .error_for_status()?
    .json()
    .await?;
    assert_eq!(resp["words"][0]["speaker"], 1);
    assert_eq!(resp["segments"][0]["text"], "Bonjour");
    for (format, mime) in [("srt", "application/x-subrip"), ("vtt", "text/vtt")] {
        let resp = post(run(format)).await?.error_for_status()?;
        assert!(resp.headers()["content-type"].to_str()?.starts_with(mime));
        assert!(resp.text().await?.contains("Bonjour"));
    }
    for invalid in [
        run("json"),
        run("verbose_json").text("vad_filter", "true"),
        run("srt").text("timestamp_granularities[]", "word"),
        run("verbose_json").text("timestamp_granularities[]", "bad"),
        run("verbose_json").text("temperature", "nan"),
    ] {
        assert_eq!(post(invalid).await?.status(), 400);
    }
    Ok(())
}

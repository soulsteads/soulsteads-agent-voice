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

async fn round_trip(recognizer: &str) -> Result<()> {
    let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
    let mut config = Config::default();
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

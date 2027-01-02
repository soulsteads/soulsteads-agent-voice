#![cfg_attr(
    not(any(feature = "neutts", feature = "gguf-mmap", feature = "audio-cuda")),
    forbid(unsafe_code)
)]
#![cfg_attr(
    all(
        any(feature = "gguf-mmap", feature = "audio-cuda"),
        not(feature = "neutts")
    ),
    deny(unsafe_code)
)]
// wgpu adapter types require deeper Send/Sync trait resolution in Axum.
#![cfg_attr(any(feature = "webgpu", feature = "vulkan"), recursion_limit = "256")]

mod accelerator;
mod agents;
mod audio;
#[cfg(feature = "onnx")]
mod chatterbox;
#[cfg(feature = "onnx")]
mod cohere;
mod docs;
mod gguf;
mod hardware;
mod library;
mod local_tts;
mod native;
mod nemotron;
#[cfg(feature = "onnx")]
mod onnx;
mod realtime;
mod remote;
#[cfg(feature = "livekit")]
mod room;
mod salm;
mod sdk;
mod speculative;
mod streaming;
mod synthesis;
mod timeline;
mod vad;
mod wav2vec;
mod whisper;

use accelerator::{AudioDevice, CandleDevice};
use anyhow::{Result, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::{Parser, Subcommand};
use indexmap::IndexMap;
use native::Entry;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, Mutex},
};
use tokio::task::spawn_blocking;

#[derive(Parser)]
#[command(version, about = "Local speech and agent conversations")]
struct Args {
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    #[arg(long, global = true)]
    listen: Option<SocketAddr>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// List native Rust backends as JSON, optionally exercising each device.
    Hardware {
        /// Initialize compiled devices and check a matrix multiplication.
        #[arg(long)]
        probe: bool,
    },
    /// List local speech presets.
    Catalog,
    /// Download and verify one or more presets.
    Install {
        /// Verify and import from a local model mirror instead of downloading.
        #[arg(long)]
        from: Option<PathBuf>,
        #[arg(required = true)]
        models: Vec<String>,
    },
    /// Plan or fetch verified GGUF files for a separate NeMo-Speech.cpp server.
    PrepareNemotron(salm::Options),
    /// Save the default model for a task.
    Activate { model: String },
    /// Serve the model library and OpenAI-compatible API.
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: std::net::IpAddr,
        #[arg(long, default_value_t = 8765)]
        port: u16,
    },
    /// Print a loopback Model Router configuration.
    RouterConfig {
        #[arg(long)]
        key_file: PathBuf,
        #[arg(long, default_value_t = 14821)]
        port: u16,
        #[arg(long, default_value_t = 8765)]
        voice_port: u16,
    },
    /// Join a room as a voice participant.
    Livekit {
        #[arg(long)]
        caller: String,
        #[command(flatten)]
        turn: realtime::Turn,
    },
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct OpenAISettings {
    models: BTreeMap<String, String>,
    voices: BTreeMap<String, String>,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    model_dir: PathBuf,
    provider: String,
    audio_device: AudioDevice,
    packed_q8: bool,
    packed_q4k: bool,
    candle_device: CandleDevice,
    gguf: BTreeMap<String, gguf::Spec>,
    speculative: BTreeMap<String, speculative::Spec>,
    openai: OpenAISettings,
    threads: i32,
    agents: BTreeMap<String, agents::Agent>,
    local: BTreeMap<String, sdk::Spec>,
    servers: BTreeMap<String, remote::Server>,
    vad: vad::Settings,
    pocket_voices: BTreeMap<String, PathBuf>,
    #[cfg(feature = "onnx")]
    chatterbox_voices: BTreeMap<String, PathBuf>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                .join(".cache/agent-voice"),
            provider: "cpu".into(),
            audio_device: Default::default(),
            packed_q8: true,
            packed_q4k: true,
            candle_device: Default::default(),
            gguf: Default::default(),
            speculative: Default::default(),
            openai: OpenAISettings::default(),
            threads: 2,
            agents: Default::default(),
            local: Default::default(),
            servers: Default::default(),
            vad: Default::default(),
            pocket_voices: BTreeMap::new(),
            #[cfg(feature = "onnx")]
            chatterbox_voices: BTreeMap::new(),
        }
    }
}
#[derive(Clone, Deserialize)]
struct Weight {
    name: String,
    url: String,
    sha256: String,
    size: u64,
}
#[derive(Clone, Deserialize)]
struct Bundle {
    #[serde(default)]
    files: Vec<Weight>,
    task: String,
    directory: String,
    #[serde(default)]
    sha256: String,
    title: String,
    publisher: String,
    languages: String,
    archive_size: u64,
    family: String,
    #[serde(default)]
    #[cfg(feature = "onnx")]
    model_file: String,
    #[serde(default)]
    language_hints: Vec<String>,
}
struct Service {
    config: Config,
    models: IndexMap<String, Entry>,
    library: library::Library,
    http: reqwest::Client,
    adapters: BTreeMap<String, sdk::Adapter>,
}
type App = Arc<Service>;

#[derive(Debug)]
struct Error(StatusCode, String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.1)
    }
}
impl std::error::Error for Error {}
fn upstream() -> Error {
    Error(
        StatusCode::BAD_GATEWAY,
        "Invalid or unsuccessful upstream response".into(),
    )
}
impl IntoResponse for Error {
    fn into_response(self) -> Response {
        let kind = if self.0.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        (
            self.0,
            Json(json!({"error":{"message":self.1,"type":kind}})),
        )
            .into_response()
    }
}
fn bad(msg: &str) -> Error {
    Error(StatusCode::BAD_REQUEST, msg.into())
}
fn internal(_: tokio::task::JoinError) -> Error {
    Error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "Inference thread failed".into(),
    )
}

impl Service {
    fn new(config: Config) -> Result<Self> {
        ensure!(
            config.threads > 0 && matches!(config.provider.as_str(), "cpu" | "cuda" | "coreml"),
            "Invalid threads/provider"
        );
        let mut bundles = native::catalog()?;
        config.candle_device.validate()?;
        let layouts = gguf::register(&config, &mut bundles)?;
        ensure!(
            config.provider == "cpu" || cfg!(feature = "onnx"),
            "GPU provider requires a matching ONNX build"
        );
        for (alias, target) in &config.openai.models {
            ensure!(
                !alias.trim().is_empty()
                    && !bundles.contains_key(alias)
                    && bundles.contains_key(target),
                "Expected a unique alias and a local preset for {alias}"
            );
        }
        config.vad.validate()?;
        for (key, server) in &config.servers {
            ensure!(
                !key.is_empty()
                    && !bundles.contains_key(key)
                    && !config.openai.models.contains_key(key),
                "Duplicate model {key}"
            );
            server.endpoint()?;
        }
        for agent in config.agents.values() {
            agent.validate()?;
        }
        let adapters = sdk::registry(&config.local, config.candle_device)?;
        for name in adapters.keys() {
            ensure!(
                !bundles.contains_key(name)
                    && !config.servers.contains_key(name)
                    && !config.openai.models.contains_key(name),
                "Duplicate model {name}"
            );
        }
        let mut models = IndexMap::new();
        let mut selector = hardware::Selector::default();
        for (name, mut b) in bundles {
            if matches!(b.family.as_str(), "whisper" | "rust-whisper")
                && b.language_hints.is_empty()
            {
                b.language_hints = include_str!("../../assets/whisper-languages.txt")
                    .split_whitespace()
                    .map(String::from)
                    .collect();
                if b.directory.starts_with("rust-whisper-large-v3-turbo-gguf-")
                    || name.ends_with("whisper-large-v3-turbo")
                    || name.ends_with("whisper-large-v3")
                {
                    b.language_hints.push("yue".into());
                }
            }
            #[cfg(feature = "onnx")]
            if b.family == "cohere-transcribe-2-nano" {
                b.language_hints = cohere::LANGUAGES
                    .split_whitespace()
                    .map(String::from)
                    .collect();
            }
            let spec = config.gguf.get(&name);
            use candle_core::quantized::GgmlDType;
            use gguf::Packing;
            // Built-in presets may not be installed yet. Local files have
            // already been inspected for uniform, row-aligned projections.
            let projection = match layouts.get(&name) {
                Some(layout) => layout.projection_quant,
                None if b.family == "rust-nemotron" => Some(GgmlDType::Q8_0),
                None if b.family == "rust-phonon" => {
                    b.files.iter().find_map(|f| match f.name.as_str() {
                        "model.q8.gguf" => Some(GgmlDType::Q8_0),
                        "model.q4k.gguf" => Some(GgmlDType::Q4K),
                        _ => None,
                    })
                }
                _ => None,
            };
            let packing = match projection {
                Some(GgmlDType::Q8_0)
                    if spec.and_then(|s| s.packed_q8).unwrap_or(config.packed_q8) =>
                {
                    Packing::Q8
                }
                Some(GgmlDType::Q4K)
                    if spec.and_then(|s| s.packed_q4k).unwrap_or(config.packed_q4k) =>
                {
                    Packing::Q4K
                }
                _ => Packing::Dense,
            };
            let device = selector.resolve(
                config.audio_device.for_model(spec.and_then(|s| s.device))?,
                &b.family,
                packing,
            );
            let packing = if device == AudioDevice::Cpu
                && layouts.get(&name).is_some_and(|layout| layout.cpu_blocks)
            {
                Packing::CpuBlocks
            } else {
                packing.for_device(device)
            };
            models.insert(
                name,
                Entry {
                    speculation: None,
                    checkpoint: spec.map(|s| s.path.clone()),
                    device,
                    packing,
                    q4k: projection == Some(GgmlDType::Q4K),
                    bundle: b,
                    model: Mutex::new(None),
                },
            );
        }
        speculative::configure(&config, &mut models)?;
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(std::time::Duration::from_secs(120))
            .build()?;
        Ok(Self {
            config,
            models,
            http,
            adapters,
            library: Default::default(),
        })
    }

    // The installer atomically publishes each directory. Check on demand so a
    // running server sees completed downloads and never a staging directory.
    fn installed(&self, entry: &Entry) -> bool {
        if let Some(path) = &entry.checkpoint {
            return path.is_file();
        }
        self.config.model_dir.join(&entry.bundle.directory).is_dir()
    }

    fn resolve(&self, name: Option<String>, task: &str) -> Result<String, Error> {
        if let Some(name) = name {
            return Ok(self
                .config
                .openai
                .models
                .get(&name)
                .cloned()
                .unwrap_or(name));
        }
        let saved = std::fs::read(self.config.model_dir.join("defaults.json"))
            .ok()
            .and_then(|raw| serde_json::from_slice::<Value>(&raw).ok());
        if let Some(name) = saved.as_ref().and_then(|prefs| prefs[task].as_str()) {
            if self.check(name, task).is_err() {
                return Err(Error(
                    StatusCode::CONFLICT,
                    format!(
                        "Saved {task} model {name} unavailable. Select another model or use a build with the matching features and weights."
                    ),
                ));
            }
            return Ok(name.to_owned());
        }
        self.models
            .iter()
            .find(|(_, entry)| entry.bundle.task == task && self.installed(entry))
            .map(|(id, _)| id.clone())
            .ok_or_else(|| Error(StatusCode::CONFLICT, format!("Choose a {task} model first")))
    }

    fn configured_task(&self, name: &str) -> Option<&str> {
        if let Some(adapter) = self.adapters.get(name) {
            return Some(adapter.task());
        }
        self.config.servers.get(name).map(|s| s.task.as_str())
    }
    fn check(&self, name: &str, task: &str) -> Result<(), Error> {
        if let Some(actual) = self.configured_task(name) {
            if actual != task {
                return Err(bad("Wrong model task"));
            }
        } else {
            self.require(name, task)?;
        }
        Ok(())
    }
    fn require(&self, name: &str, task: &str) -> Result<&Entry, Error> {
        let entry = self
            .models
            .get(name)
            .filter(|entry| self.installed(entry))
            .ok_or_else(|| Error(StatusCode::NOT_FOUND, "Unknown or uninstalled model".into()))?;
        if entry.bundle.task != task {
            return Err(bad("Wrong model task"));
        }
        Ok(entry)
    }

    fn infer<T>(
        &self,
        name: &str,
        task: &str,
        language: &str,
        f: impl FnOnce(&mut native::Model) -> Result<T>,
    ) -> Result<T, Error> {
        let entry = self.require(name, task)?;
        let mut guard = entry.model.lock().map_err(|_| {
            Error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Model unavailable".into(),
            )
        })?;
        // Canary and Whisper language is configured when the recognizer is built. Keep one
        // cached instance per model, including when successive calls switch languages.
        let selected = if matches!(entry.bundle.family.as_str(), "canary-flash" | "whisper")
            && !language.is_empty()
        {
            language
        } else {
            "en"
        };
        if guard.as_ref().is_none_or(|(lang, _)| lang != selected) {
            let model = entry
                .load(name, &self.config, selected)
                .map_err(|e| Error(StatusCode::SERVICE_UNAVAILABLE, e.to_string()))?;
            *guard = Some((selected.into(), model));
        }
        f(&mut guard.as_mut().unwrap().1).map_err(|e| bad(&e.to_string()))
    }
}

async fn models(State(app): State<App>) -> Json<Value> {
    let mut data = Vec::new();
    for (name, entry) in &app.models {
        if !app.installed(entry) {
            continue;
        }
        let mut item = json!({
            "id": name, "task": entry.bundle.task,
            "object": "model", "owned_by": "local", "created": 0
        });
        if let Some(device) = entry.compute_device(&app.config) {
            item["audio_device"] = device;
        }
        if let Some(plan) = &entry.speculation {
            item["speculative"] = plan.report();
            if let Some(tokens) = plan.draft_width() {
                item["draft_tokens"] = json!(tokens);
            }
        }
        if entry.timestamps() {
            item["timestamps"] = json!(true);
        }
        if entry.is_gguf() {
            item["format"] = json!("gguf");
            if let Some(enabled) = entry.q8_policy() {
                item["packed_q8"] = json!(enabled);
            }
            if let Some(enabled) = entry.q4k_policy() {
                item["packed_q4k"] = json!(enabled);
            }
        }
        if !entry.bundle.language_hints.is_empty() {
            item["language_hints"] = json!(entry.bundle.language_hints);
        }
        if entry.bundle.family == "pocket-tts-int8" {
            let voices = native::pocket_voices(&app.config, &entry.bundle);
            item["voices"] = json!(voices.keys().collect::<Vec<_>>());
        } else if let Some(voices) = local_tts::voices(&entry.bundle.family, &app.config) {
            item["voices"] = json!(voices);
            item["streaming_pcm"] = json!(true);
        }
        data.push(item.clone());
        for (alias, target) in &app.config.openai.models {
            if target == name {
                let mut alias_item = item.clone();
                alias_item["id"] = json!(alias);
                alias_item["alias_of"] = json!(name);
                data.push(alias_item);
            }
        }
    }

    for (name, adapter) in &app.adapters {
        data.push(json!({"id":name,"object":"model","audio_device":adapter.device(),"task":adapter.task(),"created":0,"owned_by":"local"}));
    }
    for (name, server) in &app.config.servers {
        data.push(json!({"id":name,"object":"model","task":server.task,"timestamps":server.nemo_speech(),"diarization":server.nemo_speech(),"created":0,"owned_by":"configured"}));
    }
    Json(json!({"object":"list","data":data}))
}

fn api(state: App) -> Router {
    Router::new()
        .route(
            "/docs",
            get(async || axum::response::Html(include_str!("../../assets/web/docs.html"))),
        )
        .route("/openapi.json", get(docs::schema))
        .route("/models", get(models))
        .route("/audio/transcriptions", post(remote::transcribe))
        .route("/audio/speech", post(remote::speech))
        .route("/v1/models", get(models))
        .route("/v1/audio/transcriptions", post(remote::transcribe))
        .route("/v1/audio/transcriptions/stream", get(streaming::websocket))
        .route("/v1/audio/speech", post(remote::speech))
        .route("/v1/voice/turns", post(realtime::turn))
        .route("/v1/voice/realtime", get(realtime::websocket))
        .merge(library::routes())
        .layer(axum::middleware::from_fn(library::origin))
        .layer(DefaultBodyLimit::max(25 * 1024 * 1024 + 65536))
        .with_state(state)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let config = match args.config {
        Some(path) => {
            let raw = std::fs::read_to_string(path)?;
            let table: toml::Table = toml::from_str(&raw)?;
            ensure!(
                !["mlx", "qwen_tts", "whisper", "neutts"]
                    .iter()
                    .any(|key| table.contains_key(*key)),
                "Legacy SDK settings have been retired. Configure [local] model files or explicit [servers] endpoints. See README.md for migration."
            );
            toml::from_str(&raw)?
        }
        None => Config::default(),
    };
    let app = Arc::new(Service::new(config)?);
    let addr = match args.command {
        Some(Command::Hardware { probe }) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&hardware::inventory(&app, probe))?
            );
            return Ok(());
        }
        Some(Command::PrepareNemotron(opts)) => {
            let plan = spawn_blocking(move || opts.prepare(&app.config.model_dir)).await??;
            println!("{}", serde_json::to_string_pretty(&plan)?);
            return Ok(());
        }
        Some(Command::Catalog) => {
            for (name, m) in &app.models {
                println!(
                    "{} {} {}",
                    m.bundle.task,
                    name,
                    if app.installed(m) {
                        "installed"
                    } else {
                        "available"
                    }
                );
            }
            return Ok(());
        }
        Some(Command::Install { models, from }) => {
            for name in &models {
                ensure!(app.models.contains_key(name), "Unknown preset {name}");
            }
            for name in models {
                eprintln!("Installing {name}");
                let app = app.clone();
                let source = from.clone();
                spawn_blocking(move || library::install(&app, &name, source.as_deref())).await??;
            }
            return Ok(());
        }
        Some(Command::Activate { model }) => {
            library::activate(&app, &model)?;
            return Ok(());
        }
        Some(Command::RouterConfig {
            key_file,
            port,
            voice_port,
        }) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&library::router_config(
                    &app, key_file, port, voice_port
                )?)?
            );
            return Ok(());
        }
        Some(Command::Livekit { caller, turn }) => {
            #[cfg(feature = "livekit")]
            return room::join(app, turn, caller).await;
            #[cfg(not(feature = "livekit"))]
            {
                let _ = (caller, turn);
                anyhow::bail!("Build soulsteads-voice with --features livekit to join rooms")
            }
        }
        Some(Command::Serve { host, port }) => SocketAddr::new(host, port),
        None => SocketAddr::from(([127, 0, 0, 1], 8765)),
    };
    let listener = tokio::net::TcpListener::bind(args.listen.unwrap_or(addr)).await?;
    println!("Listening on http://{}", listener.local_addr()?);
    axum::serve(
        listener,
        api(app).into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_openai_aliases_and_whisper_languages() -> Result<()> {
        let config: Config = toml::from_str(include_str!("../../examples/openai-local.toml"))?;
        let service = Service::new(config)?;
        for (name, task, target) in [
            ("whisper-1", "stt", "whisper-base"),
            ("tts-1", "tts", "piper"),
        ] {
            assert_eq!(
                service.resolve(Some(name.into()), task).ok().as_deref(),
                Some(target)
            );
        }
        assert_eq!(service.config.openai.voices["alloy"], "0");
        let hints = |key: &str| &service.models[key].bundle.language_hints;
        let prefix = if cfg!(feature = "onnx") { "rust-" } else { "" };
        for id in [
            "wav2vec2-base-960h",
            "whisper-tiny.en",
            "whisper-base.en",
            "whisper-small.en",
            "whisper-medium.en",
        ] {
            let key = format!("{prefix}{id}");
            assert_eq!(hints(&key), &["en"]);
            assert_eq!(
                service.models[&key].compute_device(&service.config),
                Some(json!("cpu"))
            );
        }
        for id in ["whisper-small", "whisper-medium", "whisper-large-v3"] {
            let langs = hints(&format!("{prefix}{id}"));
            assert!(langs.iter().any(|lang| lang == "pt"));
            assert_eq!(
                langs.iter().any(|lang| lang == "yue"),
                id == "whisper-large-v3"
            );
        }
        assert!(hints("whisper-base").iter().any(|lang| lang == "pt"));
        assert!(!hints("whisper-tiny").iter().any(|lang| lang == "yue"));
        assert!(
            hints("whisper-large-v3-turbo")
                .iter()
                .any(|lang| lang == "yue")
        );
        Ok(())
    }

    #[test]
    fn reject_shadowing_local_models() {
        let mut config = Config::default();
        config
            .openai
            .models
            .insert("piper".into(), "piper-uk".into());
        assert!(Service::new(config).is_err());
    }

    #[test]
    fn discover_installs_and_follow_gateway_defaults() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "agent-voice-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&dir)?;
        let service = Service::new(Config {
            model_dir: dir.clone(),
            ..Config::default()
        })?;
        assert!(service.resolve(None, "tts").is_err());
        for key in ["whisper-tiny.en", "whisper-base", "piper"] {
            std::fs::create_dir(dir.join(&service.models[key].bundle.directory))?;
        }
        assert_eq!(service.resolve(None, "tts").ok().as_deref(), Some("piper"));
        let file = dir.join("defaults.json");
        std::fs::write(&file, r#"{"tts":"missing-voice","stt":"whisper-base"}"#)?;
        assert_eq!(
            service.resolve(None, "stt").ok().as_deref(),
            Some("whisper-base")
        );
        assert!(service.resolve(None, "tts").is_err());
        assert_eq!(
            service.resolve(Some("piper".into()), "tts").ok().as_deref(),
            Some("piper")
        );
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
}

#[cfg(test)]
mod integration;

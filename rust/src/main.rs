mod audio;
mod native;

use anyhow::{Result, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::Parser;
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
struct Args {
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1:8766")]
    listen: SocketAddr,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct OpenAISettings {
    models: BTreeMap<String, String>,
    voices: BTreeMap<String, String>,
}

#[derive(Deserialize)]
#[serde(default)]
struct Config {
    model_dir: PathBuf,
    provider: String,
    openai: OpenAISettings,
    threads: i32,
    pocket_voices: BTreeMap<String, PathBuf>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                .join(".cache/agent-voice"),
            provider: "cpu".into(),
            openai: OpenAISettings::default(),
            threads: 2,
            pocket_voices: BTreeMap::new(),
        }
    }
}
#[derive(Deserialize)]
struct Bundle {
    task: String,
    directory: String,
    family: String,
    #[serde(default)]
    model_file: String,
    #[serde(default)]
    language_hints: Vec<String>,
}
struct Service {
    config: Config,
    models: IndexMap<String, Entry>,
}
type App = Arc<Service>;

struct Error(StatusCode, String);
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
        let bundles: IndexMap<String, Bundle> =
            serde_json::from_str(include_str!("../../agent_voice/models.json"))?;
        for (alias, target) in &config.openai.models {
            ensure!(
                !alias.trim().is_empty()
                    && !bundles.contains_key(alias)
                    && bundles.contains_key(target),
                "Expected a unique alias and a local preset for {alias}"
            );
        }
        let mut models = IndexMap::new();
        for (name, mut b) in bundles {
            if b.family == "whisper" && b.language_hints.is_empty() {
                b.language_hints = include_str!("../../agent_voice/whisper-languages.txt")
                    .split_whitespace()
                    .map(String::from)
                    .collect();
                if name == "whisper-large-v3-turbo" {
                    b.language_hints.push("yue".into());
                }
            }
            // Sherpa 1.x does not support Cohere v2's grouped-query KV cache.
            if name != "cohere-transcribe-2-nano" {
                models.insert(
                    name,
                    Entry {
                        bundle: b,
                        model: Mutex::new(None),
                    },
                );
            }
        }
        Ok(Self { config, models })
    }

    // The installer atomically publishes each directory. Check on demand so a
    // running server sees completed downloads and never a staging directory.
    fn installed(&self, entry: &Entry) -> bool {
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
            // Never substitute a different model for a Python-only selection.
            self.require(name, task)?;
            return Ok(name.to_owned());
        }
        self.models
            .iter()
            .find(|(_, entry)| entry.bundle.task == task && self.installed(entry))
            .map(|(id, _)| id.clone())
            .ok_or_else(|| Error(StatusCode::CONFLICT, format!("Choose a {task} model first")))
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
        f: impl FnOnce(&native::Model) -> Result<T>,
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
        f(&guard.as_ref().unwrap().1).map_err(|e| bad(&e.to_string()))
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
        if !entry.bundle.language_hints.is_empty() {
            item["language_hints"] = json!(entry.bundle.language_hints);
        }
        if entry.bundle.family == "pocket-tts-int8" {
            let voices = native::pocket_voices(&app.config, &entry.bundle);
            item["voices"] = json!(voices.keys().collect::<Vec<_>>());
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
    Json(json!({"object":"list","data":data}))
}

async fn transcribe(State(app): State<App>, mut form: Multipart) -> Result<Response, Error> {
    let mut file = None;
    let mut name = None;
    let mut language = String::new();
    let mut format = "json".to_string();
    let mut vad = false;
    while let Some(field) = form.next_field().await.map_err(|_| bad("Invalid form"))? {
        let key = field.name().unwrap_or_default().to_owned();
        if key == "file" {
            let bytes = field.bytes().await.map_err(|_| bad("Invalid file"))?;
            if bytes.len() > 25 * 1024 * 1024 {
                return Err(Error(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "File exceeds 25 MiB".into(),
                ));
            }
            file = Some(bytes.to_vec());
            continue;
        }
        let value = field.text().await.map_err(|_| bad("Invalid form field"))?;
        match key.as_str() {
            "model" => name = Some(value),
            "response_format" => format = value,
            "language" => language = value,
            "vad_filter" => vad = value.parse().map_err(|_| bad("Invalid VAD flag"))?,
            "temperature" if value.parse::<f32>() != Ok(0.0) => {
                return Err(bad("This model only supports temperature 0"));
            }
            "stream" if !matches!(value.as_str(), "false" | "0") => {
                return Err(bad(
                    "Streaming transcription is not supported on this route",
                ));
            }
            "prompt" if !value.is_empty() => {
                return Err(bad("Prompts are unsupported by this model"));
            }
            _ => {}
        }
    }
    let bytes = file.ok_or_else(|| bad("Missing file"))?;
    let name = app.resolve(name, "stt")?;
    let entry = app.require(&name, "stt")?;
    if !matches!(format.as_str(), "json" | "text") {
        return Err(bad("Invalid transcription format"));
    }
    if !language.is_empty() && !entry.bundle.language_hints.contains(&language) {
        return Err(bad("Unsupported language hint"));
    }
    let text = spawn_blocking(move || {
        let pcm = audio::decode(bytes, vad).map_err(|_| bad("Invalid or oversized audio"))?;
        if pcm.is_empty() {
            return Ok(String::new());
        }
        app.infer(&name, "stt", &language, |m| m.transcribe(&pcm))
    })
    .await
    .map_err(internal)??;
    Ok(if format == "text" {
        text.into_response()
    } else {
        Json(json!({"text":text})).into_response()
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Speech {
    model: Option<String>,
    input: String,
    voice: Option<String>,
    speed: Option<f32>,
    response_format: Option<String>,
    stream_format: Option<String>,
    instructions: Option<String>,
}

async fn speech(State(app): State<App>, Json(body): Json<Speech>) -> Result<Response, Error> {
    if body
        .stream_format
        .as_deref()
        .is_some_and(|format| format != "audio")
    {
        return Err(bad("Only audio stream_format is supported"));
    }
    if body.instructions.is_some() {
        return Err(bad("This model does not support speech instructions"));
    }
    let name = app.resolve(body.model, "tts")?;
    app.require(&name, "tts")?;
    let speed = body.speed.unwrap_or(1.);
    if body.input.trim().is_empty()
        || body.input.chars().count() > 4096
        || body.input.contains('\0')
        || !(0.25..=4.).contains(&speed)
    {
        return Err(bad("Invalid input or speed"));
    }
    let (format, mime) = audio::format(body.response_format.as_deref().unwrap_or("mp3"))
        .map_err(|_| bad("Invalid audio format"))?;
    let data = spawn_blocking(move || {
        let voice = body.voice.as_deref().unwrap_or("default");
        let voice = app
            .config
            .openai
            .voices
            .get(voice)
            .map(String::as_str)
            .unwrap_or(voice);
        let entry = app.require(&name, "tts")?;
        let settings = native::speech_settings(&app.config, &entry.bundle, voice, speed)?;
        let (pcm, rate) = app.infer(&name, "tts", "", |m| m.speak(&body.input, &settings))?;
        audio::encode(pcm, rate, format)
            .map_err(|_| Error(StatusCode::INTERNAL_SERVER_ERROR, "Encoding failed".into()))
    })
    .await
    .map_err(internal)??;
    Ok(([(header::CONTENT_TYPE, mime)], data).into_response())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let config = match args.config {
        Some(path) => toml::from_str(&std::fs::read_to_string(path)?)?,
        None => Config::default(),
    };
    let state = Arc::new(Service::new(config)?);
    let app = Router::new()
        .route("/models", get(models))
        .route("/audio/transcriptions", post(transcribe))
        .route("/audio/speech", post(speech))
        .route("/v1/models", get(models))
        .route("/v1/audio/transcriptions", post(transcribe))
        .route("/v1/audio/speech", post(speech))
        .layer(DefaultBodyLimit::max(25 * 1024 * 1024 + 65536))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(args.listen).await?;
    println!("Listening on {}", listener.local_addr()?);
    axum::serve(listener, app).await?;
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
            ("tts-1", "tts", "piper-en-gb"),
        ] {
            assert_eq!(
                service.resolve(Some(name.into()), task).ok().as_deref(),
                Some(target)
            );
        }
        assert_eq!(service.config.openai.voices["alloy"], "0");
        let hints = |key: &str| &service.models[key].bundle.language_hints;
        assert_eq!(hints("whisper-tiny.en"), &["en"]);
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
        for key in ["piper", "piper-es"] {
            std::fs::create_dir(dir.join(&service.models[key].bundle.directory))?;
        }
        assert_eq!(service.resolve(None, "tts").ok().as_deref(), Some("piper"));
        let file = dir.join("defaults.json");
        std::fs::write(
            &file,
            r#"{"tts":"piper-es","stt":"cohere-transcribe-2-nano"}"#,
        )?;
        assert_eq!(
            service.resolve(None, "tts").ok().as_deref(),
            Some("piper-es")
        );
        assert!(service.resolve(None, "stt").is_err());
        assert_eq!(
            service.resolve(Some("piper".into()), "tts").ok().as_deref(),
            Some("piper")
        );
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
}

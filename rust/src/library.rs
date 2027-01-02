//! Embedded UI and loopback-only model management.
use super::*;
use anyhow::Context;
use axum::{
    extract::{ConnectInfo, Path, Request},
    middleware::Next,
};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Seek, Write},
    time::Duration,
};

#[derive(Default)]
pub struct Library {
    jobs: Mutex<IndexMap<String, Value>>,
    downloads: tokio::sync::Mutex<()>,
    preferences: Mutex<()>,
}

pub async fn origin(req: Request, next: Next) -> Response {
    let h = req.headers();
    let host = h
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if let Some(origin) = h.get(header::ORIGIN)
        && origin.as_bytes() != format!("http://{host}").as_bytes()
    {
        return Error(StatusCode::FORBIDDEN, "Browser origin disabled".into()).into_response();
    }
    next.run(req).await
}
async fn local(ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request, next: Next) -> Response {
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<axum::http::uri::Authority>().ok());
    if !peer.ip().is_loopback()
        || !host.is_some_and(|a| matches!(a.host(), "localhost" | "127.0.0.1" | "[::1]"))
        || (req.method() == "POST"
            && req
                .headers()
                .get("x-agent-voice")
                .is_none_or(|v| v != "library"))
    {
        return Error(
            StatusCode::FORBIDDEN,
            "Open the model library on localhost".into(),
        )
        .into_response();
    }
    next.run(req).await
}

pub fn routes() -> Router<App> {
    Router::new()
        .route("/", get(index))
        .route("/assets/{name}", get(asset))
        .route("/api/library", get(list))
        .route("/api/vad/preview", post(preview_vad))
        .route("/api/download", post(download))
        .route("/api/activate", post(select_model))
        .route("/api/unload", post(unload))
        .layer(axum::middleware::from_fn(local))
}

async fn select_model(
    State(app): State<App>,
    Json(s): Json<Selection>,
) -> Result<Json<Value>, Error> {
    activate(&app, &s.model).map(Json)
}

async fn index() -> impl IntoResponse {
    let csp = "default-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'";
    (
        [
            (header::CONTENT_SECURITY_POLICY, csp),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        axum::response::Html(include_str!("../../assets/web/index.html")),
    )
}

async fn asset(Path(name): Path<String>) -> Response {
    let (mime, body) = match name.as_str() {
        "theme.css" => (
            "text/css",
            include_str!("../../vendor/soulsteads-platform/ui/theme.css"),
        ),
        "components.css" => (
            "text/css",
            include_str!("../../vendor/soulsteads-platform/ui/components.css"),
        ),
        "app.css" => ("text/css", include_str!("../../assets/web/app.css")),
        "app.js" => ("text/javascript", include_str!("../../assets/web/app.js")),
        "icon.svg" => ("image/svg+xml", include_str!("../../assets/web/icon.svg")),
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    ([(header::CONTENT_TYPE, mime)], body).into_response()
}

fn defaults(app: &Service) -> Value {
    let mut d = json!({});
    for task in ["stt", "tts"] {
        if let Ok(name) = app.resolve(None, task) {
            d[task] = json!(name);
        }
    }
    d
}

impl Bundle {
    fn archive_url(&self) -> String {
        let tag = if self.task == "stt" {
            "asr-models"
        } else {
            "tts-models"
        };
        format!(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/{tag}/{}.tar.bz2",
            self.directory
        )
    }

    fn sources(&self) -> BTreeMap<String, String> {
        if self.files.is_empty() {
            return BTreeMap::from([(format!("{}.tar.bz2", self.directory), self.archive_url())]);
        }
        self.files
            .iter()
            .map(|f| (format!("{}/{}", self.directory, f.name), f.url.clone()))
            .collect()
    }
}

async fn list(State(app): State<App>) -> Json<Value> {
    let mut models = Vec::new();
    for (id, m) in &app.models {
        let b = &m.bundle;
        let aliases: Vec<_> = app
            .config
            .openai
            .models
            .iter()
            .filter(|(_, v)| *v == id)
            .map(|(k, _)| k)
            .collect();
        let streaming = local_tts::voices(&b.family, &app.config);
        let voices = if b.family == "pocket-tts-int8" {
            json!(
                native::pocket_voices(&app.config, b)
                    .into_keys()
                    .collect::<Vec<_>>()
            )
        } else {
            json!(streaming.as_deref().unwrap_or_default())
        };
        let loaded = m.model.try_lock().map(|v| v.is_some()).unwrap_or(true);
        let runtime = match b.family.as_str() {
            "rust-phonon" | "rust-pocket" => "Rust · ptts",
            "rust-nemotron" => "Rust · FastConformer RNN-T",
            "rust-qwen3-asr" => "Rust · Qwen ASR",
            "rust-vibevoice" | "rust-piper" | "rust-whisper" | "rust-wav2vec2" => "Rust · Candle",
            "chatterbox" | "chatterbox-turbo" => "Rust · ONNX Runtime",
            _ => "Sherpa ONNX",
        };
        models.push(json!({
            "id":id, "title":b.title, "aliases":aliases, "publisher":b.publisher,
            "languages":b.languages, "task":b.task, "size":b.archive_size,
            "configured":m.checkpoint.is_some(), "format":m.is_gguf().then_some("gguf"),
            "speculative":m.speculation.as_ref().map(crate::speculative::Plan::report),"timestamps":m.timestamps(),"draft_tokens":m.speculation.as_ref().and_then(crate::speculative::Plan::draft_width),
            "audio_device":m.compute_device(&app.config), "packed_q8":m.q8_policy(), "packed_q4k":m.q4k_policy(),
            "installed":app.installed(m), "hints":b.language_hints, "voices":voices, "streaming_pcm":streaming.is_some(),
            "downloadable":m.checkpoint.is_none() && cfg!(feature="https"), "loaded":loaded, "runtime":runtime,
            "sha256":b.sha256, "sources":m.checkpoint.is_none().then(||b.sources()),
            "checksums":b.files.iter().map(|f|(&f.name,&f.sha256)).collect::<BTreeMap<_,_>>()
        }));
    }

    for (id, m) in &app.adapters {
        models.push(json!({"id":id,"title":id,"publisher":"Local","audio_device":m.device(),"task":m.task(),"installed":true,"configured":true,"loaded":m.loaded()}));
    }
    for (id, m) in &app.config.servers {
        models.push(json!({"id":id,"title":id,"publisher":"Server","task":m.task,"timestamps":m.nemo_speech(),"diarization":m.nemo_speech(),"configured":true,"installed":true}));
    }
    let agents: BTreeMap<_, _> = app
        .config
        .agents
        .iter()
        .map(|(k, v)| (k, v.protocol()))
        .collect();
    let root = app
        .config
        .model_dir
        .ancestors()
        .find(|p| p.exists())
        .unwrap_or(std::path::Path::new("."));
    Json(
        json!({"models":models,"vad":app.config.vad,"defaults":defaults(&app),"agents":agents,"jobs":*app.library.jobs.lock().unwrap(),
        "disk":{"total":fs2::total_space(root).unwrap_or(1),"free":fs2::available_space(root).unwrap_or(0)}}),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    model: String,
}

pub fn activate(app: &Service, name: &str) -> Result<Value, Error> {
    let task = app
        .models
        .get(name)
        .filter(|m| app.installed(m))
        .map(|m| m.bundle.task.as_str())
        .or_else(|| app.configured_task(name))
        .ok_or_else(|| Error(StatusCode::NOT_FOUND, "Model is not installed".into()))?;
    let _guard = app.library.preferences.lock().unwrap();
    let mut prefs = defaults(app);
    prefs[task] = json!(name);
    save_preferences(app, &prefs)?;
    Ok(prefs)
}

fn save_preferences(app: &Service, prefs: &Value) -> Result<(), Error> {
    let root = &app.config.model_dir;
    let save = || -> Result<()> {
        fs::create_dir_all(root)?;
        let mut f = tempfile::NamedTempFile::new_in(root)?;
        serde_json::to_writer(&mut f, &prefs)?;
        f.persist(root.join("defaults.json"))?;
        Ok(())
    };
    save().map_err(|_| {
        Error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Could not save defaults".into(),
        )
    })
}

async fn unload(State(app): State<App>, Json(s): Json<Selection>) -> Result<Json<Value>, Error> {
    if let Some(model) = app.adapters.get(&s.model) {
        model.unload()?;
        return Ok(Json(json!({"loaded":false})));
    }
    let m = app
        .models
        .get(&s.model)
        .filter(|m| app.installed(m))
        .ok_or_else(|| Error(StatusCode::NOT_FOUND, "Unknown local model".into()))?;
    let busy = || Error(StatusCode::CONFLICT, "Model is in use".into());
    let mut guard = m.model.try_lock().map_err(|_| busy())?;
    if let Some((_, native::Model::Nemotron(engine))) = guard.as_ref()
        && Arc::strong_count(engine) > 1
    {
        return Err(busy());
    }
    guard.take();
    Ok(Json(json!({"loaded":false})))
}

async fn download(
    State(app): State<App>,
    Json(s): Json<Selection>,
) -> Result<(StatusCode, Json<Value>), Error> {
    if !cfg!(feature = "https") {
        return Err(bad("Downloads disabled. Use install --from DIR"));
    }
    let name = s.model;
    let m = app
        .models
        .get(&name)
        .ok_or_else(|| Error(StatusCode::NOT_FOUND, "Unknown preset".into()))?;
    if m.checkpoint.is_some() {
        return Err(bad("Configured GGUF models cannot be downloaded"));
    }
    if app.installed(m) {
        return Err(Error(StatusCode::CONFLICT, "Already installed".into()));
    }
    let queued = json!({"state":"queued","bytes":0});
    {
        let mut jobs = app.library.jobs.lock().unwrap();
        if let Some(job) = jobs.get(&name)
            && job["state"] != "failed"
            && job["state"] != "installed"
        {
            return Ok((StatusCode::ACCEPTED, Json(job.clone())));
        }
        jobs.insert(name.clone(), queued.clone());
    }
    tokio::spawn(async move {
        let _guard = app.library.downloads.lock().await;
        let state = app.clone();
        let key = name.clone();
        let result = spawn_blocking(move || install(&state, &key, None)).await;
        let status = match result {
            Ok(Ok(())) => json!({"state":"installed","bytes":0}),
            _ => {
                json!({"state":"failed","error":"Download or verification failed. Check connectivity and disk space."})
            }
        };
        app.library.jobs.lock().unwrap().insert(name, status);
    });
    Ok((StatusCode::ACCEPTED, Json(queued)))
}

pub fn install(app: &Service, name: &str, source: Option<&std::path::Path>) -> Result<()> {
    let entry = &app.models[name];
    ensure!(
        entry.checkpoint.is_none(),
        "Configured GGUF models cannot be installed"
    );
    if app.installed(entry) {
        return Ok(());
    }
    let b = &entry.bundle;
    let root = &app.config.model_dir;
    fs::create_dir_all(root)?;
    let staging = tempfile::tempdir_in(root)?;

    let progress = |state: &str, bytes: u64| {
        if let Some(job) = app.library.jobs.lock().unwrap().get_mut(name) {
            *job = json!({"state":state,"bytes":bytes})
        }
    };
    progress("downloading", 0);
    ensure!(
        source.is_some() || cfg!(feature = "https"),
        "Use install --from DIR or enable the https feature"
    );
    let client = if source.is_none() {
        Some(
            reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(1800))
                .https_only(true)
                .build()?,
        )
    } else {
        None
    };
    let open = |url: &str, relative: &str| -> Result<Box<dyn Read>> {
        if let Some(root) = source {
            return Ok(Box::new(fs::File::open(root.join(relative))?));
        }
        let client = client.as_ref().context("Missing download client")?;
        Ok(Box::new(client.get(url).send()?.error_for_status()?))
    };
    let dir = staging.path().join(&b.directory);
    if b.files.is_empty() {
        let url = b.archive_url();
        let mut file = tempfile::tempfile_in(root)?;
        verify(
            open(&url, &format!("{}.tar.bz2", b.directory))?,
            &mut file,
            b.archive_size,
            &b.sha256,
            &progress,
        )?;
        progress("extracting", b.archive_size);
        file.rewind()?;
        tar::Archive::new(bzip2::read::BzDecoder::new(file)).unpack(staging.path())?;
    } else {
        fs::create_dir(&dir)?;
        let mut done = 0;
        for part in &b.files {
            let path = std::path::Path::new(&part.name);
            ensure!(
                path.components()
                    .all(|c| matches!(c, std::path::Component::Normal(_))),
                "Invalid model path"
            );
            let path = dir.join(path);
            fs::create_dir_all(path.parent().context("Missing parent directory")?)?;
            let mut file = fs::File::create_new(path)?;
            let response = open(&part.url, &format!("{}/{}", b.directory, part.name))?;
            verify(response, &mut file, part.size, &part.sha256, &|state, n| {
                progress(state, done + n)
            })?;
            done += part.size;
        }
    }
    ensure!(dir.symlink_metadata()?.is_dir(), "Missing model directory");
    // Capture the active pair before publishing a preset earlier in catalog order.
    let _guard = app.library.preferences.lock().unwrap();
    let mut prefs = defaults(app);
    if prefs[&b.task].is_null() {
        prefs[&b.task] = json!(name)
    }
    fs::rename(dir, root.join(&b.directory))?;
    save_preferences(app, &prefs)?;
    Ok(())
}

pub fn router_config(app: &Service, key: PathBuf, port: u16, voice: u16) -> Result<Value> {
    ensure!(key.is_absolute(), "Use an absolute key file path");
    ensure!(
        port > 0 && voice > 0 && port != voice,
        "Choose different nonzero ports"
    );
    let mut aliases = json!({});
    let mut routes = vec![];
    for (task, endpoint) in [("tts", "speech"), ("stt", "transcriptions")] {
        let model = app.resolve(None, task)?;
        app.require(&model, task)?;
        let route = format!("{task}-local");
        routes.push(json!({"name":route,"kind":"local","model":model,"base_url":format!("http://127.0.0.1:{voice}/v1"),
            "safe_concurrency":1,"context_limit":4096,"adapter_version":"openai-audio-v1","capabilities":["text"],"streaming":false,"enabled":true}));
        aliases[format!("local-{task}")] = json!({"endpoint":endpoint,"context_limit":4096,"capabilities":["text"],"streaming":false,
            "routes":[{"route":route,"priority":10}]});
    }
    Ok(
        json!({"listener_mode":"loopback","bind":"127.0.0.1","port":port,"routes":routes,"aliases":aliases,
        "credentials":[{"name":"voice-client","key_file":key,"class":"interactive","aliases":["local-tts","local-stt"],
        "allowed_routes":["tts-local","stt-local"],"max_in_flight":2}]}),
    )
}

pub(crate) fn verify(
    mut res: impl Read,
    mut file: impl Write,
    size: u64,
    sha256: &str,
    progress: &impl Fn(&str, u64),
) -> Result<()> {
    let mut digest = Sha256::new();
    let mut buf = vec![0; 256 * 1024];
    let mut total = 0;
    loop {
        let n = res.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        ensure!(total <= size, "File larger than catalog");
        digest.update(&buf[..n]);
        file.write_all(&buf[..n])?;
        progress("downloading", total);
    }
    ensure!(total == size, "Incomplete model file");
    ensure!(
        format!("{:x}", digest.finalize()) == sha256,
        "Model checksum mismatch"
    );

    Ok(())
}

/// Evaluate normal onset and barge-in independently, on the same recording.
async fn preview_vad(State(app): State<App>, form: Multipart) -> Result<Json<Value>, Error> {
    let (file, fields) = remote::upload(form).await?;
    let settings = remote::vad_settings(app.config.vad, &fields)?.unwrap_or(app.config.vad);
    let pcm = remote::decode(file, None).await?;
    let report = spawn_blocking(move || vad::preview(&pcm, settings))
        .await
        .map_err(internal)?;
    Ok(Json(report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archives_are_bounded_and_verified_before_unpacking() -> Result<()> {
        let app = Service::new(Config::default())?;
        let mut b = app.models.into_iter().next().unwrap().1.bundle;
        b.archive_size = 3;
        b.sha256 = format!("{:x}", Sha256::digest(b"abc"));
        let check =
            |data: &[u8]| verify(data, std::io::sink(), b.archive_size, &b.sha256, &|_, _| {});
        check(b"abc")?;
        assert!(check(b"bad").is_err());
        assert!(check(b"ab").is_err());
        assert!(check(b"abcd").is_err());
        Ok(())
    }

    #[test]
    fn offline_import_publishes_only_a_complete_verified_bundle() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let mirror = temp.path().join("mirror");
        let mut app = Service::new(Config {
            model_dir: temp.path().join("cache"),
            ..Default::default()
        })?;
        let (id, entry) = app
            .models
            .iter_mut()
            .find(|(_, m)| m.bundle.family == "rust-piper")
            .unwrap();
        let id = id.clone();
        let partdir = mirror.join(&entry.bundle.directory);
        entry.bundle.files[0].name = "voices/preset.pt".into();
        fs::create_dir_all(partdir.join("voices"))?;
        for f in &mut entry.bundle.files {
            f.sha256 = format!("{:x}", Sha256::digest(b"abc"));
            f.size = 3;
            fs::write(partdir.join(&f.name), b"abc")?;
        }
        let last = partdir.join(&entry.bundle.files.last().unwrap().name);
        fs::write(&last, b"bad")?;
        assert!(install(&app, &id, Some(&mirror)).is_err());
        assert!(!app.installed(&app.models[&id]));
        assert!(!app.config.model_dir.join("defaults.json").exists());
        fs::write(&last, b"abc")?;
        install(&app, &id, Some(&mirror))?;
        assert!(app.installed(&app.models[&id]));
        assert_eq!(app.resolve(None, "tts")?, id);
        Ok(())
    }
}

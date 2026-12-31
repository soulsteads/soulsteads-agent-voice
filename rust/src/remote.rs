//! Shared audio operations for HTTP, agent turns, and real-time sessions.
use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::{
    RequestBuilder, Url,
    multipart::{Form, Part},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Server {
    pub task: String,
    model: String,
    base_url: Option<String>,
    url: Option<String>,
    voice: Option<String>,
    token_env: Option<String>,
    api: Option<String>,
}

pub fn url(value: &str) -> Result<Url> {
    let url = Url::parse(value)?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.has_host()
            && url.username().is_empty()
            && url.password().is_none()
            && url.query().is_none()
            && url.fragment().is_none(),
        "Use HTTP(S) without credentials, query or fragment"
    );
    ensure!(
        url.scheme() != "https" || cfg!(feature = "https"),
        "HTTPS endpoint requires the https feature"
    );
    Ok(url)
}

impl Server {
    fn nemotron(&self) -> bool {
        self.api.as_deref() == Some("nemotron")
    }
    pub fn endpoint(&self) -> Result<Url> {
        ensure!(
            self.base_url.is_some() != self.url.is_some(),
            "Set either url or base_url"
        );
        ensure!(
            !self.model.trim().is_empty()
                && matches!(self.task.as_str(), "tts" | "stt")
                && matches!(self.api.as_deref(), None | Some("audio" | "nemotron"))
                && (!self.nemotron() || self.task == "stt")
                && (self.voice.is_none() || self.task == "tts"),
            "Invalid server settings"
        );
        let mut url = url(self.url.as_ref().or(self.base_url.as_ref()).unwrap())?;
        let suffix = if self.nemotron() {
            "/chat/completions"
        } else if self.task == "tts" {
            "/audio/speech"
        } else {
            "/audio/transcriptions"
        };
        let path = url.path().trim_end_matches('/');
        let direct = self.url.is_some()
            || [
                "/audio/speech",
                "/audio/transcriptions",
                "/chat/completions",
            ]
            .iter()
            .any(|s| path.ends_with(s));
        let dest = if direct {
            ensure!(
                path.ends_with(suffix),
                "Expected endpoint ending in {suffix}"
            );
            path.to_string()
        } else {
            format!("{}{suffix}", if path.is_empty() { "/v1" } else { path })
        };
        url.set_path(&dest);
        Ok(url)
    }
}

pub async fn send(req: RequestBuilder, key: &Option<String>) -> Result<Vec<u8>, Error> {
    let req = if let Some(key) = key {
        let value = std::env::var(key)
            .ok()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| {
                Error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Missing configured credential".into(),
                )
            })?;
        req.bearer_auth(value)
    } else {
        req
    };
    let mut response = req.send().await.map_err(|e| {
        if e.is_timeout() {
            Error(StatusCode::GATEWAY_TIMEOUT, "Upstream timed out".into())
        } else {
            upstream()
        }
    })?;
    let code = response.status();
    if !code.is_success() {
        return Err(Error(
            if matches!(code.as_u16(), 400 | 413 | 422 | 429) {
                code
            } else {
                StatusCode::BAD_GATEWAY
            },
            format!("Upstream returned HTTP {}", code.as_u16()),
        ));
    }
    let mut bytes = vec![];
    while let Some(chunk) = response.chunk().await.map_err(|_| upstream())? {
        if bytes.len() + chunk.len() > 64 * 1024 * 1024 {
            return Err(upstream());
        }
        bytes.extend(chunk);
    }
    Ok(bytes)
}

pub async fn upload(mut form: Multipart) -> Result<(Vec<u8>, BTreeMap<String, String>), Error> {
    let mut file = None;
    let mut fields = BTreeMap::new();
    while let Some(field) = form.next_field().await.map_err(|_| bad("Invalid form"))? {
        let key = field.name().unwrap_or_default().to_owned();
        if key == "file" {
            let data = field.bytes().await.map_err(|_| bad("Invalid file"))?;
            if data.len() > 25 * 1024 * 1024 {
                return Err(Error(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "File exceeds 25 MiB".into(),
                ));
            }
            file = Some(data.to_vec());
        } else {
            let text = field.text().await.map_err(|_| bad("Invalid form field"))?;
            if text.len() > 16384 || fields.len() > 64 {
                return Err(bad("Form field too large"));
            }
            fields.insert(key, text);
        }
    }
    Ok((file.ok_or_else(|| bad("Missing file"))?, fields))
}

pub async fn decode(bytes: Vec<u8>, vad: Option<vad::Settings>) -> Result<Vec<i16>, Error> {
    spawn_blocking(move || audio::decode(bytes, vad).map_err(|_| bad("Invalid or oversized audio")))
        .await
        .map_err(internal)?
}

pub fn vad_settings(
    defaults: vad::Settings,
    fields: &BTreeMap<String, String>,
) -> Result<Option<vad::Settings>, Error> {
    let patch = fields.get("vad");
    match fields.get("vad_filter").map(String::as_str) {
        Some("false" | "0") if patch.is_some() => Err(bad("Remove vad or enable vad_filter")),
        Some("false" | "0") => Ok(None),
        None if patch.is_none() => Ok(None),
        None | Some("true" | "1") => match patch {
            Some(p) => defaults
                .overlay(&serde_json::from_str(p).map_err(|_| bad("Invalid vad JSON"))?)
                .map(Some)
                .map_err(|e| bad(&e.to_string())),
            None => Ok(Some(defaults)),
        },
        _ => Err(bad("Invalid VAD flag")),
    }
}

pub async fn transcribe(State(app): State<App>, form: Multipart) -> Result<Response, Error> {
    let (file, mut fields) = upload(form).await?;
    let format = fields.remove("response_format").unwrap_or("json".into());
    if !matches!(format.as_str(), "text" | "json") {
        return Err(bad("Invalid transcription format"));
    }
    if fields
        .get("stream")
        .is_some_and(|s| !matches!(s.as_str(), "false" | "0"))
    {
        return Err(bad("Streaming transcription is unsupported"));
    }
    let vad = vad_settings(app.config.vad, &fields)?;
    let temp = fields
        .remove("temperature")
        .map(|s| s.parse::<f32>())
        .transpose()
        .map_err(|_| bad("Invalid temperature"))?;
    let model = app.resolve(fields.remove("model"), "stt")?;
    app.check(&model, "stt")?;
    let pcm = decode(file, vad).await?;
    let text = recognize(
        app,
        model,
        pcm,
        fields.remove("language").unwrap_or_default(),
        fields.remove("prompt").filter(|v| !v.is_empty()),
        temp,
    )
    .await?;
    Ok(if format == "text" {
        text.into_response()
    } else {
        Json(json!({"text":text})).into_response()
    })
}

pub async fn recognize(
    app: App,
    model: String,
    pcm: Vec<i16>,
    lang: String,
    prompt: Option<String>,
    temperature: Option<f32>,
) -> Result<String, Error> {
    if lang.len() > 32 || temperature.is_some_and(|t| !(0.0..=1.0).contains(&t)) {
        return Err(bad("Invalid language or temperature"));
    }
    if pcm.is_empty() {
        return Ok(String::new());
    }
    if let Some(s) = app.config.servers.get(&model) {
        let post = app.http.post(s.endpoint().map_err(|_| upstream())?);
        let wav = audio::wav(&pcm, 16000).map_err(|_| upstream())?;
        let req = if s.nemotron() {
            if temperature.unwrap_or_default() != 0. {
                return Err(bad("Expected temperature 0"));
            }
            let mut text = String::from("Transcribe the following audio.");
            if !lang.is_empty() {
                text.push_str(&format!(" Source language: {lang}."));
            }
            if let Some(prompt) = prompt {
                text.push_str(&format!(" Context: {prompt}"));
            }
            let data = format!("data:audio/wav;base64,{}", STANDARD.encode(wav));
            post.json(&json!({"model":s.model,"temperature":0,"skip_special_tokens":false,"chat_template_kwargs":{"enable_thinking":false},
                "messages":[{"role":"user","content":[{"type":"text","text":text},{"type":"audio_url","audio_url":{"url":data}}]}]}))
        } else {
            let mut form = Form::new()
                .text("model", s.model.clone())
                .text("response_format", "json")
                .part(
                    "file",
                    Part::bytes(wav)
                        .file_name("audio.wav")
                        .mime_str("audio/wav")
                        .unwrap(),
                );
            if !lang.is_empty() {
                form = form.text("language", lang)
            }
            if let Some(p) = prompt {
                form = form.text("prompt", p)
            }
            if let Some(t) = temperature {
                form = form.text("temperature", t.to_string())
            }
            post.multipart(form)
        };
        let v: Value =
            serde_json::from_slice(&send(req, &s.token_env).await?).map_err(|_| upstream())?;
        let text = if s.nemotron() {
            &v["choices"][0]["message"]["content"]
        } else {
            &v["text"]
        };
        return Ok(text.as_str().ok_or_else(upstream)?.trim().to_owned());
    }

    if app.adapters.contains_key(&model) {
        if temperature.unwrap_or_default() != 0. {
            return Err(bad("Expected temperature 0"));
        }
        return spawn_blocking(move || app.adapters[&model].recognize(&pcm, &lang, prompt))
            .await
            .map_err(internal)?;
    }
    if prompt.is_some() || temperature.unwrap_or_default() != 0. {
        return Err(bad("Local preset requires temperature 0 and no prompt"));
    }
    if !lang.is_empty()
        && !app
            .require(&model, "stt")?
            .bundle
            .language_hints
            .contains(&lang)
    {
        return Err(bad("Unsupported language hint"));
    }
    spawn_blocking(move || app.infer(&model, "stt", &lang, |m| m.transcribe(&pcm, &lang)))
        .await
        .map_err(internal)?
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Speech {
    model: Option<String>,
    input: String,
    voice: Option<String>,
    speed: Option<f32>,
    response_format: Option<String>,
    stream_format: Option<String>,
    instructions: Option<String>,
}
pub async fn speech(State(app): State<App>, Json(body): Json<Speech>) -> Result<Response, Error> {
    if body.stream_format.as_deref().is_some_and(|v| v != "audio") {
        return Err(bad("Only audio stream_format is supported"));
    }
    let name = app.resolve(body.model, "tts")?;
    let (format, mime) = audio::format(body.response_format.as_deref().unwrap_or("mp3"))
        .map_err(|_| bad("Invalid audio format"))?;
    let data = synthesize(
        app,
        name,
        body.input,
        body.voice.unwrap_or("default".into()),
        body.speed.unwrap_or(1.),
        format,
        body.instructions,
    )
    .await?;
    Ok(([(header::CONTENT_TYPE, mime)], data.body().await?).into_response())
}

pub async fn synthesize(
    app: App,
    name: String,
    input: String,
    voice: String,
    speed: f32,
    format: &'static str,
    instructions: Option<String>,
) -> Result<synthesis::Chunks, Error> {
    app.check(&name, "tts")?;
    if input.trim().is_empty()
        || input.chars().count() > 4096
        || input.contains('\0')
        || !(0.25..=4.).contains(&speed)
        || voice.is_empty()
        || voice.len() > 128
        || instructions
            .as_ref()
            .is_some_and(|i| i.chars().count() > 4096)
    {
        return Err(bad("Invalid speech settings"));
    }
    let remote = if let Some(s) = app.config.servers.get(&name) {
        let url = s.endpoint().map_err(|_| upstream())?;
        let speaker = if voice == "default" {
            s.voice
                .as_deref()
                .unwrap_or(if url.host_str() == Some("api.openai.com") {
                    "alloy"
                } else {
                    "default"
                })
        } else {
            &voice
        };
        let mut body = json!({"model":s.model,"input":input,"voice":speaker,"speed":speed,"response_format":"wav"});
        if let Some(i) = instructions {
            body["instructions"] = json!(i)
        }
        Some(send(app.http.post(url).json(&body), &s.token_env).await?)
    } else {
        if instructions.is_some() {
            return Err(bad("Speech instructions unsupported by local preset"));
        }
        if let Some(stream) = synthesis::start(&app, &name, &input, &voice, speed)? {
            if format == "s16le" {
                return Ok(stream);
            }
            let pcm = stream.collect().await?;
            return spawn_blocking(move || audio::encode(pcm, 24000, format))
                .await
                .map_err(internal)?
                .map(synthesis::Chunks::once)
                .map_err(|_| upstream());
        }
        None
    };
    spawn_blocking(move || {
        let (pcm, rate) = if let Some(data) = remote {
            let samples = audio::read_pcm(data, 24000).map_err(|_| upstream())?;
            if samples.is_empty() || samples.len() > 24000 * 600 {
                return Err(upstream());
            }
            (
                samples.into_iter().flat_map(i16::to_le_bytes).collect(),
                24000,
            )
        } else {
            let voice = app.config.openai.voices.get(&voice).unwrap_or(&voice);

            if let Some(adapter) = app.adapters.get(&name) {
                let (pcm, rate) = adapter.speak(&input, voice, speed)?;
                return audio::encode(pcm, rate, format).map_err(|_| upstream());
            }
            let settings = native::speech_settings(
                &app.config,
                &app.require(&name, "tts")?.bundle,
                voice,
                speed,
            )?;
            app.infer(&name, "tts", "", |m| m.speak(&input, &settings))?
        };
        audio::encode(pcm, rate, format)
            .map_err(|_| Error(StatusCode::INTERNAL_SERVER_ERROR, "Encoding failed".into()))
    })
    .await
    .map_err(internal)?
    .map(synthesis::Chunks::once)
}

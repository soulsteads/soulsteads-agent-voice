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
    pub fn nemo_speech(&self) -> bool {
        self.api.as_deref() == Some("nemo-speech")
    }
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
                && matches!(
                    self.api.as_deref(),
                    None | Some("audio" | "nemotron" | "nemo-speech")
                )
                && (!(self.nemotron() || self.nemo_speech()) || self.task == "stt")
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
            if key == "timestamp_granularities[]" {
                let item = fields.entry(key).or_insert_with(String::new);
                if !matches!(text.as_str(), "word" | "segment") || item.len() > 7 {
                    return Err(bad("Invalid timestamp granularities"));
                }
                if !item.is_empty() {
                    item.push(',');
                }
                item.push_str(&text);
            } else {
                fields.insert(key, text);
            }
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

fn subtitles(text: String, vtt: bool) -> Response {
    let mime = if vtt {
        "text/vtt; charset=utf-8"
    } else {
        "application/x-subrip; charset=utf-8"
    };
    ([(header::CONTENT_TYPE, mime)], text).into_response()
}

struct Timing {
    format: String,
    words: bool,
    segments: bool,
    diarization: bool,
}

impl Timing {
    fn parse(format: String, fields: &BTreeMap<String, String>) -> Result<Option<Self>, Error> {
        let diarization = match fields.get("diarization").map(String::as_str) {
            None | Some("false" | "0") => false,
            Some("true" | "1") => true,
            _ => return Err(bad("Invalid diarization flag")),
        };
        let granularities = fields.get("timestamp_granularities[]");
        if granularities.is_some() && format != "verbose_json" {
            return Err(bad("Timestamp granularities require verbose_json"));
        }
        if matches!(format.as_str(), "text" | "json") {
            if diarization {
                return Err(bad("Speaker labels require verbose_json, srt or vtt"));
            }
            return Ok(None);
        }
        if !matches!(format.as_str(), "verbose_json" | "srt" | "vtt") {
            return Err(bad("Invalid transcription format"));
        }
        let mut words = false;
        let mut segments = granularities.is_none();
        if let Some(values) = granularities {
            for g in values.split(',') {
                match g {
                    "word" => words = true,
                    "segment" => segments = true,
                    _ => return Err(bad("Expected word or segment timestamp granularity")),
                }
            }
        }
        Ok(Some(Self {
            format,
            words,
            segments,
            diarization,
        }))
    }

    async fn render(
        self,
        app: App,
        model: String,
        pcm: Vec<i16>,
        lang: String,
    ) -> Result<Response, Error> {
        let vtt = self.format == "vtt";
        if let Some(server) = app.config.servers.get(&model).filter(|s| s.nemo_speech()) {
            let wav = audio::wav(&pcm, 16000).map_err(|_| upstream())?;
            let mut form = Form::new()
                .text("model", server.model.clone())
                .text("response_format", self.format.clone())
                .part(
                    "file",
                    Part::bytes(wav)
                        .file_name("audio.wav")
                        .mime_str("audio/wav")
                        .unwrap(),
                );
            if !lang.is_empty() {
                form = form.text("language", lang);
            }
            if self.diarization {
                form = form.text("diarization", "true");
            }
            let post = app
                .http
                .post(server.endpoint().map_err(|_| upstream())?)
                .multipart(form);
            let response = send(post, &server.token_env).await?;
            if self.format == "verbose_json" {
                let mut v: Value = serde_json::from_slice(&response).map_err(|_| upstream())?;
                if !v["text"].is_string() {
                    return Err(upstream());
                }
                // Preserve the server's word-level speaker labels and metadata.
                if !self.words && !self.diarization && v["segments"].is_array() {
                    v.as_object_mut().unwrap().remove("words");
                }
                if !self.segments && v["words"].is_array() {
                    v.as_object_mut().unwrap().remove("segments");
                }
                return Ok(Json(v).into_response());
            }
            let text = String::from_utf8(response).map_err(|_| upstream())?;
            if !text.is_empty()
                && (if vtt {
                    !text.starts_with("WEBVTT")
                } else {
                    !text.contains(" --> ")
                })
            {
                return Err(upstream());
            }
            return Ok(subtitles(text, vtt));
        }
        if self.diarization {
            return Err(bad("Speaker labels require a nemo-speech server"));
        }
        let Some(entry) = app.models.get(&model).filter(|m| m.timestamps()) else {
            return Err(bad(
                "Timed output requires Nemotron Streaming, Wav2Vec2 or a nemo-speech server",
            ));
        };
        if !lang.is_empty() && !entry.bundle.language_hints.contains(&lang) {
            return Err(bad("Unsupported language hint"));
        }
        let language = if entry.bundle.family == "rust-wav2vec2" {
            "en".to_owned()
        } else {
            lang.clone()
        };
        let samples = pcm.len();
        let result = spawn_blocking(move || {
            app.infer(&model, "stt", &lang, |m| match m {
                native::Model::Nemotron(engine) => {
                    let mut stream = engine.stream(&lang)?;
                    stream.push(&pcm)?;
                    stream.finish()
                }
                native::Model::Wav2Vec(engine) => engine.timed(&pcm),
                _ => anyhow::bail!("Expected a timed recognizer"),
            })
        })
        .await
        .map_err(internal)??;
        Ok(if self.format == "verbose_json" {
            Json(result.verbose(samples, &language, self.words, self.segments)).into_response()
        } else {
            subtitles(result.subtitles(vtt), vtt)
        })
    }
}

pub async fn transcribe(State(app): State<App>, form: Multipart) -> Result<Response, Error> {
    let (file, mut fields) = upload(form).await?;
    let format = fields.remove("response_format").unwrap_or("json".into());
    let timing = Timing::parse(format.clone(), &fields)?;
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
    let lang = fields.remove("language").unwrap_or_default();
    let prompt = fields.remove("prompt").filter(|v| !v.is_empty());
    if let Some(options) = timing {
        if vad.is_some() {
            return Err(bad("Disable vad_filter to preserve original timestamps"));
        }
        if lang.len() > 32 || temp.unwrap_or_default() != 0. || prompt.is_some() {
            return Err(bad(
                "Timed output requires a valid language, temperature 0 and no prompt",
            ));
        }
        return options
            .render(app, model, decode(file, None).await?, lang)
            .await;
    }
    let pcm = decode(file, vad).await?;
    let text = recognize(app, model, pcm, lang, prompt, temp).await?;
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

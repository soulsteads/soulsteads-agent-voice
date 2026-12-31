//! Optional direct bindings to third-party SDKs. Only the selected model imports its SDK.
//! No application code is loaded from Python files or run via a child interpreter.
use super::*;
use pyo3::{prelude::*, types::PyDict};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mlx {
    task: String,
    model: String,
    #[serde(default)]
    options: BTreeMap<String, Value>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen {
    model: String,
    task: Option<String>,
    device: Option<String>,
    speaker: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Whisper {
    model: String,
    device: Option<String>,
    compute_type: Option<String>,
}
enum Backend {
    Mlx(Mlx),
    Qwen(Qwen),
    Whisper(Whisper),
    Neu,
}
pub struct Adapter {
    backend: Backend,
    model: Mutex<Option<Py<PyAny>>>,
    threads: i32,
}
pub fn registry(cfg: &mut Config) -> Result<BTreeMap<String, Adapter>> {
    let mut entries = BTreeMap::new();
    let mut add = |id: String, backend| -> Result<()> {
        ensure!(
            !id.trim().is_empty() && !entries.contains_key(&id),
            "Invalid or duplicate model {id}"
        );
        entries.insert(
            id,
            Adapter {
                backend,
                model: Mutex::default(),
                threads: cfg.threads,
            },
        );
        Ok(())
    };
    for (id, spec) in std::mem::take(&mut cfg.mlx) {
        ensure!(
            matches!(spec.task.as_str(), "stt" | "tts") && !spec.model.is_empty(),
            "Invalid MLX model"
        );
        add(id, Backend::Mlx(spec))?;
    }
    for (id, spec) in std::mem::take(&mut cfg.qwen_tts) {
        ensure!(
            spec.task.as_deref().unwrap_or("tts") == "tts" && !spec.model.is_empty(),
            "Invalid Qwen TTS model"
        );
        add(id, Backend::Qwen(spec))?;
    }
    for (id, spec) in std::mem::take(&mut cfg.whisper) {
        ensure!(
            matches!(spec.device.as_deref(), None | Some("cpu" | "cuda" | "auto"))
                && !spec.model.is_empty(),
            "Invalid Whisper model"
        );
        add(id, Backend::Whisper(spec))?;
    }
    if cfg.neutts {
        add("neutts-mini-1".into(), Backend::Neu)?;
    }
    Ok(entries)
}

impl Adapter {
    pub fn task(&self) -> &str {
        match &self.backend {
            Backend::Mlx(s) => &s.task,
            Backend::Whisper(_) => "stt",
            _ => "tts",
        }
    }
    pub fn loaded(&self) -> bool {
        self.model.try_lock().map(|m| m.is_some()).unwrap_or(true)
    }
    pub fn unload(&self) -> Result<(), Error> {
        self.model
            .try_lock()
            .map_err(|_| Error(StatusCode::CONFLICT, "Model in use".into()))?
            .take();
        Ok(())
    }
    fn load<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let args = PyDict::new(py);
        match &self.backend {
            Backend::Mlx(s) => py
                .import(format!("mlx_audio.{}", s.task))?
                .call_method1("load", (&s.model,)),
            Backend::Whisper(s) => {
                args.set_item("device", s.device.as_deref().unwrap_or("cpu"))?;
                args.set_item("compute_type", s.compute_type.as_deref().unwrap_or("int8"))?;
                args.set_item("cpu_threads", self.threads)?;
                py.import("faster_whisper")?
                    .getattr("WhisperModel")?
                    .call((&s.model,), Some(&args))
            }
            Backend::Qwen(s) => {
                let torch = py.import("torch")?;
                let device = s.device.as_deref().unwrap_or("cuda:0");
                args.set_item("device_map", device)?;
                args.set_item(
                    "dtype",
                    torch.getattr(if device.starts_with("cuda") {
                        "bfloat16"
                    } else {
                        "float32"
                    })?,
                )?;
                py.import("qwen_tts")?
                    .getattr("Qwen3TTSModel")?
                    .call_method("from_pretrained", (&s.model,), Some(&args))
            }
            Backend::Neu => {
                py.import("os")?
                    .getattr("environ")?
                    .call_method1("setdefault", ("NEUTTS_TELEMETRY", "0"))?;
                py.import("neutts")?.call_method0("NeuTTSMini")
            }
        }
    }
    fn infer<T>(&self, f: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>) -> Result<T, Error> {
        // Take the per-model lock before attaching to avoid waiting while holding the GIL.
        let mut guard = self.model.lock().map_err(|_| upstream())?;
        Python::attach(|py| {
            if guard.is_none() {
                *guard = Some(
                    self.load(py)
                        .map_err(|_| {
                            Error(
                                StatusCode::SERVICE_UNAVAILABLE,
                                "Check the installed model SDK, weights and device".into(),
                            )
                        })?
                        .unbind(),
                );
            }
            f(guard.as_ref().unwrap().bind(py))
                .map_err(|_| Error(StatusCode::BAD_GATEWAY, "Model SDK inference failed".into()))
        })
    }
    pub fn recognize(
        &self,
        pcm: &[i16],
        language: &str,
        prompt: Option<String>,
    ) -> Result<String, Error> {
        if prompt.is_some() && !matches!(self.backend, Backend::Whisper(_)) {
            return Err(bad("Unsupported prompt"));
        }
        let samples: Vec<_> = pcm.iter().map(|&v| v as f32 / 32768.).collect();
        self.infer(|model| {
            let py = model.py();
            let np = py.import("numpy")?;
            let audio = np.call_method1("asarray", (samples, np.getattr("float32")?))?;
            let args = PyDict::new(py);
            if !language.is_empty() {
                args.set_item("language", language)?
            }
            let mut text = String::new();
            if matches!(self.backend, Backend::Whisper(_)) {
                args.set_item("initial_prompt", prompt)?;
                for segment in model
                    .call_method("transcribe", (audio,), Some(&args))?
                    .get_item(0)?
                    .try_iter()?
                {
                    text.push_str(&segment?.getattr("text")?.extract::<String>()?);
                }
            } else {
                text = model
                    .call_method("generate", (audio,), Some(&args))?
                    .getattr("text")?
                    .extract()?;
            }
            Ok(text.trim().into())
        })
    }
    pub fn speak(&self, text: &str, voice: &str, speed: f32) -> Result<(Vec<u8>, i32), Error> {
        if !voice
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '_' | ' ' | '-'))
        {
            return Err(bad("Use a speaker name or ID"));
        }
        if speed != 1. && !matches!(self.backend, Backend::Mlx(_)) {
            return Err(bad("This SDK requires speed 1"));
        }
        let (bytes, rate) = self.infer(|model| {
            let py = model.py();
            let np = py.import("numpy")?;
            let args = PyDict::new(py);
            let mut samples = Vec::new();
            let mut rate = 0i32;
            match &self.backend {
                Backend::Qwen(s) => {
                    args.set_item("text", text)?;
                    args.set_item("language", "Auto")?;
                    args.set_item(
                        "speaker",
                        if voice == "default" {
                            s.speaker.as_deref().unwrap_or("Vivian")
                        } else {
                            voice
                        },
                    )?;
                    let result = model.call_method("generate_custom_voice", (), Some(&args))?;
                    rate = result.get_item(1)?.extract()?;
                    samples.push(result.get_item(0)?.get_item(0)?);
                }
                Backend::Neu => {
                    if voice != "default" {
                        args.set_item("speaker", voice)?
                    }
                    samples.push(model.call_method("infer", (text,), Some(&args))?);
                    rate = model.getattr("sample_rate")?.extract()?;
                }
                Backend::Mlx(s) => {
                    let options = py
                        .import("json")?
                        .call_method1("loads", (json!(s.options).to_string(),))?;
                    let args = options.cast::<PyDict>()?;
                    args.set_item("text", text)?;
                    args.set_item("speed", speed)?;
                    if voice != "default" {
                        args.set_item("voice", voice)?
                    }
                    for chunk in model.call_method("generate", (), Some(args))?.try_iter()? {
                        let chunk = chunk?;
                        rate = chunk.getattr("sample_rate")?.extract()?;
                        samples.push(
                            np.call_method1(
                                "asarray",
                                (chunk.getattr("audio")?, np.getattr("float32")?),
                            )?
                            .call_method0("flatten")?,
                        );
                    }
                }
                Backend::Whisper(_) => unreachable!(),
            }
            let joined = np.call_method1("concatenate", (samples,))?;
            let data = np
                .call_method1("clip", (joined, -1., 1.))?
                .call_method1("__mul__", (32767,))?
                .call_method1("astype", ("<i2",))?
                .call_method0("tobytes")?;
            Ok((data.extract::<Vec<u8>>()?, rate))
        })?;
        if !(8000..=192000).contains(&rate) || bytes.is_empty() {
            return Err(upstream());
        }
        Ok((bytes, rate))
    }
}

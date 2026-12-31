//! One ACP process or A2A context per conversation. Configuration is operator-only.
use super::*;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout},
};
use uuid::Uuid;

#[derive(Clone, Deserialize)]
#[serde(tag = "protocol", rename_all = "lowercase", deny_unknown_fields)]
pub enum Agent {
    Acp {
        command: Vec<String>,
        cwd: Option<PathBuf>,
        #[serde(default)]
        pass_env: Vec<String>,
    },
    A2a {
        url: String,
        token_env: Option<String>,
        version: Option<String>,
    },
}
impl Agent {
    pub fn protocol(&self) -> &'static str {
        match self {
            Self::Acp { .. } => "acp",
            Self::A2a { .. } => "a2a",
        }
    }
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Acp {
                command, pass_env, ..
            } => {
                ensure!(
                    !command.is_empty() && command.iter().all(|s| !s.trim().is_empty()),
                    "Missing ACP command"
                );
                ensure!(
                    pass_env.iter().all(|k| k
                        .starts_with(|c: char| c == '_' || c.is_ascii_alphabetic())
                        && k.bytes().all(|c| c == b'_' || c.is_ascii_alphanumeric())),
                    "Invalid environment name"
                );
            }
            Self::A2a { url, version, .. } => {
                remote::url(url)?;
                ensure!(
                    matches!(version.as_deref(), None | Some("1.0" | "0.3")),
                    "Unknown A2A version"
                );
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct Conversation {
    acp: Option<Process>,
    context: Option<String>,
}

impl Conversation {
    pub async fn ask(&mut self, app: &Service, agent: &str, text: &str) -> Result<String, Error> {
        if text.trim().is_empty() {
            return Err(bad("No speech recognized"));
        }
        let spec = app
            .config
            .agents
            .get(agent)
            .ok_or_else(|| Error(StatusCode::NOT_FOUND, "Unknown agent".into()))?;
        let request = async {
            match spec {
                Agent::Acp {
                    command,
                    cwd,
                    pass_env,
                } => {
                    // A cancelled prompt drops the process. Late updates can never enter the next turn.
                    let mut process = match self.acp.take() {
                        Some(proc) => proc,
                        None => Process::start(command, cwd, pass_env).await?,
                    };
                    let params = json!({
                        "sessionId":process.session,
                        "prompt":[{"type":"text","text":text}]
                    });
                    let reply = process.call("session/prompt", params).await?;
                    self.acp = Some(process);
                    Ok(reply.1)
                }
                Agent::A2a {
                    url,
                    token_env,
                    version,
                } => {
                    let legacy = version.as_deref() == Some("0.3");
                    let id = Uuid::new_v4().to_string();
                    let mut msg = json!({"messageId":Uuid::new_v4().to_string(),"role":"ROLE_USER","parts":[{"text":text}]});
                    if let Some(context) = &self.context {
                        msg["contextId"] = json!(context);
                    }
                    let mut post = app.http.post(url);
                    let (method, configuration) = if legacy {
                        msg["kind"] = json!("message");
                        msg["role"] = json!("user");
                        msg["parts"][0]["kind"] = json!("text");
                        ("message/send", json!({"blocking":true}))
                    } else {
                        post = post.header("A2A-Version", "1.0");
                        ("SendMessage", json!({"returnImmediately":false}))
                    };
                    let req = json!({"jsonrpc":"2.0","id":id,"method":method,"params":{"message":msg,"configuration":configuration}});
                    let raw = remote::send(post.json(&req), token_env).await?;
                    let reply: Value = serde_json::from_slice(&raw).map_err(|_| upstream())?;
                    if reply["id"] != id || reply.get("error").is_some() {
                        return Err(upstream());
                    }
                    let result = &reply["result"];
                    let item = if legacy {
                        result
                    } else {
                        result
                            .get("message")
                            .filter(|v| !v.is_null())
                            .unwrap_or(&result["task"])
                    };
                    let status = &item["status"];
                    if !status.is_null()
                        && !matches!(
                            status["state"].as_str(),
                            Some(
                                "completed"
                                    | "input-required"
                                    | "TASK_STATE_COMPLETED"
                                    | "TASK_STATE_INPUT_REQUIRED"
                            )
                        )
                    {
                        return Err(upstream());
                    }
                    if let Some(c) = item["contextId"].as_str() {
                        self.context = Some(c.to_owned());
                    }
                    let fallback = status.get("message").unwrap_or(item);
                    let outputs = item["artifacts"]
                        .as_array()
                        .filter(|a| !a.is_empty())
                        .map(Vec::as_slice)
                        .unwrap_or(std::slice::from_ref(fallback));
                    Ok(outputs
                        .iter()
                        .flat_map(|m| m["parts"].as_array().into_iter().flatten())
                        .filter_map(|p| p["text"].as_str())
                        .collect::<Vec<_>>()
                        .join("\n"))
                }
            }
        };
        let reply = tokio::time::timeout(std::time::Duration::from_secs(120), request)
            .await
            .map_err(|_| Error(StatusCode::GATEWAY_TIMEOUT, "Agent timed out".into()))??;
        if reply.trim().is_empty() || reply.len() > 1024 * 1024 {
            return Err(upstream());
        }
        Ok(reply.trim().to_owned())
    }
}

struct Process {
    _child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    session: String,
    id: u64,
}
impl Process {
    async fn start(
        command: &[String],
        cwd: &Option<PathBuf>,
        pass_env: &[String],
    ) -> Result<Self, Error> {
        let cwd = cwd
            .as_deref()
            .unwrap_or(std::path::Path::new("."))
            .canonicalize()
            .map_err(|_| upstream())?;
        let mut cmd = tokio::process::Command::new(&command[0]);
        cmd.args(&command[1..])
            .current_dir(&cwd)
            .env_clear()
            .kill_on_drop(true)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped());
        for key in [
            "HOME",
            "PATH",
            "USER",
            "LANG",
            "SHELL",
            "TERM",
            "TMPDIR",
            "SYSTEMROOT",
            "USERPROFILE",
        ] {
            if let Some(v) = std::env::var_os(key) {
                cmd.env(key, v);
            }
        }
        for key in pass_env {
            let value = std::env::var_os(key)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| {
                    Error(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "Missing configured ACP variable".into(),
                    )
                })?;
            cmd.env(key, value);
        }
        let mut child = cmd.spawn().map_err(|_| upstream())?;
        let mut proc = Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            _child: child,
            id: 0,
            session: String::new(),
        };
        let (init, _) = proc
            .call(
                "initialize",
                json!({"protocolVersion":1,"clientCapabilities":{"session":{"configOptions":{}}}}),
            )
            .await?;
        if init["protocolVersion"] != 1 {
            return Err(upstream());
        }
        let (session, _) = proc
            .call("session/new", json!({"cwd":cwd,"mcpServers":[]}))
            .await?;
        proc.session = session["sessionId"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(upstream)?
            .to_owned();
        Ok(proc)
    }
    async fn write(&mut self, v: Value) -> Result<(), Error> {
        let mut line = v.to_string();
        line.push('\n');
        self.input
            .write_all(line.as_bytes())
            .await
            .map_err(|_| upstream())
    }
    async fn call(&mut self, method: &str, params: Value) -> Result<(Value, String), Error> {
        use tokio::io::AsyncReadExt;
        self.id += 1;
        self.write(json!({"jsonrpc":"2.0","id":self.id,"method":method,"params":params}))
            .await?;
        let mut text = String::new();
        loop {
            let mut line = String::new();
            (&mut self.output)
                .take(4 * 1024 * 1024)
                .read_line(&mut line)
                .await
                .map_err(|_| upstream())?;
            if !line.ends_with('\n') {
                return Err(upstream());
            }
            let msg: Value = serde_json::from_str(&line).map_err(|_| upstream())?;
            if let Some(name) = msg["method"].as_str() {
                if let Some(id) = msg.get("id") {
                    let reply = if name == "session/request_permission" {
                        json!({"jsonrpc":"2.0","id":id,"result":{"outcome":{"outcome":"cancelled"}}})
                    } else {
                        json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"Unsupported client method"}})
                    };
                    self.write(reply).await?;
                } else if name == "session/update"
                    && method == "session/prompt"
                    && msg["params"]["sessionId"] == self.session
                {
                    let u = &msg["params"]["update"];
                    if u["sessionUpdate"] == "agent_message_chunk" && u["content"]["type"] == "text"
                    {
                        text.push_str(u["content"]["text"].as_str().ok_or_else(upstream)?);
                        if text.len() > 1024 * 1024 {
                            return Err(upstream());
                        }
                    }
                }
            } else if msg["id"] == self.id {
                if msg.get("error").is_some() || !msg["result"].is_object() {
                    return Err(upstream());
                }
                return Ok((msg["result"].clone(), text));
            }
        }
    }
}

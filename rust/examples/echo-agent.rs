//! Minimal local ACP peer for the voice example.
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
fn main() -> anyhow::Result<()> {
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let req: Value = serde_json::from_str(&line?)?;
        let result = match req["method"].as_str() {
            Some("initialize") => json!({"protocolVersion":1,"agentCapabilities":{}}),
            Some("session/new") => json!({"sessionId":"demo"}),
            Some("session/prompt") => {
                let text = req["params"]["prompt"][0]["text"]
                    .as_str()
                    .unwrap_or_default();
                for (kind, part) in [
                    ("agent_thought_chunk", "private"),
                    ("agent_message_chunk", "You said "),
                    ("agent_message_chunk", text),
                ] {
                    let update =
                        json!({"sessionUpdate":kind,"content":{"type":"text","text":part}});
                    let event = json!({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"demo","update":update}});
                    writeln!(out, "{event}")?;
                }
                json!({"stopReason":"end_turn"})
            }
            _ => continue,
        };
        let response = json!({"jsonrpc":"2.0","id":req["id"],"result":result});
        writeln!(out, "{response}")?;
        out.flush()?;
    }
    Ok(())
}

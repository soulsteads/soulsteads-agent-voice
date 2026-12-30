"""Minimal stdio ACP peer for testing, with a thought that must never be spoken."""

import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    method = request["method"]
    if method == "initialize":
        result = {"protocolVersion": 1, "agentCapabilities": {}}
    elif method == "session/new":
        result = {"sessionId": "demo"}
    elif method == "session/prompt":
        text = request["params"]["prompt"][0]["text"]
        for kind, part in [
            ("agent_thought_chunk", "private"),
            ("agent_message_chunk", "You said "),
            ("agent_message_chunk", text),
        ]:
            update = {"sessionUpdate": kind, "content": {"type": "text", "text": part}}
            print(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {"sessionId": "demo", "update": update},
                    }
                ),
                flush=True,
            )
        result = {"stopReason": "end_turn"}
    else:
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)

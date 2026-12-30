"""Export a standalone, loopback-only Model Router configuration."""

from pathlib import Path

from .catalog import CATALOG
from .engine import Engine


def router_config(engine: Engine, key_file: Path, port: int, voice_port: int) -> dict:
    if not key_file.is_absolute():
        raise ValueError("Use an absolute Router client key file path")
    if port == voice_port or not all(1 <= p <= 65535 for p in (port, voice_port)):
        raise ValueError("Choose different Router and Voice ports between 1 and 65535")
    aliases, routes = {}, []
    for task, endpoint in (("tts", "speech"), ("stt", "transcriptions")):
        model = engine.defaults.get(task)
        if model not in CATALOG or engine.models.get(model) != task:
            raise ValueError(f"Activate an installed local {task.upper()} preset first")
        name = f"{task}-local"
        limits = {"context_limit": 4096, "capabilities": ["text"], "streaming": False}
        routes.append(
            {
                "name": name,
                "kind": "local",
                "base_url": f"http://127.0.0.1:{voice_port}/v1",
                "model": model,
                "safe_concurrency": 1,
                "adapter_version": "openai-audio-v1",
                "enabled": True,
                **limits,
            }
        )
        aliases[f"local-{task}"] = {
            "endpoint": endpoint,
            "routes": [{"route": name, "priority": 10}],
            **limits,
        }
    return {
        "listener_mode": "loopback",
        "bind": "127.0.0.1",
        "port": port,
        "credentials": [
            {
                "name": "voice-client",
                "key_file": str(key_file),
                "class": "interactive",
                "aliases": list(aliases),
                "allowed_routes": [route["name"] for route in routes],
                "max_in_flight": 2,
            }
        ],
        "routes": routes,
        "aliases": aliases,
    }

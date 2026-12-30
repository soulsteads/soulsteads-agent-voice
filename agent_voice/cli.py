import argparse
import asyncio
import json
import os
from pathlib import Path

from .catalog import CATALOG
from .config import Config


def main():
    parser = argparse.ArgumentParser(prog="agent-voice")
    parser.add_argument("--config", type=Path, help="Path to voice.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog")
    install = commands.add_parser("install")
    install.add_argument("models", nargs="+", choices=list(CATALOG))
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    router = commands.add_parser(
        "router-config", help="Print Model Router config for active local presets"
    )
    router.add_argument("--key-file", type=Path, required=True)
    router.add_argument("--port", type=int, default=14821)
    router.add_argument("--voice-port", type=int, default=8765)
    livekit = commands.add_parser("livekit")
    for key in ("agent", "stt-model", "tts-model", "caller"):
        livekit.add_argument(f"--{key}", required=key in ("agent", "caller"))
    livekit.add_argument("--language")
    livekit.add_argument("--voice", default="default")
    args = parser.parse_args()
    config = Config.read(args.config)
    if args.command == "catalog":
        for key, bundle in CATALOG.items():
            installed = (config.model_dir / bundle.directory).is_dir()
            print(bundle.task, key, "installed" if installed else "available")
    elif args.command == "install":
        for key in args.models:
            print(f"Installing {key} in {config.model_dir}", flush=True)
            CATALOG[key].install(config.model_dir)
    elif args.command == "router-config":
        from .engine import Engine
        from .router import router_config

        try:
            export = router_config(Engine(config), args.key_file, args.port, args.voice_port)
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(export, indent=2))
    elif args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(config), host=args.host, port=args.port)
    else:
        from .engine import Engine
        from .realtime import Turn

        try:
            from .room import join
        except ImportError:
            parser.error("Install the livekit extra")
        if not os.getenv("LIVEKIT_URL") or not os.getenv("LIVEKIT_TOKEN"):
            parser.error("Set LIVEKIT_URL and LIVEKIT_TOKEN for the voice participant")
        turn = Turn(
            agent=args.agent,
            stt_model=args.stt_model,
            tts_model=args.tts_model,
            voice=args.voice,
            language=args.language,
        )
        asyncio.run(
            join(
                Engine(config),
                turn,
                args.caller,
                os.environ["LIVEKIT_URL"],
                os.environ["LIVEKIT_TOKEN"],
            )
        )


if __name__ == "__main__":
    main()

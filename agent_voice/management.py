"""Loopback-only model library for the Python gateway."""

import asyncio
import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, Request
from fastapi.responses import FileResponse

from .audio import VoiceError
from .catalog import CATALOG
from .config import Settings
from .engine import Engine
from .native import pocket_voices

WEB = Path(__file__).with_name("web")
PLATFORM = WEB / "platform"
if not PLATFORM.exists():
    PLATFORM = WEB.parents[1] / "vendor/soulsteads-platform/ui"

ASSETS = {
    "theme.css": PLATFORM / "theme.css",
    "components.css": PLATFORM / "components.css",
    "app.css": WEB / "app.css",
    "app.js": WEB / "app.js",
    "icon.svg": WEB / "icon.svg",
}
LOCAL = {"localhost", "127.0.0.1", "::1"}


class Selection(Settings):
    model: str


async def local_only(request: Request):
    # Check both ends to exclude remote clients and DNS rebinding. POST also
    # requires a non-simple request header and passes the gateway origin check.
    if (
        not request.client
        or request.client.host not in LOCAL
        or request.url.hostname not in LOCAL
        or (request.method == "POST" and request.headers.get("x-agent-voice") != "library")
    ):
        raise VoiceError("Open the model library on localhost", 403)


def mount_library(app: FastAPI, engine: Engine):
    routes = APIRouter(dependencies=[Depends(local_only)], include_in_schema=False)
    jobs = {}
    lock = asyncio.Lock()
    root = engine.config.model_dir

    @routes.get("/")
    async def index():
        if not ASSETS["theme.css"].is_file():
            raise VoiceError("Run git submodule update --init vendor/soulsteads-platform", 503)
        return FileResponse(
            WEB / "index.html",
            headers={
                "Content-Security-Policy": "default-src 'self'; media-src 'self' blob:; "
                "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'",
                "Cache-Control": "no-cache",
            },
        )

    @routes.get("/assets/{name}")
    async def asset(name: str):
        if name not in ASSETS:
            raise VoiceError("Asset not found", 404)
        return FileResponse(
            ASSETS[name],
            media_type={".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml"}[
                ASSETS[name].suffix
            ],
        )

    @routes.get("/api/library")
    async def library():
        models = []
        for key, bundle in CATALOG.items():
            models.append(
                {
                    "id": key,
                    "title": bundle.title,
                    "aliases": [
                        alias
                        for alias, target in engine.config.openai.models.items()
                        if target == key
                    ],
                    "publisher": bundle.publisher,
                    "languages": bundle.languages,
                    "task": bundle.task,
                    "size": bundle.archive_size,
                    "installed": key in engine.models,
                    "hints": bundle.language_hints,
                    "loaded": key in engine.local and engine.local[key].model is not None,
                    "rust": key != "cohere-transcribe-2-nano",
                    "sha256": bundle.sha256,
                    "voices": sorted(pocket_voices(engine.config))
                    if key == "pocket-tts-int8"
                    else [],
                }
            )
        for key, task in engine.models.items():
            if key not in CATALOG:
                models.append(
                    {
                        "id": key,
                        "title": key,
                        "publisher": "Server" if key in engine.config.servers else "Adapter",
                        "task": task,
                        "installed": True,
                        "configured": True,
                        "loaded": key in engine.local and engine.local[key].model is not None,
                    }
                )
        disk = shutil.disk_usage(next(p for p in (root, *root.parents) if p.exists()))
        return {
            "models": models,
            "defaults": engine.defaults,
            "agents": {key: spec.protocol for key, spec in engine.config.agents.items()},
            "jobs": jobs,
            "disk": {"total": disk.total, "free": disk.free},
        }

    async def download(key: str):
        async with lock:
            loop = asyncio.get_running_loop()

            def update(state, count):
                jobs[key] = {"state": state, "bytes": count}

            def report(state, count):
                loop.call_soon_threadsafe(update, state, count)

            update("downloading", 0)
            try:
                await asyncio.to_thread(CATALOG[key].install, root, report)
                engine.register(key)
                update("installed", 0)
            except Exception as exc:
                logging.getLogger(__name__).exception("Install failed for %s", key)
                message = "Download failed. Check connectivity and available space, then retry."
                if isinstance(exc, ValueError):
                    message = "Download failed verification. Retry the download."
                if isinstance(exc, VoiceError):
                    message = str(exc)
                jobs[key] = {"state": "failed", "error": message}

    @routes.post("/api/download", status_code=202)
    async def enqueue(body: Selection, background: BackgroundTasks):
        key = body.model
        if key not in CATALOG:
            raise VoiceError("Unknown preset", 404)
        if key in engine.models:
            raise VoiceError("Model is already installed", 409)
        if key not in jobs or jobs[key]["state"] == "failed":
            jobs[key] = {"state": "queued", "bytes": 0}
            background.add_task(download, key)
        return jobs[key]

    @routes.post("/api/activate")
    async def activate(body: Selection):
        engine.activate(body.model)
        return engine.defaults

    @routes.post("/api/unload")
    async def unload(body: Selection):
        preset = engine.local.get(body.model)
        if preset is None:
            raise VoiceError("Unknown local model", 404)
        if not preset.lock.acquire(blocking=False):
            raise VoiceError("Model is in use. Try again when inference finishes.", 409)
        try:
            preset.model = None
            preset.loaded_language = None
        finally:
            preset.lock.release()
        return {"loaded": False}

    app.include_router(routes)

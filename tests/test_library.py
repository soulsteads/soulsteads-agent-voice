import hashlib
import json

from fastapi.testclient import TestClient

from agent_voice.api import create_app
from agent_voice.audio import encode
from agent_voice.catalog import CATALOG, Bundle
from agent_voice.config import Config
from agent_voice.management import PLATFORM

HEADERS = {"X-Agent-Voice": "library"}


def local(app):
    return TestClient(app, base_url="http://localhost", client=("127.0.0.1", 9000))


def test_platform_assets_and_catalog(tmp_path):
    with local(create_app(Config(model_dir=tmp_path / "new"))) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert "frame-ancestors 'none'" in index.headers["content-security-policy"]
        manifest = json.loads((PLATFORM / "manifest.json").read_text())["assets"]
        for name in ("components.css", "theme.css"):
            response = client.get("/assets/" + name)
            assert name in index.text
            assert response.headers["content-type"].startswith("text/css")
            assert hashlib.sha256(response.content).hexdigest() == manifest[name]["sha256"]
        assert client.get("/assets/app.js").is_success
        assert client.get("/assets/app.css").is_success
        assert client.get("/assets/manifest.json").status_code == 404
        library = client.get("/api/library").json()
        assert not library["defaults"]
        assert all(m["size"] and m["title"] and not m["installed"] for m in library["models"])
        assert {m["id"] for m in library["models"]} == set(CATALOG)
        assert not (tmp_path / "new").exists()


def test_controls_require_local_intent(tmp_path):
    app = create_app(Config(model_dir=tmp_path))
    body = {"model": "piper"}
    with TestClient(app, base_url="http://localhost", client=("192.0.2.1", 123)) as client:
        assert client.get("/api/library").status_code == 403
        assert client.post("/api/download", headers=HEADERS, json=body).status_code == 403
    with local(app) as client:
        assert client.get("/api/library", headers={"Host": "external.test"}).status_code == 403
        assert client.post("/api/download", json=body).status_code == 403
        assert (
            client.post(
                "/api/download", headers={**HEADERS, "Origin": "http://external.test"}, json=body
            ).status_code
            == 403
        )
        assert (
            client.post("/api/download", headers=HEADERS, json={"model": "../x"}).status_code == 404
        )
        assert client.post("/api/activate", headers=HEADERS, json=body).status_code == 404


def test_download_retry_switch_and_restart(tmp_path, monkeypatch):
    config = Config(model_dir=tmp_path)
    failed = True

    def install(bundle, root, progress):
        nonlocal failed
        progress("downloading", 12)
        if failed:
            failed = False
            raise ValueError("secret path")
        progress("extracting", bundle.archive_size)
        (root / bundle.directory).mkdir()

    monkeypatch.setattr(Bundle, "install", install)
    app = create_app(config)
    with local(app) as client:

        def download(name):
            return client.post("/api/download", json={"model": name}, headers=HEADERS)

        assert download("piper").status_code == 202
        job = client.get("/api/library").json()["jobs"]["piper"]
        assert job["state"] == "failed" and "secret" not in job["error"]
        assert client.get("/v1/models").json()["data"] == []
        for name in ("piper", "moonshine-tiny", "piper-es"):
            assert download(name).status_code == 202
        assert download("piper").status_code == 409
        state = client.get("/api/library").json()
        assert state["defaults"] == {"stt": "moonshine-tiny", "tts": "piper"}
        assert all(job["state"] == "installed" for job in state["jobs"].values())
        assert len(client.get("/v1/models").json()["data"]) == 3
        engine = app.state.engine
        engine.local["moonshine-tiny"].transcribe = lambda *args: "Hi"
        files = {"file": ("voice.wav", encode(bytes(32000), 16000, "wav"))}
        assert client.post("/v1/audio/transcriptions", files=files).json() == {"text": "Hi"}
        assert (
            client.post("/api/activate", json={"model": "piper-es"}, headers=HEADERS).json()["tts"]
            == "piper-es"
        )

    restored = create_app(config)
    engine = restored.state.engine
    assert engine.defaults == {"stt": "moonshine-tiny", "tts": "piper-es"}
    engine.local["piper-es"].speak = lambda *args: (bytes(16000), 16000)
    engine.local["piper"].speak = lambda *args: (bytes(32000), 16000)
    with local(restored) as client:
        fields = {"input": "Hello", "response_format": "pcm"}
        url = "/v1/audio/speech"
        assert len(client.post(url, json=fields).content) == 24000
        assert len(client.post(url, json={**fields, "model": "piper"}).content) == 48000


def test_adapters_require_explicit_selection(tmp_path):
    config = Config(
        model_dir=tmp_path,
        servers={
            "remote": {
                "task": "tts",
                "model": "tts",
                "base_url": "http://localhost:9000/v1",
                "token_env": "PRIVATE_TOKEN",
            }
        },
    )
    (tmp_path / "defaults.json").write_text('{"tts":"missing"}')
    with local(create_app(config)) as client:
        library = client.get("/api/library")
        assert "PRIVATE_TOKEN" not in library.text and "localhost:9000" not in library.text
        assert not library.json()["defaults"]
        assert client.post("/v1/audio/speech", json={"input": "Hello"}).status_code == 409
        assert client.post("/api/activate", headers=HEADERS, json={"model": "remote"}).is_success
    assert create_app(config).state.engine.defaults == {"tts": "remote"}


def test_unload_does_not_interrupt_inference(tmp_path):
    (tmp_path / CATALOG["piper"].directory).mkdir()
    app = create_app(Config(model_dir=tmp_path))
    preset = app.state.engine.local["piper"]
    preset.model = object()
    with local(app) as client:
        body = {"model": "piper"}
        with preset.lock:
            assert client.post("/api/unload", headers=HEADERS, json=body).status_code == 409
            assert preset.model is not None
        assert client.post("/api/unload", headers=HEADERS, json=body).is_success
        assert preset.model is None
        assert client.get("/api/library").json()["defaults"] == {"tts": "piper"}


def test_realtime_snapshots_defaults_per_connection(tmp_path):
    for key in ("piper", "piper-es", "moonshine-tiny"):
        (tmp_path / CATALOG[key].directory).mkdir()
    from agent_voice.realtime import Turn

    app = create_app(
        Config(model_dir=tmp_path, agents={"echo": {"protocol": "acp", "command": ["echo"]}})
    )
    engine = app.state.engine
    first = Turn(agent="echo")
    first.connect(engine)
    engine.activate("piper-es")
    second = Turn(agent="echo")
    second.connect(engine)
    assert first.tts_model == "piper"
    assert second.tts_model == "piper-es"
    assert first.stt_model == second.stt_model == "moonshine-tiny"


def test_library_only_exposes_agent_alias_and_protocol(tmp_path):
    config = Config(
        model_dir=tmp_path,
        agents={
            "helper": {
                "protocol": "acp",
                "command": ["private-binary"],
                "pass_env": ["PRIVATE_KEY"],
            },
            "remote": {"protocol": "a2a", "url": "https://private.invalid/rpc"},
        },
    )
    with local(create_app(config)) as client:
        response = client.get("/api/library")
        assert response.json()["agents"] == {"helper": "acp", "remote": "a2a"}
        assert "private" not in response.text.lower()

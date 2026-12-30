"""Pinned, opt-in CPU model bundles. No model downloads from user requests."""

import hashlib
import json
import shutil
import tarfile
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import urlopen


@dataclass(frozen=True)
class Bundle:
    task: str
    directory: str
    sha256: str
    family: str = ""
    model_file: str = ""
    language_hints: list[str] = field(default_factory=list)

    @property
    def url(self):
        tag = "asr-models" if self.task == "stt" else "tts-models"
        return f"https://github.com/k2-fsa/sherpa-onnx/releases/download/{tag}/{self.directory}.tar.bz2"

    def install(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        destination = root / self.directory
        if destination.is_dir():
            return
        with tempfile.TemporaryDirectory(dir=root) as staging:
            path = Path(staging)
            with urlopen(self.url, timeout=120) as response, tempfile.TemporaryFile(dir=root) as f:
                shutil.copyfileobj(response, f)
                f.seek(0)
                if hashlib.file_digest(f, "sha256").hexdigest() != self.sha256:
                    raise ValueError(f"Checksum mismatch for {self.directory}")
                f.seek(0)
                with tarfile.open(fileobj=f, mode="r:bz2") as archive:
                    archive.extractall(path, filter="data")
            (path / self.directory).rename(destination)


CATALOG = {
    name: Bundle(**info)
    for name, info in json.loads(Path(__file__).with_name("models.json").read_text()).items()
}

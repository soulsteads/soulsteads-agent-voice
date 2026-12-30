"""Only the CLI and local management API install pinned bundles."""

import hashlib
import json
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

    title: str = ""
    publisher: str = ""
    languages: str = ""
    archive_size: int = 0

    @property
    def url(self):
        tag = "asr-models" if self.task == "stt" else "tts-models"
        return f"https://github.com/k2-fsa/sherpa-onnx/releases/download/{tag}/{self.directory}.tar.bz2"

    def install(self, root: Path, progress=None):
        root.mkdir(parents=True, exist_ok=True)
        destination = root / self.directory
        if destination.is_dir():
            return
        with tempfile.TemporaryDirectory(dir=root) as staging:
            path = Path(staging)
            with urlopen(self.url, timeout=120) as response, tempfile.TemporaryFile(dir=root) as f:
                digest = hashlib.sha256()
                while chunk := response.read(256 * 1024):
                    f.write(chunk)
                    digest.update(chunk)
                    if progress:
                        progress("downloading", f.tell())
                if digest.hexdigest() != self.sha256:
                    raise ValueError(f"Checksum mismatch for {self.directory}")
                if progress:
                    progress("extracting", f.tell())
                f.seek(0)
                with tarfile.open(fileobj=f, mode="r:bz2") as archive:
                    archive.extractall(path, filter="data")
            (path / self.directory).rename(destination)


def preset(name, info):
    if info["family"] == "whisper" and not info.get("language_hints"):
        hints = Path(__file__).with_name("whisper-languages.txt").read_text().split()
        if name == "whisper-large-v3-turbo":
            hints.append("yue")
        return Bundle(**info, language_hints=hints)
    return Bundle(**info)


CATALOG = {
    name: preset(name, info)
    for name, info in json.loads(Path(__file__).with_name("models.json").read_text()).items()
}

"""Include only verified Soulsteads Platform styles in the wheel."""

import hashlib
import json
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class Build(build_py):
    def run(self):
        super().run()
        vendor = Path("vendor/soulsteads-platform")
        ui = vendor / "ui"
        dest = Path(self.build_lib) / "agent_voice/web/platform"
        dest.mkdir(parents=True, exist_ok=True)
        manifest = ui / "manifest.json"
        if not manifest.is_file():
            raise RuntimeError("Run git submodule update --init vendor/soulsteads-platform")
        assets = json.loads(manifest.read_text())["assets"]
        for name in ("theme.css", "components.css"):
            data = (ui / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != assets[name]["sha256"]:
                raise RuntimeError(f"Unexpected Soulsteads Platform asset: {name}")
            (dest / name).write_bytes(data)
        for path in (manifest, vendor / "NOTICE", vendor / "LICENSE"):
            (dest / path.name).write_bytes(path.read_bytes())


setup(cmdclass={"build_py": Build})

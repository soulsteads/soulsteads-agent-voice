"""Exercise the piped installer without a network, compiler or login service."""
import os
from pathlib import Path
import plistlib
import select
import subprocess
import sys
import tempfile
import time
import unittest

INSTALLER = (Path(__file__).resolve().parents[1] / "install.sh").read_text()


class InstallTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.home = root / "Voice & Co"
        self.home.mkdir()
        self.bin = root / "tools"
        self.bin.mkdir()
        self.exe = self.home / ".soulsteads/bin/soulsteads-voice"
        self.unit = self.home / ".config/systemd/user/soulsteads-voice.service"
        self.log = root / "actions"
        self.env = dict(HOME=str(self.home), PATH=f"{self.bin}:/usr/bin:/bin",
                        LOG=str(self.log), OS="Linux", UNIT=str(self.unit))
        self.stub("uname", 'echo "$OS"')
        self.stub("rustc", "exit 0")
        self.stub("git", """
case "$1" in
  clone) mkdir source ;;
  -c) touch platform-ready ;;
  rev-parse) echo abc123 ;;
  *) exit 1 ;;
esac""")
        self.stub("cargo", """
test -f platform-ready
test "$1" = build
test "${BREAK_BUILD:-}" != yes
while test "$1" != --target-dir; do shift; done
mkdir -p "$2/release"
printf '#!/bin/sh\\necho soulsteads-voice-%s\\n' "${VERSION:-1}" >"$2/release/soulsteads-voice"
chmod +x "$2/release/soulsteads-voice" """)
        self.stub("systemctl", """
test "$1" = --user
case "$*" in
  *UnitPath*) test "${OFFLINE:-}" != yes ;;
  *FragmentPath*) echo "${FRAGMENT:-$UNIT}" ;;
  *DropInPaths*) echo "${OVERRIDE:-}" ;;
  *MainPID*) echo 1234 ;;
esac""")
        self.stub("launchctl", """
case "$*" in
  print*/*/*) test -e "$HOME/loaded" || exit 1
    echo "path = ${FRAGMENT:-$HOME/Library/LaunchAgents/com.soulsteads.voice.plist}"
    echo "pid = 1234" ;;
  bootstrap*) touch "$HOME/loaded" ;;
esac""")
        self.stub("curl", "exit 0")

    def stub(self, command, body):
        path = self.bin / command
        path.write_text('#!/bin/bash\nset -eu\necho "${0##*/} $*" >> "$LOG"\n' + body + '\n')
        path.chmod(0o700)

    def install(self, *options, success=True, script=INSTALLER):
        result = subprocess.run(["bash", "-s", "--", *options], input=script, text=True,
                                env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                start_new_session=True, timeout=15)
        self.assertEqual(result.returncode == 0, success, result.stdout)
        return result.stdout

    def test_noninteractive_install_and_upgrade(self):
        self.install()
        self.assertTrue(os.access(self.exe, os.X_OK))
        self.assertIn("serve --host 127.0.0.1 --port 8765", self.unit.read_text())
        calls = self.log.read_text()
        self.assertIn("--branch main", calls)
        self.assertIn("https://github.com/soulsteads/soulsteads-agent-voice.git", calls)
        self.assertIn("submodule update --init -- vendor/soulsteads-platform", calls)
        self.assertIn("cargo build --release --locked --features https", calls)
        self.assertNotIn("systemctl --user restart", calls)
        cache = self.home / ".cache/agent-voice/defaults.json"
        cache.parent.mkdir(parents=True)
        cache.write_text("keep")
        self.env["VERSION"] = "2"
        output = self.install("--start")
        self.assertIn("http://127.0.0.1:8765", output)
        self.assertIn("systemctl --user enable soulsteads-voice.service", self.log.read_text())
        self.assertIn("systemctl --user restart soulsteads-voice.service", self.log.read_text())
        self.assertIn("soulsteads-voice-2", self.exe.read_text())
        self.assertEqual(cache.read_text(), "keep")

    def test_failed_build_preserves_installation_and_cleans_up(self):
        self.install("--no-start")
        self.env.update(BREAK_BUILD="yes", VERSION="2")
        self.install("--start", success=False)
        self.assertIn("soulsteads-voice-1", self.exe.read_text())
        self.assertEqual(list(self.exe.parent.glob(".voice-build.*")), [])
        self.assertNotIn("systemctl", self.log.read_text())

    def test_protect_existing_files_and_overrides(self):
        self.install("--no-start")
        original = self.exe.read_bytes()
        self.env["VERSION"] = "2"
        for key, value in [("OVERRIDE", "local.conf"), ("FRAGMENT", "/other/unit")]:
            with self.subTest(conflict=key):
                self.env[key] = value
                self.install("--start", success=False)
                del self.env[key]
                self.assertEqual(original, self.exe.read_bytes())
        self.assertNotIn("systemctl --user enable", self.log.read_text())
        self.assertNotIn("systemctl --user restart", self.log.read_text())
        self.unit.write_text("custom")
        self.install("--start", success=False)
        self.assertEqual(self.unit.read_text(), "custom")
        self.unit.unlink()
        self.install("--no-start", success=False)
        self.exe.unlink()
        self.exe.symlink_to(self.home / "absent")
        self.install("--no-start", success=False)
        self.assertTrue(self.exe.is_symlink())

    def test_fresh_conflict_leaves_no_service_or_cli(self):
        self.env["OVERRIDE"] = "local.conf"
        self.install("--start", success=False)
        self.assertFalse(self.unit.exists())
        self.assertFalse(self.exe.exists())
        self.assertEqual(list(self.unit.parent.glob(".voice-service.*")), [])

    def test_missing_manager_does_not_report_readiness(self):
        self.env["OFFLINE"] = "yes"
        output = self.install("--start", success=False)
        self.assertFalse(self.exe.exists())
        self.assertIn("foreground", output)
        self.assertNotIn("http://127.0.0.1", output)

    def test_mac_preparation_does_not_enroll_at_login(self):
        self.env["OS"] = "Darwin"
        agent = self.home / "Library/LaunchAgents/com.soulsteads.voice.plist"
        self.install("--no-start")
        prepared = self.home / ".soulsteads/com.soulsteads.voice.plist"
        self.assertEqual(plistlib.loads(prepared.read_bytes())["Label"], "com.soulsteads.voice")
        self.assertFalse(agent.exists())
        self.install()
        self.assertFalse(agent.exists())
        self.assertTrue(self.exe.exists())
        self.assertNotIn("launchctl bootstrap", self.log.read_text())
        self.install("--start")
        self.assertTrue(agent.is_file())
        original = agent.stat().st_ino
        self.log.write_text("")
        self.env["VERSION"] = "2"
        self.install("--no-start")
        self.assertEqual(agent.stat().st_ino, original)
        self.assertIn("voice-2", self.exe.read_text())
        self.assertNotIn("launchctl", self.log.read_text())

    def install_at_terminal(self, answer):
        # Let the host's script(1) own the PTY and its controlling session.
        # Bash still reads the installer from a pipe and the reply from /dev/tty.
        self.env["INSTALLER"] = str(Path(__file__).resolve().parents[1] / "install.sh")
        self.env["SHELL"] = "/bin/bash"
        command = 'cat "$INSTALLER" | bash -s'
        if sys.platform == "darwin":
            args = ["script", "-q", "/dev/null", "bash", "-c", command]
        else:
            args = ["script", "-qec", command, "/dev/null"]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, env=self.env) as proc:
            try:
                output = bytearray()
                deadline = time.monotonic() + 15
                while b"Enable and start" not in output:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([proc.stdout], [], [], remaining)[0]:
                        break
                    chunk = os.read(proc.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    output.extend(chunk)
                self.assertIn(b"Enable and start", output)
                proc.stdin.write(answer + b"\n")
                proc.stdin.flush()
                self.assertEqual(proc.wait(timeout=15), 0, output)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        self.assertTrue(self.exe.exists())
        return output

    def test_mac_declining_at_terminal_leaves_login_disabled(self):
        self.env["OS"] = "Darwin"
        self.install_at_terminal(b"n")
        self.assertFalse((self.home / "Library/LaunchAgents/com.soulsteads.voice.plist").exists())
        self.assertNotIn("launchctl bootstrap", self.log.read_text())

    def test_mac_blank_at_terminal_leaves_login_disabled(self):
        self.env["OS"] = "Darwin"
        output = self.install_at_terminal(b"")
        self.assertFalse((self.home / "Library/LaunchAgents/com.soulsteads.voice.plist").exists())
        self.assertNotIn("launchctl bootstrap", self.log.read_text())
        self.assertIn(b"[y/N]", output)

    def test_linux_blank_at_terminal_does_not_start_service(self):
        output = self.install_at_terminal(b"")
        calls = self.log.read_text()
        self.assertNotIn("systemctl --user enable", calls)
        self.assertNotIn("systemctl --user restart", calls)
        self.assertIn(b"[y/N]", output)

    def test_mac_affirmative_at_terminal_enrolls_at_login(self):
        self.env["OS"] = "Darwin"
        self.install_at_terminal(b"yes")
        self.assertTrue((self.home / "Library/LaunchAgents/com.soulsteads.voice.plist").is_file())
        self.assertIn("launchctl bootstrap", self.log.read_text())

    def test_launch_agent_arguments(self):
        self.env["OS"] = "Darwin"
        self.install("--start")
        plist = self.home / "Library/LaunchAgents/com.soulsteads.voice.plist"
        job = plistlib.loads(plist.read_bytes())
        self.assertEqual(job["ProgramArguments"],
                         [str(self.exe), "serve", "--host", "127.0.0.1", "--port", "8765"])
        self.assertTrue(job["RunAtLoad"])
        self.assertIn("launchctl bootstrap gui/", self.log.read_text())
        self.install("--start")
        self.assertIn("launchctl bootout gui/", self.log.read_text())
        self.env.update(VERSION="2", FRAGMENT="/other.plist")
        original = self.exe.read_bytes()
        self.log.write_text("")
        self.install("--start", success=False)
        self.assertEqual(self.exe.read_bytes(), original)
        self.assertNotIn("launchctl bootout", self.log.read_text())

    def test_invalid_or_truncated_input_cannot_install(self):
        self.install("--unknown", success=False)
        self.install(script=INSTALLER.rsplit("}", 1)[0], success=False)
        self.assertFalse(self.exe.exists())
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()

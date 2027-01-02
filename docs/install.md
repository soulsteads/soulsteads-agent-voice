# Install and manage the Voice user service

[Soulsteads Voice](../README.md) · [All guides](../README.md#guides)

The [one-line installer](../README.md#quick-start) builds the latest official `main` on your computer. Run it as your regular account. It needs Bash, curl, Git, a native linker and [Rust 1.95 or later](https://rustup.rs/). On macOS, install the Xcode Command Line Tools. On Debian or Ubuntu, the `build-essential` package provides the compiler and linker.

## What gets installed

The [script](../install.sh) clones Voice into a temporary directory, checks out its pinned Soulsteads Platform dependency and builds the HTTPS-enabled release with `Cargo.lock`. Allow several minutes and several gigabytes of free disk space for compilation. It prints the source revision and runs the new executable's version check before replacing the installed CLI.

| Item | Default location |
| --- | --- |
| CLI | `~/.soulsteads/bin/soulsteads-voice` |
| Linux systemd unit | `~/.config/systemd/user/soulsteads-voice.service` under your XDG configuration directory |
| macOS service prepared for later use | `~/.soulsteads/com.soulsteads.voice.plist` |
| macOS LaunchAgent after opt-in | `~/Library/LaunchAgents/com.soulsteads.voice.plist` |
| Downloaded models and defaults | `~/.cache/agent-voice` |

No model files are bundled. Open [the model library](http://127.0.0.1:8765) after startup to download voices and recognizers. To use the CLI by name, add `export PATH="$HOME/.soulsteads/bin:$PATH"` to your shell profile.

## Start or upgrade

Run the same [install command](../README.md#quick-start) to rebuild from the current main branch. Answer `y` at the terminal prompt to start the service at login and restart any running instance now. Press Enter to decline. An active conversation will end on restart. Voice listens only on `127.0.0.1:8765`. Stop a foreground copy before starting the service.

If you decline, use `--no-start` or run without a terminal, the installer prints a foreground command. A fresh install stays disabled at login. On macOS the installer keeps the prepared service file outside `~/Library/LaunchAgents`. On upgrades it preserves your existing login setting and leaves running processes alone.

```sh
"$HOME/.soulsteads/bin/soulsteads-voice" serve
```

For automation, append `-s -- --start` or `-s -- --no-start` to the final `bash` in the install command. An explicit start requires a working user service manager. If the manager is unavailable or reports a conflicting service file or systemd override, the installer stops before replacing your CLI. To inspect the script first, download [install.sh](../install.sh) and run `bash install.sh --help`.

The installer preserves the model cache and defaults. If it finds a custom unit or an existing CLI without its matching service file, it stops. Review those files before retrying. For a custom TOML configuration or another port, see [manual setup](setup.md).

## Linux

Run these commands from your normal login session. Use the status and log commands if the model library does not open.

```sh
systemctl --user daemon-reload
systemctl --user enable --now soulsteads-voice.service
systemctl --user status soulsteads-voice.service
journalctl --user -u soulsteads-voice.service -n 50
```

To stop the service and disable automatic startup, run `systemctl --user disable --now soulsteads-voice.service`. To remove it, delete only the unit file listed above, run `systemctl --user daemon-reload` and remove the CLI. Keep the cache to reuse your models.

## macOS

To enable a prepared service, rerun the [installer](../README.md#quick-start) in a graphical login session and answer `y` at the prompt. The installer registers the LaunchAgent and starts Voice. Check its status with the following command.

```sh
launchctl print "gui/$UID/com.soulsteads.voice"
```

If it is already loaded, use `launchctl kickstart -k "gui/$UID/com.soulsteads.voice"` to restart it. To unload it, run `launchctl bootout "gui/$UID/com.soulsteads.voice"`. Remove the LaunchAgent file to prevent it loading at the next login. Remove the CLI and any prepared service file separately if you no longer need them.

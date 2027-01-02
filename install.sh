#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Bash must receive the entire block before a piped installation can start.
{
set -euo pipefail
umask 077

die() { printf 'Voice installer: %s\n' "$*" >&2; exit 1; }
mode=ask
[[ $# -le 1 ]] || die 'Use --start or --no-start.'
case ${1:-} in
  --start) mode=start ;;
  --no-start) mode=prepare ;;
  -h|--help)
    echo 'Usage: bash install.sh [--start | --no-start]'
    echo 'Build official main, install the CLI and write the user service.'
    echo 'Ask before starting or restarting. Without a terminal, prepare files only.'
    exit 0 ;;
  '') ;;
  *) die 'Unknown option. Use --help.' ;;
esac

[[ $EUID != 0 ]] || die 'Run as the account that will use Voice, without sudo.'
[[ ${HOME:-} == /* && -d $HOME && -O $HOME ]] || die 'Set HOME to your own home directory.'
for tool in git cargo rustc curl; do
  command -v "$tool" >/dev/null || die "Install $tool first. Voice needs Rust 1.95 or later."
done
bin="$HOME/.soulsteads/bin"
exe="$bin/soulsteads-voice"
url=http://127.0.0.1:8765
os=$(uname -s)
case $os in
  Linux)
    dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
    [[ $dir == /* ]] || die 'XDG_CONFIG_HOME must be absolute.'
    name=soulsteads-voice.service
    file="$dir/$name" ;;
  Darwin)
    dir="$HOME/Library/LaunchAgents"
    name=com.soulsteads.voice
    file="$dir/$name.plist"
    domain="gui/$UID" ;;
  *) die 'User services require Linux with systemd or macOS with launchd.' ;;
esac

# Build in a fresh checkout, independent of the directory curl was run from.
build_voice() (
  cd "$work"
  for key in ${!GIT_@}; do unset "$key"; done
  export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0
  export GIT_ALLOW_PROTOCOL=https GIT_CEILING_DIRECTORIES="$work"
  git clone --quiet --depth 1 --branch main --single-branch --no-tags \
    https://github.com/soulsteads/soulsteads-agent-voice.git source
  cd source
  git -c submodule.vendor/soulsteads-platform.url=https://github.com/soulsteads/soulsteads-platform.git \
    submodule update --init -- vendor/soulsteads-platform
  printf 'Building Voice from main at %s\n' "$(git rev-parse --short HEAD)"
  cargo build --release --locked --features https --bin soulsteads-voice --target-dir "$work/target"
  "$work/target/release/soulsteads-voice" --version
)

write_service() {
  if [[ $os == Linux ]]; then
    cat <<'UNIT'
[Unit]
Description=Soulsteads Voice

[Service]
Type=exec
ExecStart="%h/.soulsteads/bin/soulsteads-voice" serve --host 127.0.0.1 --port 8765
UMask=0077
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
UNIT
  else
    local escaped
    escaped=$(printf '%s' "$exe" | sed 's/\&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g')
    cat <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$name</string>
  <key>ProgramArguments</key><array>
    <string>$escaped</string><string>serve</string>
    <string>--host</string><string>127.0.0.1</string><string>--port</string><string>8765</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>Umask</key><integer>63</integer>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
</dict></plist>
PLIST
  fi
}

for path in "$HOME/.soulsteads" "$bin" "$dir"; do
  [[ ! -L $path ]] || die "Refusing a redirected directory: $path"
  mkdir -p "$path"
  [[ -O $path ]] || die "You must own $path"
done
work=$(mktemp -d "$bin/.voice-build.XXXXXXXX")
pending=
published=no
cleanup() {
  if [[ -n $pending ]]; then
    if [[ $published == no && $pending -ef $destination ]]; then rm -f -- "$destination"; fi
    rm -f -- "$pending"
  fi
  rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
write_service >"$work/service"

check_destinations() {
  local path matched=no
  for path in "$exe" "${service_files[@]}"; do
    [[ ! -L $path && ( ! -e $path || ( -f $path && -O $path ) ) ]] || die "Unsafe destination: $path"
    if [[ $path != "$exe" && -e $path ]]; then
      cmp -s "$work/service" "$path" || die "Preserving custom service at $path. Review it before installing."
      matched=yes
    fi
  done
  if [[ -e $exe && $matched == no ]]; then
    die "Preserving existing executable without a matching service: $exe"
  fi
}

manager_available() {
  if [[ $os == Linux ]]; then
    systemctl --user show -p UnitPath --value >/dev/null 2>&1
  else
    launchctl print "$domain" >/dev/null 2>&1
  fi
}

service_files=("$file")
if [[ $os == Darwin ]]; then
  staged="$HOME/.soulsteads/$name.plist"
  service_files+=("$staged")
fi
check_destinations
build_voice </dev/null
if [[ $mode == ask ]] && manager_available && { true </dev/tty; } 2>/dev/null; then
  printf 'Enable and start Voice now (restart if running)? [Y/n] ' >/dev/tty
  if read -r answer </dev/tty; then
    case $answer in ''|[yY]|[yY][eE][sS]) mode=start ;; esac
  fi
fi

check_destinations
if [[ $mode == start ]] && ! manager_available; then
  die 'No user service manager is available. Use --no-start for a foreground install.'
fi

# launchd scans LaunchAgents at login. Leave an enrolled agent in place on
# upgrade, but keep a fresh install outside that directory until opt-in.
destination=$file
reload_job=no
if [[ $os == Darwin ]]; then
  if [[ $mode != start && ! -e $file ]]; then
    destination=$staged
  elif [[ $mode == start ]] && job=$(launchctl print "$domain/$name" 2>/dev/null); then
    job_path=$(awk '/^[[:space:]]*path = / {sub(/^[[:space:]]*path = /, ""); print; exit}' <<<"$job")
    [[ $job_path == "$file" ]] ||
      die 'An existing launchd job uses a different file.'
    reload_job=yes
  fi
fi

if [[ ! -e $destination ]]; then
  pending=$(mktemp "${destination%/*}/.voice-service.XXXXXXXX")
  cat "$work/service" >"$pending"
  ln "$pending" "$destination"
fi

# systemd needs the unit on disk to resolve its fragment and drop-ins.
# Keep the previous CLI in place until the service manager accepts the unit.
if [[ $mode == start && $os == Linux ]]; then
  systemctl --user daemon-reload
  [[ $(systemctl --user show "$name" -p FragmentPath --value) == "$file" ]] ||
    die 'The user service manager found a different unit.'
  overrides=$(systemctl --user show "$name" -p DropInPaths --value)
  [[ -z $overrides ]] || die 'Review existing systemd overrides before starting Voice.'
fi

chmod 700 "$work/target/release/soulsteads-voice"
mv -f "$work/target/release/soulsteads-voice" "$exe"
published=yes
printf 'Installed %s\nUser service: %s\n' "$exe" "$destination"
if [[ $mode != start ]]; then
  printf 'No service started or restarted. Run in the foreground with:\n  %q serve\n' "$exe"
  exit 0
fi

if [[ $os == Linux ]]; then
  systemctl --user enable "$name"
  systemctl --user restart "$name"
  service_pid() { systemctl --user show "$name" -p MainPID --value; }
else
  if [[ $reload_job == yes ]]; then
    launchctl bootout "$domain/$name"
  fi
  launchctl bootstrap "$domain" "$file"
  service_pid() { launchctl print "$domain/$name" | awk '$1 == "pid" && $2 == "=" {print $3}'; }
fi
for attempt in {1..15}; do
  if pid=$(service_pid) && [[ $pid =~ ^[1-9][0-9]*$ ]] &&
     curl -q --noproxy '*' --fail --silent --max-time 2 "$url/api/library" >/dev/null &&
     sleep 1 && [[ $(service_pid) == "$pid" ]]; then
    printf 'Open %s on this machine.\n' "$url"
    exit 0
  fi
  sleep 1
done
die "Voice did not become ready. Check $name and whether port 8765 is in use."
}

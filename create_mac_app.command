#!/bin/bash
REPO="ydeswal/pyphotometryanalysis"
BRANCH="main"
APPNAME="PyPhotometry Analysis"
HOME_DIR="$HOME/Library/Application Support/$APPNAME"
PY_VERSION="3.13"
MODE="${1:-install}"

export UV_PYTHON_INSTALL_DIR="$HOME_DIR/python"
export UV_CACHE_DIR="$HOME_DIR/cache"
export UV_PYTHON_PREFERENCE="only-managed"
export UV_NO_CONFIG=1
UV="$HOME_DIR/bin/uv"
UPDATED=0
BUNDLE_VERSION=2

say() { printf '\n\033[1;34m==>\033[0m %s\n' "$*"; }

fail() {
  printf '\n\033[1;31mProblem:\033[0m %s\n' "$1"
  osascript -e "display alert \"$APPNAME\" message \"$1\" as critical" >/dev/null 2>&1
  exit 1
}

ask_permission() {
  osascript >/dev/null 2>&1 <<EOF
display dialog "Install $APPNAME on this Mac?

This downloads:
•  the app from github.com/$REPO
•  its own copy of Python and the packages it needs (about 700 MB)

Everything is kept in one folder (~/Library/Application Support/$APPNAME) and an app icon is put on your Desktop. Nothing else on your Mac is changed. The app updates itself each time you open it." buttons {"Cancel", "Install"} default button "Install" cancel button "Cancel" with title "$APPNAME" with icon note
EOF
}

get_uv() {
  [ -x "$UV" ] && return 0
  local arch tmp
  case "$(uname -m)" in
    arm64) arch="aarch64-apple-darwin" ;;
    x86_64) arch="x86_64-apple-darwin" ;;
    *) fail "This Mac's processor ($(uname -m)) is not supported." ;;
  esac
  say "Downloading the Python installer..."
  mkdir -p "$HOME_DIR/bin"
  tmp="$(mktemp -d)"
  curl -fL --progress-bar -o "$tmp/uv.tgz" \
    "https://github.com/astral-sh/uv/releases/latest/download/uv-$arch.tar.gz" \
    || fail "Could not download the Python installer. Check the internet connection and try again."
  tar -xzf "$tmp/uv.tgz" -C "$tmp" && cp "$tmp/uv-$arch/uv" "$UV" && chmod +x "$UV"
  rm -rf "$tmp"
  [ -x "$UV" ] || fail "Could not unpack the Python installer."
}

remote_sha() {
  local s
  s="$(curl -fsS --max-time 8 -H "Accept: application/vnd.github.sha" \
    "https://api.github.com/repos/$REPO/commits/$BRANCH" 2>/dev/null)"
  if ! printf '%s' "$s" | grep -Eq '^[0-9a-f]{40}$'; then
    s="$(curl -fsSL --max-time 8 "https://github.com/$REPO/commits/$BRANCH.atom" 2>/dev/null \
      | grep -Eo 'Commit/[0-9a-f]{40}' | head -1 | cut -d/ -f2)"
  fi
  printf '%s' "$s" | grep -Eq '^[0-9a-f]{40}$' && printf '%s' "$s"
}

update_code() {
  local sha cur tmp src
  sha="$(remote_sha)"
  cur="$(cat "$HOME_DIR/version" 2>/dev/null)"
  if [ -f "$HOME_DIR/app/app.py" ]; then
    if [ -z "$sha" ]; then
      echo "Could not check for updates (no internet?). Using the installed version."
      return 0
    fi
    if [ "$sha" = "$cur" ]; then
      echo "The app is up to date."
      return 0
    fi
  fi
  say "Downloading the latest version of the app..."
  tmp="$(mktemp -d)"
  local url="https://codeload.github.com/$REPO/zip/refs/heads/$BRANCH"
  [ -n "$sha" ] && url="https://codeload.github.com/$REPO/zip/$sha"
  if ! curl -fsSL --max-time 300 -o "$tmp/code.zip" "$url"; then
    rm -rf "$tmp"
    [ -f "$HOME_DIR/app/app.py" ] && { echo "Download failed; using the installed version."; return 0; }
    fail "Could not download the app. Check the internet connection and try again."
  fi
  unzip -q "$tmp/code.zip" -d "$tmp/x" || fail "The download was damaged. Try again."
  src="$(find "$tmp/x" -mindepth 1 -maxdepth 1 -type d | head -1)"
  [ -f "$src/app.py" ] || fail "The download does not contain the app."
  rm -rf "$HOME_DIR/app.old"
  [ -d "$HOME_DIR/app" ] && mv "$HOME_DIR/app" "$HOME_DIR/app.old"
  mv "$src" "$HOME_DIR/app"
  rm -rf "$tmp" "$HOME_DIR/app.old"
  chmod +x "$HOME_DIR/app/create_mac_app.command" 2>/dev/null
  echo "${sha:-unknown}" > "$HOME_DIR/version"
  UPDATED=1
  echo "Updated to the latest version."
}

copy_secrets() {
  if [ -f "$HOME_DIR/secrets.toml" ]; then
    mkdir -p "$HOME_DIR/app/.streamlit"
    cp "$HOME_DIR/secrets.toml" "$HOME_DIR/app/.streamlit/secrets.toml"
  fi
}

ensure_env() {
  local py="$HOME_DIR/venv/bin/python"
  if [ ! -x "$py" ] || ! "$py" -c "import sys" >/dev/null 2>&1; then
    say "Setting up Python $PY_VERSION (first time only)..."
    rm -rf "$HOME_DIR/venv"
    "$UV" venv --python "$PY_VERSION" "$HOME_DIR/venv" || fail "Could not set up Python. Check the internet connection and try again."
    rm -f "$HOME_DIR/requirements.installed"
  fi
  if ! cmp -s "$HOME_DIR/app/requirements.txt" "$HOME_DIR/requirements.installed"; then
    say "Installing the packages the app needs..."
    "$UV" pip install --python "$py" -r "$HOME_DIR/app/requirements.txt" \
      || fail "Installing the packages failed. Check the internet connection and open the app again."
    cp "$HOME_DIR/app/requirements.txt" "$HOME_DIR/requirements.installed"
    "$UV" cache clean >/dev/null 2>&1
  fi
}

write_start() {
  cat > "$HOME_DIR/start.command" <<'START'
#!/bin/bash
main() {
  H="$HOME/Library/Application Support/PyPhotometry Analysis"
  PY="$H/venv/bin/python"
  printf '\033]0;PyPhotometry Analysis\007'
  clear
  printf '\033[1mPyPhotometry Analysis\033[0m\n\n'
  QUERY=""
  if [ -f "$H/open_request" ]; then
    REQ="$(cat "$H/open_request")"
    rm -f "$H/open_request"
    if [ -f "$REQ" ] && [ -x "$PY" ]; then
      echo "Opening $(basename "$REQ")"
      QUERY="?open=$("$PY" -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))' "$REQ")"
    fi
  fi
  if [ -f "$H/server.pid" ]; then
    read -r OLD_PID OLD_PORT < "$H/server.pid"
    if [ -n "$OLD_PID" ] && ps -p "$OLD_PID" -o command= 2>/dev/null | grep -q "PyPhotometry Analysis/venv"; then
      echo "The app is already running; opening it in your browser."
      open "http://localhost:$OLD_PORT/$QUERY"
      sleep 2
      exit 0
    fi
    rm -f "$H/server.pid"
  fi
  echo "Checking for updates..."
  bash "$H/app/create_mac_app.command" --update
  if [ ! -x "$PY" ]; then
    echo "The app is not installed properly. Run the installer again (see README)."
    read -r -p "Press Enter to close this window." _
    exit 1
  fi
  PORT="$("$PY" - <<'PYEOF'
import socket
for port in [8517] + list(range(8518, 8600)):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        print(port)
        break
    except OSError:
        continue
    finally:
        s.close()
PYEOF
)"
  [ -n "$PORT" ] || PORT=8517
  echo ""
  echo "Starting the app. It opens in your browser at http://localhost:$PORT"
  echo "Keep this window open while you use the app. Close it to stop the app."
  echo ""
  cd "$H/app" || exit 1
  "$PY" -m streamlit run app.py --server.port "$PORT" --server.address localhost \
    --server.headless true --browser.gatherUsageStats false --server.maxUploadSize 4096 --logger.level error &
  SP=$!
  echo "$SP $PORT" > "$H/server.pid"
  trap 'kill "$SP" 2>/dev/null; rm -f "$H/server.pid"' EXIT HUP INT TERM
  for _ in $(seq 1 120); do
    curl -fs --max-time 1 "http://localhost:$PORT/_stcore/health" >/dev/null 2>&1 && break
    kill -0 "$SP" 2>/dev/null || break
    sleep 1
  done
  open "http://localhost:$PORT/$QUERY"
  wait "$SP"
  rm -f "$H/server.pid"
  echo ""
  echo "The app stopped."
  read -r -p "Press Enter to close this window." _
}
main "$@"; exit
START
  chmod +x "$HOME_DIR/start.command"
  cat > "$HOME_DIR/open.sh" <<'OPEN'
#!/bin/bash
H="$HOME/Library/Application Support/PyPhotometry Analysis"
REQ="$1"
if [ -f "$H/server.pid" ]; then
  read -r PID PORT < "$H/server.pid"
  if [ -n "$PID" ] && ps -p "$PID" -o command= 2>/dev/null | grep -q "PyPhotometry Analysis/venv"; then
    . "$H/app/create_mac_app.command" --functions-only 2>/dev/null
    NEW="$(remote_sha 2>/dev/null)"
    if [ -n "$NEW" ] && [ "$NEW" != "$(cat "$H/version" 2>/dev/null)" ]; then
      kill "$PID" 2>/dev/null
      for _ in $(seq 1 40); do kill -0 "$PID" 2>/dev/null || break; sleep 0.25; done
      rm -f "$H/server.pid"
      [ -n "$REQ" ] && printf '%s' "$REQ" > "$H/open_request"
      open -a Terminal "$H/start.command"
      exit 0
    fi
    Q=""
    if [ -n "$REQ" ] && [ -f "$REQ" ]; then
      Q="?open=$("$H/venv/bin/python" -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))' "$REQ")"
    fi
    open "http://localhost:$PORT/$Q"
    exit 0
  fi
fi
[ -n "$REQ" ] && printf '%s' "$REQ" > "$H/open_request"
open -a Terminal "$H/start.command"
OPEN
  chmod +x "$HOME_DIR/open.sh"
}

build_shell_app() {
  local dest="$1" c
  c="$dest/Contents"
  rm -rf "$dest"
  mkdir -p "$c/MacOS" "$c/Resources" || return 1
  cp "$HOME_DIR/app/assets/AppIcon.icns" "$c/Resources/AppIcon.icns"
  cat > "$c/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>$APPNAME</string>
  <key>CFBundleDisplayName</key><string>$APPNAME</string>
  <key>CFBundleIdentifier</key><string>org.pyphotometry.analysis</string>
  <key>CFBundleVersion</key><string>$BUNDLE_VERSION</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>launch</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST
  cat > "$c/MacOS/launch" <<'LAUNCH'
#!/bin/bash
exec /bin/bash "$HOME/Library/Application Support/PyPhotometry Analysis/open.sh"
LAUNCH
  chmod +x "$c/MacOS/launch"
  touch "$dest"
}

build_applet() {
  local dest="$1" c p src
  c="$dest/Contents"
  p="$c/Info.plist"
  src="$(mktemp -d)/launcher.applescript"
  cat > "$src" <<'OSA'
on run
	my launchWith("")
end run

on open theItems
	set p to ""
	repeat with i from 1 to count of theItems
		set fp to POSIX path of (item i of theItems)
		if fp ends with ".pyphot" then
			set p to fp
			exit repeat
		end if
	end repeat
	my launchWith(p)
end open

on launchWith(p)
	set supportDir to (POSIX path of (path to home folder)) & "Library/Application Support/PyPhotometry Analysis/"
	do shell script "/bin/bash " & quoted form of (supportDir & "open.sh") & " " & quoted form of p
end launchWith
OSA
  rm -rf "$dest"
  osacompile -o "$dest" "$src" >/dev/null 2>&1 || return 1
  [ -f "$p" ] || return 1
  cp "$HOME_DIR/app/assets/AppIcon.icns" "$c/Resources/applet.icns"
  rm -f "$c/Resources/Assets.car"
  plutil -remove CFBundleIconName "$p" >/dev/null 2>&1
  plutil -replace CFBundleIconFile -string "applet" "$p"
  plutil -replace CFBundleIdentifier -string "org.pyphotometry.analysis" "$p"
  plutil -replace CFBundleName -string "$APPNAME" "$p"
  plutil -replace CFBundleVersion -string "$BUNDLE_VERSION" "$p"
  plutil -replace CFBundleDocumentTypes -xml '<array><dict>
    <key>CFBundleTypeName</key><string>PyPhotometry analysis</string>
    <key>CFBundleTypeRole</key><string>Editor</string>
    <key>LSHandlerRank</key><string>Owner</string>
    <key>CFBundleTypeIconFile</key><string>applet</string>
    <key>CFBundleTypeExtensions</key><array><string>pyphot</string></array>
    <key>LSItemContentTypes</key><array><string>org.pyphotometry.analysis.session</string></array>
  </dict></array>' "$p" || return 1
  plutil -replace UTExportedTypeDeclarations -xml '<array><dict>
    <key>UTTypeIdentifier</key><string>org.pyphotometry.analysis.session</string>
    <key>UTTypeDescription</key><string>PyPhotometry analysis</string>
    <key>UTTypeIconFile</key><string>applet</string>
    <key>UTTypeConformsTo</key><array><string>public.data</string></array>
    <key>UTTypeTagSpecification</key><dict>
      <key>public.filename-extension</key><array><string>pyphot</string></array>
    </dict>
  </dict></array>' "$p" || return 1
  codesign --force --deep --sign - "$dest" >/dev/null 2>&1
  /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister \
    -f "$dest" >/dev/null 2>&1
  touch "$dest"
}

build_app() {
  local dest="$1"
  if command -v osacompile >/dev/null 2>&1 && build_applet "$dest"; then
    :
  else
    build_shell_app "$dest" || return 1
  fi
  echo "$dest" > "$HOME_DIR/app_location"
  echo "$BUNDLE_VERSION" > "$HOME_DIR/bundle_version"
}

refresh_app() {
  [ "$(cat "$HOME_DIR/bundle_version" 2>/dev/null)" = "$BUNDLE_VERSION" ] && return 0
  local dest
  dest="$(cat "$HOME_DIR/app_location" 2>/dev/null)"
  if [ -z "$dest" ] || [ ! -d "$dest" ]; then
    for d in "$HOME/Desktop/$APPNAME.app" "$HOME/Applications/$APPNAME.app"; do
      [ -d "$d" ] && dest="$d" && break
    done
  fi
  [ -n "$dest" ] || return 0
  build_app "$dest" >/dev/null 2>&1 && echo "Updated the app icon on your Desktop."
}

install() {
  [ "$(uname -s)" = "Darwin" ] || fail "This installer is for macOS."
  ask_permission || { echo "Cancelled. Nothing was installed."; exit 0; }
  mkdir -p "$HOME_DIR" || fail "Could not create $HOME_DIR"
  get_uv
  update_code
  copy_secrets
  ensure_env
  write_start
  say "Putting the app on your Desktop..."
  local dest="$HOME/Desktop/$APPNAME.app"
  if ! build_app "$dest" 2>/dev/null; then
    mkdir -p "$HOME/Applications"
    dest="$HOME/Applications/$APPNAME.app"
    build_app "$dest" || fail "Could not create the app."
    echo "The Desktop could not be used; the app is in your Applications folder (in your home folder)."
  fi
  say "Done."
  local answer
  answer="$(osascript -e "button returned of (display dialog \"$APPNAME is installed.

Double-click its icon on your Desktop to start it. It checks for updates every time it opens. Saved analyses (.pyphot files) open in it with a double-click.\" buttons {\"Done\", \"Open now\"} default button \"Open now\" with title \"$APPNAME\" with icon note)" 2>/dev/null)"
  [ "$answer" = "Open now" ] && open "$dest"
}

case "$MODE" in
  --functions-only)
    return 0 2>/dev/null || exit 0
    ;;
  --update)
    mkdir -p "$HOME_DIR"
    get_uv
    update_code
    if [ "$UPDATED" = 1 ]; then
      exec bash "$HOME_DIR/app/create_mac_app.command" --after-update
    fi
    copy_secrets
    ensure_env
    ;;
  --after-update)
    get_uv
    copy_secrets
    ensure_env
    write_start
    refresh_app
    ;;
  *)
    install
    ;;
esac

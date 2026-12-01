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
  curl -fsS --max-time 8 -H "Accept: application/vnd.github.sha" \
    "https://api.github.com/repos/$REPO/commits/$BRANCH" 2>/dev/null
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
  if ! curl -fsSL --max-time 300 -o "$tmp/code.zip" "https://codeload.github.com/$REPO/zip/refs/heads/$BRANCH"; then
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
  PORT=8501
  printf '\033]0;PyPhotometry Analysis\007'
  clear
  printf '\033[1mPyPhotometry Analysis\033[0m\n\n'
  if curl -fs --max-time 2 "http://localhost:$PORT/_stcore/health" >/dev/null 2>&1; then
    echo "The app is already running; opening it in your browser."
    open "http://localhost:$PORT"
    sleep 2
    exit 0
  fi
  echo "Checking for updates..."
  bash "$H/app/create_mac_app.command" --update
  if [ ! -x "$H/venv/bin/python" ]; then
    echo "The app is not installed properly. Run the installer again (see README)."
    read -r -p "Press Enter to close this window." _
    exit 1
  fi
  echo ""
  echo "Starting the app. It opens in your browser at http://localhost:$PORT"
  echo "Keep this window open while you use the app. Close it to stop the app."
  echo ""
  cd "$H/app" || exit 1
  "$H/venv/bin/python" -m streamlit run app.py --server.port "$PORT" --server.address localhost \
    --server.headless true --browser.gatherUsageStats false --server.maxUploadSize 4096 --logger.level error &
  SP=$!
  for _ in $(seq 1 120); do
    curl -fs --max-time 1 "http://localhost:$PORT/_stcore/health" >/dev/null 2>&1 && break
    kill -0 "$SP" 2>/dev/null || break
    sleep 1
  done
  open "http://localhost:$PORT"
  wait "$SP"
  echo ""
  echo "The app stopped."
  read -r -p "Press Enter to close this window." _
}
main "$@"; exit
START
  chmod +x "$HOME_DIR/start.command"
}

build_app() {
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
  <key>CFBundleVersion</key><string>15</string>
  <key>CFBundleShortVersionString</key><string>15</string>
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
open -a Terminal "$HOME/Library/Application Support/PyPhotometry Analysis/start.command"
LAUNCH
  chmod +x "$c/MacOS/launch"
  touch "$dest"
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

Double-click its icon on your Desktop to start it. It checks for updates every time it opens.\" buttons {\"Done\", \"Open now\"} default button \"Open now\" with title \"$APPNAME\" with icon note)" 2>/dev/null)"
  [ "$answer" = "Open now" ] && open "$dest"
}

case "$MODE" in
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
    ;;
  *)
    install
    ;;
esac

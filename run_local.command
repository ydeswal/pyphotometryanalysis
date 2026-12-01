#!/bin/bash
cd "$(dirname "$0")" || exit 1
pause() { read -r -p "Press Enter to close this window." _; }

PY=""
for c in python3.13 python3.12 python3.14 python3.11 python3; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3 is not installed. Install Python 3.13 from https://www.python.org/downloads/ and run this again."
  pause; exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "First run: setting up the app (1-3 minutes, needs internet)..."
  "$PY" -m venv .venv || { echo "Could not create the environment."; pause; exit 1; }
fi
VPY=.venv/bin/python

STAMP=.venv/.requirements_installed
if [ ! -f "$STAMP" ] || ! cmp -s requirements.txt "$STAMP"; then
  echo "Installing / updating packages..."
  "$VPY" -m pip install --upgrade pip --disable-pip-version-check
  "$VPY" -m pip install --upgrade --prefer-binary --disable-pip-version-check -r requirements.txt \
    || { echo "Package installation failed (see above)."; pause; exit 1; }
  cp requirements.txt "$STAMP"
fi

echo ""
echo "Starting the app at http://localhost:8501 . Keep this window open; close it to stop the app."
echo ""
"$VPY" -m streamlit run app.py --server.maxUploadSize 4096 --browser.gatherUsageStats false
pause

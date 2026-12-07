"""Which version is running, whether GitHub has a newer one, and a button that updates and restarts."""
from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import streamlit as st

REPO = "ydeswal/pyphotometryanalysis"
BRANCH = "main"
APP_DIR = Path(__file__).resolve().parent.parent
MAC_HOME = Path.home() / "Library" / "Application Support" / "PyPhotometry Analysis"
_CACHE = {"t": 0.0, "sha": None}
_SHA = re.compile(r"^[0-9a-f]{40}$")


def install_kind():
    if sys.platform == "darwin" and APP_DIR == (MAC_HOME / "app").resolve():
        return "mac"
    if os.name == "nt" and (APP_DIR / "run_local.bat").exists() and not (APP_DIR / ".git").exists():
        return "windows"
    return None


def installed_sha():
    kind = install_kind()
    f = MAC_HOME / "version" if kind == "mac" else APP_DIR / ".app_version" if kind == "windows" else None
    try:
        v = f.read_text().strip() if f else ""
    except OSError:
        v = ""
    return v if _SHA.match(v) else None


def _get(url, accept=None, timeout=4.0):
    req = urllib.request.Request(url, headers={"User-Agent": "pyphotometry-app", **({"Accept": accept} if accept else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def latest_sha(max_age=3600.0):
    if time.time() - _CACHE["t"] < max_age and _CACHE["sha"]:
        return _CACHE["sha"]
    sha = None
    try:
        s = _get(f"https://api.github.com/repos/{REPO}/commits/{BRANCH}", "application/vnd.github.sha").strip()
        sha = s if _SHA.match(s) else None
    except Exception:
        pass
    if sha is None:
        try:
            m = re.search(r"Commit/([0-9a-f]{40})", _get(f"https://github.com/{REPO}/commits/{BRANCH}.atom"))
            sha = m.group(1) if m else None
        except Exception:
            pass
    _CACHE.update(t=time.time(), sha=sha)
    return sha


def _restart_mac():
    pid = os.getpid()
    start = MAC_HOME / "start.command"
    script = (f'while kill -0 {pid} 2>/dev/null; do sleep 0.3; done; rm -f "{MAC_HOME}/server.pid"; '
              f'open -a Terminal "{start}"')
    subprocess.Popen(["/bin/bash", "-c", script], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _restart_windows():
    bat = APP_DIR / "run_local.bat"
    subprocess.Popen(["cmd", "/c", f'timeout /t 4 /nobreak >nul & start "" "{bat}"'], cwd=str(APP_DIR),
                     creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))


def _stop_soon():
    threading.Timer(1.5, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()


def panel():
    """Small sidebar block: version, and an update button when GitHub has a newer version."""
    kind = install_kind()
    if kind is None:
        return
    cur = installed_sha()
    new = latest_sha()
    if new and cur and new != cur:
        st.warning("A newer version of the app is available.")
        if st.button("Update now (the app restarts)", key="upd_now", width="stretch",
                     help="Closes this copy, downloads the new version and opens it again in a new window. "
                          "Save your analysis first if you want to keep it."):
            (_restart_mac if kind == "mac" else _restart_windows)()
            st.info("Updating… a new window opens in a few seconds. You can close this tab.")
            _stop_soon()
    else:
        st.caption(f"Version {cur[:7] if cur else 'unknown'}" +
                   (" · up to date" if new and cur == new else " · could not check for updates" if not new else ""))

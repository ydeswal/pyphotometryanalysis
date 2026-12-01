# pyPhotometry Analysis

A Streamlit app for fibre photometry recorded with pyPhotometry (`.ppd`) or Plexon, together with FED3 feeding data:
motion correction, dF/F and z-score, a custom baseline, lights on/off responses, meal analysis, daily rhythms and
group comparisons.

## Run it on your computer

**Mac**
1. Install Python 3.13 from <https://www.python.org/downloads/macos/>. At the end of the installer, double-click
   *Install Certificates.command*.
2. Unzip this folder and move it somewhere permanent, e.g. Documents.
3. Right-click **PyPhotometry Analysis.app** → **Open** → **Open** (first time only; if macOS refuses, use
   System Settings → Privacy & Security → *Open Anyway*). After that, double-click it.

**Windows**
1. Install Python 3.13 from <https://www.python.org/downloads/windows/> and tick *Add python.exe to PATH*.
2. Double-click **run_local.bat**.

The first start installs the packages (a few minutes). The app then opens at <http://localhost:8501>. Keep the
black/Terminal window open while you work; close it to stop the app.

## Use

Drag one ZIP with the `.ppd` recordings and the FED3 folder into **Upload files or one ZIP** in the sidebar.
Files are sorted and the analysis starts by itself. Every graph has a **How to read this graph** button that
explains the colours. The maths is under **Methods & math** in the app.

## Optional: Ask AI panel

Put your own key in `.streamlit/secrets.toml` (never share or commit this file):

    GEMINI_API_KEY = "your key"

## Files

| | |
|---|---|
| `app.py` | the app |
| `lib/` | analysis and graph modules |
| `run_local.bat`, `run_local.command`, `PyPhotometry Analysis.app` | start the app on Windows / Mac |
| `requirements.txt` | packages |

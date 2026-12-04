# pyPhotometry Analysis

A Streamlit app for fibre photometry recorded with pyPhotometry (`.ppd`) or Plexon, together with FED3 feeding data:
motion correction, dF/F and z-score, sliding means, a custom baseline, lights on/off responses, meal analysis, daily
rhythms and group comparisons.

## Install on a Mac (nothing needed beforehand)

1. Open **Terminal** (press ⌘ Space, type *Terminal*, press Return).
2. Paste this line and press Return:

       /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/ydeswal/pyphotometryanalysis/main/create_mac_app.command)"

3. Click **Install** in the window that appears. The first install takes a few minutes; it brings its own Python, so
   nothing else has to be installed first.
4. Double-click **PyPhotometry Analysis** on your Desktop. A Terminal window shows what it is doing, and the app opens
   in your browser. Keep that window open while you work; close it to stop the app.

The app checks GitHub for a newer version every time you open it and updates itself. Everything lives in
`~/Library/Application Support/PyPhotometry Analysis`; delete that folder and the Desktop icon to remove it.

## Run on Windows

1. Install Python 3.13 from <https://www.python.org/downloads/windows/> and tick *Add python.exe to PATH*.
2. Double-click **run_local.bat**.

## Use

Drag one ZIP with the `.ppd` recordings and the FED3 folder into **Upload files or one ZIP** in the sidebar.
Files are sorted and the analysis starts by itself. Every graph has a **How to read this graph** button that
explains the colours, and a **Sliding mean** switch with its own window; the default for all graphs is in the
sidebar under *Graph display*. The maths is under **Methods & math** in the app.

## Save and reopen an analysis

Open **💾 Save or open an analysis** at the top of the sidebar and click **Save to Desktop**. This writes one
`.pyphot` file with the recordings, results, groups, baselines, events and graph settings. Double-click it on a Mac,
or pick it under *Saved analyses on this computer*, and everything comes back without uploading or re-running. On
the website, use **Download the analysis file** and open it with the upload box in the same panel.

Files are small (about 1–2 MB per day-long recording) because the original recordings are left out unless you
tick *Include the original recordings*. FED3 files are always kept. API keys are never saved.

## Optional: Ask AI panel

Put your own key in a file called `secrets.toml` (Mac: in `~/Library/Application Support/PyPhotometry Analysis`;
Windows: in the `.streamlit` folder). Never share or commit this file.

    GEMINI_API_KEY = "your key"

## Files

| | |
|---|---|
| `app.py` | the app |
| `lib/` | analysis and graph modules |
| `assets/` | app icon |
| `create_mac_app.command` | Mac installer and updater |
| `run_local.bat` | start the app on Windows |
| `requirements.txt` | packages |

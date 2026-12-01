# Run the app on a Mac (no command line, no git needed)

## One-time setup (about 10 minutes)

1. **Install Python.**
   - Go to <https://www.python.org/downloads/macos/> and download the latest
     **macOS 64-bit universal2 installer** for Python 3.13 (3.12 and 3.14 also work).
   - Open the downloaded `.pkg` and click through the installer.
   - At the end, a Finder window opens. Double-click **Install Certificates.command** in it.
     This lets Python download packages securely.

2. **Put the app folder somewhere permanent.**
   - Unzip `pyphotometryanalysis_v14_full.zip` (double-click it).
   - Move the folder `pyphotometryanalysis` to e.g. `Documents`. Not Downloads, which some
     people clear.

3. **Allow the launcher once.** macOS blocks apps downloaded from the internet that are not
   from the App Store.
   - In the folder, **right-click** (or Control-click) **PyPhotometry Analysis.app** → **Open** →
     **Open**.
   - If macOS only offers "Move to Trash" or "Done": click **Done**. Then go to **System Settings →
     Privacy & Security**, scroll down to the message about "PyPhotometry Analysis" and click
     **Open Anyway**. Then open the app again.
   - You only do this once. Afterwards a normal double-click works.

4. **First start.**
   - A Terminal window opens and installs the packages. This takes 1–3 minutes and needs internet;
     you will see "Installing / updating packages...".
   - Your web browser then opens the app at <http://localhost:8501>.

## Every day

- Double-click **PyPhotometry Analysis.app**.
  - A Terminal window opens, then the app opens in your browser.
  - Keep the Terminal window open while you work.
- To stop the app, close the Terminal window (or press Ctrl+C in it).
- Tip: drag **PyPhotometry Analysis.app** into the Dock (keep it in the folder; the Dock icon is
  only a shortcut).

## If something goes wrong

| What you see | What to do |
|---|---|
| "Python 3 is not installed" in the Terminal window | Do step 1, then start again. |
| "cannot be opened because it is from an unidentified developer" | Step 3 (right-click → Open, or Privacy & Security → Open Anyway). |
| Package installation failed with a certificate error | Run **Install Certificates.command** (Applications → Python 3.x folder), then start again. |
| The browser does not open | Open <http://localhost:8501> yourself while the Terminal window is open. |
| "Port 8501 is already in use" | The app is already running in another Terminal window. Use that one, or close it first. |
| The launcher does nothing | Make sure **PyPhotometry Analysis.app** is inside the `pyphotometryanalysis` folder, next to `run_local.command`. You can also double-click `run_local.command` directly. |

Last resort, if macOS keeps blocking the files after you downloaded the zip: open **Terminal** (Applications →
Utilities) and paste this, changing the path if you put the folder elsewhere:

    xattr -dr com.apple.quarantine ~/Documents/pyphotometryanalysis

## The AI panel (optional)

Create a text file named `secrets.toml` inside the folder's hidden `.streamlit` folder. In Finder, press
**Cmd+Shift+.** to show hidden folders. Put one line in it:

    GEMINI_API_KEY = "your own key"

Never put this file on GitHub or share it.

## Updating the website (GitHub) without the command line

The website is <https://pyphotometrysweeneylab.streamlit.app>. It rebuilds itself whenever the GitHub
repository changes.

**Easiest: GitHub Desktop** (<https://desktop.github.com>, free)

1. Install it, sign in, then go to **File → Clone repository** and choose `ydeswal/pyphotometryanalysis`.
2. Copy every file and folder from the new `pyphotometryanalysis` folder into the cloned folder and
   replace when asked.
   - In Finder, press **Cmd+Shift+.** so that `.streamlit` and `.gitignore` are copied too.
   - Do not copy `.venv` if you have one.
3. Delete the old `__pycache__` folder and `.DS_Store` file in the cloned folder. They are leftovers and
   should not be on GitHub.
4. In GitHub Desktop, type a summary (e.g. "v14"), click **Commit to main**, then **Push origin**.

**Or in the browser**

1. Go to github.com/ydeswal/pyphotometryanalysis.
2. Click **Add file → Upload files**.
3. Drag in all files and folders from the new folder.
   - The browser cannot upload hidden files. `.streamlit/config.toml` is unchanged in this version, so
     that does not matter.
4. Click **Commit changes**.
5. Delete the `__pycache__` folder and `.DS_Store`: open each, click the **⋯** menu → **Delete**.

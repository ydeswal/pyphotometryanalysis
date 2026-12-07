@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title pyPhotometry analysis
echo Folder: %CD%
echo.
echo Checking for updates...
powershell -NoProfile -ExecutionPolicy Bypass -File "lib\update_windows.ps1"
if exist "run_local.bat.new" (
  copy /y "run_local.bat.new" "run_local.bat" >nul
  del "run_local.bat.new"
  start "" "%~f0"
  exit
)
echo.

set "PY="
for %%V in (3.13 3.12 3.11 3.14) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY goto :nopython
echo Using Python:
%PY% --version
echo.

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys" >nul 2>nul || (
    echo The old .venv folder does not work any more; making a new one...
    rmdir /s /q ".venv"
  )
)
if not exist ".venv\Scripts\python.exe" (
  echo First run: setting up the app. This takes 2-10 minutes and needs internet.
  %PY% -m venv .venv
  if errorlevel 1 goto :novenv
  if exist ".venv\requirements_installed.txt" del ".venv\requirements_installed.txt"
)
set "VPY=.venv\Scripts\python.exe"

fc /b requirements.txt .venv\requirements_installed.txt >nul 2>nul
if errorlevel 1 (
  echo Installing / updating packages. You will see each download below;
  echo about 150 MB the first time, so this can take several minutes.
  echo.
  "%VPY%" -m pip install --upgrade pip --disable-pip-version-check --timeout 60 --retries 5
  "%VPY%" -m pip install --upgrade --prefer-binary --disable-pip-version-check --timeout 60 --retries 5 --log pip_install_log.txt -r requirements.txt
  if errorlevel 1 goto :pipfailed
  copy /y requirements.txt .venv\requirements_installed.txt >nul
  echo Packages installed.
)

"%VPY%" -c "import streamlit, numpy, pandas, scipy, plotly, matplotlib" >nul 2>nul
if errorlevel 1 (
  echo Some packages are missing; installing them again...
  del ".venv\requirements_installed.txt" >nul 2>nul
  "%VPY%" -m pip install --upgrade --prefer-binary --timeout 60 --retries 5 --log pip_install_log.txt -r requirements.txt
  if errorlevel 1 goto :pipfailed
  copy /y requirements.txt .venv\requirements_installed.txt >nul
)

echo.
echo Starting the app... it opens in your browser at http://localhost:8501
echo Keep this window open while you use it. Close it to stop.
echo.
"%VPY%" -m streamlit run app.py --server.address localhost --server.maxUploadSize 4096 --browser.gatherUsageStats false
echo.
echo The app stopped.
pause
exit /b 0

:nopython
echo Python 3.11, 3.12 or 3.13 was not found.
echo Install Python 3.13 from https://www.python.org/downloads/windows/
echo ("Windows installer (64-bit)") and tick "Add python.exe to PATH" on the
echo first installer screen. Then double-click this file again.
pause
exit /b 1

:novenv
echo Could not create the .venv folder here: %CD%
echo Move the pyphotometryanalysis folder to a normal folder you own
echo (e.g. Documents) and try again.
pause
exit /b 1

:pipfailed
echo.
echo Package installation FAILED (the reason is in the red text above, and in
echo pip_install_log.txt in this folder).
echo Common causes: no internet / a proxy at work, or a Python version that is
echo too new. Send pip_install_log.txt (in this folder) if it keeps failing.
pause
exit /b 1

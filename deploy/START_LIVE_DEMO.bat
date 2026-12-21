@echo off
rem ==== Live PPE demo ===========================================================
rem Double-click this file. It starts the dashboard (if it is not already running) and
rem opens it in the browser. In the dashboard, pick a video under "Video source" and
rem press Start; press Stop or pick another video to switch.
rem ==============================================================================
cd /d "%~dp0.."
rem Python: the repo's own venv if there is one, else %USERPROFILE%\ppe_env, else python on PATH
set "PY=python"
if exist "%USERPROFILE%\ppe_env\Scripts\python.exe" set "PY=%USERPROFILE%\ppe_env\Scripts\python.exe"
if exist "venv\Scripts\python.exe" set "PY=%CD%\venv\Scripts\python.exe"
set "PYTHONIOENCODING=utf-8"

netstat -ano | findstr ":8501" | findstr "LISTENING" >nul
if errorlevel 1 (
  echo Starting the dashboard...
  start "PPE dashboard (close this window to stop the dashboard)" /min "%PY%" -m streamlit run deploy\dashboard.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false -- --store deploy\store_live
  ping -n 9 127.0.0.1 >nul
)
start "" http://127.0.0.1:8501

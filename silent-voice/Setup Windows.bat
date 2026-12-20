@echo off
setlocal
cd /d "%~dp0"
if not exist "venv-live\Scripts\python.exe" (
    py -3.11 -m venv venv-live
    if errorlevel 1 goto fail
)
"venv-live\Scripts\python.exe" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
"venv-live\Scripts\python.exe" -m pip install -r requirements-desktop.txt
if errorlevel 1 goto fail
"venv-live\Scripts\python.exe" -B setup_assets.py %*
if errorlevel 1 goto fail
echo Setup complete.
exit /b 0
:fail
echo Setup failed. See the error above.
exit /b 1

@echo off
cd /d "%~dp0"
set ONEDNN_PRIMITIVE_CACHE_CAPACITY=1
"venv-live\Scripts\python.exe" -B -m lipread.conversation %*
if errorlevel 1 pause

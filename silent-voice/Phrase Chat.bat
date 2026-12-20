@echo off
cd /d "%~dp0"
"venv-live\Scripts\python.exe" -B -m lipread.phrase_chat %*
if errorlevel 1 pause

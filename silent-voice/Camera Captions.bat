@echo off
cd /d "%~dp0"
"venv-live\Scripts\python.exe" -m lipread.chat %*
if errorlevel 1 pause

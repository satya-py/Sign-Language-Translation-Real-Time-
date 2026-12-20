@echo off
cd /d "%~dp0"
"venv-live\Scripts\python.exe" -B -m multi_voice.convert
pause

@echo off
rem One-command launcher: double-click or run `start.bat` from this folder.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*

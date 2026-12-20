@echo off
setlocal
cd /d "%~dp0"
echo Unplug the laptop charger and wall-powered accessories before attaching pads.
echo Close Camera Captions and the Arduino IDE. Use the A0-only sketch rig\uno_one_channel\uno_one_channel.ino.
choice /c 123 /m "Choose session (1 or 2 for training, 3 for testing)"
set "record_session=%errorlevel%"
if %record_session% GTR 3 exit /b 1
if %record_session% LSS 1 exit /b 1
if not exist logs mkdir logs
"venv-live\Scripts\python.exe" rig\signal_check.py logs\one-channel-check.npz --channels 1
if errorlevel 1 goto done
"venv-live\Scripts\python.exe" rig\signal_report.py logs\one-channel-check.npz
if errorlevel 1 goto done
choice /c YN /m "Does A0 say OK and respond to the cues?"
if errorlevel 2 goto done
"venv-live\Scripts\python.exe" recorder\record.py --channels 1 --speaker presenter --root recordings\one_channel --session %record_session% --width 640 --height 480
:done
pause

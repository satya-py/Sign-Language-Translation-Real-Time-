@echo off
cd /d "%~dp0"
call "Camera Captions.bat" --cam 0 --cpu --no-final --no-emotion --size 640x480 --preview-hz 8 --tick-ms 200 --face-adapter "checkpoints\a0_session01\face_6.pth"

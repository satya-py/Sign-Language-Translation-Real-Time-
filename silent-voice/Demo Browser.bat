@echo off
setlocal
cd /d "%~dp0"
set RECLAIM_WORKDIR=%CD%
set BIND=127.0.0.1
set ONEDNN_PRIMITIVE_CACHE_CAPACITY=1
set CUDNN_CONV_WSCAP_DBG=64
echo When ready, open http://127.0.0.1:7860 in Chrome
"venv-live\Scripts\python.exe" -B -m space_demo.server
if errorlevel 1 pause

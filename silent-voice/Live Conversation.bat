@echo off
setlocal
cd /d "%~dp0"
set ONEDNN_PRIMITIVE_CACHE_CAPACITY=1
set CUDNN_CONV_WSCAP_DBG=64
set TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT=8
"venv-live\Scripts\python.exe" -B -m lipread.conversation --continuous %*
if errorlevel 1 pause

# One-command setup + launch for the SignBridge AI live web app.
#   .\start.ps1                 install deps if needed, then run the server
#   .\start.ps1 -RunTests       run the offline test suite with coverage first
#   .\start.ps1 -Port 8000       choose the port (default 8000)
#
# Works from a clean machine: it creates .venv inside this folder on first run,
# installs requirements.txt, checks the two model files and .env, then starts
# uvicorn and opens the browser at the printed URL.
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [switch]$RunTests,
    [switch]$SkipBrowser
)

$ErrorActionPreference = "Stop"
$Live = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Live

# ---- Python environment -----------------------------------------------------
# Reuse the demo venv when present, otherwise create a local one.
$VenvPython = Join-Path $Live ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "[setup] creating virtual environment in .venv" -ForegroundColor Cyan
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.11+ must be installed and on PATH." }
}
$Python = $VenvPython

Write-Host "[setup] checking dependencies (first run downloads ~2 GB of ML wheels)" -ForegroundColor Cyan
& $Python -m pip install --quiet --disable-pip-version-check -r (Join-Path $Live "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "pip install failed." }

# ---- required files ---------------------------------------------------------
foreach ($model in @(
    (Join-Path $Live "models\signs.pt"),
    (Join-Path (Split-Path -Parent $Live) "fingerspell\action.h5")
)) {
    if (-not (Test-Path $model)) { throw "Missing model file: $model" }
}

$envFile = Join-Path $Live ".env"
if (-not (Test-Path $envFile)) {
    Copy-Item (Join-Path $Live ".env.example") $envFile
    Write-Warning "Created .env from .env.example - add your GROQ_API_KEY for translations."
}

# ---- optional test gate -----------------------------------------------------
if ($RunTests) {
    Write-Host "[tests] running offline suite with coverage" -ForegroundColor Cyan
    & $Python -m pytest
    if ($LASTEXITCODE -ne 0) { throw "Tests failed; server not started." }
}

# ---- launch -----------------------------------------------------------------
$Url = "http://127.0.0.1:$Port"
if (-not $SkipBrowser) {
    Start-Process $Url   # opens even before the server is warm; refresh if needed
}
Write-Host "[run] starting SignBridge AI at $Url (model warm-up takes ~1 min)" -ForegroundColor Green
& $Python (Join-Path $Live "server.py") --host 127.0.0.1 --port $Port --threshold 0.50 --pause 1.8

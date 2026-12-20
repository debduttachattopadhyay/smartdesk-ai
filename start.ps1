# Starts SmartDesk AI at http://localhost:8000. Creates the venv and search index on first run.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
# The venv lives outside OneDrive so thousands of package files are not synced.
$venv = Join-Path $HOME '.venvs\smartdesk-ai'
$py = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path $py)) {
    python -m venv $venv
    & $py -m pip install -r requirements.txt
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
if (-not (Test-Path chroma_db)) {
    & $py -m app.kb.ingest
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& $py -m uvicorn app.main:app --port 8000

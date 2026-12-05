# Build the interface and serve the local codec. AI-assisted by OpenAI ChatGPT/Codex.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonExe = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Create the project .venv and install requirements.txt first; see SETUP.md.'
}
$npmExecutable = (Get-Command npm.cmd -ErrorAction SilentlyContinue).Source
if (-not $npmExecutable) {
    $npmExecutable = Join-Path $env:ProgramFiles 'nodejs\npm.cmd'
}
if (-not (Test-Path -LiteralPath $npmExecutable)) {
    throw 'Node.js and npm are required to build project_ui.'
}
$env:Path = (Split-Path -Parent $npmExecutable) + ';' + $env:Path
Push-Location -LiteralPath (Join-Path $PSScriptRoot 'project_ui')
try {
    if (-not (Test-Path -LiteralPath 'node_modules')) {
        & $npmExecutable ci
        if ($LASTEXITCODE -ne 0) { throw 'npm ci failed.' }
    }
    & $npmExecutable run build
    if ($LASTEXITCODE -ne 0) { throw 'UI build failed.' }
} finally {
    Pop-Location
}
Write-Host 'Open http://127.0.0.1:8000 after the server starts. Press Ctrl+C to stop.'
& $pythonExe src/server.py

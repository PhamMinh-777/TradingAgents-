param([switch]$Docker, [switch]$OpenBrowser, [switch]$PickModel, [string]$Model = '', [string]$OllamaUrl = '')
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if ($Docker) {
        $files = @('-f', 'compose.yaml')
        if (Test-Path '.cache/web-wheels/scikit_learn-*.whl') {
            $files += @('-f', 'compose.offline.yaml')
        }
        docker compose --env-file config/compose.env @files up -d --build --wait web
        if ($LASTEXITCODE -ne 0) { throw 'Docker Compose failed. Check Docker Desktop and docker compose logs web.' }
        Write-Output 'http://127.0.0.1:8501'
        if ($OpenBrowser) { Start-Process 'http://127.0.0.1:8501' }
    } else {
        $options = @('--no-auto-sync')
        if ($OpenBrowser) { $options += '--open-browser' }
        if ($PickModel) { $options += '--pick-model' }
        if ($Model) { $options += @('--model', $Model) }
        if ($OllamaUrl) { $options += @('--ollama-url', $OllamaUrl) }
        & .\.venv\Scripts\python.exe -X utf8 -m src.web.server @options
        if ($LASTEXITCODE -ne 0) { throw 'Web server failed.' }
    }
} finally {
    Pop-Location
}

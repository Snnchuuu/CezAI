param(
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"

$project = (Resolve-Path "$PSScriptRoot\..\..").Path

if (-not $Python) {
    $Python = Join-Path $project ".venv\Scripts\python.exe"
}

$downloads = Join-Path $env:LOCALAPPDATA "CezAI-OCR-Downloads"
$destination = Join-Path $env:LOCALAPPDATA "CezAI-OCR\CPU"

$wheels = Join-Path $downloads "wheels"
$modelSource = Join-Path $downloads "latin-model"

$worker = Join-Path $destination "venv\Scripts\python.exe"
$model = Join-Path $destination "latin-model"
$cache = Join-Path $destination "cache"

$manifest = Get-Content "$PSScriptRoot\model-manifest.json" -Raw |
    ConvertFrom-Json

if (-not (Test-Path $destination)) {

    Write-Host "[PaddleOCR] Downloading dependencies..."

    New-Item -ItemType Directory -Force $wheels | Out-Null
    New-Item -ItemType Directory -Force $modelSource | Out-Null

    & $Python -m pip download `
        --require-hashes `
        --only-binary=:all: `
        --index-url https://pypi.org/simple `
        -r "$PSScriptRoot\requirements.lock" `
        --dest $wheels

    if ($LASTEXITCODE -ne 0) {
        throw "Paddle dependency download failed."
    }

    foreach ($entry in $manifest) {
        $target = Join-Path $modelSource $entry.file

        Invoke-WebRequest -UseBasicParsing `
            -Uri $entry.url -OutFile $target

        if ((Get-FileHash $target -Algorithm SHA256).Hash -ne $entry.sha256) {
            throw "Model hash mismatch: $($entry.file)"
        }
    }

    & $Python -B "$PSScriptRoot\setup_worker.py" `
        --destination $destination `
        --wheelhouse $wheels `
        --model-source $modelSource

    if ($LASTEXITCODE -ne 0) {
        throw "Paddle installation failed."
    }
}

if (-not (Test-Path $worker)) {
    throw "Paddle environment is incomplete: $destination"
}

foreach ($entry in $manifest) {
    $target = Join-Path $model $entry.file

    if (-not (Test-Path $target)) {
        throw "Missing Paddle model: $target"
    }

    if ((Get-FileHash $target -Algorithm SHA256).Hash -ne $entry.sha256) {
        throw "Installed model hash mismatch."
    }
}

& $worker -m pip check

if ($LASTEXITCODE -ne 0) {
    throw "Paddle dependency validation failed."
}

$env:DISABLE_MODEL_SOURCE_CHECK = "True"

$result = '{"stop":true}' | & $worker -B `
    "$project\cezai\vision\paddle_worker.py" `
    --model-directory $model `
    --cpu-threads 4

if ($LASTEXITCODE -ne 0 -or
    -not ($result -match '"kind":\s*"ready"')) {
    throw "Paddle worker smoke test failed."
}

New-Item -ItemType Directory -Force $cache | Out-Null

Push-Location $project

try {
    & $Python -c "import sys; from cezai.ui.ocr_config import OCRConfiguration; OCRConfiguration(worker_python=sys.argv[1], model_directory=sys.argv[2], cache_directory=sys.argv[3]).save_paths()" $worker $model $cache

    if ($LASTEXITCODE -ne 0) {
        throw "OCR configuration failed."
    }
}
finally {
    Pop-Location
}

Write-Host "[PaddleOCR] Ready." -ForegroundColor Green

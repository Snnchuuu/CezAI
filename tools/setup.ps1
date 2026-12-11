$ErrorActionPreference = "Stop"

$project = (Resolve-Path "$PSScriptRoot\..").Path
Set-Location $project

function Assert-Success {
    param([string]$Message)
    if ($LASTEXITCODE -ne 0) {
        throw $Message
    }
}

$python = Join-Path $project ".venv\Scripts\python.exe"

Write-Host "[CezAI] Checking environment..."

if (-not (Test-Path $python)) {
    py -3.12 -c "import struct; assert struct.calcsize('P') == 8"
    Assert-Success "Python 3.12 x64 is required."

    py -3.12 -m venv .venv
    Assert-Success "Virtual environment creation failed."
}

& $python -c "import sys,struct; assert sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8"
Assert-Success "Invalid Python environment."

& $python -c "import sys,importlib.metadata as m; versions={d.metadata['Name'].lower():d.version.split('+')[0] for d in m.distributions()}; sys.exit(0 if versions.get('torch')=='2.11.0' and versions.get('torchvision')=='0.26.0' else 1)" 2>$null

if ($LASTEXITCODE -ne 0) {

    $index = "https://download.pytorch.org/whl/cpu"

    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $gpuInfo = nvidia-smi | Out-String

        if ($gpuInfo -match 'CUDA (?:UMD )?Version:\s*(\d+\.\d+)') {
            if ([version]$Matches[1] -ge [version]"12.8") {
                $index = "https://download.pytorch.org/whl/cu128"
            }
        }
    }

    Write-Host "[CezAI] Installing PyTorch: $index"

    & $python -m pip install `
        torch==2.11.0 torchvision==0.26.0 `
        --index-url $index

    Assert-Success "PyTorch installation failed."
}

Write-Host "[CezAI] Checking dependencies..."

& $python -m pip install -r requirements.txt
Assert-Success "Dependency installation failed."

& $python -m pip check
Assert-Success "Dependency validation failed."

if (-not (Test-Path ".\models\plate_best.pt")) {
    throw "Missing team model: models/plate_best.pt"
}

if (-not (Test-Path ".\models\yolov8n.pt")) {
    Write-Host "[CezAI] Downloading YOLO model..."

    Push-Location ".\models"

    try {
        & $python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
        Assert-Success "YOLO download failed."
    }
    finally {
        Pop-Location
    }
}

Write-Host "[CezAI] Checking EasyOCR models..."

& $python -c "import easyocr; easyocr.Reader(['en'], gpu=False, download_enabled=True)"
Assert-Success "EasyOCR preparation failed."

Write-Host "[CezAI] Preparing PaddleOCR..."

& "$PSScriptRoot\paddle_cpu\setup_paddle.ps1" -Python $python

Write-Host "[CezAI] Checking main application..."

& $python -c "import torch,cv2,easyocr,ultralytics,sqlalchemy,bcrypt,fpdf,openpyxl; from PyQt6.QtWidgets import QApplication; from ultralytics import YOLO; YOLO('models/yolov8n.pt'); YOLO('models/plate_best.pt'); print('CUDA available:', torch.cuda.is_available())"
Assert-Success "Application validation failed."

Write-Host "[CezAI] Setup completed." -ForegroundColor Green

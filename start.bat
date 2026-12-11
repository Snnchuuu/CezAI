@echo off
setlocal
cd /d "%~dp0"

title CezAI
set "PYTHONUTF8=1"
set "DISABLE_MODEL_SOURCE_CHECK=True"

echo ========================================
echo              CezAI
echo ========================================

if /i "%~1"=="--repair" goto setup

if not exist ".venv\Scripts\python.exe" goto setup
if not exist ".venv\.cezai_setup_complete" goto setup
if not exist "models\yolov8n.pt" goto setup
if not exist "models\plate_best.pt" goto setup
if not exist "%LOCALAPPDATA%\CezAI-OCR\CPU\venv\Scripts\python.exe" goto setup
if not exist "%LOCALAPPDATA%\CezAI-OCR\CPU\latin-model\inference.pdiparams" goto setup
if not exist "%USERPROFILE%\.EasyOCR\model\craft_mlt_25k.pth" goto setup
if not exist "%USERPROFILE%\.EasyOCR\model\english_g2.pth" goto setup

goto launch

:setup
echo.
echo [CezAI] Preparing application...
echo First installation may take several minutes.

if exist ".venv\.cezai_setup_complete" del ".venv\.cezai_setup_complete"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "tools\setup.ps1"

if errorlevel 1 goto failed

echo verified>".venv\.cezai_setup_complete"

:launch
echo.
echo [CezAI] Starting application...

".venv\Scripts\python.exe" -m cezai.ui

if errorlevel 1 goto failed

exit /b 0

:failed
echo.
echo [CezAI] An error occurred.
echo Check the messages above.
pause
exit /b 1

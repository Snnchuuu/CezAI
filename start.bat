@echo off
setlocal
cd /d "%~dp0"

title CezAI
set "PYTHONUTF8=1"

echo ========================================
echo              CezAI
echo ========================================

if not defined EASYOCR_MODULE_PATH set "EASYOCR_MODULE_PATH=%USERPROFILE%\.EasyOCR"
if /i "%~1"=="--repair" goto setup

if not exist ".venv\Scripts\python.exe" goto setup
if not exist ".venv\.cezai_setup_complete" goto setup
if not exist "models\yolov8n.pt" goto setup
if not exist "models\plate_best.pt" goto setup
if not exist "%EASYOCR_MODULE_PATH%\model\craft_mlt_25k.pth" goto setup
if not exist "%EASYOCR_MODULE_PATH%\model\english_g2.pth" goto setup

goto launch

:setup
echo.
echo [CezAI] Uygulama hazirlaniyor...
echo Ilk kurulum birkac dakika surebilir.

if exist ".venv\.cezai_setup_complete" del ".venv\.cezai_setup_complete"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "tools\setup.ps1"

if errorlevel 1 goto failed

echo verified>".venv\.cezai_setup_complete"

:launch
echo.
echo [CezAI] Uygulama baslatiliyor...

".venv\Scripts\python.exe" -m cezai.ui

if errorlevel 1 goto failed

exit /b 0

:failed
echo.
echo [CezAI] Baslatma hatasi. Python 3.12 x64 ve model dosyalarini kontrol edin.
echo Kurulumu yeniden kontrol etmek icin start.bat --repair komutunu kullanin.
pause
exit /b 1

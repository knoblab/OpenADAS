@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo   OpenADAS / LaneVision - Model Installer
echo ==================================================
echo.

where uv >nul 2>nul
if errorlevel 1 (
    echo [ERROR] 'uv' is not installed or not in PATH.
    echo Install uv first: powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    pause
    exit /b 1
)

echo [1/2] Downloading LiteRT lane models (ufld.tflite, twinlite.tflite, yolox_tiny.tflite)...
uv run --python 3.12 scripts\download_models.py
if errorlevel 1 (
    echo [ERROR] Failed to download LiteRT models.
    pause
    exit /b 1
)

echo.
echo [2/2] Exporting YOLO11n / YOLO11s 640x384 ONNX models...
uv run --python 3.12 --with ultralytics --with onnx --with onnxslim scripts\export_yolo11.py
if errorlevel 1 (
    echo [ERROR] Failed to export YOLO11 ONNX models.
    pause
    exit /b 1
)

echo.
echo [DONE] All models are ready in .\models\
pause

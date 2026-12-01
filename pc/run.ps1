$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    # Stop any previous LaneVision python server listening on port 8000
    $existing = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
    foreach ($conn in $existing) {
        $proc = Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue
        if ($proc -and $proc.ProcessName -like "python*") {
            Write-Host "Stopping previous LaneVision server (PID $($proc.Id))..."
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 350
        }
    }

    if (-not (Test-Path "models\yolox_tiny.tflite") -or -not (Test-Path "models\twinlite.tflite")) {
        Write-Host "Downloading LiteRT models..."
        uv run --no-project python scripts\download_models.py
    }
    Set-Location "$Root\pc"
    uv run python -m lanevision
} finally {
    Pop-Location
}

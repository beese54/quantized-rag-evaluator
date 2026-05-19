# Launch both MLflow (port 5000) and Phoenix (port 6006) dashboards
# Usage: powershell -File start_all.ps1

Write-Host "Starting all observability dashboards..." -ForegroundColor Cyan

# Start MLflow
$mlflow = "C:\Users\allti\anaconda3\envs\pub-rag-eval\Scripts\mlflow.exe"
try {
    $null = Invoke-WebRequest -Uri "http://localhost:5000" -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
    Write-Host "MLflow already running at http://localhost:5000" -ForegroundColor Yellow
} catch {
    if (Test-Path $mlflow) {
        Start-Process -FilePath $mlflow -ArgumentList "ui", "--host", "127.0.0.1", "--port", "5000" `
            -WorkingDirectory $PSScriptRoot -WindowStyle Minimized
        Write-Host "MLflow starting on http://localhost:5000 ..." -ForegroundColor Cyan
    } else {
        Write-Host "WARNING: mlflow.exe not found at $mlflow" -ForegroundColor Red
    }
}

# Start Phoenix
$phoenix = "C:\Users\allti\anaconda3\envs\pub-rag-eval\Scripts\phoenix.exe"
try {
    $null = Invoke-WebRequest -Uri "http://localhost:6006" -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
    Write-Host "Phoenix already running at http://localhost:6006" -ForegroundColor Yellow
} catch {
    if (Test-Path $phoenix) {
        Start-Process -FilePath $phoenix -ArgumentList "serve", "--port", "6006" `
            -WorkingDirectory $PSScriptRoot -WindowStyle Minimized
        Write-Host "Phoenix starting on http://localhost:6006 ..." -ForegroundColor Cyan
    } else {
        Write-Host "WARNING: phoenix.exe not found at $phoenix" -ForegroundColor Red
        Write-Host "Install with: pip install arize-phoenix" -ForegroundColor Yellow
    }
}

# Wait for both servers
Write-Host "`nWaiting for servers to be ready..."
$mlflowReady = $false
$phoenixReady = $false
for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Seconds 1
    if (-not $mlflowReady) {
        try { $null = Invoke-WebRequest -Uri "http://localhost:5000" -TimeoutSec 1 -UseBasicParsing -ErrorAction Stop; $mlflowReady = $true } catch {}
    }
    if (-not $phoenixReady) {
        try { $null = Invoke-WebRequest -Uri "http://localhost:6006" -TimeoutSec 1 -UseBasicParsing -ErrorAction Stop; $phoenixReady = $true } catch {}
    }
    if ($mlflowReady -and $phoenixReady) { break }
}

if ($mlflowReady)  { Write-Host "MLflow  ready → http://localhost:5000" -ForegroundColor Green; Start-Process "http://localhost:5000" }
if ($phoenixReady) { Write-Host "Phoenix ready → http://localhost:6006" -ForegroundColor Green; Start-Process "http://localhost:6006" }
if (-not $mlflowReady)  { Write-Host "MLflow  did not start in time. Open http://localhost:5000 manually." -ForegroundColor Red }
if (-not $phoenixReady) { Write-Host "Phoenix did not start in time. Open http://localhost:6006 manually." -ForegroundColor Red }

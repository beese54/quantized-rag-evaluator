# Start MLflow UI for the quantized RAG evaluator project
# Usage: Right-click > Run with PowerShell, or: powershell -File start_mlflow.ps1

$mlflow = "C:\Users\allti\anaconda3\envs\pub-rag-eval\Scripts\mlflow.exe"
$port   = 5000
$url    = "http://localhost:$port"

# Check if already running
try {
    $null = Invoke-WebRequest -Uri $url -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
    Write-Host "MLflow UI already running at $url" -ForegroundColor Yellow
    Start-Process $url
    exit 0
} catch { }

if (-not (Test-Path $mlflow)) {
    Write-Host "ERROR: mlflow.exe not found at $mlflow" -ForegroundColor Red
    exit 1
}

Write-Host "Starting MLflow UI on $url ..." -ForegroundColor Cyan
Start-Process -FilePath $mlflow `
    -ArgumentList "ui", "--host", "127.0.0.1", "--port", $port `
    -WorkingDirectory $PSScriptRoot `
    -WindowStyle Minimized

# Wait for server to be ready (up to 15s)
$ready = $false
for ($i = 0; $i -lt 15; $i++) {
    Start-Sleep -Seconds 1
    try {
        $null = Invoke-WebRequest -Uri $url -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        $ready = $true
        break
    } catch { }
}

if ($ready) {
    Write-Host "MLflow UI is ready. Opening $url ..." -ForegroundColor Green
    Start-Process $url
} else {
    Write-Host "Server did not respond within 15s. Try opening $url manually." -ForegroundColor Red
}

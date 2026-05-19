# Start Arize Phoenix UI for the quantized RAG evaluator project
# Usage: Right-click > Run with PowerShell, or: powershell -File start_phoenix.ps1

$phoenix = "C:\Users\allti\anaconda3\envs\pub-rag-eval\Scripts\phoenix.exe"
$port    = 6006
$url     = "http://localhost:$port"

# Check if already running
try {
    $null = Invoke-WebRequest -Uri $url -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
    Write-Host "Phoenix UI already running at $url" -ForegroundColor Yellow
    Start-Process $url
    exit 0
} catch { }

if (-not (Test-Path $phoenix)) {
    Write-Host "ERROR: phoenix.exe not found at $phoenix" -ForegroundColor Red
    Write-Host "Install with: pip install arize-phoenix" -ForegroundColor Yellow
    exit 1
}

Write-Host "Starting Arize Phoenix UI on $url ..." -ForegroundColor Cyan
Start-Process -FilePath $phoenix -ArgumentList "serve", "--port", $port `
    -WorkingDirectory $PSScriptRoot -WindowStyle Minimized

# Wait for server to be ready (up to 20s)
$ready = $false
for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Seconds 1
    try {
        $null = Invoke-WebRequest -Uri $url -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        $ready = $true
        break
    } catch { }
}

if ($ready) {
    Write-Host "Phoenix UI is ready. Opening $url ..." -ForegroundColor Green
    Start-Process $url
} else {
    Write-Host "Server did not respond within 20s. Try opening $url manually." -ForegroundColor Red
}

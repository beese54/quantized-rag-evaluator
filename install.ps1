# Quantized RAG Evaluator — one-click environment setup
# Run this in PowerShell from the project root:
#   .\install.ps1
#
# Or right-click the file → "Run with PowerShell"

Write-Host "`n=== PUB RAG Evaluator Setup ===" -ForegroundColor Cyan

# ── Step 1: Create conda environment ─────────────────────────────────────────
Write-Host "`n[1/4] Creating conda environment 'pub-rag-eval' (Python 3.11)..." -ForegroundColor Yellow
conda create -n pub-rag-eval python=3.11 -y
if (-not $?) { Write-Host "ERROR: conda create failed. Is Anaconda/Miniconda installed and on PATH?" -ForegroundColor Red; exit 1 }

# ── Step 2: Install PyTorch with CUDA 12.4 ───────────────────────────────────
Write-Host "`n[2/4] Installing PyTorch with CUDA 12.4 (for RTX 4060/4070/4080)..." -ForegroundColor Yellow
conda run -n pub-rag-eval pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
if (-not $?) { Write-Host "ERROR: PyTorch install failed." -ForegroundColor Red; exit 1 }

# ── Step 3: Install project dependencies ─────────────────────────────────────
Write-Host "`n[3/4] Installing project dependencies from requirements.txt..." -ForegroundColor Yellow
conda run -n pub-rag-eval pip install -r requirements.txt
if (-not $?) { Write-Host "ERROR: pip install failed." -ForegroundColor Red; exit 1 }

# ── Step 4: Hardware check ────────────────────────────────────────────────────
Write-Host "`n[4/4] Running hardware check..." -ForegroundColor Yellow
conda run -n pub-rag-eval python src/utils/hardware_check.py

Write-Host "`n=== Setup complete! ===" -ForegroundColor Green
Write-Host @"

Next steps:
  1. Place your PUB PDF files in: data\raw\pub_documents\
  2. Run: conda activate pub-rag-eval
  3. Run: python src\data_prep\auto_metadata.py
  4. Open metadata.csv and fill in the 'title' and 'source_url' columns
  5. Run: python src\rag\build_index.py

"@ -ForegroundColor Cyan

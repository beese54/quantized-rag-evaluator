# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

Measures how LLM answer quality changes as Qwen2.5-1.5B-Instruct is quantized from BF16 → INT8 → INT4 NF4 on a RAG pipeline over 14 PUB Singapore annual reports (2012–2025). The embedding model (BAAI/bge-small-en-v1.5) is held fixed across all experiments to isolate quantization effects.

## Environment

- **Conda env:** `pub-rag-eval` (Python 3.11, CUDA 12.4)
- **Windows paths:** Use `& 'C:\Users\allti\anaconda3\envs\pub-rag-eval\python.exe'` or `& 'C:\Users\allti\anaconda3\envs\pub-rag-eval\Scripts\streamlit.exe'` when running outside the activated env
- **Required env var:** `ANTHROPIC_API_KEY` in `.env` — powers the Claude Haiku LLM judge; load via `python-dotenv`
- **PyTorch must be installed before requirements.txt:** `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124`

## Key Commands

```powershell
# Build FAISS index (one-time, or after changing chunk settings)
python src/rag/build_index.py

# Run a single experiment
python src/evaluation/run_eval.py --experiment bf16_baseline
python src/evaluation/run_eval.py --experiment int8
python src/evaluation/run_eval.py --experiment int4_nf4

# Run all three sequentially (default)
python src/evaluation/run_eval.py

# Automated loop: eval + failure analysis + optional RAG grid search
python run_loop.py --experiment int4_nf4 --iterations 3 --tune-rag

# Streamlit dashboard
& 'C:\Users\allti\anaconda3\envs\pub-rag-eval\Scripts\streamlit.exe' run streamlit_app.py --server.port 8501

# MLflow UI
mlflow ui   # → http://localhost:5000

# Phoenix traces
phoenix serve --port 6006   # → http://localhost:6006

# Both dashboards at once (Windows)
.\start_all.ps1

# Hardware check
python src/utils/hardware_check.py

# Tests
pytest tests/test_metrics.py -v
```

## Pipeline Architecture

```
data/raw/pub_documents/*.pdf
        ↓  (src/data_prep/load_documents.py — pypdf page extraction, NOT SimpleDirectoryReader)
list[Document] with {file_name, page_num} metadata
        ↓  (src/rag/build_index.py)
FAISS index at indexes/pub_rag_index/  ← shared across ALL experiments
        ↓  (src/rag/retrieve.py)
top_k=5 chunks + context string + source list
        ↓  (src/models/generation.py)
answer string + latency + token counts
        ↓  (src/evaluation/metrics.py)
rule-based scores: keyword_recall, token_overlap, citation_present, source_file_match
        ↓  (src/evaluation/llm_judge.py — Claude Haiku)
LLM scores: correctness/faithfulness/completeness/relevance/citation_accuracy (1–5) + hallucination_detected
        ↓
data/eval/predictions_{exp_name}.jsonl  ← read by Streamlit dashboard
MLflow run (mlruns/)                    ← aggregate metrics + artifacts
```

`run_eval.py` is the main orchestrator. It loads one model at a time, loops over `data/eval/pub_qa_eval.jsonl` (30 Q&A pairs), collects all scores, saves per-question JSONL, then logs aggregates to MLflow.

## Config Files

| File | Controls |
|---|---|
| `configs/model_configs.yaml` | LLM name, quantization flags per experiment (bf16/int8/int4_nf4) |
| `configs/rag_config.yaml` | chunk_size (512), chunk_overlap (64), top_k (5), embedding device |
| `configs/eval_config.yaml` | MLflow URI, LLM judge model, Phoenix enabled flag |

Phoenix tracing is disabled by default (`enabled: false` in eval_config.yaml) — enabling it floods logs when Phoenix isn't running.

## Quantization Configs

Defined in `src/models/quantization_configs.py`, applied in `src/models/load_model.py`:
- **bf16_baseline** — `torch_dtype=bfloat16`, no BitsAndBytes
- **int8** — `load_in_8bit=True`
- **int4_nf4** — `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, double quantization enabled

## FAISS Index

- Built from 1,389 chunks across 852 readable pages from 14 PDFs
- **Must use pypdf** (`src/data_prep/load_documents.py`) — SimpleDirectoryReader pulls XMP image metadata as text, poisoning the index
- To rebuild: delete `indexes/` and run `python src/rag/build_index.py`
- The index is shared; changing the LLM never requires rebuilding

## Prediction Files

- `data/eval/predictions_{exp_name}.jsonl` — one JSON object per question, all metric fields present
- `data/eval/last_predictions.jsonl` — overwritten on every run (latest experiment)
- Streamlit reads these directly; re-running an experiment overwrites the file

## Hallucination Rate Context

The 77–83% hallucination rate is a **retrieval problem**, not a quantization problem. The 14 annual reports (2012–2025) cover the same programmes with different numbers each year. FAISS retrieves chunks from different editions; the model picks the wrong year's statistic, which the LLM judge flags as hallucination even though the number exists in the corpus. Retrieval fixes (hybrid BM25+FAISS, year-metadata filtering) are the highest-leverage improvement.

## Measured Results (30-question eval, May 2026)

| Experiment | VRAM | Latency/Q | Keyword Recall | Faithfulness | Correctness | Hallucination Rate |
|---|---|---|---|---|---|---|
| BF16 | 2,944 MB | 8.8 s | 0.633 | 2.33/5 | 2.90/5 | 80% |
| INT8 | 1,714 MB | 30.6 s | 0.636 | 2.27/5 | 2.90/5 | 83% |
| INT4 NF4 | 1,103 MB | 13.4 s | **0.644** | **2.53/5** | **3.07/5** | **77%** |

INT4 NF4 wins on every quality metric and uses 62% less VRAM than BF16. INT8 is worst-of-both-worlds at 1.5B parameters — 3.5× slower than INT4 due to per-layer dequantization, no quality gain.

## Docker

Three services in `docker-compose.yml`: `rag-eval` (GPU, port 6006), `streamlit` (GPU, port 8501), `mlflow` (port 5000). HuggingFace model cache lives in named volume `model-cache:/app/models`. Data, indexes, outputs, and mlruns mount from the host.

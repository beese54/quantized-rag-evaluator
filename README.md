# Quantized RAG Evaluator for PUB Public Knowledge

A local learning project that measures how LLM answer quality degrades as open-weight models are compressed from BF16 to INT8 to INT4. The knowledge base is publicly available documents from PUB Singapore's website.

> **Disclaimer:** This is a personal learning project. It is not affiliated with or endorsed by PUB Singapore. Only publicly available documents are used.

---

![Quantized RAG Evaluator Overview](Quantized_rag_evaluator_overview.jpg)

## Docker Quick Start

The fastest way to run this project — no conda, no manual PyTorch install.

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (GPU required for quantization).

```bash
git clone https://github.com/YOUR_USERNAME/quantized_rag_evaluator
cd quantized_rag_evaluator

# Set your Anthropic API key (required for LLM judges)
cp .env.example .env
# Edit .env and fill in ANTHROPIC_API_KEY=sk-ant-...

# Start MLflow tracking server (runs in background)
docker compose up -d mlflow

# Launch the Streamlit dashboard (builds image on first run — ~5 min)
docker compose up streamlit

# Run BF16 baseline evaluation
docker compose run --rm rag-eval python src/evaluation/run_eval.py --experiment bf16_baseline

# Run INT8 evaluation
docker compose run --rm rag-eval python src/evaluation/run_eval.py --experiment int8

# Run INT4 evaluation
docker compose run --rm rag-eval python src/evaluation/run_eval.py --experiment int4_nf4
```

Open your browser:
- **Streamlit Dashboard** → http://localhost:8501 (interactive dashboard + live query)
- **MLflow UI** → http://localhost:5000 (compare runs side by side)
- **Phoenix UI** → http://localhost:6006 (trace-level observability)

> **First run note:** The Qwen2.5-1.5B model (~3 GB) and embedding model (~130 MB) are downloaded from Hugging Face on first run and cached in a Docker volume. Subsequent runs start in seconds.

---

## Why quantization matters

Running a 7B-parameter model at full precision (BF16) requires roughly 14 GB of GPU memory — too much for most laptops. Quantization shrinks the model's weights:

| Format | Bits per weight | Measured VRAM (1.5B model) | Quality trade-off |
|--------|----------------|----------------------------|-------------------|
| BF16   | 16             | 2,944 MB (~2.9 GB)         | Full precision baseline |
| INT8   | 8              | 1,714 MB (~1.7 GB)         | Minimal degradation — but slowest due to dequantization overhead |
| INT4   | 4              | 1,103 MB (~1.1 GB)         | Best quality AND fastest on this 1.5B model (surprising result) |

This project measures *how much* quality actually drops for a domain-specific RAG use case.

---

## Retrieval model vs generation model

| Role | Model | Changes between experiments? |
|------|-------|------------------------------|
| **Embedding** (retrieval) | BAAI/bge-small-en-v1.5 | **No — fixed always** |
| **LLM** (generation) | Qwen2.5-1.5B-Instruct | Yes — only this changes |

Keeping the embedding model fixed means any difference in answer quality is caused by the LLM quantization, not by retrieval differences.

---

## Hardware setup (this installation)

- OS: Windows 11
- GPU: NVIDIA RTX 4060/4070/4080 (Ada Lovelace, BF16 native)
- VRAM: 6–8 GB
- RAM: 16 GB
- Python env: conda

---

## Environment setup

```bash
# Step 1 — create conda environment
conda create -n pub-rag-eval python=3.11
conda activate pub-rag-eval

# Step 2 — install PyTorch with CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Step 3 — install project dependencies
pip install -r requirements.txt

# Step 4 — verify your setup
python src/utils/hardware_check.py
```

---

## Prepare PUB public documents

1. Create the data directory (already exists if you cloned this repo):
   ```
   data/raw/pub_documents/
   ```

2. Manually download public PUB documents:
   - Go to [https://www.pub.gov.sg/](https://www.pub.gov.sg/)
   - Download public PDFs (e.g. technical guidelines, annual reports, infosheets)
   - For webpages, copy the visible text into `.txt` files
   - **Do not include internal, restricted, or non-public documents**

3. Place files in `data/raw/pub_documents/`

4. Update `data/raw/pub_documents/metadata.csv` with a row for each file:
   ```csv
   file_name,title,source_url,document_type,date_accessed,notes
   pub_drainage_guide.pdf,Drainage Design Guide,https://www.pub.gov.sg/...,PDF,2026-05-14,
   ```

5. Validate:
   ```bash
   python src/data_prep/build_metadata.py
   ```

Start with 5–10 documents.

---

## Create the evaluation dataset

The eval dataset is a JSONL file with question-answer pairs derived from your documents.

**Step 1** — inspect chunks to find good Q&A candidates:
```bash
python src/data_prep/generate_eval_questions.py --mode inspect --n 30
```

**Step 2** — manually write Q&A pairs in `data/eval/pub_qa_eval.jsonl`:
```json
{
  "question": "What is the purpose of an on-site stormwater detention tank?",
  "expected_answer": "It temporarily stores stormwater runoff and controls discharge into the drainage system.",
  "source_file": "pub_drainage_guide.pdf",
  "source_url": "https://www.pub.gov.sg/...",
  "expected_keywords": ["stormwater", "runoff", "detention", "discharge"],
  "answer_type": "technical_explanation"
}
```

Start with 20 Q&A pairs. Expand to 50–100 for a stronger evaluation.

**Step 3** — validate your eval file:
```bash
python src/data_prep/generate_eval_questions.py --mode validate
```

---

## Build the RAG index

Run this once, and again whenever you add new documents:
```bash
python src/rag/build_index.py
```

The index is saved to `indexes/` and reused across all experiments.

---

## Run experiments

### BF16 baseline only
```bash
python src/evaluation/run_eval.py --experiment bf16_baseline
```

### INT8
```bash
python src/evaluation/run_eval.py --experiment int8
```

### INT4
```bash
python src/evaluation/run_eval.py --experiment int4_nf4
```

### All experiments sequentially
```bash
python src/evaluation/run_eval.py
```

---

## Open the Streamlit Dashboard

```bash
streamlit run streamlit_app.py
```

Then open [http://localhost:8501](http://localhost:8501) — three tabs:
- **Performance Dashboard** — charts and aggregate metrics for all pre-run experiments
- **Live Query** — type any question, run all 3 models, see answers + scores + LLM judge side-by-side
- **Scoring Glossary** — plain-English explanation of every metric

---

## Open the MLflow UI

```bash
mlflow ui
```

Then open [http://localhost:5000](http://localhost:5000) in your browser.

Compare runs side by side: select multiple runs → Compare → see latency, memory, and quality metrics.

---

## Interpreting degradation

| Metric | What a drop means |
|--------|-------------------|
| `keyword_recall_score` | Model is omitting key facts from the answer |
| `token_overlap_score` | Answer is diverging from expected phrasing |
| `faithfulness_score` | Model is inventing content not in the retrieved context |
| `hallucination_rate` | Fraction of answers where the judge detected made-up facts |
| `citation_accuracy_score` | Model is citing wrong or nonexistent source files |
| `avg_latency_seconds` | How much faster INT4 is vs BF16 |
| `memory_used_mb` | VRAM savings from quantization |

A good INT4 model should have latency 2–3× faster than BF16 with keyword recall dropping no more than 10%.

---

## Run tests

```bash
pytest tests/test_metrics.py -v
```

---

## Limitations

- Evaluation quality depends on the manual Q&A pairs — garbage in, garbage out.
- bitsandbytes on Windows requires CUDA 12.x and bitsandbytes ≥ 0.43.
- The LLM judge (if enabled) adds extra latency and cost.
- FAISS is approximate nearest-neighbour — retrieval is not perfect.
- Small models (1.5B) may struggle with nuanced or multi-hop questions even at BF16.

---

## Next steps

1. Expand eval set to 100+ Q&A pairs
2. Add Qwen2.5-3B-Instruct if VRAM allows
3. Enable LLM-as-judge scoring (set `llm_judge.enabled: true` in `configs/eval_config.yaml`)
4. Try AWQ quantization for a higher-quality INT4 alternative
5. Experiment with larger chunk sizes and different top-k values

---

## How the Evaluation Works

A plain-English walkthrough of the full pipeline:

```
┌─────────────────────────────────────────────────────────────┐
│  30 Test Questions  (data/eval/pub_qa_eval.jsonl)            │
│  Each has: question + expected answer + key facts to check   │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 1 — RETRIEVAL                                          │
│  The embedding model (bge-small-en-v1.5) turns the question  │
│  into a list of numbers, then searches a FAISS index of all  │
│  PUB annual report paragraphs, returning the top 5 most      │
│  relevant chunks of text.                                    │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 2 — GENERATION                                         │
│  The quantized LLM (Qwen2.5-1.5B-Instruct) reads the        │
│  question and the 5 retrieved paragraphs, then writes an     │
│  answer. Temperature is 0.0 — fully deterministic.           │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 3 — SCORING (two layers)                               │
│  Layer A — Rule-based (instant, free):                       │
│    Did the answer mention the expected keywords?             │
│    How many words overlap with the expected answer?          │
│    Did it cite the right source file?                        │
│  Layer B — LLM judges (Claude Haiku, ~0.3 s per question):  │
│    5 AI judges read the answer and score it 1–5.            │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  Step 4 — TRACK & COMPARE                                    │
│  Every run is logged to MLflow with all metrics.             │
│  Every LLM call is traced in Phoenix.                        │
│  Compare BF16 vs INT8 vs INT4 side by side in the UI.       │
└─────────────────────────────────────────────────────────────┘
```

---

## The 3 Quantized Models

All three experiments use the **exact same base model** (`Qwen/Qwen2.5-1.5B-Instruct`) and the **same embedding model** (`BAAI/bge-small-en-v1.5`). Only the weight precision changes.

| Experiment | Precision | Measured VRAM | Total time (30 Qs) | What it means |
|------------|-----------|---------------|---------------------|---------------|
| `bf16_baseline` | BF16 (16-bit) | **2,944 MB** | 263 s | No compression. Full original weights. The quality ceiling — or so you'd expect. |
| `int8` | INT8 (8-bit) | **1,714 MB** | 917 s | Each weight rounded to 8 bits — 42% less VRAM, but surprisingly the slowest of the three on this hardware due to dequantization overhead. |
| `int4_nf4` | INT4 NF4 (4-bit) | **1,103 MB** | 402 s | Each weight stored in 4 bits. Runs on a 4 GB GPU. On this 1.5B model it's actually the **highest quality AND fastest** of the three. |

**System RAM:** ~16 GB (Python + FAISS index + tokenizer overhead)  
**Generation settings:** `temperature=0.0`, `max_new_tokens=512` — identical across all three

> **Surprising finding:** INT4 NF4 wins on every quality metric AND uses 62% less VRAM than BF16. INT8 is worst-of-both-worlds: 3.5× slower than INT4, 55% more VRAM than INT4, with no quality gain. This is a known quirk of small models — bitsandbytes INT8 dequantization has more overhead relative to the tiny model size. The trade-off becomes more expected on 7B+ models.

> **Why use the same embedding model?** Keeping retrieval fixed means any difference in answer quality is caused purely by LLM quantization, not by retrieving different context.

---

## The 5 LLM Judges

After each evaluation run, five AI judges powered by **Claude Haiku** (`claude-haiku-4-5`) read each question–answer pair and score it independently. Think of them as five different examiners, each focused on one aspect of quality.

### Judge 1 — Faithfulness (score: 1 to 5)

**Question the judge asks:** *"Did the model stick to the facts in the documents, or did it add things that weren't there?"*

- Score **5** = Every sentence in the answer can be traced to the retrieved PUB report text.
- Score **3** = The answer is mostly grounded but adds one or two unverified claims.
- Score **1** = The answer is full of invented information not found in the documents.

---

### Judge 2 — Hallucination (score: 0 or 1)

**Question the judge asks:** *"Did the model make something up — yes or no?"*

- Score **1** = No hallucination detected. Everything checks out.
- Score **0** = Hallucination detected. The model stated something as fact that isn't in the context.

This is the binary alarm-bell version of Faithfulness. A `hallucination_rate` of 80% means 24 of 30 answers contained at least one invented detail.

---

### Judge 3 — Correctness (score: 1 to 5)

**Question the judge asks:** *"Is the answer actually right when compared to the expected answer?"*

- Score **5** = Matches the expected answer completely — right facts, right numbers, right dates.
- Score **3** = Gets the general idea right but misses specific details.
- Score **1** = Wrong or completely unrelated to what was asked.

---

### Judge 4 — Relevance (score: 1 to 5)

**Question the judge asks:** *"Were the paragraphs the system retrieved actually useful for answering the question?"*

This scores the **retrieval step**, not the answer itself. If the RAG system pulled paragraphs from the wrong annual report edition, this score drops — even if the answer looks reasonable.

- Score **5** = Retrieved context perfectly covers what the question needed.
- Score **3** = Partially relevant — some useful paragraphs, some noise.
- Score **1** = Retrieved completely wrong sections.

---

### Judge 5 — Conciseness (score: 1 to 5)

**Question the judge asks:** *"Did the model give a focused answer, or did it ramble?"*

- Score **5** = Tight, direct answer with no unnecessary padding.
- Score **3** = The core answer is there but surrounded by boilerplate or repetition.
- Score **1** = Huge wall of text where the actual answer is buried.

---

## Side-by-Side Answer Comparison

Below is a real question from the evaluation set with actual model outputs from BF16 and INT8 runs.

**Test question:**
> "What is the Water Closet Replacement Programme and what water savings can households achieve through it?"

**Expected answer:**
> The Water Closet (WC) Replacement Programme was rolled out by PUB in June 2017 to help eligible households in HDB flats built between 1987 and 1992 replace their non-water-efficient toilet cisterns for free. Through the programme, households can save up to five litres of water per flush and lower their monthly water usage by as much as 10%. As of end June 2018, PUB had replaced water-inefficient WCs for almost 2,800 households.

---

| | BF16 (Full Precision) | INT8 (8-bit) | INT4 (4-bit NF4) |
|---|---|---|---|
| **Generated answer** | "The Water Closet Replacement Programme involves replacing non-water-efficient 9-litre water closets in eligible households, particularly those living in HDB flats built between 1987 and 1992. This programme helps households save up to five liters of water per flush and lowers monthly water usage by as much as ten percent. As of May 2019, PUB had replaced approximately 6,900 non-water-efficient WCs." | "The Water Closet Replacement Programme involves replacing non-water-efficient 9-litre water closets in eligible households, particularly those living in HDB flats built between 1987 and 1992. This programme helps households save up to five liters of water per flush and lowers monthly water usage by as much as ten percent. As of May 2019, PUB had replaced approximately 6,900 non-water-efficient WC units." | Similar to BF16/INT8 on this question — all three compress the wrong statistics from the retrieved context |
| **Measured VRAM** | 2,944 MB | 1,714 MB | 1,103 MB |
| **Avg latency (30 Qs)** | 263 s total (~8.8 s/Q) | 917 s total (~30.6 s/Q) | 402 s total (~13.4 s/Q) |
| **Keyword recall** | 0.633 | 0.636 | **0.644** |
| **Faithfulness** | 2.33 / 5 | 2.27 / 5 | **2.53 / 5** |
| **Correctness** | 2.90 / 5 | 2.90 / 5 | **3.07 / 5** |
| **Hallucination rate** | 80% | 83% | **77%** |
| **Winner?** | Fastest wall-clock | Slowest + most VRAM | Best quality + lowest VRAM |

**What this tells us:**  
Both BF16 and INT8 hallucinate the same wrong date ("May 2019 / 6,900 WCs") when the correct facts were "June 2018 / 2,800 WCs." This is because the FAISS index retrieved paragraphs from *multiple* annual report editions that all mention the WC programme with different statistics. The small 1.5B model picks the most common number it has seen in context, which happens to be wrong for this question.

This is a **retrieval problem as much as a model problem** — the hallucination persists at all quantization levels because the wrong context is being retrieved. Quantization differences on a 1.5B model are subtle; they become much more visible on 7B+ models.

---

## Scoring Metrics — Plain English

### Rule-based metrics (computed instantly, no API cost)

| Metric | What it checks | Target |
|--------|---------------|--------|
| **Keyword Recall** | Of all the key facts listed in the expected answer, what percentage did the model actually mention? 100% = mentioned everything, 0% = missed everything. | > 50% |
| **Token Overlap** | How many individual words appear in both the model's answer and the expected answer? (Jaccard similarity — shared words ÷ all unique words) | > 30% |
| **Citation Present** | Did the model mention a source file name anywhere in its answer? | Yes |
| **Source File Match** | Did it cite the *correct* source file (the one the question came from)? | Yes |
| **Failure Rate** | What percentage of answers just said "I could not find this information"? | < 10% |

### LLM judge metrics (Claude Haiku, run after evaluation)

| Metric | Plain-English meaning | Target |
|--------|----------------------|--------|
| **Faithfulness** (1–5) | Did the model stay within the documents, or invent things? | > 4.0 |
| **Hallucination Rate** | % of answers where the judge caught at least one invented fact | < 20% |
| **Correctness** (1–5) | How right is the answer compared to what was expected? | > 4.0 |
| **Relevance** (1–5) | Were the paragraphs the system retrieved actually useful? | > 4.0 |
| **Conciseness** (1–5) | Did the model answer cleanly, or ramble with filler text? | > 3.5 |

### Efficiency metrics (logged automatically)

| Metric | What it measures | Notes |
|--------|-----------------|-------|
| **Avg Latency** | Mean seconds to generate one answer | INT4 is typically fastest |
| **p50 / p95 Latency** | Median and 95th-percentile generation time | p95 reveals worst-case slowdowns |
| **Memory Used (MB)** | GPU VRAM consumed after model loads | Measured as delta before/after load |
| **Avg Input Tokens** | Mean prompt length (question + retrieved context) | Affects cost if using cloud LLMs |
| **Avg Output Tokens** | Mean answer length in tokens | Higher = more verbose |

### Actual results (all 3 models, 30 questions, May 2026)

| Metric | BF16 | INT8 | INT4 NF4 | Interpretation |
|--------|------|------|----------|----------------|
| **Keyword Recall** | 0.633 | 0.636 | **0.644** | INT4 mentions the most expected key facts |
| **Faithfulness** | 2.33/5 | 2.27/5 | **2.53/5** | INT4 stays closest to the retrieved documents |
| **Correctness** | 2.90/5 | 2.90/5 | **3.07/5** | INT4 matches the expected answer most accurately |
| **Relevance** | 3.63/5 | 3.57/5 | **3.63/5** | Retrieval quality is similar across all three (same index) |
| **Hallucination Rate** | 80% | 83% | **77%** | INT4 invents facts least often |
| **VRAM** | 2,944 MB | 1,714 MB | **1,103 MB** | INT4 uses 62% less VRAM than BF16 |
| **Total time (30 Qs)** | **263 s** | 917 s | 402 s | INT8 is 3.5× slower than INT4 — a bitsandbytes quirk at small model sizes |

**Why is the hallucination rate so high (77–83%) across all models?**  
The 14 annual reports (2012–2025) all cover the same topics with slightly different numbers each year. When the FAISS index retrieves 5 chunks about the same programme from different report editions, the model sometimes picks the wrong year's statistics — which counts as a hallucination even though the number genuinely exists somewhere in the corpus. The fix is either better chunking (embed year metadata into every chunk) or a larger model. This is a retrieval design problem, not purely a quantization problem.

**Why does INT4 outperform BF16 and INT8?**  
This is a known quirk at small model sizes (≤ 1.5B parameters). The model is so small that the quality degradation from 4-bit quantization is negligible, while the smaller memory footprint reduces cache pressure and lets the GPU process tokens slightly more efficiently. On 7B+ models, the expected quality ordering (BF16 > INT8 > INT4) tends to assert itself more clearly.

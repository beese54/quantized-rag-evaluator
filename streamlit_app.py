"""
Quantized RAG Evaluator — Streamlit Dashboard
Tabs: Performance Dashboard | Live Query | Scoring Glossary
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Quantized RAG Evaluator",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
EXPERIMENT_ORDER = ["bf16_baseline", "int8", "int4_nf4"]

QUANT_LABELS = {
    "bf16_baseline": "BF16 — Full Precision",
    "int8": "INT8 — 8-bit",
    "int4_nf4": "INT4 NF4 — 4-bit",
}

# Measured VRAM from actual experiment runs
VRAM_MB = {"bf16_baseline": 2944, "int8": 1714, "int4_nf4": 1103}

PRED_DIR = Path("data/eval")
CACHE_MODELS = os.getenv("CACHE_MODELS", "true").lower() == "true"


# ── Config loaders (cached data — fast, serialisable) ─────────────────────────

@st.cache_data
def load_model_configs() -> dict:
    with open("configs/model_configs.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {exp["name"]: exp for exp in cfg["experiments"]}


@st.cache_data
def load_eval_config() -> dict:
    with open("configs/eval_config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data
def load_eval_questions() -> list[dict]:
    path = PRED_DIR / "pub_qa_eval.jsonl"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@st.cache_data
def load_all_predictions() -> dict[str, list[dict]]:
    """Return {experiment_name: [prediction_dicts]} for each found JSONL file."""
    results: dict[str, list[dict]] = {}
    for exp in EXPERIMENT_ORDER:
        path = PRED_DIR / f"predictions_{exp}.jsonl"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            preds = [json.loads(line) for line in f if line.strip()]
        if preds:
            results[exp] = preds
    return results


# ── Model / retriever loaders (resource-cached — survives reruns) ─────────────

@st.cache_resource(show_spinner=False)
def get_retriever():
    from src.rag.retrieve import load_retriever
    return load_retriever()


@st.cache_resource(show_spinner=False)
def get_model_cached(experiment_name: str):
    """Load and cache a quantized model + its config dict."""
    from src.models.load_model import load_model_and_tokenizer
    cfg = load_model_configs()[experiment_name]
    model, tokenizer = load_model_and_tokenizer(cfg)
    return model, tokenizer, cfg


# ── Helpers ───────────────────────────────────────────────────────────────────

def safe_mean(preds: list[dict], key: str) -> float | None:
    vals = [p[key] for p in preds if key in p and p[key] is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def compute_aggregate(preds: list[dict]) -> dict:
    halluc = sum(1 for p in preds if p.get("hallucination_detected") is True)
    return {
        "n": len(preds),
        "keyword_recall": safe_mean(preds, "keyword_recall"),
        "token_overlap": safe_mean(preds, "token_overlap"),
        "latency_s": safe_mean(preds, "latency_seconds"),
        "faithfulness": safe_mean(preds, "faithfulness"),
        "correctness": safe_mean(preds, "correctness"),
        "completeness": safe_mean(preds, "completeness"),
        "relevance": safe_mean(preds, "relevance"),
        "citation_accuracy": safe_mean(preds, "citation_accuracy"),
        "hallucination_rate": round(halluc / len(preds), 3) if preds else None,
    }


def run_single_model(
    question: str,
    experiment_name: str,
    expected_answer: str,
    expected_keywords: list[str],
    expected_source: str,
    judge_config: dict,
    include_judge: bool,
) -> dict:
    """Retrieve → generate → score for one model on one question."""
    from src.evaluation.llm_judge import run_judge
    from src.evaluation.metrics import compute_all_rule_based, compute_ground_truth_metrics
    from src.models.generation import generate_answer
    from src.rag.retrieve import retrieve

    result: dict = {"experiment": experiment_name, "error": None}

    try:
        # Retrieval (shared FAISS index, cached)
        retriever = get_retriever()
        nodes, context_str, sources = retrieve(retriever, question)
        result["retrieved_context"] = context_str
        result["retrieved_sources"] = sources
        result["num_chunks"] = len(nodes)

        # Generation
        if CACHE_MODELS:
            model, tokenizer, model_cfg = get_model_cached(experiment_name)
        else:
            from src.models.load_model import load_model_and_tokenizer
            model_cfg = load_model_configs()[experiment_name]
            model, tokenizer = load_model_and_tokenizer(model_cfg)

        gen = generate_answer(question, context_str, model_cfg, model, tokenizer, sources)
        result.update(gen)

        if not CACHE_MODELS:
            del model, tokenizer
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

        # Rule-based scores (free, instant)
        rule_scores = compute_all_rule_based(
            gen["answer"],
            expected_keywords,
            sources,
            expected_source=expected_source,
        )
        result.update(rule_scores)

        # Ground-truth scores (only if eval question matched)
        if expected_answer:
            gt = compute_ground_truth_metrics(gen["answer"], expected_answer, expected_keywords)
            result.update(gt)

        # LLM judge (calls Claude Haiku)
        if include_judge:
            judge = run_judge(
                question=question,
                expected_answer=expected_answer or "(no reference answer provided)",
                generated_answer=gen["answer"],
                retrieved_context=context_str,
                retrieved_sources=sources,
                judge_config=judge_config,
            )
            result.update(judge)

    except Exception as exc:
        result["error"] = str(exc)

    return result


# ── Glossary (static) ─────────────────────────────────────────────────────────

GLOSSARY = [
    ("Keyword Recall", "Rule-based", "Of all the key facts expected, what % did the model mention?", "> 50%"),
    ("Token Overlap", "Rule-based", "How many words appear in both the model's answer and the expected answer? (Jaccard similarity — shared words ÷ all unique words)", "> 30%"),
    ("Citation Present", "Rule-based", "Did the model mention any retrieved source file name in its answer?", "Yes"),
    ("Source File Match", "Rule-based", "Did it cite the *correct* source file the question came from?", "Yes"),
    ("Faithfulness (1–5)", "LLM Judge", "Did the model stick to facts in the retrieved documents, or add things that weren't there? 5 = fully grounded.", "> 4.0"),
    ("Hallucination Detected", "LLM Judge", "Did the model state something as fact that isn't in the retrieved context? 0 = hallucination caught, 1 = clean.", "False / 1"),
    ("Hallucination Rate", "LLM Judge", "% of answers across the 30-question eval set where at least one invented fact was caught.", "< 20%"),
    ("Correctness (1–5)", "LLM Judge", "How right is the answer compared to the expected answer? 5 = matches perfectly — right facts, right numbers, right dates.", "> 4.0"),
    ("Completeness (1–5)", "LLM Judge", "Did the answer include all key points from the expected answer? 5 = nothing missing.", "> 4.0"),
    ("Relevance (1–5)", "LLM Judge", "Were the retrieved paragraphs actually useful for answering the question? Scores the retrieval step, not the answer.", "> 4.0"),
    ("Citation Accuracy (1–5)", "LLM Judge", "Did the model cite the right source files? 5 = cited correctly.", "> 4.0"),
    ("Avg Latency (s)", "Efficiency", "Mean seconds to generate one answer.", "< 15 s"),
    ("VRAM Used (MB)", "Efficiency", "GPU memory consumed by the model after loading.", "Lower = better"),
]


def render_glossary():
    st.subheader("Scoring Metrics — Plain English")

    df = pd.DataFrame(GLOSSARY, columns=["Metric", "Type", "What it checks", "Target"])
    st.dataframe(df, width="stretch", hide_index=True)

    st.info(
        "**Why is the hallucination rate so high (77–83%)?**  \n"
        "The 14 PUB annual reports (2012–2025) all cover the same topics with slightly different "
        "numbers each year. When FAISS retrieves 5 chunks from different editions, the model "
        "sometimes picks the wrong year's statistics — which counts as a hallucination even if "
        "that number genuinely exists somewhere in the corpus. "
        "This is a **retrieval design problem**, not purely a quantization problem."
    )
    st.info(
        "**Why does INT4 outperform BF16 and INT8 on this project?**  \n"
        "At 1.5B parameters, the quality degradation from 4-bit compression is negligible, "
        "while the smaller memory footprint reduces cache pressure and speeds up token generation. "
        "On 7B+ models the expected ordering (BF16 > INT8 > INT4) asserts itself more clearly. "
        "INT8 is worst-of-both-worlds here: 3.5× slower than INT4 due to per-layer dequantisation overhead."
    )


# ── Per-question table styling helpers ───────────────────────────────────────

def _style_0_to_1(val, low=0.4, high=0.7):
    if val is None or not isinstance(val, (int, float)):
        return ""
    if val >= high: return "background-color: #22c55e; color: white; font-weight: bold"
    if val >= low:  return "background-color: #f59e0b; color: white; font-weight: bold"
    return                 "background-color: #ef4444; color: white; font-weight: bold"

def _style_1_to_5(val):
    if val is None or not isinstance(val, (int, float)):
        return ""
    if val >= 4: return "background-color: #22c55e; color: white; font-weight: bold"
    if val >= 3: return "background-color: #f59e0b; color: white; font-weight: bold"
    return              "background-color: #ef4444; color: white; font-weight: bold"

def _style_hallucination(val):
    if val == "No":  return "background-color: #22c55e; color: white; font-weight: bold"
    if val == "Yes": return "background-color: #ef4444; color: white; font-weight: bold"
    return ""

def _style_latency(val):
    if val is None or not isinstance(val, (int, float)):
        return ""
    if val <= 15: return "background-color: #22c55e; color: white; font-weight: bold"
    if val <= 35: return "background-color: #f59e0b; color: white; font-weight: bold"
    return               "background-color: #ef4444; color: white; font-weight: bold"


# ── Tab 1: Performance Dashboard ──────────────────────────────────────────────

def render_dashboard():
    all_preds = load_all_predictions()

    if not all_preds:
        st.warning(
            "No prediction files found in `data/eval/`. Run an experiment first:\n\n"
            "```bash\npython src/evaluation/run_eval.py --experiment bf16_baseline\n```"
        )
        return

    models_present = [e for e in EXPERIMENT_ORDER if e in all_preds]
    agg = {e: compute_aggregate(all_preds[e]) for e in models_present}

    # ── Aggregate summary table ───────────────────────────────────────────────
    st.subheader("Aggregate Performance — All Models")

    rows = []
    for exp in models_present:
        a = agg[exp]
        rows.append({
            "Model": QUANT_LABELS[exp],
            "VRAM (MB)": VRAM_MB.get(exp, "—"),
            "Keyword Recall": f"{a['keyword_recall']:.3f}" if a["keyword_recall"] is not None else "—",
            "Token Overlap": f"{a['token_overlap']:.3f}" if a["token_overlap"] is not None else "—",
            "Faithfulness": f"{a['faithfulness']:.2f}/5" if a["faithfulness"] is not None else "—",
            "Correctness": f"{a['correctness']:.2f}/5" if a["correctness"] is not None else "—",
            "Completeness": f"{a['completeness']:.2f}/5" if a["completeness"] is not None else "—",
            "Relevance": f"{a['relevance']:.2f}/5" if a["relevance"] is not None else "—",
            "Citation Acc.": f"{a['citation_accuracy']:.2f}/5" if a["citation_accuracy"] is not None else "—",
            "Hallucination Rate": f"{a['hallucination_rate']*100:.0f}%" if a["hallucination_rate"] is not None else "—",
            "Avg Latency (s)": f"{a['latency_s']:.1f}" if a["latency_s"] is not None else "—",
        })

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # Key finding callout
    if "int4_nf4" in models_present:
        st.success(
            "**Surprising finding:** INT4 NF4 wins on every quality metric AND uses 62% less "
            "VRAM than BF16. See the Scoring Glossary tab for an explanation."
        )

    # ── Charts ────────────────────────────────────────────────────────────────
    st.subheader("Visual Comparison")
    chart_a, chart_b = st.columns(2)
    model_labels = [QUANT_LABELS[e] for e in models_present]

    with chart_a:
        st.markdown("**Quality Metrics (1–5 scale)**")
        dims = [("faithfulness", "Faithfulness"), ("correctness", "Correctness"),
                ("completeness", "Completeness"), ("relevance", "Relevance")]
        fig = go.Figure()
        for key, name in dims:
            vals = [agg[e][key] for e in models_present]
            fig.add_trace(go.Bar(name=name, x=model_labels, y=vals))
        fig.update_layout(
            barmode="group",
            yaxis=dict(range=[0, 5], title="Score (1–5)"),
            height=340,
            legend=dict(orientation="h", y=-0.3),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig, width="stretch")

    with chart_b:
        st.markdown("**VRAM vs Avg Latency**")
        vrams = [VRAM_MB.get(e, 0) for e in models_present]
        latencies = [agg[e]["latency_s"] or 0 for e in models_present]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            name="VRAM (MB)", x=model_labels, y=vrams,
            marker_color="#4C78A8", yaxis="y",
        ))
        fig2.add_trace(go.Scatter(
            name="Avg Latency (s)", x=model_labels, y=latencies,
            mode="lines+markers",
            marker=dict(size=10, color="#F58518"),
            line=dict(color="#F58518", width=2),
            yaxis="y2",
        ))
        fig2.update_layout(
            yaxis=dict(title="VRAM (MB)", side="left"),
            yaxis2=dict(title="Latency (s)", side="right", overlaying="y"),
            height=340,
            legend=dict(orientation="h", y=-0.3),
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig2, width="stretch")

    # ── Hallucination rate bar ─────────────────────────────────────────────────
    st.subheader("Hallucination Rate by Model")
    halluc_vals = [agg[e]["hallucination_rate"] * 100 if agg[e]["hallucination_rate"] is not None else 0
                   for e in models_present]
    fig3 = go.Figure(go.Bar(
        x=model_labels, y=halluc_vals,
        marker_color=["#E45756" if v > 80 else "#F58518" if v > 60 else "#54A24B" for v in halluc_vals],
        text=[f"{v:.0f}%" for v in halluc_vals],
        textposition="outside",
    ))
    fig3.update_layout(
        yaxis=dict(range=[0, 100], title="Hallucination Rate (%)"),
        height=280,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig3, width="stretch")

    # ── Per-question breakdown ─────────────────────────────────────────────────
    with st.expander("View all questions — per-question breakdown"):
        for exp in models_present:
            st.markdown(f"#### {QUANT_LABELS[exp]}")
            rows_q = []
            for p in all_preds[exp]:
                rows_q.append({
                    "Question":       p.get("question", "")[:90] + ("…" if len(p.get("question", "")) > 90 else ""),
                    "Keyword Recall": p.get("keyword_recall"),
                    "Token Overlap":  p.get("token_overlap"),
                    "Faithfulness":   p.get("faithfulness"),
                    "Correctness":    p.get("correctness"),
                    "Relevance":      p.get("relevance"),
                    "Hallucination":  "Yes" if p.get("hallucination_detected") else "No",
                    "Latency (s)":    round(p["latency_seconds"], 2) if p.get("latency_seconds") else None,
                })
            df_q = pd.DataFrame(rows_q)
            styled = (
                df_q.style
                .applymap(_style_0_to_1,                         subset=["Keyword Recall"])
                .applymap(lambda v: _style_0_to_1(v, 0.3, 0.5), subset=["Token Overlap"])
                .applymap(_style_1_to_5,                         subset=["Faithfulness", "Correctness", "Relevance"])
                .applymap(_style_hallucination,                   subset=["Hallucination"])
                .applymap(_style_latency,                         subset=["Latency (s)"])
                .format({
                    "Keyword Recall": lambda v: f"{v:.2f}" if isinstance(v, float) else "—",
                    "Token Overlap":  lambda v: f"{v:.2f}" if isinstance(v, float) else "—",
                    "Latency (s)":    lambda v: f"{v:.1f}s" if isinstance(v, float) else "—",
                })
            )
            st.dataframe(styled, use_container_width=True, hide_index=True)


# ── Tab 2: Live Query ─────────────────────────────────────────────────────────

def _render_result_column(col, result: dict, experiment: str) -> None:
    """Render a single model's result into a Streamlit column."""
    label = QUANT_LABELS.get(experiment, experiment)
    vram = VRAM_MB.get(experiment, "?")

    with col:
        if result.get("error"):
            st.error(f"**{label}** — error:\n\n{result['error']}")
            return

        latency = result.get("latency_seconds", 0)
        out_tokens = result.get("output_tokens", 0)

        st.markdown(f"### {label}")
        st.caption(f"VRAM: {vram} MB · {latency:.2f} s · {out_tokens} tokens")

        # Answer
        answer = result.get("answer", "")
        st.markdown("**Answer**")
        st.text_area(
            "", value=answer, height=220,
            disabled=True, key=f"answer_{experiment}_{hash(answer[:30])}",
        )

        # Retrieved context (collapsible)
        num_chunks = result.get("num_chunks", 0)
        with st.expander(f"Retrieved context ({num_chunks} chunks)"):
            st.markdown(result.get("retrieved_context", "—"))

        st.divider()

        # Rule-based scores
        st.markdown("**Rule-based Scores**")
        rb1, rb2 = st.columns(2)
        kr = result.get("keyword_recall")
        to = result.get("token_overlap")
        with rb1:
            st.metric("Keyword Recall", f"{kr:.1%}" if kr is not None else "—")
            st.metric(
                "Citation Present",
                "Yes" if result.get("citation_present") else "No",
            )
        with rb2:
            st.metric("Token Overlap", f"{to:.1%}" if to is not None else "—")
            st.metric(
                "Length OK",
                "Yes" if result.get("length_ok") else "No",
            )

        # LLM Judge scores
        correctness = result.get("correctness")
        if correctness is not None and correctness > 0:
            st.markdown("**LLM Judge (Claude Haiku)**")
            j1, j2, j3 = st.columns(3)
            with j1:
                st.metric("Correctness", f"{result['correctness']}/5")
                st.metric("Faithfulness", f"{result.get('faithfulness', 0)}/5")
            with j2:
                st.metric("Completeness", f"{result.get('completeness', 0)}/5")
                st.metric("Relevance", f"{result.get('relevance', 0)}/5")
            with j3:
                st.metric("Citation Acc.", f"{result.get('citation_accuracy', 0)}/5")

            if result.get("hallucination_detected"):
                st.error("⚠ Hallucination detected")
            else:
                st.success("No hallucination detected")

            reason = result.get("reason", "")
            if reason and not reason.startswith("Judge error"):
                st.caption(f"Judge note: {reason}")

        elif result.get("reason", "").startswith("Judge error"):
            st.warning(f"Judge failed: {result['reason']}")


def render_live_query():
    st.markdown(
        "Type any question and run it through all 3 quantized models simultaneously. "
        "Scores and LLM judge results appear for each model."
    )

    # Prerequisites
    index_exists = Path("indexes").exists() and any(Path("indexes").iterdir())
    api_key_set = bool(os.getenv("ANTHROPIC_API_KEY"))

    if not index_exists:
        st.error(
            "**FAISS index not found.** Build it first:\n\n"
            "```bash\npython src/rag/build_index.py\n```\n\n"
            "Then restart the app."
        )
        return

    if not api_key_set:
        st.warning(
            "**`ANTHROPIC_API_KEY` not set** — LLM judge scoring will be unavailable. "
            "Add it to your `.env` file and restart."
        )

    eval_questions = load_eval_questions()
    eval_config = load_eval_config()
    judge_config = eval_config.get("llm_judge", {
        "provider": "anthropic",
        "model": "claude-haiku-4-5-20251001",
    })

    # ── Question input ────────────────────────────────────────────────────────
    preset_col, input_col = st.columns([2, 3])

    with preset_col:
        preset_opts = ["— type a custom question —"] + [q["question"] for q in eval_questions]
        selected = st.selectbox("Or pick from the 30-question eval set", preset_opts)

    with input_col:
        default_text = "" if selected.startswith("—") else selected
        question = st.text_area(
            "Your question",
            value=default_text,
            height=100,
            placeholder="e.g. What is the Water Closet Replacement Programme?",
        )

    # Look up eval metadata for this question (if it matches)
    matched = next((q for q in eval_questions if q.get("question") == question), None)
    expected_answer = matched.get("expected_answer", "") if matched else ""
    expected_keywords = matched.get("expected_keywords", []) if matched else []
    expected_source = matched.get("source_file", "") if matched else ""

    if matched:
        with st.expander("Expected answer (from eval set — used for correctness scoring)"):
            st.markdown(f"**Expected:** {expected_answer}")
            if expected_keywords:
                st.markdown(f"**Keywords:** {', '.join(expected_keywords)}")

    include_judge = st.checkbox(
        "Include LLM judge scoring — calls Claude Haiku (~3 s per model)",
        value=api_key_set,
        disabled=not api_key_set,
    )

    run_btn = st.button(
        "Run all 3 models",
        type="primary",
        disabled=not question.strip(),
    )

    if not run_btn:
        return

    # ── Run & render ──────────────────────────────────────────────────────────
    st.divider()
    col1, col2, col3 = st.columns(3)
    cols = [col1, col2, col3]
    results: dict[str, dict] = {}

    for i, experiment in enumerate(EXPERIMENT_ORDER):
        label = QUANT_LABELS[experiment]
        with cols[i]:
            status = st.empty()
            status.info(f"Waiting to run **{label}**…")

        with cols[i]:
            with st.spinner(f"Running {label}…"):
                res = run_single_model(
                    question=question,
                    experiment_name=experiment,
                    expected_answer=expected_answer,
                    expected_keywords=expected_keywords,
                    expected_source=expected_source,
                    judge_config=judge_config,
                    include_judge=include_judge,
                )
            status.empty()
        results[experiment] = res

    # Render all 3 results now that computation is done
    for i, experiment in enumerate(EXPERIMENT_ORDER):
        _render_result_column(cols[i], results[experiment], experiment)

    # ── Glossary below results (always visible after a query) ─────────────────
    st.divider()
    with st.expander("What do these scores mean?", expanded=True):
        render_glossary()


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("### Quantized RAG Evaluator")
        st.markdown(
            "Measuring how compressing **Qwen2.5-1.5B-Instruct** from BF16 → INT8 → INT4 "
            "affects answer quality on a PUB Singapore knowledge base (14 annual reports, 2012–2025)."
        )
        st.divider()

        st.markdown("**Embedding model**")
        st.code("BAAI/bge-small-en-v1.5", language=None)

        st.markdown("**Eval set**")
        st.markdown("30 manually curated Q&A pairs")

        st.markdown("**LLM judge**")
        st.code("claude-haiku-4-5-20251001", language=None)

        st.divider()
        st.markdown("**Measured VRAM**")
        for exp in EXPERIMENT_ORDER:
            st.markdown(f"- {QUANT_LABELS[exp]}: **{VRAM_MB[exp]} MB**")

        st.divider()
        st.markdown("[MLflow UI :arrow_upper_right:](http://localhost:5000)")
        st.markdown("[Phoenix Traces :arrow_upper_right:](http://localhost:6006)")

        if CACHE_MODELS:
            st.caption("Models cached in memory (CACHE_MODELS=true)")
        else:
            st.caption("Models load/unload per query (CACHE_MODELS=false)")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    render_sidebar()

    st.title("Quantized RAG Evaluator")
    st.markdown(
        "Comparing **BF16**, **INT8**, and **INT4 NF4** variants of Qwen2.5-1.5B-Instruct "
        "on a domain-specific RAG pipeline over PUB Singapore annual reports."
    )

    tab_dashboard, tab_query, tab_glossary = st.tabs([
        "Performance Dashboard",
        "Live Query",
        "Scoring Glossary",
    ])

    with tab_dashboard:
        render_dashboard()

    with tab_query:
        render_live_query()

    with tab_glossary:
        render_glossary()


if __name__ == "__main__":
    main()

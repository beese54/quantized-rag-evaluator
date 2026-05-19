"""
Post-run Phoenix evaluation runner.

After run_eval.py completes a run, call run_phoenix_evals() to:
  1. Read predictions from data/eval/last_predictions.jsonl (saved by run_eval.py)
  2. Run 5 LLM-as-judge evaluators (faithfulness, hallucination, correctness, relevance, conciseness)
     using Claude Haiku via direct API calls
  3. Upload evaluation annotations back to Phoenix (matched by question → span lookup)
  4. Return aggregate scores for MLflow logging

Calls Claude Haiku directly — avoids async_evaluate_dataframe jsonpath compatibility issues
in phoenix-evals 3.1.0.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

PREDICTIONS_FILE = Path("data/eval/last_predictions.jsonl")

# ──────────────────────────────────────────────────────────────────────────────
# Prompt templates
# ──────────────────────────────────────────────────────────────────────────────

_FAITHFULNESS_PROMPT = """\
Evaluate whether the generated answer is faithful to the retrieved context.
Faithful means the answer only uses facts from the context — no invented details.

Question: {input}
Retrieved Context: {context}
Generated Answer: {output}

Score faithfulness 1-5:
5 = fully grounded, no invented facts
4 = mostly grounded, minor speculation
3 = mix of grounded and invented content
2 = mostly invented
1 = completely fabricated or contradicts context

Respond with ONLY valid JSON:
{{"score": <1-5>, "label": "faithful or unfaithful", "explanation": "<one sentence>"}}"""

_HALLUCINATION_PROMPT = """\
Check whether the generated answer contains hallucinations (invented facts not in the context).

Question: {input}
Retrieved Context: {context}
Generated Answer: {output}

Respond with ONLY valid JSON:
{{"score": <0 if hallucination detected, 1 if no hallucination>, "label": "hallucination or no_hallucination", "explanation": "<one sentence>"}}"""

_CORRECTNESS_PROMPT = """\
Evaluate whether the generated answer is factually correct compared to the expected answer.

Question: {input}
Expected Answer: {reference}
Generated Answer: {output}

Score correctness 1-5:
5 = correct and complete
4 = mostly correct, minor gaps
3 = partially correct
2 = mostly incorrect
1 = incorrect or irrelevant

Respond with ONLY valid JSON:
{{"score": <1-5>, "label": "correct or incorrect", "explanation": "<one sentence>"}}"""

_RELEVANCE_PROMPT = """\
Evaluate whether the retrieved context is relevant to the question.

Question: {input}
Retrieved Context: {context}

Score relevance 1-5:
5 = highly relevant, directly answers the question
4 = mostly relevant
3 = partially relevant
2 = mostly irrelevant
1 = completely irrelevant

Respond with ONLY valid JSON:
{{"score": <1-5>, "label": "relevant or irrelevant", "explanation": "<one sentence>"}}"""

_CONCISENESS_PROMPT = """\
Evaluate whether the generated answer is appropriately concise without omitting key information.

Question: {input}
Generated Answer: {output}

Score conciseness 1-5:
5 = perfectly concise
4 = slightly verbose but acceptable
3 = moderately verbose or too brief
2 = very verbose or missing key points
1 = extremely verbose or almost empty

Respond with ONLY valid JSON:
{{"score": <1-5>, "label": "concise or verbose", "explanation": "<one sentence>"}}"""


_EVALUATOR_DEFS = [
    # (name, prompt_template, direction, needs_context, needs_reference)
    ("faithfulness",  _FAITHFULNESS_PROMPT,  "maximize", True,  False),
    ("hallucination", _HALLUCINATION_PROMPT, "minimize", True,  False),
    ("correctness",   _CORRECTNESS_PROMPT,   "maximize", False, True),
    ("relevance",     _RELEVANCE_PROMPT,     "maximize", True,  False),
    ("conciseness",   _CONCISENESS_PROMPT,   "maximize", False, False),
]


# ──────────────────────────────────────────────────────────────────────────────
# Claude Haiku caller
# ──────────────────────────────────────────────────────────────────────────────

def _call_haiku(prompt: str) -> dict:
    import anthropic
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    text = msg.content[0].text
    match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON in response: {text[:150]}")
    return json.loads(match.group())


# ──────────────────────────────────────────────────────────────────────────────
# Load predictions file
# ──────────────────────────────────────────────────────────────────────────────

def _load_predictions(predictions_file: Path) -> list[dict]:
    rows = []
    if not predictions_file.exists():
        return rows
    with open(predictions_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────

def run_phoenix_evals(
    eval_file: str = "data/eval/pub_qa_eval.jsonl",
    project_name: str = "pub_quantized_rag_evaluator",
    host: str = "127.0.0.1",
    port: int = 6006,
    run_name: str | None = None,
) -> dict:
    """
    Read last_predictions.jsonl, run Haiku LLM-judge, upload to Phoenix, return scores.
    Returns {} if predictions file missing or ANTHROPIC_API_KEY not set.
    """
    from dotenv import load_dotenv
    load_dotenv()

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("WARNING: ANTHROPIC_API_KEY not set — skipping Phoenix evals.")
        return {}

    os.environ["ANTHROPIC_API_KEY"] = api_key

    rows = _load_predictions(PREDICTIONS_FILE)
    if not rows:
        print(f"WARNING: No predictions found at {PREDICTIONS_FILE} — run run_eval.py first.")
        return {}

    print(f"Loaded {len(rows)} predictions. Running Phoenix LLM evals with Claude Haiku...")

    has_references = any(r.get("expected_answer") for r in rows)

    scores: dict[str, list[float]] = {name: [] for name, *_ in _EVALUATOR_DEFS}
    per_question_scores: list[dict] = []
    total_calls = len(rows) * len(_EVALUATOR_DEFS)
    done = 0

    for row in rows:
        q_scores: dict[str, float] = {}
        for name, prompt_tpl, direction, needs_ctx, needs_ref in _EVALUATOR_DEFS:
            done += 1
            if needs_ref and not row.get("expected_answer"):
                continue

            prompt = prompt_tpl.format(
                input=row.get("question", ""),
                output=row.get("answer", ""),
                context=row.get("retrieved_context", "") if needs_ctx else "",
                reference=row.get("expected_answer", "") if needs_ref else "",
            )

            try:
                result = _call_haiku(prompt)
                score_val = float(result["score"])
                scores[name].append(score_val)
                q_scores[name] = score_val
                print(f"  [{done}/{total_calls}] {name}: {score_val:.1f}  {row.get('question','')[:50]}...")
            except Exception as exc:
                print(f"  [{done}/{total_calls}] {name} ERROR: {exc}")

        per_question_scores.append({
            "question": row.get("question", ""),
            **q_scores,
        })

    # ── Upload annotations to Phoenix ──────────────────────────────────────────
    _upload_to_phoenix(per_question_scores, host, port, project_name)

    # ── Aggregate for MLflow ───────────────────────────────────────────────────
    return _aggregate_scores(scores)


def _upload_to_phoenix(per_question_scores: list[dict], host: str, port: int, project_name: str):
    """Match questions to Phoenix span IDs and upload annotations."""
    try:
        from phoenix.client import Client
        import pandas as pd

        client = Client(base_url=f"http://{host}:{port}")
        spans_df = client.spans.get_spans_dataframe(
            project_identifier=project_name,
            root_spans_only=False,
            limit=2000,
        )
        if spans_df is None or spans_df.empty:
            print("Phoenix: no spans found — skipping annotation upload.")
            return

        # Build question → span_id map from retriever spans (input.value = question)
        q_to_span: dict[str, str] = {}
        for _, row in spans_df.iterrows():
            inp = str(row.get("attributes.input.value", "") or "").strip()
            sid = str(row.get("context.span_id", ""))
            if inp and sid:
                q_to_span[inp] = sid

        annotation_rows = []
        for q_scores in per_question_scores:
            question = q_scores.get("question", "")
            span_id = q_to_span.get(question, "")
            if not span_id:
                continue
            for name, *_ in _EVALUATOR_DEFS:
                if name in q_scores:
                    annotation_rows.append({
                        "span_id":        span_id,
                        "name":           name,
                        "score":          float(q_scores[name]),
                        "label":          "",
                        "annotator_kind": "LLM",
                    })

        if not annotation_rows:
            print("Phoenix: no span IDs matched questions — skipping annotation upload.")
            return

        ann_df = pd.DataFrame(annotation_rows)
        client.spans.log_span_annotations_dataframe(
            dataframe=ann_df,
            annotator_kind="LLM",
        )
        print(f"Uploaded {len(ann_df)} span annotations to Phoenix.")
    except Exception as exc:
        print(f"WARNING: Phoenix annotation upload failed: {exc}")


def _aggregate_scores(scores: dict[str, list[float]]) -> dict:
    aggregates: dict[str, float] = {}

    for name, vals in scores.items():
        if not vals:
            continue
        mean_val = sum(vals) / len(vals)
        aggregates[f"phoenix_{name}_mean"] = round(mean_val, 4)

    # Hallucination rate: score=0 means hallucination detected
    if "hallucination" in scores and scores["hallucination"]:
        hall_vals = scores["hallucination"]
        rate = sum(1 for v in hall_vals if v == 0) / len(hall_vals)
        aggregates["phoenix_hallucination_rate"] = round(rate, 4)

    print("\nPhoenix aggregate scores:")
    for k, v in aggregates.items():
        print(f"  {k}: {v:.4f}")

    return aggregates

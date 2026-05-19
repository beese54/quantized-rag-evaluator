"""
Automated RAG evaluation loop.

Implements the Arize AI evaluation cycle:
  dataset → annotate → analyse → fix & deploy → instrument → trace → evaluation

Usage:
    # Single iteration, one experiment
    python run_loop.py --experiment int4_nf4

    # Single iteration, all experiments
    python run_loop.py

    # Multiple iterations (re-runs eval after each RAG config change)
    python run_loop.py --experiment int4_nf4 --iterations 3

    # Run with RAG hyperparameter grid search to maximise faithfulness
    python run_loop.py --experiment int4_nf4 --tune-rag

Steps per iteration:
  1. run_eval   — generate predictions, log to MLflow + Phoenix traces
  2. judge      — LLM judge scores already embedded in run_eval (Claude Haiku)
  3. phoenix    — pull spans, run Phoenix evals (faithfulness/correctness/relevance/conciseness)
  4. analyse    — identify top failing questions
  5. report     — write outputs/reports/loop_run_{timestamp}.json
  6. tune (opt) — grid search top_k × chunk_overlap, update rag_config.yaml with best combo
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import yaml


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _save_yaml(data: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


def _load_predictions(output_dir: str = "outputs/predictions") -> list[dict]:
    """Load the most recent full_predictions.jsonl from MLflow artifacts."""
    import mlflow
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("pub_quantized_rag_evaluator")
    if not experiment:
        return []
    runs = client.search_runs(experiment.experiment_id, order_by=["start_time DESC"], max_results=1)
    if not runs:
        return []
    run_id = runs[0].info.run_id
    artifact_path = Path("mlruns") / experiment.experiment_id / run_id / "artifacts" / "full_predictions.jsonl"
    if not artifact_path.exists():
        return []
    entries = []
    with open(artifact_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def analyse_failures(predictions: list[dict]) -> list[dict]:
    """Return questions sorted by worst keyword_recall, with reason."""
    scored = []
    for p in predictions:
        scored.append({
            "question": p.get("question", ""),
            "keyword_recall": p.get("keyword_recall", 0.0),
            "judge_faithfulness": p.get("faithfulness", None),
            "judge_correctness": p.get("correctness", None),
            "answer_preview": p.get("answer", "")[:100],
            "hallucination_detected": p.get("hallucination_detected", False),
        })
    return sorted(scored, key=lambda x: x["keyword_recall"])


def _run_eval(experiment: str | None, eval_cfg: dict, model_cfg_file: dict, rag_cfg: dict):
    """Run evaluation for one or all experiments."""
    from src.evaluation.run_eval import load_eval_set, run_experiment

    phoenix_cfg = eval_cfg.get("phoenix", {})
    if phoenix_cfg.get("enabled", False):
        try:
            from src.tracking.phoenix_tracer import init_phoenix_tracer
            init_phoenix_tracer(
                project_name=phoenix_cfg["project_name"],
                host=phoenix_cfg.get("host", "127.0.0.1"),
                port=phoenix_cfg.get("port", 6006),
            )
        except Exception as exc:
            print(f"WARNING: Phoenix tracer failed: {exc}")

    eval_entries = load_eval_set(eval_cfg["eval"]["eval_file"])
    experiments = model_cfg_file["experiments"]
    if experiment:
        experiments = [e for e in experiments if e["name"] == experiment]
        if not experiments:
            raise ValueError(f"Experiment '{experiment}' not found in model_configs.yaml")

    all_predictions = []
    for exp_config in experiments:
        preds = run_experiment(exp_config, eval_entries, rag_cfg, eval_cfg)
        all_predictions.extend(preds)
    return all_predictions


def _run_rag_grid_search(experiment: str, eval_cfg: dict, model_cfg_file: dict):
    """
    Grid search over top_k × chunk_overlap to find the combo with highest avg faithfulness.
    Updates rag_config.yaml with the winning parameters.
    """
    import copy
    import mlflow

    top_k_options      = [5, 7, 10]
    overlap_options    = [64, 128]

    best_score = -1.0
    best_params = None
    results = []

    print("\n[tune-rag] Grid search: top_k × chunk_overlap")
    print(f"  top_k options:    {top_k_options}")
    print(f"  overlap options:  {overlap_options}\n")

    base_rag_cfg = _load_yaml("configs/rag_config.yaml")

    for top_k in top_k_options:
        for overlap in overlap_options:
            print(f"  Testing top_k={top_k}, chunk_overlap={overlap} ...")
            rag_cfg_trial = copy.deepcopy(base_rag_cfg)
            rag_cfg_trial["retrieval"]["top_k"] = top_k
            rag_cfg_trial["chunking"]["chunk_overlap"] = overlap

            preds = _run_eval(experiment, eval_cfg, model_cfg_file, rag_cfg_trial)

            faithfulness_scores = [p.get("faithfulness", 0) for p in preds if p.get("faithfulness")]
            avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0.0

            keyword_scores = [p.get("keyword_recall", 0) for p in preds]
            avg_keyword = sum(keyword_scores) / len(keyword_scores) if keyword_scores else 0.0

            combo_score = avg_faithfulness * 0.6 + avg_keyword * 0.4
            results.append({
                "top_k": top_k,
                "chunk_overlap": overlap,
                "avg_faithfulness": round(avg_faithfulness, 4),
                "avg_keyword_recall": round(avg_keyword, 4),
                "combined_score": round(combo_score, 4),
            })
            print(f"    faithfulness={avg_faithfulness:.3f}  keyword_recall={avg_keyword:.3f}  combined={combo_score:.3f}")

            if combo_score > best_score:
                best_score = combo_score
                best_params = {"top_k": top_k, "chunk_overlap": overlap}

    print(f"\n[tune-rag] Winner: top_k={best_params['top_k']}, chunk_overlap={best_params['chunk_overlap']} (score={best_score:.4f})")

    # Apply best params to rag_config.yaml
    base_rag_cfg["retrieval"]["top_k"] = best_params["top_k"]
    base_rag_cfg["chunking"]["chunk_overlap"] = best_params["chunk_overlap"]
    _save_yaml(base_rag_cfg, "configs/rag_config.yaml")
    print("[tune-rag] rag_config.yaml updated with winning parameters.\n")

    return results, best_params


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Automated RAG evaluation and improvement loop")
    parser.add_argument("--experiment", default=None, help="Run only this experiment (default: all)")
    parser.add_argument("--iterations", type=int, default=1, help="Number of eval-improve iterations")
    parser.add_argument("--tune-rag", action="store_true", help="Run RAG hyperparameter grid search")
    args = parser.parse_args()

    model_cfg_file = _load_yaml("configs/model_configs.yaml")
    rag_cfg        = _load_yaml("configs/rag_config.yaml")
    eval_cfg       = _load_yaml("configs/eval_config.yaml")

    Path("outputs/reports").mkdir(parents=True, exist_ok=True)

    loop_results = []

    for iteration in range(1, args.iterations + 1):
        print(f"\n{'='*60}")
        print(f"EVAL LOOP — ITERATION {iteration}/{args.iterations}")
        print(f"{'='*60}\n")

        # ── Step 1: Run eval + trace ──────────────────────────────────────────
        print("[1/4] Running evaluation experiments...")
        t0 = time.perf_counter()
        # Reload rag_cfg each iteration so grid-search changes take effect
        rag_cfg = _load_yaml("configs/rag_config.yaml")
        predictions = _run_eval(args.experiment, eval_cfg, model_cfg_file, rag_cfg)
        eval_time = time.perf_counter() - t0
        print(f"      Done in {eval_time:.0f}s — {len(predictions)} predictions")

        # ── Step 2: Phoenix evals ─────────────────────────────────────────────
        phoenix_scores: dict = {}
        if eval_cfg.get("phoenix", {}).get("enabled", False):
            print("\n[2/4] Running Phoenix evals (faithfulness / correctness / relevance / conciseness)...")
            try:
                from src.evaluation.phoenix_evals import run_phoenix_evals
                phoenix_cfg = eval_cfg["phoenix"]
                phoenix_scores = run_phoenix_evals(
                    eval_file=eval_cfg["eval"]["eval_file"],
                    project_name=phoenix_cfg["project_name"],
                    host=phoenix_cfg.get("host", "127.0.0.1"),
                    port=phoenix_cfg.get("port", 6006),
                )
                # Log Phoenix scores to the most recent MLflow run
                if phoenix_scores:
                    import mlflow
                    client = mlflow.tracking.MlflowClient()
                    exp = client.get_experiment_by_name(eval_cfg["mlflow"]["experiment_name"])
                    if exp:
                        runs = client.search_runs(exp.experiment_id, order_by=["start_time DESC"], max_results=1)
                        if runs:
                            with mlflow.start_run(run_id=runs[0].info.run_id):
                                mlflow.log_metrics(phoenix_scores)
            except Exception as exc:
                print(f"WARNING: Phoenix evals failed: {exc}")
        else:
            print("\n[2/4] Phoenix disabled — skipping Phoenix evals.")

        # ── Step 3: Analyse failures ──────────────────────────────────────────
        print("\n[3/4] Analysing failures...")
        failures = analyse_failures(predictions)
        print(f"  Top 3 worst-performing questions:")
        for q in failures[:3]:
            print(f"    keyword_recall={q['keyword_recall']:.2f}  "
                  f"faithfulness={q['judge_faithfulness']}  "
                  f"hallucination={q['hallucination_detected']}")
            print(f"    Q: {q['question'][:80]}")

        # ── Step 4: RAG tuning (optional) ────────────────────────────────────
        grid_results = []
        if args.tune_rag and iteration == args.iterations:
            print("\n[4/4] Running RAG hyperparameter grid search...")
            grid_results, best_params = _run_rag_grid_search(args.experiment, eval_cfg, model_cfg_file)
        else:
            print("\n[4/4] RAG tuning skipped (use --tune-rag to enable).")

        # Aggregate keyword_recall
        keyword_recalls = [p.get("keyword_recall", 0.0) for p in predictions]
        avg_keyword = sum(keyword_recalls) / len(keyword_recalls) if keyword_recalls else 0.0

        judge_dims = ["correctness", "faithfulness", "completeness", "relevance"]
        judge_avgs = {}
        for dim in judge_dims:
            vals = [p.get(dim, 0) for p in predictions if p.get(dim, 0) > 0]
            if vals:
                judge_avgs[f"avg_judge_{dim}"] = round(sum(vals) / len(vals), 4)

        iter_result = {
            "iteration": iteration,
            "timestamp": datetime.now().isoformat(),
            "avg_keyword_recall": round(avg_keyword, 4),
            **judge_avgs,
            **phoenix_scores,
            "rag_config": {
                "top_k": rag_cfg["retrieval"]["top_k"],
                "chunk_overlap": rag_cfg["chunking"]["chunk_overlap"],
            },
            "grid_search": grid_results,
        }
        loop_results.append(iter_result)

        print(f"\n--- Iteration {iteration} Summary ---")
        print(f"  avg_keyword_recall : {avg_keyword:.4f}")
        for k, v in judge_avgs.items():
            print(f"  {k:30s}: {v:.4f}")
        for k, v in phoenix_scores.items():
            print(f"  {k:30s}: {v:.4f}")

    # ── Write final report ────────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(f"outputs/reports/loop_run_{ts}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(loop_results, f, indent=2, ensure_ascii=False)
    print(f"\nReport written to {report_path}")

    print("\n[Done] View results:")
    print("  MLflow  → http://localhost:5000")
    print("  Phoenix → http://localhost:6006")


if __name__ == "__main__":
    main()

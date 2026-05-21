"""
Main evaluation loop.

Iterates over all experiment configs in model_configs.yaml.
For each config:
  1. Load the quantized model
  2. For each Q&A pair in pub_qa_eval.jsonl:
     - Retrieve context
     - Generate answer
     - Score with rule-based + ground-truth metrics
     - Optionally run LLM judge
  3. Log everything to MLflow

Usage:
    python src/evaluation/run_eval.py
    python src/evaluation/run_eval.py --experiment int4_nf4   # single experiment only
"""

import sys
from pathlib import Path
# Ensure this project's modules resolve before any installed package (e.g. stale editable installs)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import argparse
import json
import gc
import os

import torch
import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.evaluation.metrics import compute_all_rule_based, compute_ground_truth_metrics
from src.models.generation import generate_answer
from src.models.load_model import load_model_and_tokenizer
from src.rag.retrieve import load_retriever, retrieve
from src.tracking.mlflow_logger import (
    end_run, log_artifact_json, log_artifact_jsonl,
    log_metrics_from_results, log_params, setup_experiment, start_run,
)
from src.utils.memory import gpu_memory_used_mb


def load_eval_set(eval_file: str) -> list[dict]:
    path = Path(eval_file)
    if not path.exists():
        raise FileNotFoundError(f"Eval file not found: {path.resolve()}")
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    print(f"Loaded {len(entries)} eval entries from {path}")
    return entries


def run_experiment(model_config: dict, eval_entries: list[dict], rag_cfg: dict, eval_cfg: dict):
    experiment_name = eval_cfg["mlflow"]["experiment_name"]
    run_name = model_config["name"]

    setup_experiment(experiment_name, tracking_uri=eval_cfg["mlflow"].get("tracking_uri", ""))

    print(f"\n{'='*60}")
    print(f"Starting run: {run_name}")
    print(f"{'='*60}")

    retriever = load_retriever()
    model, tokenizer = load_model_and_tokenizer(model_config)

    judge_cfg = eval_cfg.get("llm_judge", {})
    judge_enabled = judge_cfg.get("enabled", False)
    if judge_enabled:
        from src.evaluation.llm_judge import run_judge

    predictions = []
    mem_before = gpu_memory_used_mb()

    with start_run(run_name=run_name):
        # Log params
        log_params({
            "model_name": model_config["model_name"],
            "quantization_type": model_config.get("quantization_type", "bf16"),
            "embedding_model": rag_cfg["embedding"]["model_name"],
            "chunk_size": rag_cfg["chunking"]["chunk_size"],
            "chunk_overlap": rag_cfg["chunking"]["chunk_overlap"],
            "top_k": rag_cfg["retrieval"]["top_k"],
            "temperature": model_config.get("temperature", 0.0),
            "max_new_tokens": model_config.get("max_new_tokens", 512),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "torch_dtype": model_config.get("torch_dtype", "bfloat16"),
        })

        for i, entry in enumerate(eval_entries):
            question = entry["question"]
            expected_answer = entry.get("expected_answer", "")
            expected_keywords = entry.get("expected_keywords", [])
            expected_source = entry.get("source_file", "")

            nodes, context_str, sources = retrieve(retriever, question)

            result = generate_answer(
                question=question,
                retrieved_context=context_str,
                model_config=model_config,
                model=model,
                tokenizer=tokenizer,
                retrieved_sources=sources,
            )
            result["retrieved_context"] = context_str[:2000]

            # Rule-based scoring
            rb = compute_all_rule_based(
                answer=result["answer"],
                expected_keywords=expected_keywords,
                retrieved_sources=sources,
                expected_source=expected_source,
                min_len=eval_cfg["scoring"].get("min_answer_length", 20),
                max_len=eval_cfg["scoring"].get("max_answer_length", 2000),
            )
            result.update(rb)

            # Ground-truth scoring
            gt = compute_ground_truth_metrics(result["answer"], expected_answer, expected_keywords)
            result.update(gt)

            # LLM judge (optional)
            if judge_enabled:
                scores = run_judge(
                    question=question,
                    expected_answer=expected_answer,
                    generated_answer=result["answer"],
                    retrieved_context=context_str,
                    retrieved_sources=sources,
                    judge_config=judge_cfg,
                )
                result.update(scores)

            result["question"] = question
            result["expected_answer"] = expected_answer
            predictions.append(result)

            if (i + 1) % 5 == 0:
                print(f"  [{i+1}/{len(eval_entries)}] keyword_recall={rb['keyword_recall']:.2f}  "
                      f"latency={result['latency_seconds']:.1f}s")

        # Log metrics + artifacts
        mem_after = gpu_memory_used_mb()
        summary_metrics = log_metrics_from_results(predictions)

        import mlflow
        mlflow.log_metric("memory_used_mb", mem_after - mem_before)

        failures = [p for p in predictions if p.get("error")]
        log_artifact_jsonl(predictions, "full_predictions.jsonl")
        log_artifact_jsonl(failures, "failed_cases.jsonl")
        log_artifact_json(summary_metrics or {}, "evaluation_summary.json")
        log_artifact_json(model_config, "model_config.json")

        # Save locally so phoenix_evals.py can read without MLflow access
        _save_local_predictions(predictions, run_name)

    # Free VRAM before next model
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Run complete: {run_name}")
    return predictions


def _save_local_predictions(predictions: list[dict], run_name: str):
    out_dir = Path("data/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save all fields so the Streamlit dashboard can read metrics directly
    named_path = out_dir / f"predictions_{run_name}.jsonl"
    with open(named_path, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    # Canonical latest-run file (overwritten each run — used by run_loop.py)
    latest_path = out_dir / "last_predictions.jsonl"
    with open(latest_path, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default=None, help="Run only this experiment name from model_configs.yaml")
    args = parser.parse_args()

    with open("configs/model_configs.yaml", encoding="utf-8") as f:
        model_cfg_file = yaml.safe_load(f)
    with open("configs/rag_config.yaml", encoding="utf-8") as f:
        rag_cfg = yaml.safe_load(f)
    with open("configs/eval_config.yaml", encoding="utf-8") as f:
        eval_cfg = yaml.safe_load(f)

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
            print(f"WARNING: Phoenix tracer init failed (is Phoenix running?): {exc}")

    eval_entries = load_eval_set(eval_cfg["eval"]["eval_file"])

    experiments = model_cfg_file["experiments"]
    if args.experiment:
        experiments = [e for e in experiments if e["name"] == args.experiment]
        if not experiments:
            raise ValueError(f"Experiment '{args.experiment}' not found in model_configs.yaml")

    for exp_config in experiments:
        run_experiment(exp_config, eval_entries, rag_cfg, eval_cfg)


if __name__ == "__main__":
    main()

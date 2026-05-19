"""
MLflow logging helpers for the RAG evaluator.

Usage:
    from src.tracking.mlflow_logger import start_run, log_run_results, end_run
"""

import json
import tempfile
from pathlib import Path

import mlflow
import numpy as np


def setup_experiment(experiment_name: str, tracking_uri: str = ""):
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def start_run(run_name: str):
    return mlflow.start_run(run_name=run_name)


def log_params(params: dict):
    for k, v in params.items():
        mlflow.log_param(k, v)


def log_metrics_from_results(predictions: list[dict]):
    """Compute and log aggregate metrics from a list of generate_answer() results."""
    if not predictions:
        return

    latencies = [p["latency_seconds"] for p in predictions if p.get("latency_seconds") is not None]
    input_tokens = [p["input_tokens"] for p in predictions if p.get("input_tokens")]
    output_tokens = [p["output_tokens"] for p in predictions if p.get("output_tokens")]
    keyword_recalls = [p["keyword_recall"] for p in predictions if "keyword_recall" in p]
    token_overlaps = [p["token_overlap"] for p in predictions if "token_overlap" in p]
    failures = [p for p in predictions if p.get("error")]
    cannot_finds = [p for p in predictions if p.get("is_cannot_find")]
    hallucinations = [p for p in predictions if p.get("hallucination_detected")]

    metrics = {}
    if latencies:
        metrics["avg_latency_seconds"] = float(np.mean(latencies))
        metrics["p50_latency_seconds"] = float(np.percentile(latencies, 50))
        metrics["p95_latency_seconds"] = float(np.percentile(latencies, 95))
    if input_tokens:
        metrics["avg_input_tokens"] = float(np.mean(input_tokens))
    if output_tokens:
        metrics["avg_output_tokens"] = float(np.mean(output_tokens))
    if keyword_recalls:
        metrics["keyword_recall_score"] = float(np.mean(keyword_recalls))
    if token_overlaps:
        metrics["token_overlap_score"] = float(np.mean(token_overlaps))

    metrics["failure_rate"] = len(failures) / len(predictions)
    metrics["cannot_find_rate"] = len(cannot_finds) / len(predictions)
    metrics["hallucination_rate"] = len(hallucinations) / len(predictions)

    # LLM judge scores (if present)
    for dim in ("correctness", "faithfulness", "completeness", "relevance", "citation_accuracy"):
        scores = [p[dim] for p in predictions if isinstance(p.get(dim), (int, float)) and p[dim] > 0]
        if scores:
            metrics[f"{dim}_score"] = float(np.mean(scores))

    mlflow.log_metrics(metrics)
    return metrics


def _artifact_path(filename: str) -> str | None:
    p = Path(filename).parent.as_posix()
    return None if p == "." else p


def log_artifact_jsonl(data: list[dict], filename: str):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        tmp_path = f.name
    mlflow.log_artifact(tmp_path, artifact_path=_artifact_path(filename))
    Path(tmp_path).unlink(missing_ok=True)


def log_artifact_json(data: dict, filename: str):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        tmp_path = f.name
    mlflow.log_artifact(tmp_path, artifact_path=_artifact_path(filename))
    Path(tmp_path).unlink(missing_ok=True)


def end_run():
    mlflow.end_run()

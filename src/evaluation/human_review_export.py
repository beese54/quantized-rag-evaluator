"""
Export a human-review CSV by sampling interesting cases from predictions.

Sampling strategy:
  - Cases where INT4 answer differs significantly from BF16 (low token_overlap)
  - Cases where judge scores disagree across runs
  - Cases where citation accuracy failed
  - Random 10% of the eval set

Usage:
    python src/evaluation/human_review_export.py \
        --bf16 outputs/predictions/bf16_baseline.jsonl \
        --int8 outputs/predictions/int8.jsonl \
        --int4 outputs/predictions/int4_nf4.jsonl \
        --out  outputs/human_review_sample.csv
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd


def load_jsonl(path: str) -> list[dict]:
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def export_human_review(bf16_path: str, int8_path: str, int4_path: str, out_path: str, sample_fraction: float = 0.10):
    bf16 = load_jsonl(bf16_path)
    int8 = load_jsonl(int8_path)
    int4 = load_jsonl(int4_path)

    n = min(len(bf16), len(int8), len(int4))
    rows = []
    interesting_indices = set()

    for i in range(n):
        b = bf16[i]
        q = int4[i]

        # Flag cases where INT4 has much lower token overlap vs BF16
        bf16_overlap = b.get("token_overlap", 1.0)
        int4_overlap = q.get("token_overlap", 1.0)
        if bf16_overlap - int4_overlap > 0.3:
            interesting_indices.add(i)

        # Flag citation failures
        if not q.get("citation_present", True):
            interesting_indices.add(i)

        # Flag judge disagreements (if scored)
        bf16_correct = b.get("correctness", 0)
        int4_correct = q.get("correctness", 0)
        if bf16_correct and int4_correct and abs(bf16_correct - int4_correct) >= 2:
            interesting_indices.add(i)

    # Add random sample
    random_sample = random.sample(range(n), max(1, int(n * sample_fraction)))
    all_indices = sorted(interesting_indices | set(random_sample))

    for i in all_indices:
        rows.append({
            "question": bf16[i].get("question", ""),
            "expected_answer": bf16[i].get("expected_answer", ""),
            "bf16_answer": bf16[i].get("answer", ""),
            "int8_answer": int8[i].get("answer", ""),
            "int4_answer": int4[i].get("answer", ""),
            "retrieved_sources": ", ".join(bf16[i].get("retrieved_sources", [])),
            "human_preferred_model": "",
            "human_correctness_score": "",
            "human_notes": "",
        })

    df = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Human review CSV saved: {out_path}  ({len(rows)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bf16", required=True)
    parser.add_argument("--int8", required=True)
    parser.add_argument("--int4", required=True)
    parser.add_argument("--out", default="outputs/human_review_sample.csv")
    args = parser.parse_args()

    export_human_review(args.bf16, args.int8, args.int4, args.out)

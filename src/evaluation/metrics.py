"""
Rule-based and ground-truth evaluation metrics.
All functions take plain strings — no model calls.
"""

from __future__ import annotations

import re


CANNOT_FIND_PHRASES = [
    "i could not find",
    "not in the provided",
    "i don't have",
    "no information",
    "cannot find",
]


def keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    answer_lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return round(hits / len(expected_keywords), 4)


def is_empty_answer(answer: str) -> bool:
    return not answer or len(answer.strip()) < 5


def is_cannot_find(answer: str) -> bool:
    lower = answer.lower()
    return any(phrase in lower for phrase in CANNOT_FIND_PHRASES)


def answer_length_ok(answer: str, min_len: int = 20, max_len: int = 2000) -> bool:
    return min_len <= len(answer.strip()) <= max_len


def citation_present(answer: str, retrieved_sources: list[str]) -> bool:
    """Check if the answer mentions at least one of the retrieved source file names."""
    answer_lower = answer.lower()
    return any(src.lower() in answer_lower for src in retrieved_sources if src)


def source_file_match(answer: str, expected_source: str) -> bool:
    if not expected_source:
        return True
    return expected_source.lower() in answer.lower()


def token_overlap(answer: str, expected_answer: str) -> float:
    def tokenize(text):
        return set(re.findall(r"\w+", text.lower()))

    answer_tokens = tokenize(answer)
    expected_tokens = tokenize(expected_answer)
    if not expected_tokens:
        return 0.0
    overlap = answer_tokens & expected_tokens
    return round(len(overlap) / len(expected_tokens), 4)


def compute_all_rule_based(
    answer: str,
    expected_keywords: list[str],
    retrieved_sources: list[str],
    expected_source: str = "",
    min_len: int = 20,
    max_len: int = 2000,
) -> dict:
    return {
        "is_empty": is_empty_answer(answer),
        "is_cannot_find": is_cannot_find(answer),
        "length_ok": answer_length_ok(answer, min_len, max_len),
        "keyword_recall": keyword_recall(answer, expected_keywords),
        "citation_present": citation_present(answer, retrieved_sources),
        "source_file_match": source_file_match(answer, expected_source),
    }


def compute_ground_truth_metrics(answer: str, expected_answer: str, expected_keywords: list[str]) -> dict:
    return {
        "token_overlap": token_overlap(answer, expected_answer),
        "keyword_recall": keyword_recall(answer, expected_keywords),
    }

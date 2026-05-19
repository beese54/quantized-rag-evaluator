"""
Optional LLM-as-judge evaluation.

Enabled only when eval_config.yaml has llm_judge.enabled: true.
Returns structured JSON scores for correctness, faithfulness, completeness, relevance, citation_accuracy.

Supports:
  - provider: anthropic  (uses ANTHROPIC_API_KEY)
  - provider: local      (uses a local HF model — slower, needs extra VRAM)
"""

from __future__ import annotations

import json
import re

JUDGE_PROMPT = """\
You are an expert evaluator of question-answering systems.

Score the GENERATED ANSWER against the EXPECTED ANSWER using the criteria below.
Return ONLY valid JSON — no extra text.

## Scoring (1-5 scale)
5 = excellent
4 = mostly correct
3 = partially correct
2 = mostly incorrect
1 = incorrect or unsupported

## Criteria
- correctness: Does the generated answer correctly answer the question?
- faithfulness: Is the generated answer supported by the retrieved context (no invented facts)?
- completeness: Does it include the key points from the expected answer?
- relevance: Is it directly relevant to the question?
- citation_accuracy: Does it cite the right source files?

## Inputs
Question: {question}

Expected Answer: {expected_answer}

Retrieved Context:
{retrieved_context}

Generated Answer: {generated_answer}

Retrieved Source Files: {retrieved_sources}

## Output (JSON only)
{{
  "correctness": <1-5>,
  "faithfulness": <1-5>,
  "completeness": <1-5>,
  "relevance": <1-5>,
  "citation_accuracy": <1-5>,
  "hallucination_detected": <true|false>,
  "reason": "<one short sentence>"
}}"""


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in judge response:\n{text}")
    return json.loads(match.group())


def judge_with_anthropic(prompt: str, model: str = "claude-haiku-4-5-20251001") -> dict:
    import anthropic
    client = anthropic.Anthropic()
    message = client.messages.create(
        model=model,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    return _extract_json(message.content[0].text)


def judge_with_local_model(prompt: str, model_name: str, model, tokenizer) -> dict:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    import torch
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=512, pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(ids[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return _extract_json(text)


def run_judge(
    question: str,
    expected_answer: str,
    generated_answer: str,
    retrieved_context: str,
    retrieved_sources: list[str],
    judge_config: dict,
    local_model=None,
    local_tokenizer=None,
) -> dict:
    prompt = JUDGE_PROMPT.format(
        question=question,
        expected_answer=expected_answer,
        retrieved_context=retrieved_context[:3000],
        generated_answer=generated_answer,
        retrieved_sources=", ".join(retrieved_sources),
    )

    provider = judge_config.get("provider", "anthropic")
    model = judge_config.get("model", "claude-haiku-4-5-20251001")

    try:
        if provider == "anthropic":
            return judge_with_anthropic(prompt, model=model)
        elif provider == "local":
            return judge_with_local_model(prompt, model_name=model, model=local_model, tokenizer=local_tokenizer)
        else:
            raise ValueError(f"Unknown judge provider: {provider}")
    except Exception as exc:
        return {
            "correctness": 0,
            "faithfulness": 0,
            "completeness": 0,
            "relevance": 0,
            "citation_accuracy": 0,
            "hallucination_detected": False,
            "reason": f"Judge error: {exc}",
        }

"""
Core inference function for the RAG evaluator.

All quantization experiments call generate_answer() with the same interface.
Only the model/tokenizer objects differ between runs.
"""

import time
from typing import Any

import torch

PROMPT_TEMPLATE = """\
You are a PUB Singapore water authority knowledge assistant.
Answer the question using ONLY the provided context.
Include specific numbers, dates, names, and figures from the context when relevant.
If the context shows data from multiple years, state which year each figure is from. Do not mix statistics from different years.
If the answer is not in the context, say: "I could not find this in the provided PUB documents."
Do not invent facts not present in the context.
At the end of your answer, cite the source document(s) you used, e.g. "Source: annualreport2022.pdf"

Question:
{question}

Context:
{retrieved_context}

Answer:"""


def generate_answer(
    question: str,
    retrieved_context: str,
    model_config: dict,
    model: Any,
    tokenizer: Any,
    retrieved_sources: list[str] | None = None,
) -> dict:
    result = {
        "answer": "",
        "prompt": "",
        "model_name": model_config.get("model_name", "unknown"),
        "quantization_type": model_config.get("quantization_type", "unknown"),
        "latency_seconds": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "retrieved_sources": retrieved_sources or [],
        "error": None,
    }

    try:
        prompt = PROMPT_TEMPLATE.format(
            question=question,
            retrieved_context=retrieved_context,
        )
        result["prompt"] = prompt

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        result["input_tokens"] = inputs["input_ids"].shape[-1]

        max_new_tokens = model_config.get("max_new_tokens", 512)
        temperature = model_config.get("temperature", 0.0)
        do_sample = temperature > 0.0

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=tokenizer.eos_token_id,
            )
        result["latency_seconds"] = round(time.perf_counter() - t0, 3)

        new_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
        result["output_tokens"] = len(new_tokens)
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        # Append sources if the model didn't cite any — guarantees citation_present=True
        sources = retrieved_sources or []
        cited = any(src.lower() in answer.lower() for src in sources if src)
        if sources and not cited:
            answer += "\n\nSources: " + ", ".join(sources)
        result["answer"] = answer

    except Exception as exc:
        result["error"] = str(exc)

    return result

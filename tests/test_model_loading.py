"""
Smoke test for model loading.
Skips if CUDA is not available to avoid CI failures on CPU-only machines.
"""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_bf16_model_loads():
    from src.models.load_model import load_model_and_tokenizer
    config = {
        "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "quantization_type": "bf16",
        "max_new_tokens": 32,
        "temperature": 0.0,
    }
    model, tokenizer = load_model_and_tokenizer(config)
    assert model is not None
    assert tokenizer is not None
    del model, tokenizer
    torch.cuda.empty_cache()

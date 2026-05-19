"""
Load a Hugging Face causal LM with a given quantization config.

Usage:
    from src.models.load_model import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer(model_config)

model_config keys (see configs/model_configs.yaml):
    model_name, quantization_type, torch_dtype (string), max_new_tokens, temperature
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models.quantization_configs import get_bnb_config, torch_dtype_for
from src.utils.memory import gpu_memory_used_mb


def load_model_and_tokenizer(model_config: dict):
    model_name = model_config["model_name"]
    quant_type = model_config.get("quantization_type", "bf16")

    bnb_config = get_bnb_config(quant_type)
    dtype = torch_dtype_for(quant_type)

    print(f"Loading {model_name} [{quant_type}] ...")
    mem_before = gpu_memory_used_mb()

    load_kwargs = dict(
        pretrained_model_name_or_path=model_name,
        device_map="auto",
        dtype=dtype,
        trust_remote_code=True,
    )
    if bnb_config is not None:
        load_kwargs["quantization_config"] = bnb_config

    model = AutoModelForCausalLM.from_pretrained(**load_kwargs)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    mem_after = gpu_memory_used_mb()
    print(f"  VRAM used: {mem_after - mem_before:.0f} MB  (total allocated: {mem_after:.0f} MB)")

    return model, tokenizer

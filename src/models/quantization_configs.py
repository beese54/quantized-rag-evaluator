"""
BitsAndBytes quantization config presets.
Loaded by load_model.py based on model_config["quantization_type"].
"""

import torch


def get_bnb_config(quant_type: str):
    """Return a BitsAndBytesConfig for the requested quantization type, or None for bf16/fp16."""
    if quant_type in ("bf16", "fp16"):
        return None

    try:
        from transformers import BitsAndBytesConfig
    except ImportError as e:
        raise ImportError("transformers is not installed") from e

    if quant_type == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)

    if quant_type == "int4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    raise ValueError(f"Unknown quantization_type: {quant_type!r}. Choose from: bf16, fp16, int8, int4")


def torch_dtype_for(quant_type: str):
    """Return the torch dtype to pass to from_pretrained for the given quant type."""
    if quant_type == "fp16":
        return torch.float16
    return torch.bfloat16

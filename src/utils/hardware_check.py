"""
Run this FIRST before any other project script.
Validates that your environment is ready for quantized inference.

Usage:
    python src/utils/hardware_check.py
"""

import platform
import sys


def check_hardware():
    results = {}

    # OS + Python
    results["os"] = platform.system()
    results["os_version"] = platform.version()
    results["python_version"] = sys.version

    # PyTorch
    try:
        import torch
        results["torch_version"] = torch.__version__
        results["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            results["cuda_version"] = torch.version.cuda
            results["gpu_count"] = torch.cuda.device_count()
            results["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            results["vram_total_gb"] = round(props.total_memory / 1024**3, 2)
            results["bf16_supported"] = torch.cuda.is_bf16_supported()
        else:
            results["cuda_version"] = None
            results["gpu_count"] = 0
            results["gpu_name"] = "None (CPU-only)"
            results["vram_total_gb"] = 0
            results["bf16_supported"] = False
    except ImportError:
        results["torch_version"] = "NOT INSTALLED"
        results["cuda_available"] = False

    # RAM
    try:
        import psutil
        results["ram_total_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
        results["ram_available_gb"] = round(psutil.virtual_memory().available / 1024**3, 1)
    except ImportError:
        results["ram_total_gb"] = "psutil not installed"
        results["ram_available_gb"] = "psutil not installed"

    # Disk
    try:
        import shutil
        total, used, free = shutil.disk_usage(".")
        results["disk_free_gb"] = round(free / 1024**3, 1)
    except Exception:
        results["disk_free_gb"] = "unknown"

    # Key ML libraries
    for lib in ["transformers", "bitsandbytes", "accelerate", "llama_index", "mlflow", "sentence_transformers", "faiss"]:
        try:
            mod = __import__(lib)
            results[f"{lib}_version"] = getattr(mod, "__version__", "installed")
        except ImportError:
            results[f"{lib}_version"] = "NOT INSTALLED"

    return results


def print_report(results: dict):
    print("\n" + "=" * 60)
    print("  Hardware & Environment Check")
    print("=" * 60)

    sections = {
        "System": ["os", "os_version", "python_version"],
        "PyTorch": ["torch_version", "cuda_available", "cuda_version", "bf16_supported"],
        "GPU": ["gpu_count", "gpu_name", "vram_total_gb"],
        "Memory": ["ram_total_gb", "ram_available_gb", "disk_free_gb"],
        "ML Libraries": [
            "transformers_version", "bitsandbytes_version", "accelerate_version",
            "llama_index_version", "mlflow_version", "sentence_transformers_version", "faiss_version",
        ],
    }

    for section, keys in sections.items():
        print(f"\n[{section}]")
        for k in keys:
            v = results.get(k, "N/A")
            status = ""
            if "NOT INSTALLED" in str(v):
                status = "  ← MISSING"
            print(f"  {k:<30} {v}{status}")

    print("\n" + "=" * 60)

    # Recommendation
    cuda_ok = results.get("cuda_available", False)
    vram = results.get("vram_total_gb", 0)
    bf16 = results.get("bf16_supported", False)

    print("\n[Recommendation]")
    if cuda_ok and isinstance(vram, (int, float)) and vram >= 6:
        print(f"  Profile B/C — GPU detected ({results.get('gpu_name')}, {vram} GB VRAM)")
        print(f"  BF16 supported: {bf16}")
        print("  Recommended starter: Qwen/Qwen2.5-1.5B-Instruct")
        print("  Quantization plan: BF16 → INT8 → INT4 (bitsandbytes)")
    elif cuda_ok and isinstance(vram, (int, float)) and vram >= 4:
        print(f"  Profile B lower end — {vram} GB VRAM")
        print("  Recommended starter: Qwen/Qwen2.5-0.5B-Instruct")
    else:
        print("  Profile A — CPU-only or insufficient VRAM")
        print("  Recommended: Qwen2.5-0.5B-Instruct or GGUF via Ollama")

    bnb = results.get("bitsandbytes_version", "NOT INSTALLED")
    if "NOT INSTALLED" in str(bnb):
        print("\n  WARNING: bitsandbytes not installed — run: pip install bitsandbytes>=0.43.1")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    report = check_hardware()
    print_report(report)

"""
Build and persist the FAISS vector index from PUB public documents.

Supports two index variants:
  --variant specific   chunk_size=256, saved to index.persist_dir_specific
  --variant general    chunk_size=512, saved to index.persist_dir_general

Run this once per variant (or after changing documents).

Usage:
    python src/rag/build_index.py --variant specific
    python src/rag/build_index.py --variant general
"""

import argparse
import sys
from pathlib import Path

import yaml
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.data_prep.load_documents import load_pub_documents


def build_index(config_path: str = "configs/rag_config.yaml", variant: str = "specific") -> VectorStoreIndex:
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    embed_cfg = cfg["embedding"]
    index_cfg = cfg["index"]
    doc_cfg = cfg["documents"]

    persist_dir = Path(index_cfg[f"persist_dir_{variant}"])
    chunk_size   = index_cfg[f"chunk_size_{variant}"]
    chunk_overlap = index_cfg[f"chunk_overlap_{variant}"]

    persist_dir.mkdir(parents=True, exist_ok=True)

    print(f"Embedding model: {embed_cfg['model_name']}")
    embed_model = HuggingFaceEmbedding(
        model_name=embed_cfg["model_name"],
        embed_batch_size=embed_cfg.get("embed_batch_size", 32),
        device=embed_cfg.get("device", "cpu"),
    )

    documents = load_pub_documents(data_dir=doc_cfg["data_dir"])

    print(f"Variant: {variant}  chunk_size={chunk_size}, overlap={chunk_overlap}")
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    nodes = splitter.get_nodes_from_documents(documents)
    print(f"Total chunks: {len(nodes)}")

    print("Building vector index ...")
    index = VectorStoreIndex(
        nodes,
        embed_model=embed_model,
        show_progress=True,
    )

    index.storage_context.persist(persist_dir=str(persist_dir))
    print(f"Index persisted to: {persist_dir.resolve()}")

    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=["specific", "general"],
        default="specific",
        help="Which index to build: 'specific' (c256) or 'general' (c512)",
    )
    args = parser.parse_args()
    build_index(variant=args.variant)

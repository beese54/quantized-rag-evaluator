"""
Load the persisted FAISS index and retrieve top-k nodes for a query.

Usage:
    from src.rag.retrieve import load_retriever, retrieve
    retriever = load_retriever()
    nodes, context_str, sources = retrieve(retriever, "What is an on-site detention tank?")
"""

from pathlib import Path

import yaml
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


def load_retriever(config_path: str = "configs/rag_config.yaml"):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    persist_dir = Path(cfg["index"]["persist_dir"])
    if not persist_dir.exists():
        raise FileNotFoundError(
            f"Index not found at {persist_dir.resolve()}. Run src/rag/build_index.py first."
        )

    embed_model = HuggingFaceEmbedding(
        model_name=cfg["embedding"]["model_name"],
        device=cfg["embedding"].get("device", "cpu"),
    )

    storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
    index = load_index_from_storage(storage_context, embed_model=embed_model)

    top_k = cfg["retrieval"]["top_k"]
    retriever = index.as_retriever(similarity_top_k=top_k)
    return retriever


def retrieve(retriever, query: str) -> tuple[list, str, list[str]]:
    nodes = retriever.retrieve(query)

    context_parts = []
    sources = []
    for node in nodes:
        source = Path(node.metadata.get("file_name", "unknown")).name
        sources.append(source)
        context_parts.append(f"[Source: {source}]\n{node.text}")

    context_str = "\n\n---\n\n".join(context_parts)
    return nodes, context_str, sources

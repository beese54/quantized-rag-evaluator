"""
Load the persisted FAISS index and retrieve top-k nodes for a query.

Hybrid mode (default): Reciprocal Rank Fusion over BM25 (sparse) + FAISS (dense).
Set hybrid_mode: false in rag_config.yaml to fall back to dense-only.

Usage:
    from src.rag.retrieve import load_retriever, retrieve
    retriever = load_retriever()
    nodes, context_str, sources = retrieve(retriever, "What is an on-site detention tank?")
"""

import re
from pathlib import Path

import yaml
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


def _reciprocal_rank_fusion(ranked_lists: list, top_k: int, k: int = 60) -> list:
    """Merge multiple ranked NodeWithScore lists using Reciprocal Rank Fusion (k=60)."""
    scores: dict[str, float] = {}
    node_map: dict[str, object] = {}
    for ranked in ranked_lists:
        for rank, node_with_score in enumerate(ranked):
            nid = node_with_score.node.node_id
            scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + rank + 1)
            node_map[nid] = node_with_score
    sorted_ids = sorted(scores, key=lambda nid: scores[nid], reverse=True)
    return [node_map[nid] for nid in sorted_ids[:top_k]]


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

    retrieval_cfg = cfg["retrieval"]
    top_k = retrieval_cfg["top_k"]
    hybrid_mode = retrieval_cfg.get("hybrid_mode", True)

    if not hybrid_mode:
        return index.as_retriever(similarity_top_k=top_k)

    try:
        from llama_index.retrievers.bm25 import BM25Retriever

        bm25_top_k = retrieval_cfg.get("bm25_top_k", top_k)
        vector_retriever = index.as_retriever(similarity_top_k=top_k)
        bm25_retriever = BM25Retriever.from_defaults(
            docstore=storage_context.docstore,
            similarity_top_k=bm25_top_k,
        )
        print(f"Hybrid retriever: FAISS top_k={top_k} + BM25 top_k={bm25_top_k}, RRF fusion")
        return _HybridRetriever(vector_retriever, bm25_retriever, top_k)

    except ImportError:
        print(
            "Warning: llama-index-retrievers-bm25 not installed — falling back to dense-only. "
            "Install with: pip install rank_bm25 llama-index-retrievers-bm25"
        )
        return index.as_retriever(similarity_top_k=top_k)


class _HybridRetriever:
    """Thin wrapper that fuses a dense and sparse retriever via Reciprocal Rank Fusion."""

    def __init__(self, vector_retriever, bm25_retriever, top_k: int):
        self._vector = vector_retriever
        self._bm25 = bm25_retriever
        self._top_k = top_k

    def retrieve(self, query: str) -> list:
        dense_nodes = self._vector.retrieve(query)
        sparse_nodes = self._bm25.retrieve(query)
        return _reciprocal_rank_fusion([dense_nodes, sparse_nodes], self._top_k)


def retrieve(retriever, query: str) -> tuple[list, str, list[str]]:
    nodes = retriever.retrieve(query)

    context_parts = []
    sources = []
    for node in nodes:
        source = Path(node.metadata.get("file_name", "unknown")).name
        sources.append(source)
        # Derive year from filename (e.g. annualreport2019.pdf → 2019)
        year_match = re.search(r"(\d{4})", source)
        year_tag = f", Year: {year_match.group(1)}" if year_match else ""
        context_parts.append(f"[Source: {source}{year_tag}]\n{node.text}")

    context_str = "\n\n---\n\n".join(context_parts)
    return nodes, context_str, sources

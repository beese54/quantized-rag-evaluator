"""
Build and persist the FAISS vector index from PUB public documents.

Run this ONCE (or after adding new documents).
The index is saved to indexes/ and reloaded by retrieve.py.

Usage:
    python src/rag/build_index.py
"""

from pathlib import Path

import yaml
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.data_prep.load_documents import load_pub_documents


def build_index(config_path: str = "configs/rag_config.yaml") -> VectorStoreIndex:
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    embed_cfg = cfg["embedding"]
    chunk_cfg = cfg["chunking"]
    index_cfg = cfg["index"]
    doc_cfg = cfg["documents"]

    persist_dir = Path(index_cfg["persist_dir"])
    persist_dir.mkdir(parents=True, exist_ok=True)

    print(f"Embedding model: {embed_cfg['model_name']}")
    embed_model = HuggingFaceEmbedding(
        model_name=embed_cfg["model_name"],
        embed_batch_size=embed_cfg.get("embed_batch_size", 32),
        device=embed_cfg.get("device", "cpu"),
    )

    documents = load_pub_documents(data_dir=doc_cfg["data_dir"])

    print(f"Chunking: chunk_size={chunk_cfg['chunk_size']}, overlap={chunk_cfg['chunk_overlap']}")
    splitter = SentenceSplitter(
        chunk_size=chunk_cfg["chunk_size"],
        chunk_overlap=chunk_cfg["chunk_overlap"],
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
    build_index()

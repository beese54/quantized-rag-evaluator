"""
Smoke test for retrieval.
Requires a built index (run src/rag/build_index.py first).
Skip this test if the index doesn't exist yet.
"""

import pytest
from pathlib import Path


@pytest.mark.skipif(not Path("indexes").exists(), reason="Index not built yet")
def test_retrieve_returns_nodes():
    from src.rag.retrieve import load_retriever, retrieve
    retriever = load_retriever()
    nodes, context_str, sources = retrieve(retriever, "What is a detention tank?")
    assert len(nodes) > 0
    assert isinstance(context_str, str) and len(context_str) > 10
    assert isinstance(sources, list)

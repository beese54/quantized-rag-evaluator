"""
Load the persisted FAISS index and retrieve top-k nodes for a query.

Year-aware mode (default): detects year intent in the query and applies
MetadataFilters on file_name so the model only sees chunks from the relevant
annual report edition(s). This prevents cross-year hallucinations where the
same statistic appears with different values in each year's report.

Modes detected by detect_year_intent():
  "specific" — an explicit year (or FY year) was mentioned → filter to that year
  "latest"   — "latest/recent/current" → filter to max_year
  "when"     — "when did X happen?" → retrieve across all years, wider top_k
  "general"  — no temporal signal → retrieve across all years, wider top_k

Usage:
    from src.rag.retrieve import load_retriever, retrieve
    retriever = load_retriever()
    nodes, context_str, sources = retrieve(retriever, "What happened in FY2019?")
"""

import re
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

import yaml
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.vector_stores.types import (
    MetadataFilters,
    MetadataFilter,
    FilterOperator,
    FilterCondition,
)

# ── Year intent detection ────────────────────────────────────────────────────

@dataclass
class YearIntent:
    mode: str              # "specific" | "latest" | "when" | "general"
    years: list[int] = field(default_factory=list)


def detect_year_intent(query: str, max_year: int = 2025) -> YearIntent:
    """Classify the temporal intent of a query and extract relevant years."""
    q = query

    # 1. FY pattern — PUB fiscal year offset: FY2018 data lives in annualreport2019.pdf
    fy_matches = re.findall(r"\bFY\s*(\d{4})\b", q, re.IGNORECASE)
    if fy_matches:
        years = []
        for y in fy_matches:
            y = int(y)
            years += [y, y + 1]
        return YearIntent(mode="specific", years=sorted(set(years)))

    # 2. "latest / recent / current / now / today" (checked before year scan)
    if re.search(r"\b(latest|most recent|current|now|today)\b", q, re.IGNORECASE):
        return YearIntent(mode="latest", years=[max_year])

    # 3. Explicit calendar year(s) in corpus range 2012–2025
    year_hits = [int(y) for y in re.findall(r"\b(201[2-9]|202[0-5])\b", q)]
    if year_hits:
        min_y, max_y = min(year_hits), max(year_hits)
        years = list(range(min_y, max_y + 1)) if max_y > min_y else year_hits
        return YearIntent(mode="specific", years=sorted(set(years)))

    # 4. "when" questions — broad retrieval, let model identify the year
    if re.search(r"\bwhen\b", q, re.IGNORECASE):
        return YearIntent(mode="when", years=[])

    # 5. Default — general question, retrieve across all years
    return YearIntent(mode="general", years=[])


# ── Filter helpers ───────────────────────────────────────────────────────────

def _build_year_filters(years: list[int]) -> MetadataFilters:
    """OR-combine TEXT_MATCH filters on file_name for each target year."""
    return MetadataFilters(
        filters=[
            MetadataFilter(
                key="file_name",
                value=str(y),
                operator=FilterOperator.TEXT_MATCH,
            )
            for y in years
        ],
        condition=FilterCondition.OR,
    )


def _extract_year_from_source(source: str) -> int:
    """Return the 4-digit year from a filename like annualreport2019.pdf, or 0."""
    m = re.search(r"(\d{4})", source)
    return int(m.group(1)) if m else 0


# ── Reciprocal Rank Fusion (kept for general/when queries with hybrid mode) ─

def _reciprocal_rank_fusion(ranked_lists: list, top_k: int, k: int = 60) -> list:
    scores: dict[str, float] = {}
    node_map: dict[str, object] = {}
    for ranked in ranked_lists:
        for rank, nws in enumerate(ranked):
            nid = nws.node.node_id
            scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + rank + 1)
            node_map[nid] = nws
    sorted_ids = sorted(scores, key=lambda nid: scores[nid], reverse=True)
    return [node_map[nid] for nid in sorted_ids[:top_k]]


# ── Year-aware retriever ─────────────────────────────────────────────────────

class _YearAwareRetriever:
    """Retriever that applies year-based MetadataFilters based on query intent.

    Routes specific/latest queries to index_specific (c256 — tighter chunks, less
    cross-year stat mixing) and general/when queries to index_general (c512 — wider
    chunks, richer context for open-ended questions).
    """

    def __init__(
        self,
        index_specific,
        index_general,
        storage_context_general,
        top_k: int,
        max_year: int,
        hybrid_mode: bool,
        bm25_top_k: int,
        general_top_k_mult: int,
        fallback_threshold: int,
        rerank: bool = False,
        rerank_model: str = "",
        rerank_general: bool = False,
        rerank_general_model: str = "",
    ):
        self._index_specific = index_specific
        self._index_general  = index_general
        self._storage_context = storage_context_general  # BM25 uses the general docstore
        self._top_k = top_k
        self._max_year = max_year
        self._hybrid_mode = hybrid_mode
        self._bm25_top_k = bm25_top_k
        self._general_top_k_mult = general_top_k_mult
        self._fallback_threshold = fallback_threshold
        self._bm25 = self._try_build_bm25()
        self._reranker = self._load_reranker(rerank_model) if rerank else None
        self._general_reranker = self._load_reranker(rerank_general_model) if rerank_general else None

    def _try_build_bm25(self):
        if not self._hybrid_mode:
            return None
        try:
            from llama_index.retrievers.bm25 import BM25Retriever
            return BM25Retriever.from_defaults(
                docstore=self._storage_context.docstore,
                similarity_top_k=self._bm25_top_k,
            )
        except ImportError:
            return None

    def _load_reranker(self, model_name: str):
        from sentence_transformers import CrossEncoder
        print(f"  Loading re-ranker: {model_name}")
        return CrossEncoder(model_name)

    def _rerank(self, query: str, nodes: list, reranker) -> list:
        if len(nodes) <= self._top_k:
            return nodes
        pairs = [(query, node.node.text) for node in nodes]
        scores = reranker.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(scores, nodes), key=lambda x: x[0], reverse=True)
        kept = [n for _, n in ranked[: self._top_k]]
        print(f"  [rerank] {len(nodes)} -> {len(kept)} nodes")
        return kept

    def retrieve(self, query: str) -> list:
        intent = detect_year_intent(query, max_year=self._max_year)

        if intent.mode in ("specific", "latest"):
            # c256 index: tighter chunks reduce cross-year stat mixing
            filters = _build_year_filters(intent.years)
            top_k = self._top_k * max(1, len(intent.years))
            retriever = self._index_specific.as_retriever(
                similarity_top_k=top_k,
                filters=filters,
            )
            nodes = retriever.retrieve(query)

            # Fallback: if the year isn't in corpus, retrieve without filter
            if len(nodes) < self._fallback_threshold:
                retriever = self._index_specific.as_retriever(similarity_top_k=self._top_k)
                nodes = retriever.retrieve(query)
                print(f"  [year-filter fallback] intent={intent}, got {len(nodes)} nodes unfiltered")

            if self._reranker:
                nodes = self._rerank(query, nodes, self._reranker)
            print(f"  [year-aware] mode={intent.mode}, years={intent.years}, nodes={len(nodes)}")
            return nodes

        else:
            # c512 index: wider chunks give richer context for general/when questions
            wide_top_k = self._top_k * self._general_top_k_mult
            dense_nodes = self._index_general.as_retriever(
                similarity_top_k=wide_top_k
            ).retrieve(query)

            if self._hybrid_mode and self._bm25 is not None:
                sparse_nodes = self._bm25.retrieve(query)
                nodes = _reciprocal_rank_fusion([dense_nodes, sparse_nodes], wide_top_k)
            else:
                nodes = dense_nodes

            if self._general_reranker is not None:
                nodes = self._rerank(query, nodes, self._general_reranker)

            print(f"  [year-aware] mode={intent.mode}, nodes={len(nodes)}")
            return nodes


# ── Public API ───────────────────────────────────────────────────────────────

def load_retriever(config_path: str = "configs/rag_config.yaml"):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    index_cfg = cfg["index"]
    persist_dir_specific = Path(index_cfg["persist_dir_specific"])
    persist_dir_general  = Path(index_cfg["persist_dir_general"])

    for pd, label in [(persist_dir_specific, "specific (c256)"), (persist_dir_general, "general (c512)")]:
        if not pd.exists():
            raise FileNotFoundError(
                f"Index '{label}' not found at {pd.resolve()}. "
                f"Run: python src/rag/build_index.py --variant {'specific' if 'c256' in label else 'general'}"
            )

    embed_model = HuggingFaceEmbedding(
        model_name=cfg["embedding"]["model_name"],
        device=cfg["embedding"].get("device", "cpu"),
    )

    sc_specific = StorageContext.from_defaults(persist_dir=str(persist_dir_specific))
    index_specific = load_index_from_storage(sc_specific, embed_model=embed_model)

    sc_general = StorageContext.from_defaults(persist_dir=str(persist_dir_general))
    index_general = load_index_from_storage(sc_general, embed_model=embed_model)

    retrieval_cfg = cfg["retrieval"]
    top_k = retrieval_cfg["top_k"]
    year_aware = retrieval_cfg.get("year_aware", True)

    if not year_aware:
        # Legacy dense-only — use the general (c512) index for backward compat
        return index_general.as_retriever(similarity_top_k=top_k)

    return _YearAwareRetriever(
        index_specific=index_specific,
        index_general=index_general,
        storage_context_general=sc_general,
        top_k=top_k,
        max_year=retrieval_cfg.get("max_year", 2025),
        hybrid_mode=retrieval_cfg.get("hybrid_mode", True),
        bm25_top_k=retrieval_cfg.get("bm25_top_k", top_k),
        general_top_k_mult=retrieval_cfg.get("general_top_k_multiplier", 2),
        fallback_threshold=retrieval_cfg.get("filter_fallback_threshold", 2),
        rerank=retrieval_cfg.get("rerank", False),
        rerank_model=retrieval_cfg.get("rerank_model", ""),
        rerank_general=retrieval_cfg.get("rerank_general", False),
        rerank_general_model=retrieval_cfg.get("rerank_general_model", ""),
    )


def retrieve(retriever, query: str) -> tuple[list, str, list[str]]:
    nodes = retriever.retrieve(query)

    # Determine intent for context formatting (works for both _YearAwareRetriever
    # and legacy plain retrievers returned when year_aware=false)
    max_year = getattr(retriever, "_max_year", 2025)
    intent = detect_year_intent(query, max_year=max_year)

    sources = []
    for node in nodes:
        source = Path(node.metadata.get("file_name", "unknown")).name
        sources.append(source)

    if intent.mode in ("specific", "latest"):
        # Flat format — all chunks from (approximately) the same year
        context_parts = []
        for node, source in zip(nodes, sources):
            year_tag = _extract_year_from_source(source)
            year_str = f", Year: {year_tag}" if year_tag else ""
            context_parts.append(f"[Source: {source}{year_str}]\n{node.text}")
        context_str = "\n\n---\n\n".join(context_parts)

    else:
        # Group by year so the model can reason across editions without confusion
        paired = list(zip(nodes, sources))
        paired.sort(key=lambda x: _extract_year_from_source(x[1]))
        sections = []
        for year_val, grp in groupby(paired, key=lambda x: _extract_year_from_source(x[1])):
            year_label = f"=== Year {year_val} ===" if year_val else "=== Unknown Year ==="
            chunks = [f"[Source: {src}]\n{nd.text}" for nd, src in grp]
            sections.append(year_label + "\n\n" + "\n\n".join(chunks))
        context_str = "\n\n".join(sections)

    return nodes, context_str, sources

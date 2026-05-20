"""
Load PUB public documents from data/raw/pub_documents/ using pypdf page-by-page extraction.

SimpleDirectoryReader is NOT used here — it ingests embedded PDF image metadata (Adobe XMP,
Photoshop color profiles) instead of the actual report text, polluting the FAISS index with
172K+ garbage nodes.  pypdf extracts text per page and filters to readable English prose only.

Usage:
    from src.data_prep.load_documents import load_pub_documents
    documents = load_pub_documents(data_dir="data/raw/pub_documents")
"""

from __future__ import annotations

import re
from pathlib import Path


def _is_readable_chunk(text: str, min_word_count: int = 30) -> bool:
    """Return True only for text that looks like real English prose."""
    if len(text) < 150:
        return False
    tokens = text.split()
    word_tokens = [t for t in tokens if sum(c.isalpha() for c in t) >= 3]
    if len(word_tokens) < min_word_count:
        return False
    if len(tokens) == 0 or len(word_tokens) / len(tokens) < 0.50:
        return False
    text_lower = text.lower()
    common_words = (" the ", " of ", " and ", " in ", " to ", " is ", " was ", " are ", " that ")
    return any(w in text_lower for w in common_words)


def load_pub_documents(data_dir: str = "data/raw/pub_documents") -> list:
    """
    Extract readable text pages from all PDF files in data_dir.
    Returns a list of LlamaIndex Document objects, one per readable page.
    """
    import pypdf
    from llama_index.core import Document

    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path.resolve()}")

    pdf_files = sorted(data_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_path.resolve()}")

    documents: list[Document] = []
    skipped = 0

    for pdf_path in pdf_files:
        year_match = re.search(r"(\d{4})", pdf_path.stem)
        year = int(year_match.group(1)) if year_match else None

        try:
            reader = pypdf.PdfReader(str(pdf_path))
            for page_num, page in enumerate(reader.pages):
                try:
                    raw = page.extract_text() or ""
                    clean = "".join(c if c.isprintable() or c in "\n\t " else " " for c in raw)
                    if _is_readable_chunk(clean):
                        documents.append(Document(
                            text=clean.strip(),
                            metadata={
                                "file_name": pdf_path.name,
                                "page_num": page_num + 1,
                                "year": year,
                            },
                            id_=f"{pdf_path.stem}_p{page_num + 1}",
                        ))
                    else:
                        skipped += 1
                except Exception:
                    skipped += 1
        except Exception as exc:
            print(f"  Warning: could not read {pdf_path.name}: {exc}")

    print(f"Loaded {len(documents)} readable pages from {len(pdf_files)} PDFs "
          f"({skipped} non-text pages skipped) — {data_path.resolve()}")
    return documents

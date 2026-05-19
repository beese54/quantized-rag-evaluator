"""
Draft or auto-generate evaluation Q&A pairs from PUB document chunks.

Modes:
  inspect      — Print chunks to inspire manual Q&A writing
  validate     — Check an existing pub_qa_eval.jsonl for required fields
  llm-generate — Auto-generate 30 Q&A pairs using Claude Haiku (requires ANTHROPIC_API_KEY in .env)

Usage:
    python src/data_prep/generate_eval_questions.py --mode inspect
    python src/data_prep/generate_eval_questions.py --mode validate
    python src/data_prep/generate_eval_questions.py --mode llm-generate
    python src/data_prep/generate_eval_questions.py --mode llm-generate --count 30 --overwrite

JSONL format for each entry:
{
    "question": "...",
    "expected_answer": "...",
    "source_file": "...",
    "source_url": "...",
    "expected_keywords": ["kw1", "kw2"],
    "answer_type": "factual | technical_explanation | procedural | definition"
}
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

EVAL_FILE = Path("data/eval/pub_qa_eval.jsonl")
SOURCE_URL = "https://www.pub.gov.sg/annualreport"
REQUIRED_FIELDS = ["question", "expected_answer", "source_file", "source_url", "expected_keywords", "answer_type"]

LLM_GENERATE_PROMPT = """\
You are helping build a factual Q&A evaluation dataset from PUB (Singapore's national water agency) annual reports.

Given the document excerpt below, generate ONE high-quality question that:
- Has a clear, specific factual answer contained in the excerpt
- Tests knowledge of numbers, names, programmes, initiatives, or specific details
- Cannot be answered with a simple "yes" or "no"

Then provide:
- A concise expected answer (2-4 sentences using facts from the excerpt)
- 3-5 expected_keywords that MUST appear in any correct answer (specific nouns, numbers, or technical terms)
- answer_type: one of "factual", "technical_explanation", "procedural", "definition"

Document excerpt (source: {source_file}):
---
{chunk_text}
---

Respond with ONLY valid JSON, no other text:
{{
  "question": "...",
  "expected_answer": "...",
  "expected_keywords": ["kw1", "kw2", "kw3"],
  "answer_type": "factual"
}}"""


def inspect_chunks(data_dir: str = "data/raw/pub_documents", n_chunks: int = 20):
    from llama_index.core.node_parser import SentenceSplitter

    from src.data_prep.load_documents import load_pub_documents

    docs = load_pub_documents(data_dir)
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
    nodes = splitter.get_nodes_from_documents(docs)

    print(f"\nTotal chunks: {len(nodes)}")
    print("=" * 60)
    print(f"Showing first {min(n_chunks, len(nodes))} chunks — use these to write Q&A pairs.\n")

    for i, node in enumerate(nodes[:n_chunks]):
        source = Path(node.metadata.get("file_name", "unknown")).name
        print(f"--- Chunk {i+1} | source: {source} ---")
        print(node.text[:500])
        print()


def validate_eval_file():
    if not EVAL_FILE.exists():
        print(f"ERROR: {EVAL_FILE} does not exist yet.")
        return

    entries = []
    with open(EVAL_FILE, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                entries.append((i, entry))
            except json.JSONDecodeError as e:
                print(f"  Line {i}: JSON parse error — {e}")

    print(f"\npub_qa_eval.jsonl — {len(entries)} entries\n")
    errors = 0
    for i, entry in entries:
        missing = [f for f in REQUIRED_FIELDS if f not in entry or not entry[f]]
        if missing:
            print(f"  Line {i}: missing fields {missing}")
            errors += 1

    if errors == 0:
        print(f"All {len(entries)} entries are valid.")
    else:
        print(f"\n{errors} entries have issues.")


_REFUSAL_PREFIXES = (
    "i cannot", "i apologize", "unable to generate", "i'm unable",
    "i am unable", "i can't", "no valid question", "this excerpt",
    "this document excerpt", "the text appears", "the provided text",
)


def _is_readable_chunk(text: str, min_word_count: int = 40) -> bool:
    """
    Return True only for chunks that look like real English prose.
    Rejects: PDF color metadata, font tables, XML fragments, number sequences.
    """
    if len(text) < 150:
        return False
    # Count tokens that are real words: 3+ alphabetic characters
    tokens = text.split()
    word_tokens = [t for t in tokens if sum(c.isalpha() for c in t) >= 3]
    if len(word_tokens) < min_word_count:
        return False
    # At least 50% of tokens should be word-like
    if len(tokens) == 0 or len(word_tokens) / len(tokens) < 0.50:
        return False
    # Must contain common English function words (rules out encoded/garbage text)
    text_lower = text.lower()
    common_words = (" the ", " of ", " and ", " in ", " to ", " is ", " was ", " are ", " that ")
    if not any(w in text_lower for w in common_words):
        return False
    return True


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON in LLM response: {text[:200]}")
    return json.loads(match.group())


def _call_haiku(prompt: str) -> dict:
    import anthropic
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    return _extract_json(msg.content[0].text)


# Seed queries covering each annual report era and PUB topic domain
_SEED_QUERIES = [
    "PUB water treatment technology innovation",
    "PUB financial performance revenue expenditure",
    "PUB workforce staff employees headcount",
    "PUB solar energy floating panels reservoir",
    "PUB flood management drainage infrastructure",
    "PUB NEWater recycled water production capacity",
    "PUB desalination plant water supply",
    "PUB sponsorship scholarship engineering programme",
    "PUB reservoir water storage capacity",
    "PUB Smart Water Meter digitalisation",
    "PUB coastal protection sea level rise",
    "PUB Active Beautiful Clean ABC Waters programme",
    "PUB waterworks upgrading construction project",
    "PUB international cooperation water export",
    "PUB safety incidents workplace performance",
    "PUB customer service water tariff pricing",
    "PUB water demand consumption Singapore",
    "PUB sustainability environment carbon emissions",
    "PUB Integrated Water Master Plan future supply",
    "PUB used water sewerage treatment plant",
    "PUB Bedok Jurong Choa Chu Kang waterworks",
    "PUB Marina Barrage reservoir water quality",
    "PUB on-site detention tanks stormwater management",
    "PUB Tengeh Lower Seletar Bedok reservoir",
    "PUB grants contribution government funding",
    "PUB annual report highlights achievements awards",
    "PUB key performance indicators targets",
    "PUB water quality monitoring testing compliance",
    "PUB Deep Tunnel Sewerage System DTSS",
    "PUB climate change adaptation resilience",
]


def _extract_pdf_pages(pdf_path: Path, min_text_len: int = 300) -> list[str]:
    """Extract readable text pages directly from a PDF using pypdf."""
    import pypdf
    pages = []
    try:
        reader = pypdf.PdfReader(str(pdf_path))
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
                clean = "".join(c if c.isprintable() or c in "\n\t " else " " for c in text)
                if _is_readable_chunk(clean, min_word_count=30) and len(clean) >= min_text_len:
                    pages.append(clean.strip())
            except Exception:
                continue
    except Exception as exc:
        print(f"  Warning: could not read {pdf_path.name}: {exc}")
    return pages


def generate_with_llm(
    index_dir: str = "indexes",
    target_count: int = 30,
    overwrite: bool = False,
    seed: int = 42,
    data_dir: str = "data/raw/pub_documents",
):
    from dotenv import load_dotenv
    load_dotenv()

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise EnvironmentError("ANTHROPIC_API_KEY not set. Add it to your .env file.")

    if EVAL_FILE.exists() and not overwrite:
        print(f"{EVAL_FILE} already exists. Use --overwrite to replace it.")
        return

    # Extract text directly from PDFs page-by-page — bypasses LlamaIndex metadata issue
    pdf_dir = Path(data_dir)
    pdf_files = sorted(pdf_dir.glob("annualreport*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No annual report PDFs found in {pdf_dir.resolve()}")

    print(f"Extracting text from {len(pdf_files)} PDF files directly...")
    all_chunks: list[tuple[str, str]] = []  # (source_filename, page_text)

    for pdf_path in pdf_files:
        pages = _extract_pdf_pages(pdf_path)
        for page_text in pages:
            all_chunks.append((pdf_path.name, page_text))
        print(f"  {pdf_path.name}: {len(pages)} readable pages")

    print(f"\nTotal readable pages: {len(all_chunks)}")
    if not all_chunks:
        raise RuntimeError("No readable pages extracted. Check data/raw/pub_documents/")

    # Sample evenly across source files for year coverage
    random.seed(seed)
    by_source: dict[str, list] = {}
    for src, text in all_chunks:
        by_source.setdefault(src, []).append((src, text))

    sources = sorted(by_source.keys())
    per_source = max(2, (target_count * 2) // len(sources))

    chunks_to_use: list[tuple[str, str]] = []
    for src in sources:
        sample = random.sample(by_source[src], min(per_source, len(by_source[src])))
        chunks_to_use.extend(sample)

    random.shuffle(chunks_to_use)
    chunks_to_use = chunks_to_use[: target_count * 2]

    print(f"\nGenerating Q&A pairs with Claude Haiku (trying up to {len(chunks_to_use)} chunks, target: {target_count})...\n")

    entries = []
    failed = 0
    for i, (source_file, chunk_text_raw) in enumerate(chunks_to_use, 1):
        if len(entries) >= target_count:
            break
        chunk_text = chunk_text_raw[:1200]  # keep prompt within token budget

        prompt = LLM_GENERATE_PROMPT.format(source_file=source_file, chunk_text=chunk_text)

        try:
            result = _call_haiku(prompt)
            entry = {
                "question": result["question"].strip(),
                "expected_answer": result["expected_answer"].strip(),
                "source_file": source_file,
                "source_url": SOURCE_URL,
                "expected_keywords": [k.strip().lower() for k in result.get("expected_keywords", [])],
                "answer_type": result.get("answer_type", "factual"),
            }
            # Reject refusals and incomplete entries
            q_lower = entry["question"].lower()
            if any(q_lower.startswith(p) for p in _REFUSAL_PREFIXES):
                raise ValueError(f"Haiku refused this chunk: {entry['question'][:80]}")
            if not entry["question"] or not entry["expected_answer"] or not entry["expected_keywords"]:
                raise ValueError("Missing required fields in LLM response")
            if len(entry["expected_answer"]) < 30:
                raise ValueError("Expected answer too short")
            entries.append(entry)
            print(f"  [{i}/{len(chunks_to_use)}] ✓  {source_file}: {entry['question'][:70]}...")
        except Exception as exc:
            failed += 1
            print(f"  [{i}/{len(chunks_to_use)}] ✗  {source_file}: {exc}")

    print(f"\nGenerated {len(entries)} entries ({failed} failed).")

    if not entries:
        print("No entries generated. Check your ANTHROPIC_API_KEY and document chunks.")
        return

    EVAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_FILE, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\nSaved to {EVAL_FILE}")
    validate_eval_file()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["inspect", "validate", "llm-generate"], default="inspect")
    parser.add_argument("--n", type=int, default=20, help="Chunks to print in inspect mode")
    parser.add_argument("--count", type=int, default=30, help="Number of Q&A pairs to generate (llm-generate mode)")
    parser.add_argument("--data-dir", default="data/raw/pub_documents", help="Path to PDF documents (llm-generate mode)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing eval file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for chunk sampling")
    args = parser.parse_args()

    if args.mode == "inspect":
        inspect_chunks(n_chunks=args.n)
    elif args.mode == "validate":
        validate_eval_file()
    elif args.mode == "llm-generate":
        generate_with_llm(data_dir=args.data_dir, target_count=args.count, overwrite=args.overwrite, seed=args.seed)

"""
Auto-generate metadata.csv rows for any PDF/TXT files in the pub_documents folder
that are not already tracked.

Fills in automatically:
  - file_name, document_type, date_accessed
  - title: read from PDF /Info metadata, then fall back to filename-derived title
  - source_url: set to PUB annual reports landing page as placeholder
  - notes: "PUB public annual report"

Usage:
    python src/data_prep/auto_metadata.py
"""

import re
from datetime import date
from pathlib import Path

import pandas as pd

DOCS_DIR = Path("data/raw/pub_documents")
METADATA_FILE = DOCS_DIR / "metadata.csv"
SUPPORTED_EXTENSIONS = {".pdf": "PDF", ".txt": "TXT"}
DEFAULT_SOURCE_URL = "https://www.pub.gov.sg/annualreport"


def extract_pdf_title(fpath: Path) -> str:
    """Try to read the /Title field from a PDF's info dictionary."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(fpath))
        info = reader.metadata
        if info and info.title and info.title.strip():
            return info.title.strip()
    except Exception:
        pass
    return ""


def derive_title_from_filename(filename: str) -> str:
    """
    Convert filename to a human-readable title.
    annualreport2024.pdf  → PUB Annual Report 2024
    annualreport2012.pdf  → PUB Annual Report 2012
    anything_else.pdf     → Anything Else
    """
    stem = Path(filename).stem  # strip extension
    # Match pattern: annualreportYYYY
    match = re.match(r"annualreport(\d{4})", stem, re.IGNORECASE)
    if match:
        year = match.group(1)
        return f"PUB Annual Report {year}"
    # Generic fallback: replace underscores/hyphens with spaces, title-case
    return stem.replace("_", " ").replace("-", " ").title()


def auto_metadata():
    # Load existing metadata (or start fresh)
    if METADATA_FILE.exists():
        df = pd.read_csv(METADATA_FILE, dtype=str).fillna("")
    else:
        df = pd.DataFrame(columns=["file_name", "title", "source_url", "document_type", "date_accessed", "notes"])

    existing_files = set(df["file_name"].tolist())

    # Scan for new files
    new_rows = []
    for ext, doc_type in SUPPORTED_EXTENSIONS.items():
        for fpath in sorted(DOCS_DIR.glob(f"*{ext}")):
            if fpath.name not in existing_files:
                # Try PDF metadata first, then derive from filename
                if ext == ".pdf":
                    print(f"  Reading PDF metadata: {fpath.name} ...", end=" ", flush=True)
                    title = extract_pdf_title(fpath)
                    if title:
                        print(f"found: '{title}'")
                    else:
                        title = derive_title_from_filename(fpath.name)
                        print(f"derived: '{title}'")
                else:
                    title = derive_title_from_filename(fpath.name)

                new_rows.append({
                    "file_name": fpath.name,
                    "title": title,
                    "source_url": DEFAULT_SOURCE_URL,
                    "document_type": doc_type,
                    "date_accessed": date.today().isoformat(),
                    "notes": "PUB public annual report",
                })

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        df = pd.concat([df, new_df], ignore_index=True)
        df.to_csv(METADATA_FILE, index=False, encoding="utf-8")
        print(f"\nAdded {len(new_rows)} new file(s) to metadata.csv\n")
    else:
        print("\nNo new files found — metadata.csv is up to date.\n")

    if df.empty:
        print("metadata.csv is empty. Place PDF or TXT files in data/raw/pub_documents/ and re-run.")
        return

    print("\nFinal metadata.csv contents:")
    print(f"\n{'file_name':<30} {'title':<35} {'source_url'}")
    print("-" * 100)
    for _, row in df.iterrows():
        print(f"{row['file_name']:<30} {row['title']:<35} {row['source_url']}")

    print(f"\nTotal: {len(df)} documents")
    print(f"File: {METADATA_FILE.resolve()}")
    print("\nTip: If you have specific PDF download URLs, open metadata.csv and update the source_url column.")
    print("     Otherwise it defaults to the PUB annual reports page — that's fine to proceed.")


if __name__ == "__main__":
    auto_metadata()

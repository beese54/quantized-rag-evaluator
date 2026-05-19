"""
Validate and display metadata.csv for the PUB document corpus.

Usage:
    python src/data_prep/build_metadata.py
"""

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["file_name", "title", "source_url", "document_type", "date_accessed", "notes"]
METADATA_PATH = Path("data/raw/pub_documents/metadata.csv")
DOCS_DIR = Path("data/raw/pub_documents")


def validate_metadata():
    if not METADATA_PATH.exists():
        print(f"ERROR: {METADATA_PATH} does not exist.")
        return

    df = pd.read_csv(METADATA_PATH)

    # Check required columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        print(f"ERROR: metadata.csv is missing columns: {missing_cols}")
        return

    if df.empty:
        print("metadata.csv exists but has no rows yet. Add document entries before indexing.")
        return

    print(f"\nmetadata.csv — {len(df)} documents\n")
    print(df[["file_name", "title", "document_type", "date_accessed"]].to_string(index=False))

    # Check that each file_name actually exists on disk
    print("\n[File existence check]")
    for _, row in df.iterrows():
        fpath = DOCS_DIR / row["file_name"]
        exists = "OK" if fpath.exists() else "MISSING"
        print(f"  {exists}  {row['file_name']}")


if __name__ == "__main__":
    validate_metadata()

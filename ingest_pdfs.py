"""
Ingest 25-Year Supreme Court Judgments (PDF, TXT, CSV to ChromaDB)
==================================================================
Comprehensive pipeline to parse Indian Supreme Court judgments (2000–2026),
extract text and case metadata, split into semantic chunks, and generate
persistent ChromaDB vectors with native SQLite FTS5 keyword indexing.
Compatible with Python 3.12 through Python 3.15.2.
"""

from __future__ import annotations

import os
import re
import sys
import argparse
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm

import pymupdf  # Modern PyMuPDF API
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from legal_rag_system import (
    create_embedding_model,
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

DEFAULT_DATA_DIR = "./archive/supreme_court_judgments"


def extract_metadata(filename: str, preview_text: str) -> dict:
    """Extract case name, date, court, and summary from filename and initial text."""
    # Attempt to extract year (1950–2026)
    year_match = re.search(r"(19\d{2}|20\d{2})", filename)
    if not year_match:
        year_match = re.search(r"\b(19\d{2}|20\d{2})\b", preview_text)
    date_val = year_match.group(0) if year_match else "2020"

    case_name = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    if len(case_name) > 90:
        case_name = case_name[:87] + "..."

    summary_preview = preview_text[:300].replace("\n", " ").strip()
    if not summary_preview:
        summary_preview = f"Supreme Court judgment in {case_name} ({date_val})."

    return {
        "case_name": case_name,
        "date": date_val,
        "court": "Supreme Court of India",
        "summary": summary_preview,
        "source_file": filename,
    }


def parse_pdf(file_path: Path) -> tuple[str, str]:
    """Extract full text and first page preview from a PDF using PyMuPDF."""
    doc = pymupdf.open(file_path)
    pages = []
    first_page = ""
    for i, page in enumerate(doc):
        text = page.get_text() or ""
        text = re.sub(r"\n{3,}", "\n\n", text)
        if i == 0:
            first_page = text
        pages.append(text)
    doc.close()
    return "\n\n".join(pages).strip(), first_page


def parse_txt(file_path: Path) -> tuple[str, str]:
    """Read a raw text file."""
    for enc in ["utf-8", "latin-1", "cp1252"]:
        try:
            with open(file_path, "r", encoding=enc) as f:
                content = f.read().strip()
                return content, content[:1000]
        except UnicodeDecodeError:
            continue
    return "", ""


def load_from_directory(
    source_dir: Path,
    year_from: int = 2000,
    year_to: int = 2026,
    max_docs: int | None = None,
) -> list[tuple[str, dict]]:
    """Scan directory for PDF and TXT judgment files, filtering to the 25-year target window."""
    records = []

    # Collect PDF and TXT files
    pdf_files = list(source_dir.glob("**/*.pdf"))
    txt_files = list(source_dir.glob("**/*.txt"))
    all_files = pdf_files + txt_files

    print(f"[i] Located {len(pdf_files)} PDF(s) and {len(txt_files)} TXT file(s) in '{source_dir}'.")
    print(f"[*] Filtering judgments to 25-year window ({year_from}–{year_to})...")

    for file_path in tqdm(all_files, desc="Parsing files"):
        try:
            if file_path.suffix.lower() == ".pdf":
                text, preview = parse_pdf(file_path)
            else:
                text, preview = parse_txt(file_path)

            if not text or len(text) < 150:
                continue

            meta = extract_metadata(file_path.name, preview)
            try:
                year_int = int(meta["date"])
            except ValueError:
                year_int = 2010

            if not (year_from <= year_int <= year_to):
                continue  # Skip cases outside the 25-year timeline

            records.append((text, meta))
            if max_docs and len(records) >= max_docs:
                break
        except Exception as e:
            continue

    return records


def load_from_csv(
    csv_path: Path,
    year_from: int = 2000,
    year_to: int = 2026,
    max_docs: int | None = None,
) -> list[tuple[str, dict]]:
    """Parse Kaggle CSV datasets containing judgment text."""
    print(f"[*] Reading CSV dataset from '{csv_path}'...")
    df = pd.read_csv(csv_path)

    text_col = next((c for c in ["text", "judgment", "content", "opinion"] if c in df.columns), None)
    if not text_col:
        for col in df.columns:
            if df[col].dtype == object and df[col].astype(str).str.len().mean() > 500:
                text_col = col
                break

    if not text_col:
        raise ValueError(f"Could not identify a judgment text column in {csv_path}. Columns: {list(df.columns)}")

    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Filtering 25-year records"):
        text = str(row[text_col]).strip()
        if len(text) < 150:
            continue

        raw_date = str(row.get("date", row.get("year", "")))
        year_match = re.search(r"(19\d{2}|20\d{2})", raw_date)
        if not year_match:
            year_match = re.search(r"(19\d{2}|20\d{2})", text[:500])
        year_int = int(year_match.group(0)) if year_match else 2015

        if not (year_from <= year_int <= year_to):
            continue

        case_name = str(row.get("case_name", row.get("title", f"Judgment {year_int}"))).strip()
        meta = {
            "case_name": case_name[:85],
            "date": str(year_int),
            "court": "Supreme Court of India",
            "summary": text[:280].replace("\n", " ").strip(),
            "source_file": csv_path.name,
        }
        records.append((text, meta))
        if max_docs and len(records) >= max_docs:
            break

    return records


def ingest_legal_corpus(
    source: str,
    year_from: int = 2000,
    year_to: int = 2026,
    batch_size: int = 128,
    max_docs: int | None = None,
    device: str | None = None,
):
    """Chunk documents, compute embeddings, and build the persistent ChromaDB database."""
    load_dotenv()
    source_path = Path(source)

    if not source_path.exists():
        print(f"[!] Path '{source}' does not exist.")
        print("    Please download the Kaggle dataset and provide the folder or file path.")
        return

    # Extract documents
    if source_path.is_file() and source_path.suffix.lower() == ".csv":
        raw_records = load_from_csv(source_path, year_from, year_to, max_docs)
    elif source_path.is_dir():
        csv_files = list(source_path.glob("*.csv"))
        if csv_files:
            raw_records = load_from_csv(csv_files[0], year_from, year_to, max_docs)
        else:
            raw_records = load_from_directory(source_path, year_from, year_to, max_docs)
    else:
        print(f"[!] Unsupported source format for '{source}'.")
        return

    print(f"[OK] Total cases in target window ({year_from}–{year_to}): {len(raw_records)}")
    if not raw_records:
        print("[!] No records found matching the year range criteria.")
        return

    # Split into semantic chunks
    print(f"[*] Splitting text into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    all_chunks = []
    for text, meta in tqdm(raw_records, desc="Chunking text"):
        chunks = splitter.split_text(text)
        for idx, chunk in enumerate(chunks):
            chunk_meta = meta.copy()
            chunk_meta["chunk_id"] = idx
            all_chunks.append(Document(page_content=chunk, metadata=chunk_meta))

    print(f"[OK] Prepared {len(all_chunks):,} semantic chunks to embed.")

    # Initialize Embedding Model
    print("[*] Initializing BGE embedding model...")
    embed_model = create_embedding_model(device=device)

    # Initialize ChromaDB Vector Store
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=embed_model,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    # Batch embed into ChromaDB
    total = len(all_chunks)
    print(f"[*] Embedding and persisting into '{CHROMA_PERSIST_DIR}' (batch_size={batch_size})...")
    for i in tqdm(range(0, total, batch_size), desc="Embedding batches"):
        batch = all_chunks[i : i + batch_size]
        vector_store.add_documents(batch)

    final_count = vector_store._collection.count()
    print("=" * 72)
    print(f"🎉 [SUCCESS] 25-Year Legal Corpus successfully embedded into ChromaDB!")
    print(f"   Indexed Vectors:  {final_count:,}")
    print(f"   Persisted At:     {os.path.abspath(CHROMA_PERSIST_DIR)}")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed 25-Year Indian Supreme Court Dataset into ChromaDB")
    parser.add_argument("--dir", default=DEFAULT_DATA_DIR, help="Path to judgment files or directory")
    parser.add_argument("--year-from", type=int, default=2000, help="Start year of precedents (default: 2000)")
    parser.add_argument("--year-to", type=int, default=2026, help="End year of precedents (default: 2026)")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for embeddings")
    parser.add_argument("--max-docs", type=int, default=None, help="Optional limit for dry-run testing")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None, help="Force CPU or CUDA GPU")
    args = parser.parse_args()

    ingest_legal_corpus(
        source=args.dir,
        year_from=args.year_from,
        year_to=args.year_to,
        batch_size=args.batch_size,
        max_docs=args.max_docs,
        device=args.device,
    )

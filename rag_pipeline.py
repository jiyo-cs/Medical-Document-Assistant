import json
import os
import tempfile
from pathlib import Path

import faiss
import numpy as np

from app_paths import DATA_DIR, migrate_legacy_data
from chunking import split_pages
from embeddings import embed_text
from pdf_loader import load_pdf

EMBEDDING_MODEL = "nomic-embed-text"
DATA_DIR.mkdir(parents=True, exist_ok=True)
INDEX_PATH = DATA_DIR / "faiss.index"
CHUNKS_PATH = DATA_DIR / "chunks.json"


def _build_index(chunks):
    if not chunks:
        raise ValueError("There are no text chunks to index.")
    vectors = np.asarray([embed_text(chunk["text"]) for chunk in chunks], dtype="float32")
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise RuntimeError("Ollama returned invalid embedding dimensions.")
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def process_pdfs(files, existing_chunks=None):
    """Extract, split and embed PDFs; append new documents to existing chunks."""
    if not files:
        raise ValueError("Select at least one PDF file.")
    new_chunks = []
    for file_path in files:
        pages = load_pdf(file_path)
        new_chunks.extend(split_pages(pages))
    if not new_chunks:
        raise ValueError("No readable text was found. Scanned/image-only PDFs require OCR.")

    existing = list(existing_chunks or [])
    # Avoid duplicate chunks when a user selects the same PDF again.
    seen = {(c.get("source"), c.get("page"), c.get("text")) for c in existing}
    for chunk in new_chunks:
        key = (chunk.get("source"), chunk.get("page"), chunk.get("text"))
        if key not in seen:
            existing.append(chunk)
            seen.add(key)
    return _build_index(existing), existing


def search_pdf(question, index, chunks, top_k=6, min_score=None):
    if index is None or not chunks or getattr(index, "ntotal", 0) == 0:
        return []
    query = embed_text(question)
    vector = np.asarray([query], dtype="float32")
    faiss.normalize_L2(vector)
    count = min(max(1, int(top_k)), len(chunks), index.ntotal)
    scores, indices = index.search(vector, count)
    results = []
    for score, position in zip(scores[0], indices[0]):
        if position < 0:
            continue
        if min_score is not None and float(score) < min_score:
            continue
        item = dict(chunks[int(position)])
        item["score"] = float(score)
        results.append(item)
    return results


def save_index(index, chunks):
    if index is None or not chunks or index.ntotal != len(chunks):
        raise ValueError("Index and chunk metadata are empty or inconsistent.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(DATA_DIR)) as temp_dir:
        temp_index = Path(temp_dir) / "faiss.index"
        temp_chunks = Path(temp_dir) / "chunks.json"
        faiss.write_index(index, str(temp_index))
        temp_chunks.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_index, INDEX_PATH)
        os.replace(temp_chunks, CHUNKS_PATH)


def load_index():
    migrate_legacy_data()
    if not INDEX_PATH.is_file() or not CHUNKS_PATH.is_file():
        return None, []
    index = faiss.read_index(str(INDEX_PATH))
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    if not isinstance(chunks, list) or index.ntotal != len(chunks):
        raise ValueError("The saved FAISS index and chunks metadata do not match.")
    return index, chunks

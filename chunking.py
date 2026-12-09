from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


def split_pages(pages, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between zero and chunk_size - 1")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for page in pages:
        text = str(page.get("text", "")).strip()
        if not text:
            continue
        for part in splitter.split_text(text):
            if part.strip():
                chunks.append({
                    "text": part.strip(),
                    "source": str(page.get("source", "Unknown document")),
                    "page": int(page.get("page", 0)),
                })
    return chunks


def chunk_pages(pages, chunk_size=DEFAULT_CHUNK_SIZE, chunk_overlap=DEFAULT_CHUNK_OVERLAP):
    return split_pages(pages, chunk_size, chunk_overlap)


if __name__ == "__main__":
    import json
    from pathlib import Path

    pages_file = Path("pages.json")
    if not pages_file.exists():
        raise SystemExit("pages.json not found. Run pdf_loader.py with a PDF path first.")
    pages = json.loads(pages_file.read_text(encoding="utf-8"))
    chunks = split_pages(pages)
    Path("chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Chunking completed: {len(chunks)} chunks")

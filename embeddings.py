import requests

EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_EMBED_URL = "http://127.0.0.1:11434/api/embed"


def embed_text(text, model=EMBEDDING_MODEL, timeout=120):
    if not str(text).strip():
        raise ValueError("Cannot create an embedding for empty text")
    response = requests.post(
        OLLAMA_EMBED_URL,
        json={"model": model, "input": text},
        timeout=timeout,
    )
    response.raise_for_status()
    data = response.json()
    if data.get("embeddings"):
        return data["embeddings"][0]
    if data.get("embedding"):
        return data["embedding"]
    raise RuntimeError(f"Unexpected Ollama embedding response: {list(data)}")


def embed_chunks(chunks, model=EMBEDDING_MODEL, progress_callback=None):
    results = []
    for i, chunk in enumerate(chunks, start=1):
        item = dict(chunk)
        item["vector"] = embed_text(item["text"], model=model)
        results.append(item)
        if progress_callback:
            progress_callback(i, len(chunks))
    return results


if __name__ == "__main__":
    import json
    from pathlib import Path

    chunks_file = Path("chunks.json")
    if not chunks_file.exists():
        raise SystemExit("chunks.json not found. Run chunking.py first.")
    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
    embedded = embed_chunks(chunks, progress_callback=lambda i, total: print(f"Embedded {i}/{total}"))
    Path("embeddings.json").write_text(json.dumps(embedded, ensure_ascii=False), encoding="utf-8")
    print("Embeddings saved to embeddings.json")

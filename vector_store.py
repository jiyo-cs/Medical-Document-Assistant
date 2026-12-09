import json
import numpy as np
import faiss

from app_paths import DATA_DIR


def build_vector_store(embedded_chunks, output_dir=DATA_DIR):
    if not embedded_chunks:
        raise ValueError("No embedded chunks were provided.")
    vectors = np.asarray([item["vector"] for item in embedded_chunks], dtype="float32")
    if vectors.ndim != 2 or not vectors.size:
        raise ValueError("Embedding vectors have an invalid shape.")
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    from pathlib import Path
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_dir / "faiss.index"))
    metadata = [{k: v for k, v in item.items() if k != "vector"} for item in embedded_chunks]
    (output_dir / "chunks.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return index


if __name__ == "__main__":
    source = Path("embeddings.json")
    if not source.exists():
        raise SystemExit("embeddings.json not found. Run pdf_loader.py, chunking.py and embeddings.py first.")
    embedded_chunks = json.loads(source.read_text(encoding="utf-8"))
    index = build_vector_store(embedded_chunks)
    print(f"FAISS database created: {index.ntotal} vectors")

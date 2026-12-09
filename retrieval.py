import json
import numpy as np
import faiss

from app_paths import DATA_DIR, migrate_legacy_data
from embeddings import embed_text
from rag_pipeline import INDEX_PATH, CHUNKS_PATH


def search(query, top_k=5):
    migrate_legacy_data()
    if not INDEX_PATH.is_file() or not CHUNKS_PATH.is_file():
        raise FileNotFoundError("No saved document index. Add PDFs in MedicalRAG first.")
    index = faiss.read_index(str(INDEX_PATH))
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    if index.ntotal != len(chunks):
        raise ValueError("FAISS index and chunk metadata are inconsistent.")
    if not chunks:
        return []
    vector = np.asarray([embed_text(query)], dtype="float32")
    faiss.normalize_L2(vector)
    scores, positions = index.search(vector, min(max(1, int(top_k)), len(chunks)))
    results = []
    for score, position in zip(scores[0], positions[0]):
        if position >= 0:
            result = dict(chunks[int(position)])
            result["score"] = float(score)
            results.append(result)
    return results


if __name__ == "__main__":
    question = input("Enter your question: ").strip()
    for result in search(question):
        print("\n--------------------")
        print("Source:", result.get("source"))
        print("Page:", result.get("page"))
        print("Score:", round(result.get("score", 0), 4))
        print("Text:", result.get("text", ""))

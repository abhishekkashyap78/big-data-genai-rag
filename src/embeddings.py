"""Build a FAISS index from Gold-layer analytics facts."""

import json

from src.config import (
    EMBEDDING_MODEL,
    GOLD_DIR,
    INDEX_DIR,
    ensure_data_directories,
)


def build_faiss_index() -> int:
    """Embed Gold facts and persist a cosine-similarity FAISS index."""
    try:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Embedding dependencies are missing. Install them with "
            "`pip install -r requirements-ml.txt`."
        ) from exc

    facts_path = GOLD_DIR / "analytics_facts.json"
    if not facts_path.exists():
        raise FileNotFoundError(
            "Gold facts were not found. Run `python -m src.gold_layer` first."
        )
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    if not facts:
        raise ValueError("Gold facts are empty; there is nothing to embed.")

    model = SentenceTransformer(EMBEDDING_MODEL)
    vectors = model.encode(
        [fact["text"] for fact in facts],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / "analytics.faiss"))
    (INDEX_DIR / "metadata.json").write_text(
        json.dumps(facts, indent=2),
        encoding="utf-8",
    )
    return len(facts)


def main() -> None:
    count = build_faiss_index()
    print(f"Indexed {count} analytics facts in {INDEX_DIR}")


if __name__ == "__main__":
    main()

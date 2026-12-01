"""Retrieve analytics facts and generate cited answers using local Ollama."""

import json
from dataclasses import dataclass

import requests

from src.config import EMBEDDING_MODEL, INDEX_DIR, OLLAMA_BASE_URL, OLLAMA_MODEL


@dataclass(frozen=True)
class RetrievedFact:
    fact_id: str
    text: str
    score: float


def index_is_ready() -> bool:
    """Return whether both persisted FAISS index files exist."""
    return (INDEX_DIR / "analytics.faiss").is_file() and (
        INDEX_DIR / "metadata.json"
    ).is_file()


def retrieve(question: str, top_k: int = 3) -> list[RetrievedFact]:
    """Retrieve the closest Gold facts using normalized vector similarity."""
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Embedding dependencies are missing. Install them with "
            "`pip install -r requirements-ml.txt`."
        ) from exc

    if not index_is_ready():
        raise FileNotFoundError(
            "The vector index is not ready. Run `python -m src.embeddings` first."
        )
    if not question.strip():
        raise ValueError("question must not be empty")

    metadata = json.loads((INDEX_DIR / "metadata.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(INDEX_DIR / "analytics.faiss"))
    model = SentenceTransformer(EMBEDDING_MODEL)
    vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    scores, indices = index.search(vector, min(top_k, len(metadata)))
    return [
        RetrievedFact(
            fact_id=metadata[index]["id"],
            text=metadata[index]["text"],
            score=float(score),
        )
        for score, index in zip(scores[0], indices[0])
        if index >= 0
    ]


def answer_question(question: str, top_k: int = 3) -> dict[str, object]:
    """Generate an answer grounded in retrieved facts, with citations."""
    facts = retrieve(question, top_k=top_k)
    if not facts:
        raise RuntimeError("No matching analytics facts were retrieved.")

    context = "\n".join(f"[{fact.fact_id}] {fact.text}" for fact in facts)
    prompt = (
        "Answer the question using only the supplied analytics context. "
        "If the context does not contain the answer, say so. Cite factual claims "
        "with the provided [fact_id].\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=90,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {OLLAMA_BASE_URL}; start Ollama and pull "
            f"the {OLLAMA_MODEL} model."
        ) from exc

    answer = response.json().get("response")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Ollama returned an empty or invalid answer.")
    return {
        "answer": answer.strip(),
        "citations": [
            {"id": fact.fact_id, "text": fact.text} for fact in facts
        ],
        "confidence": round(max(0.0, min(1.0, facts[0].score)), 4),
    }

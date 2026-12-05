"""Retrieve analytics facts and answer questions with citations."""

import json
import re
from dataclasses import dataclass

import requests

from src.config import (
    EMBEDDING_MODEL,
    INDEX_DIR,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    RAG_ANSWER_MODE,
)


@dataclass(frozen=True)
class RetrievedFact:
    fact_id: str
    text: str
    score: float


_ANALYTICS_FACT_PATTERN = re.compile(
    r"Payment type (?P<payment_type>\d+) had "
    r"(?P<trip_count>[\d,]+) trips, an average fare of "
    r"\$(?P<average_fare>\d+\.\d+), an average total charge of "
    r"\$(?P<average_total>\d+\.\d+), and an average trip distance of "
    r"(?P<average_distance>\d+\.\d+) miles\."
)


def index_is_ready() -> bool:
    """Return whether both persisted FAISS index files exist."""
    return (INDEX_DIR / "analytics.faiss").is_file() and (
        INDEX_DIR / "metadata.json"
    ).is_file()


def analytics_facts_are_ready() -> bool:
    """Return whether bundled analytics facts are available."""
    return (INDEX_DIR / "metadata.json").is_file()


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


def answer_from_analytics_facts(question: str) -> dict[str, object]:
    """Answer common analytics questions directly from indexed Gold facts."""
    metadata = json.loads((INDEX_DIR / "metadata.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, list) or not metadata:
        raise RuntimeError("The analytics facts file is empty or invalid.")

    facts: list[dict[str, object]] = []
    for item in metadata:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not isinstance(item.get("text"), str)
        ):
            raise RuntimeError("The analytics facts file contains an invalid entry.")
        match = _ANALYTICS_FACT_PATTERN.fullmatch(item["text"])
        if match is None:
            raise RuntimeError("The analytics facts use an unsupported format.")
        fact: dict[str, object] = {
            "id": item["id"],
            "text": item["text"],
            **match.groupdict(),
        }
        fact["payment_type"] = int(str(fact["payment_type"]))
        fact["trip_count"] = int(str(fact["trip_count"]).replace(",", ""))
        for field in ("average_fare", "average_total", "average_distance"):
            fact[field] = float(str(fact[field]))
        facts.append(fact)

    normalized_question = question.casefold()
    if "total" in normalized_question or "charge" in normalized_question:
        metric = "average_total"
        metric_label = "average total charge"
    elif "distance" in normalized_question:
        metric = "average_distance"
        metric_label = "average trip distance"
    elif "fare" in normalized_question:
        metric = "average_fare"
        metric_label = "average fare"
    elif (
        "trip" in normalized_question
        or "count" in normalized_question
        or "how many" in normalized_question
    ):
        metric = "trip_count"
        metric_label = "trip count"
    else:
        metric = None
        metric_label = ""

    if metric is None:
        answer = "Available analytics facts: " + " ".join(
            f"{fact['text']} [{fact['id']}]" for fact in facts
        )
        selected_facts = facts
    else:
        descending = "highest" in normalized_question or "most" in normalized_question
        ascending = "lowest" in normalized_question or "least" in normalized_question
        if descending or ascending:
            selected = (
                max(facts, key=lambda fact: float(str(fact[metric])))
                if descending
                else min(facts, key=lambda fact: float(str(fact[metric])))
            )
            value = selected[metric]
            formatted_value = (
                f"{int(value):,} trips"
                if metric == "trip_count"
                else (
                    f"${float(value):.2f}"
                    if metric in {"average_fare", "average_total"}
                    else f"{float(value):.2f} miles"
                )
            )
            direction = "highest" if descending else "lowest"
            answer = (
                f"Payment type {selected['payment_type']} has the {direction} "
                f"{metric_label}: {formatted_value} [{selected['id']}]."
            )
            selected_facts = [selected]
        else:
            facts.sort(key=lambda fact: int(str(fact["payment_type"])))
            values = []
            for fact in facts:
                value = fact[metric]
                formatted_value = (
                    f"{int(value):,} trips"
                    if metric == "trip_count"
                    else (
                        f"${float(value):.2f}"
                        if metric in {"average_fare", "average_total"}
                        else f"{float(value):.2f} miles"
                    )
                )
                values.append(
                    f"Payment type {fact['payment_type']}: "
                    f"{formatted_value} [{fact['id']}]"
                )
            answer = f"{metric_label.title()} by payment type: " + "; ".join(values)
            selected_facts = facts

    return {
        "answer": answer,
        "citations": [
            {"id": str(fact["id"]), "text": str(fact["text"])}
            for fact in selected_facts
        ],
        "confidence": 1.0,
    }


def answer_question(question: str, top_k: int = 3) -> dict[str, object]:
    """Answer with indexed facts or generate a cited answer with Ollama."""
    if RAG_ANSWER_MODE == "facts":
        return answer_from_analytics_facts(question)
    if RAG_ANSWER_MODE != "ollama":
        raise RuntimeError(
            "RAG_ANSWER_MODE must be either 'facts' or 'ollama'."
        )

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

"""HTTP API for local analytics RAG."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.rag_pipeline import answer_question, index_is_ready

app = FastAPI(
    title="Big Data + GenAI RAG Analytics API",
    version="0.1.0",
    description="Ask cited questions about NYC Taxi Gold-layer analytics.",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class Citation(BaseModel):
    id: str
    text: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float = Field(ge=0.0, le=1.0)


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "index_ready": index_is_ready()}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not index_is_ready():
        raise HTTPException(
            status_code=503,
            detail="RAG index is not ready. Build it with `python -m src.embeddings`.",
        )
    try:
        return AskResponse(**answer_question(request.question))
    except (RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

"""Shared paths and runtime settings."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
GOLD_DIR = DATA_DIR / "gold"
INDEX_DIR = PROCESSED_DIR / "faiss_index"

TAXI_YEAR = int(os.getenv("TAXI_YEAR", "2024"))
TAXI_MONTH = int(os.getenv("TAXI_MONTH", "1"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
RAG_ANSWER_MODE = os.getenv("RAG_ANSWER_MODE", "ollama").strip().lower()
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5",
)


def ensure_data_directories() -> None:
    """Create the project data directories when a pipeline step is run."""
    for path in (RAW_DIR, PROCESSED_DIR, GOLD_DIR):
        path.mkdir(parents=True, exist_ok=True)

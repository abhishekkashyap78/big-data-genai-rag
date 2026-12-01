# Big Data + GenAI RAG Analytics System

A Windows-friendly starter project for a local NYC Taxi analytics pipeline and
retrieval-augmented question-answering API. Heavy model dependencies are kept
separate so the data pipeline and API can be set up before downloading models.

## Project layout

```text
data/
  raw/          downloaded source Parquet files
  processed/    cleaned Parquet and Delta outputs
  gold/         analytics tables and RAG knowledge documents
notebooks/      exploration notebooks
src/            ingestion, Spark transforms, quality, gold, embeddings, RAG
api/            FastAPI application
ui/             Streamlit API client helpers
streamlit_app.py Streamlit chat interface
tests/          API and RAG tests
```

## Prerequisites

- Windows 11, Python 3.10 or 3.11, and Git
- Java 17 for local Spark
- Docker Desktop (optional; for running the API in a container)
- 16 GB RAM is sufficient for the local setup. Start with a small dataset and
  the Qwen 2.5 3B model; avoid loading Spark and the LLM at the same time.

Check the installed tools in PowerShell:

```powershell
python --version
java -version
docker version
docker compose version
git --version
```

## 1. Create and activate the virtual environment

Run these commands from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, allow it for this terminal only, then activate
again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Install dependencies

Install the data pipeline and API dependencies:

```powershell
pip install -r requirements.txt
```

The embedding stack is optional and installed separately:

```powershell
pip install -r requirements-ml.txt
```

`faiss-cpu` may not have a compatible wheel for every native Windows/Python
combination. If that install fails, continue in WSL2 or use a compatible
environment; the API health endpoint and data pipeline do not require FAISS.

## 3. Run the tests and API

```powershell
python -m pytest
uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.
`GET /health` checks the service and whether the local FAISS index is ready.
`POST /ask` becomes available after the data pipeline and embedding steps below.

Run the Streamlit chat UI in a second terminal:

```powershell
streamlit run streamlit_app.py
```

Open `http://localhost:8501`. The sidebar shows API and index status. If the
API URL differs from `http://127.0.0.1:8000`, update it there and refresh the
status. Questions are enabled after the RAG index is built; responses display
their retrieval confidence and source citations.

## 4. Build the data layers

Download one month of NYC TLC Yellow Taxi data (the default is January 2024):

```powershell
python -m src.ingestion
```

Clean the source into Parquet and Delta outputs:

```powershell
python -m src.transformation
```

Run data-quality checks and create DuckDB Gold tables plus RAG documents:

```powershell
python -m src.data_quality
python -m src.gold_layer
```

Set a different dataset month before running ingestion if desired:

```powershell
$env:TAXI_YEAR = "2024"
$env:TAXI_MONTH = "2"
python -m src.ingestion
```

The source is the public NYC Taxi & Limousine Commission Yellow Taxi Parquet
dataset. Check the TLC data page and its current terms before redistributing
downloaded data.

## 5. Build embeddings and enable RAG

Install and start [Ollama](https://ollama.com/), then download the small Qwen
model:

```powershell
ollama pull qwen2.5:3b
```

Create the local vector index and run the API:

```powershell
python -m src.embeddings
uvicorn api.main:app --reload
```

Example request:

```powershell
$body = @{ question = "Which payment type has the highest average fare?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `
  -ContentType "application/json" -Body $body
```

The response includes the answer, source citations, and a retrieval confidence
score. The service returns a clear `503` if the index or Ollama is not ready.

## Docker

Build and run the API container:

```powershell
docker compose up --build
```

The container exposes port `8000` and mounts `data/` so locally generated
artifacts are visible. Ollama runs on the host; on Windows, the API container
uses `http://host.docker.internal:11434` to reach it.

## Streamlit Community Cloud

Streamlit Community Cloud cannot reach `127.0.0.1:8000` on your computer. Deploy
the FastAPI service to a public host, then add this value in the app's
**Settings > Secrets** page:

```toml
API_BASE_URL = "https://your-fastapi-service.example.com"
```

The app can also read `API_BASE_URL` from a deployment environment variable.
Do not commit the real secrets file; `.streamlit/secrets.toml` is ignored by Git.

### Deploy FastAPI on Render

1. Open Render and choose **New > Blueprint**.
2. Select this GitHub repository.
3. Render reads `render.yaml` and deploys the API Docker image.
4. The Render Blueprint uses `RAG_ANSWER_MODE=facts`, which answers from the
   indexed Gold facts without requiring a separately hosted language model.
5. Copy the Render service URL, which should look like
   `https://your-service.onrender.com`.
6. In Streamlit Cloud, replace `API_BASE_URL` with that Render URL and reboot.

The small Gold facts file and FAISS index are included in Git for the API
deployment. The raw taxi download and cleaned trip Parquet stay out of Git. The
facts mode is a simple, deterministic analytics response mode, not LLM-generated
text. To use Ollama-generated answers instead, set `RAG_ANSWER_MODE=ollama` and
configure `OLLAMA_BASE_URL` to a separately hosted Ollama API.

## Resource notes

- Spark is configured for local execution with a 2 GB driver memory limit.
- The default data download is one month; only use larger ranges after verifying
  free disk space and memory.
- Keep downloaded datasets, cleaned trip data, model files, and virtual
  environments out of Git; the compact Gold facts and FAISS index are the
  exception needed by the deployed API.

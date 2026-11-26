# RAG + MCP Customer Support Bot

A production-ready **Retrieval-Augmented Generation (RAG)** microservice enhanced with **Multi-Contextual Prompting (MCP)**, built with **LangChain**, **ChromaDB**, **HuggingFace Embeddings** (`sentence-transformers/all-MiniLM-L6-v2`), **FastAPI**, and **Docker**.

## Architecture Overview

```
User Query ──► FastAPI (/query) ──► MCPRetriever
                                      ├── Product Manual context (doc_type=product_manual)
                                      ├── Troubleshooting context (doc_type=troubleshooting_guide)
                                      └── Warranty context (doc_type=warranty_info)
                                            │
                                            ▼
                                   HybridLLMClient
                     (OpenAI / Gemini / Ollama Mistral-7B / Offline Extractive Fallback)
                                            │
                                            ▼
                         Grounded Answer + Source Citations + Confidence Score
```

## Project Structure

```
rag-mcp-support-bot/
├── app/
│   ├── __init__.py
│   ├── config.py          # Environment-driven configuration
│   ├── ingestion.py       # PDF/TXT/MD loaders + RecursiveCharacterTextSplitter
│   ├── vector_store.py    # ChromaDB persistent client + HuggingFace + offline TF-IDF fallback
│   ├── mcp_retriever.py   # Multi-Contextual Prompting retriever & edge-case handling
│   ├── llm_client.py      # Hybrid LLM router (Ollama / OpenAI / Gemini / Extractive)
│   ├── pipeline.py        # Async/sync RAGPipeline orchestrator
│   ├── schemas.py         # Pydantic request/response models
│   ├── main.py            # FastAPI endpoints (/, /health, /query, /ingest)
│   └── static/            # Interactive web chat frontend (HTML/CSS/JS)
├── data/
│   ├── product_manual.txt
│   ├── troubleshooting_guide.txt
│   └── warranty_info.md
├── scripts/
│   ├── ingest_kb.py       # CLI ingestion & query tool
│   └── run_demo_server.py # Zero-dependency local web UI preview server
├── tests/
│   └── test_pipeline.py   # Automated unit & integration tests
├── .env.example
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── requirements-minimal.txt
```

## Quick Start

### 1. Run Immediately (Zero Extra Downloads — Offline Mode + Web UI)
```bash
cd rag-mcp-support-bot
python3 -m unittest discover -s tests -v
python3 scripts/run_demo_server.py
```
Then open `http://127.0.0.1:8000` in your browser for the interactive chat frontend!

Or run a one-shot CLI query:
```bash
python3 scripts/ingest_kb.py --query "How do I reset the Model X printer and what is its warranty?"
```

### 2. Full Stack Installation (ChromaDB + LangChain + FastAPI)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Start the FastAPI server:
```bash
uvicorn app.main:app --reload --port 8000
```
Open interactive Swagger docs at `http://127.0.0.1:8000/docs`.

### 3. Using Local Ollama (`Mistral-7B-Instruct-v0.2`) or Cloud LLMs
- **Ollama**: Install Ollama, run `ollama pull mistral`, and set `LLM_PROVIDER=ollama` in `.env`.
- **OpenAI**: Set `OPENAI_API_KEY=...` and `LLM_PROVIDER=openai` in `.env`.
- **Gemini**: Set `GEMINI_API_KEY=...` and `LLM_PROVIDER=gemini` in `.env`.
- **Auto (default)**: Uses configured cloud keys or local Ollama if running, and gracefully falls back to citation-backed extractive synthesis when offline.

### 4. Containerizing with Docker
```bash
docker build -t rag-mcp-api:latest .
docker run -d -p 8000:80 --name rag-mcp-support rag-mcp-api:latest
```
Or with Docker Compose:
```bash
docker compose up --build
```

### 5. Deploy to Render (via GitHub)
1. Push this `rag-mcp-support-bot` folder to a GitHub repository (`.gitignore` already excludes `.env`, `.venv/`, and `chroma_db/`).
2. In Render, click **New + → Blueprint** (or **Web Service**), connect your repo, and Render will detect [`render.yaml`](./render.yaml) and [`Dockerfile`](./Dockerfile).
3. Enter your `GEMINI_API_KEY` when prompted (note: ChromaDB + `sentence-transformers` requires at least the **Starter** 512 MB–2 GB plan; for a 512 MB free instance, set `VECTOR_BACKEND=local`).
4. Once deployed, Render checks `GET /health` automatically and serves your live chat UI at `https://<your-app>.onrender.com`.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive Customer Support Web Chat Frontend |
| `GET` | `/health` | Check service readiness, chunk count, and active backends |
| `POST` | `/query` | Submit a support question (`{"query": "...", "max_results": 4}`) |
| `POST` | `/ingest` | Re-index documents from `DATA_DIR` into the vector store |

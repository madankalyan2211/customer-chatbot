"""FastAPI application exposing the Real-Time RAG + MCP Customer Support service."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import AsyncIterator

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.pipeline import RAGPipeline
from app.schemas import (
    FollowupRequest,
    FollowupResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    UploadDocumentRequest,
    UploadDocumentResponse,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    """Provide a cached singleton RAGPipeline instance for FastAPI dependency injection."""
    return RAGPipeline()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Start live knowledge-base file watching on startup and stop cleanly on shutdown."""
    pipeline = get_rag_pipeline()
    pipeline.start_watcher()
    try:
        yield
    finally:
        pipeline.stop_watcher()


app = FastAPI(
    title="RAG + MCP Customer Support API",
    description=(
        "Real-Time Retrieval-Augmented Generation (RAG) API enhanced with "
        "Multi-Contextual Prompting (MCP), SSE token streaming, and live knowledge-base sync."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Serve the interactive web chat frontend."""
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> HealthResponse:
    """Verify service health and report vector-store and LLM readiness."""
    s = rag_pipeline.settings
    if s.llm_provider == "extractive":
        active_llm = "extractive_offline"
    elif s.openai_api_key and s.llm_provider in {"auto", "openai"}:
        active_llm = f"openai:{s.openai_model}"
    elif s.gemini_api_key and s.llm_provider in {"auto", "gemini"}:
        active_llm = f"gemini:{s.gemini_model}"
    elif s.llm_provider == "ollama":
        active_llm = f"ollama:{s.ollama_model}"
    else:
        active_llm = "no_cloud_key (extractive_offline fallback)"

    return HealthResponse(
        status="ok",
        indexed_chunks=rag_pipeline.vector_store.count(),
        doc_types=rag_pipeline.vector_store.list_doc_types(),
        vector_backend=rag_pipeline.vector_store.backend_name,
        llm_provider=s.llm_provider,
        active_llm=active_llm,
        last_llm_error=rag_pipeline.llm.last_error,
    )


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query_rag(
    request: QueryRequest,
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> QueryResponse:
    """Process a customer support question using Multi-Contextual RAG."""
    try:
        result = await rag_pipeline.process_query(
            query=request.query,
            max_results=request.max_results,
            history=[t.model_dump() for t in request.history],
        )
        return QueryResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error processing query: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Internal server error during query processing.",
        ) from exc


@app.post("/query/stream", tags=["RAG"])
async def stream_query_rag(
    request: QueryRequest,
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> StreamingResponse:
    """Stream retrieval citations and answer tokens in real time via Server-Sent Events."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for item in rag_pipeline.stream_query(
                query=request.query,
                max_results=request.max_results,
                history=[t.model_dump() for t in request.history],
            ):
                event_name = item["event"]
                payload = json.dumps(item["data"], ensure_ascii=False)
                yield f"event: {event_name}\ndata: {payload}\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception("Streaming query error: %s", exc)
            err_payload = json.dumps({"detail": "Internal server error during streaming query."})
            yield f"event: error\ndata: {err_payload}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Admin"])
async def ingest_documents(
    request: IngestRequest = IngestRequest(),
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> IngestResponse:
    """Ingest or update documents from the configured data directory into the vector store."""
    try:
        summary = rag_pipeline.ingest_directory(request.directory)
        return IngestResponse(**summary)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error during document ingestion: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Internal server error during knowledge-base ingestion.",
        ) from exc


@app.post("/upload", response_model=UploadDocumentResponse, tags=["Admin"])
async def upload_document(
    request: UploadDocumentRequest,
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> UploadDocumentResponse:
    """Upload a .txt, .md, or .pdf document and index it immediately for real-time retrieval."""
    try:
        raw_bytes = (
            base64.b64decode(request.content)
            if request.is_base64
            else request.content.encode("utf-8")
        )
        summary = rag_pipeline.ingest_uploaded_file(request.filename, raw_bytes)
        return UploadDocumentResponse(**summary)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Error uploading document: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Internal server error during document upload.",
        ) from exc


@app.post("/followups", response_model=FollowupResponse, tags=["RAG"])
async def suggest_followups(
    request: FollowupRequest,
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> FollowupResponse:
    """Generate topic-relevant follow-up questions based on the current conversation turn."""
    followups = await asyncio.to_thread(
        rag_pipeline.llm.generate_followups,
        request.query,
        request.answer,
    )
    return FollowupResponse(followups=followups)

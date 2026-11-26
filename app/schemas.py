"""Pydantic request and response schemas for the RAG + MCP FastAPI service."""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    """Single historical conversation turn for multi-turn device context."""

    role: str = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., min_length=1)


class QueryRequest(BaseModel):
    """Incoming customer support query payload."""

    query: str = Field(..., min_length=1, description="User support question.")
    max_results: int = Field(default=6, ge=1, le=12, description="Max retrieved chunks to return.")
    history: List[ChatTurn] = Field(default_factory=list, description="Recent conversation turns.")


class SourceCitation(BaseModel):
    """Individual retrieved knowledge-base citation."""

    source: str
    doc_type: str
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    """Structured answer returned by the RAG + MCP pipeline."""

    query: str
    answer: str
    sources: List[str]
    citations: List[SourceCitation] = Field(default_factory=list)
    confidence: float
    llm_provider: str
    vector_backend: str


class HealthResponse(BaseModel):
    """Service readiness and knowledge-base status."""

    status: str
    indexed_chunks: int
    doc_types: List[str]
    vector_backend: str
    llm_provider: str
    active_llm: str = "extractive_offline"
    last_llm_error: Optional[str] = None


class IngestRequest(BaseModel):
    """Optional directory override for triggering knowledge-base re-ingestion."""

    directory: Optional[str] = None


class IngestResponse(BaseModel):
    """Summary of knowledge-base ingestion results."""

    files_found: int
    chunks_added: int
    total_chunks: int


class UploadDocumentRequest(BaseModel):
    """Payload for real-time document upload and immediate indexing."""

    filename: str = Field(..., min_length=1, description="Document filename (.txt, .md, or .pdf).")
    content: str = Field(..., min_length=1, description="UTF-8 text or base64-encoded file bytes.")
    is_base64: bool = Field(default=False, description="Set true for base64 binary uploads such as PDFs.")


class UploadDocumentResponse(BaseModel):
    """Summary of uploaded document indexing."""

    filename: str
    chunks_added: int
    total_chunks: int


class FollowupRequest(BaseModel):
    """Payload to generate topic-relevant follow-up questions."""

    query: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)


class FollowupResponse(BaseModel):
    """Topic-specific follow-up question suggestions."""

    followups: List[str] = Field(default_factory=list)

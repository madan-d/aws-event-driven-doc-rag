"""Pydantic request and response schemas for the RAG Query API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Natural-language question routed to the tenant's private vector store."""

    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.05, ge=0.0, le=1.0)
    source_prefix: str | None = Field(default=None, max_length=512)


class Citation(BaseModel):
    """Grounded document passage supporting a generated RAG answer."""

    document_id: str
    s3_key: str
    chunk_index: int
    score: float
    excerpt: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    """RAG query response including grounded citations and stage timings."""

    tenant_id: str
    provider: str
    answer: str
    citations: list[Citation]
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class DocumentSummary(BaseModel):
    """Metadata representation of an indexed tenant document."""

    document_id: str
    tenant_id: str
    s3_bucket: str
    s3_key: str
    content_sha256: str
    file_type: str
    chunk_count: int
    status: str
    updated_at: datetime


class IngestResponse(BaseModel):
    """Result of synchronous document ingestion."""

    document_id: str
    s3_key: str
    file_type: str
    chunk_count: int
    skipped_unchanged: bool

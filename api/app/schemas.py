"""Pydantic request and response schemas for the RAG Query API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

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


class AgentStep(BaseModel):
    """Structured trace of a single tool invocation inside the Agentic RAG loop."""

    step: int
    tool_name: str
    tool_args: dict[str, Any] = Field(default_factory=dict)
    result_summary: str
    result_count: int
    duration_ms: float


class AgentQueryRequest(BaseModel):
    """Natural-language question routed through the multi-step Agentic RAG harness."""

    question: str = Field(..., min_length=2, max_length=2000)
    max_steps: int = Field(default=5, ge=1, le=8)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.05, ge=0.0, le=1.0)
    include_trace: bool = Field(default=True)


class AgentQueryResponse(BaseModel):
    """Agentic RAG response with grounded citations, tool-call trace, and stop reason."""

    tenant_id: str
    provider: str
    answer: str
    citations: list[Citation]
    steps: list[AgentStep]
    total_steps: int
    stop_reason: Literal["answered", "insufficient_evidence", "max_steps_reached"]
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

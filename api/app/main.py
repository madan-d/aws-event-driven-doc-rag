"""FastAPI application for the Client-in-a-Box single-tenant RAG service."""

from __future__ import annotations

import hmac
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from client_box_core import (
    AIProvider,
    PgVectorStore,
    SecretsManagerCache,
    Settings,
    VectorStore,
    build_ai_provider,
    get_settings,
)
from client_box_core.documents import ingest_document_bytes
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    Security,
    UploadFile,
    status,
)
from fastapi.security import APIKeyHeader

from app.schemas import (
    Citation,
    DocumentSummary,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)

logger = logging.getLogger(__name__)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def create_app(
    *,
    settings: Settings | None = None,
    vector_store: VectorStore | None = None,
    ai_provider: AIProvider | None = None,
    secrets_cache: SecretsManagerCache | None = None,
) -> FastAPI:
    """Create a configured FastAPI instance with dependency injection support."""
    cfg = settings or get_settings()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    resolved_secrets = secrets_cache or SecretsManagerCache(
        region_name=cfg.aws_region,
        ttl_seconds=cfg.secret_refresh_ttl_seconds,
    )
    resolved_store = vector_store
    resolved_ai = ai_provider

    def _get_store() -> VectorStore:
        nonlocal resolved_store
        if resolved_store is None:
            resolved_store = PgVectorStore(settings=cfg, secrets_cache=resolved_secrets)
            app.state.vector_store = resolved_store
        return resolved_store

    def _get_ai() -> AIProvider:
        nonlocal resolved_ai
        if resolved_ai is None:
            resolved_ai = build_ai_provider(cfg, resolved_secrets)
            app.state.ai_provider = resolved_ai
        return resolved_ai

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        store = _get_store()
        ai = _get_ai()
        store.ensure_schema()
        logger.info(
            "RAG API initialized",
            extra={"tenant_id": cfg.tenant_id, "provider": ai.provider_name},
        )
        try:
            yield
        finally:
            if isinstance(store, PgVectorStore):
                store.close()

    app = FastAPI(
        title="Client-in-a-Box Enterprise RAG API",
        version="0.1.0",
        description="Single-tenant, zero-egress document retrieval and grounded QA API.",
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.secrets_cache = resolved_secrets
    app.state.vector_store = resolved_store
    app.state.ai_provider = resolved_ai

    @app.middleware("http")
    async def add_observability_headers(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    def verify_api_key(
        provided_key: Annotated[str | None, Security(_api_key_header)],
    ) -> None:
        if not cfg.require_api_key:
            return
        if not provided_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing X-API-Key header",
            )

        valid_keys = cfg.resolve_api_keys(resolved_secrets)
        if not any(hmac.compare_digest(provided_key, candidate) for candidate in valid_keys):
            # Handle zero-downtime secret rotation: refresh cache once before rejecting
            if cfg.api_secret_arn:
                resolved_secrets.invalidate(cfg.api_secret_arn)
                valid_keys = cfg.resolve_api_keys(resolved_secrets)
                if any(hmac.compare_digest(provided_key, candidate) for candidate in valid_keys):
                    return
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key",
            )

    @app.get("/health", tags=["Operations"])
    def health() -> dict[str, str]:
        return {"status": "ok", "tenant_id": cfg.tenant_id, "environment": cfg.environment}

    @app.get("/ready", tags=["Operations"])
    def readiness() -> dict[str, str]:
        if not _get_store().health_check():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Vector database unreachable",
            )
        return {"status": "ready", "provider": _get_ai().provider_name}

    @app.post(
        "/v1/query",
        response_model=QueryResponse,
        dependencies=[Depends(verify_api_key)],
        tags=["RAG"],
    )
    def query_documents(payload: QueryRequest) -> QueryResponse:
        total_start = time.perf_counter()
        ai = _get_ai()
        store = _get_store()

        retrieval_start = time.perf_counter()
        query_embedding = ai.embed_query(payload.question)
        matches = store.similarity_search(
            query_embedding=query_embedding,
            tenant_id=cfg.tenant_id,
            top_k=payload.top_k,
            min_score=payload.min_score,
            source_prefix=payload.source_prefix,
        )
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000.0

        generation_start = time.perf_counter()
        contexts = [
            {
                "document_id": m.document_id,
                "source_key": m.s3_key,
                "chunk_index": m.chunk_index,
                "content": m.content,
            }
            for m in matches
        ]
        answer = ai.generate_answer(payload.question, contexts)
        generation_ms = (time.perf_counter() - generation_start) * 1000.0
        total_ms = (time.perf_counter() - total_start) * 1000.0

        citations = [
            Citation(
                document_id=m.document_id,
                s3_key=m.s3_key,
                chunk_index=m.chunk_index,
                score=round(m.score, 4),
                excerpt=m.content[:320],
                metadata=m.metadata,
            )
            for m in matches
        ]

        return QueryResponse(
            tenant_id=cfg.tenant_id,
            provider=ai.provider_name,
            answer=answer,
            citations=citations,
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            total_ms=round(total_ms, 2),
        )

    @app.get(
        "/v1/documents",
        response_model=list[DocumentSummary],
        dependencies=[Depends(verify_api_key)],
        tags=["Documents"],
    )
    def list_documents(limit: int = Query(default=50, ge=1, le=200)) -> list[DocumentSummary]:
        docs = _get_store().list_documents(tenant_id=cfg.tenant_id, limit=limit)
        return [
            DocumentSummary(
                document_id=d.document_id,
                tenant_id=d.tenant_id,
                s3_bucket=d.s3_bucket,
                s3_key=d.s3_key,
                content_sha256=d.content_sha256,
                file_type=d.file_type,
                chunk_count=d.chunk_count,
                status=d.status,
                updated_at=d.updated_at,
            )
            for d in docs
        ]

    @app.post(
        "/v1/documents/ingest",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(verify_api_key)],
        tags=["Documents"],
    )
    async def ingest_direct(
        file: Annotated[UploadFile, File(...)],
        s3_key: str | None = Query(default=None),
    ) -> IngestResponse:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        target_key = s3_key or f"{cfg.s3_raw_prefix.rstrip('/')}/{file.filename or 'upload.txt'}"
        result = ingest_document_bytes(
            data=raw_bytes,
            tenant_id=cfg.tenant_id,
            s3_bucket=cfg.s3_bucket_name,
            s3_key=target_key,
            ai_provider=_get_ai(),
            vector_store=_get_store(),
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            extra_metadata={"ingestion_channel": "direct-api"},
        )
        return IngestResponse(**result)

    @app.delete(
        "/v1/documents",
        dependencies=[Depends(verify_api_key)],
        tags=["Documents"],
    )
    def delete_document(s3_key: str = Query(..., min_length=1)) -> dict[str, str | bool]:
        deleted = _get_store().delete_document(tenant_id=cfg.tenant_id, s3_key=s3_key)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{s3_key}' not found")
        return {"deleted": True, "s3_key": s3_key}

    return app


app = create_app()

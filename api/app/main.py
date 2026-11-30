"""FastAPI application for the BastionRAG single-tenant Agentic RAG service."""

from __future__ import annotations

import hmac
import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from client_box_core import (
    AIProvider,
    BYOGeminiPlaceholderProvider,
    GeminiProvider,
    InMemoryVectorStore,
    LocalDeterministicProvider,
    PgVectorStore,
    SecretsManagerCache,
    Settings,
    VectorStore,
    build_ai_provider,
    get_settings,
    run_agent_rag,
)
from client_box_core.documents import ingest_document_bytes
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    Security,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader

from app.schemas import (
    AgentQueryRequest,
    AgentQueryResponse,
    AgentStep,
    Citation,
    DocumentSummary,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)

logger = logging.getLogger(__name__)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_SAMPLE_FILENAMES = (
    "enterprise_security_policy.md",
    "vendor_sla_matrix.csv",
)


class _InMemoryRateLimiter:
    """Thread-safe sliding-window per-IP rate limiter for public demo endpoints."""

    def __init__(self, rpm: int) -> None:
        self._rpm = rpm
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_ip: str) -> None:
        if self._rpm <= 0:
            return
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._hits[client_ip]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._rpm:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Demo rate limit exceeded. Please wait a minute before retrying.",
                )
            bucket.append(now)


def _resolve_sample_docs_dir() -> Path | None:
    app_dir = Path(__file__).resolve().parent
    candidates = [
        app_dir.parents[1] / "tests" / "load" / "sample_docs",
        app_dir.parent / "sample_docs",
        Path("/app/sample_docs"),
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _seed_demo_documents(
    *,
    cfg: Settings,
    store: VectorStore,
    ai: AIProvider,
) -> int:
    if store.list_documents(tenant_id=cfg.tenant_id, limit=1):
        return 0
    sample_dir = _resolve_sample_docs_dir()
    if sample_dir is None:
        logger.warning("DEMO_SEED_SAMPLE_DOCS enabled but sample_docs directory was not found")
        return 0

    embedder: AIProvider = (
        LocalDeterministicProvider(embedding_dim=cfg.embedding_dim)
        if isinstance(ai, BYOGeminiPlaceholderProvider)
        else ai
    )

    seeded = 0
    prefix = cfg.s3_raw_prefix.rstrip("/")
    for filename in _SAMPLE_FILENAMES:
        file_path = sample_dir / filename
        if not file_path.is_file():
            continue
        ingest_document_bytes(
            data=file_path.read_bytes(),
            tenant_id=cfg.tenant_id,
            s3_bucket=cfg.s3_bucket_name,
            s3_key=f"{prefix}/{filename}",
            ai_provider=embedder,
            vector_store=store,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            extra_metadata={
                "ingestion_channel": "demo-seed",
                "embedding_provider": embedder.provider_name,
            },
        )
        seeded += 1
    logger.info("Seeded %d demo sample document(s) for tenant '%s'", seeded, cfg.tenant_id)
    return seeded


def _ensure_demo_docs_reembedded(
    *,
    cfg: Settings,
    store: VectorStore,
    gemini_ai: GeminiProvider,
    lock: threading.Lock,
) -> None:
    """Upgrade startup-seeded local-deterministic sample docs to Gemini embeddings once."""
    if not cfg.demo_seed_sample_docs:
        return
    sample_dir = _resolve_sample_docs_dir()
    if sample_dir is None:
        return

    prefix = cfg.s3_raw_prefix.rstrip("/")
    with lock:
        for filename in _SAMPLE_FILENAMES:
            s3_key = f"{prefix}/{filename}"
            chunks = store.get_chunks_in_range(
                tenant_id=cfg.tenant_id,
                s3_key=s3_key,
                min_chunk_index=0,
                max_chunk_index=0,
            )
            if not chunks:
                continue
            meta = chunks[0].metadata
            if meta.get("ingestion_channel") != "demo-seed":
                continue
            if meta.get("embedding_provider") != "local-deterministic":
                continue
            file_path = sample_dir / filename
            if not file_path.is_file():
                continue
            store.delete_document(tenant_id=cfg.tenant_id, s3_key=s3_key)
            ingest_document_bytes(
                data=file_path.read_bytes(),
                tenant_id=cfg.tenant_id,
                s3_bucket=cfg.s3_bucket_name,
                s3_key=s3_key,
                ai_provider=gemini_ai,
                vector_store=store,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
                extra_metadata={
                    "ingestion_channel": "demo-seed",
                    "embedding_provider": gemini_ai.provider_name,
                },
            )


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
    rate_limiter = _InMemoryRateLimiter(cfg.demo_rate_limit_rpm)
    reembed_lock = threading.Lock()
    base_path = cfg.normalized_base_path()

    def _get_store() -> VectorStore:
        nonlocal resolved_store
        if resolved_store is None:
            backend = cfg.vector_store_backend.strip().lower()
            if backend == "memory":
                resolved_store = InMemoryVectorStore()
            elif backend == "pgvector":
                resolved_store = PgVectorStore(settings=cfg, secrets_cache=resolved_secrets)
            else:
                raise ValueError(
                    f"Unsupported VECTOR_STORE_BACKEND '{cfg.vector_store_backend}'. Expected pgvector|memory."
                )
            app.state.vector_store = resolved_store
        return resolved_store

    def _get_ai() -> AIProvider:
        nonlocal resolved_ai
        if resolved_ai is None:
            resolved_ai = build_ai_provider(cfg, resolved_secrets)
            app.state.ai_provider = resolved_ai
        return resolved_ai

    def _resolve_request_ai(x_gemini_api_key: str | None = None) -> AIProvider:
        base_ai = _get_ai()
        user_key = (x_gemini_api_key or "").strip()
        if user_key:
            if not (cfg.allow_byo_gemini_key or cfg.ai_provider.strip().lower() == "gemini"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Bring-your-own Gemini API key is disabled on this deployment.",
                )
            gemini_ai = GeminiProvider(
                api_key=user_key,
                embedding_model=cfg.gemini_embedding_model,
                chat_model=cfg.gemini_chat_model,
                embedding_dim=cfg.embedding_dim,
            )
            _ensure_demo_docs_reembedded(
                cfg=cfg,
                store=_get_store(),
                gemini_ai=gemini_ai,
                lock=reembed_lock,
            )
            return gemini_ai

        if isinstance(base_ai, BYOGeminiPlaceholderProvider):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Gemini API key required. Enter your Gemini API key in the UI or pass X-Gemini-API-Key.",
            )
        return base_ai

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        store = _get_store()
        ai = _get_ai()
        store.ensure_schema()
        if cfg.demo_seed_sample_docs:
            _seed_demo_documents(cfg=cfg, store=store, ai=ai)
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
        title="BastionRAG Enterprise Agentic RAG API",
        version="0.2.0",
        description="Single-tenant, zero-egress document retrieval, Agentic RAG, and grounded QA API.",
        root_path=base_path,
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.secrets_cache = resolved_secrets
    app.state.vector_store = resolved_store
    app.state.ai_provider = resolved_ai

    cors_origins = cfg.parsed_cors_origins()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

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

    def enforce_rate_limit(request: Request) -> None:
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            client_ip = forwarded_for.split(",")[0].strip()
        elif request.client is not None:
            client_ip = request.client.host
        else:
            client_ip = "unknown"
        rate_limiter.check(client_ip)

    router = APIRouter()

    @router.get("/", include_in_schema=False)
    def serve_chat_ui() -> FileResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Chat UI asset not found")
        return FileResponse(index_path, media_type="text/html")

    @router.get("/health", tags=["Operations"])
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "tenant_id": cfg.tenant_id,
            "environment": cfg.environment,
            "base_path": base_path,
        }

    @router.get("/ready", tags=["Operations"])
    def readiness() -> dict[str, object]:
        if not _get_store().health_check():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Vector database unreachable",
            )
        ai = _get_ai()
        return {
            "status": "ready",
            "provider": ai.provider_name,
            "allow_byo_gemini_key": cfg.allow_byo_gemini_key or cfg.ai_provider.strip().lower() == "gemini",
            "byo_gemini_key_required": isinstance(ai, BYOGeminiPlaceholderProvider),
        }

    @router.post(
        "/v1/query",
        response_model=QueryResponse,
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
        tags=["RAG"],
    )
    def query_documents(
        payload: QueryRequest,
        x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    ) -> QueryResponse:
        total_start = time.perf_counter()
        ai = _resolve_request_ai(x_gemini_api_key)
        store = _get_store()

        retrieval_start = time.perf_counter()
        try:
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
        except Exception as exc:
            logger.exception("Standard RAG query failed")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"AI provider error: {exc}",
            ) from exc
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

    @router.post(
        "/v1/agent/query",
        response_model=AgentQueryResponse,
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
        tags=["RAG"],
    )
    def agent_query_documents(
        payload: AgentQueryRequest,
        x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    ) -> AgentQueryResponse:
        ai = _resolve_request_ai(x_gemini_api_key)
        store = _get_store()

        try:
            result = run_agent_rag(
                question=payload.question,
                tenant_id=cfg.tenant_id,
                ai_provider=ai,
                vector_store=store,
                max_steps=payload.max_steps,
                top_k=payload.top_k,
                min_score=payload.min_score,
            )
        except Exception as exc:
            logger.exception("Agentic RAG query failed")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"AI provider error: {exc}",
            ) from exc

        citations = [
            Citation(
                document_id=c.document_id,
                s3_key=c.s3_key,
                chunk_index=c.chunk_index,
                score=c.score,
                excerpt=c.excerpt,
                metadata=c.metadata,
            )
            for c in result.citations
        ]
        steps = (
            [
                AgentStep(
                    step=s.step,
                    tool_name=s.tool_name,
                    tool_args=s.tool_args,
                    result_summary=s.result_summary,
                    result_count=s.result_count,
                    duration_ms=s.duration_ms,
                )
                for s in result.steps
            ]
            if payload.include_trace
            else []
        )

        return AgentQueryResponse(
            tenant_id=cfg.tenant_id,
            provider=ai.provider_name,
            answer=result.answer,
            citations=citations,
            steps=steps,
            total_steps=result.total_steps,
            stop_reason=result.stop_reason,
            total_ms=result.total_ms,
        )

    @router.get(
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

    @router.post(
        "/v1/documents/ingest",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
        tags=["Documents"],
    )
    async def ingest_direct(
        file: Annotated[UploadFile, File(...)],
        s3_key: str | None = Query(default=None),
        x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-API-Key"),
    ) -> IngestResponse:
        ai = _resolve_request_ai(x_gemini_api_key)
        raw_bytes = await file.read(cfg.max_upload_bytes + 1)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(raw_bytes) > cfg.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds maximum allowed size of {cfg.max_upload_bytes} bytes",
            )

        target_key = s3_key or f"{cfg.s3_raw_prefix.rstrip('/')}/{file.filename or 'upload.txt'}"
        try:
            result = ingest_document_bytes(
                data=raw_bytes,
                tenant_id=cfg.tenant_id,
                s3_bucket=cfg.s3_bucket_name,
                s3_key=target_key,
                ai_provider=ai,
                vector_store=_get_store(),
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
                extra_metadata={
                    "ingestion_channel": "direct-api",
                    "embedding_provider": ai.provider_name,
                },
            )
        except Exception as exc:
            logger.exception("Document ingestion failed")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Ingestion failed: {exc}",
            ) from exc
        return IngestResponse(**result)

    @router.delete(
        "/v1/documents",
        dependencies=[Depends(verify_api_key)],
        tags=["Documents"],
    )
    def delete_document(s3_key: str = Query(..., min_length=1)) -> dict[str, str | bool]:
        deleted = _get_store().delete_document(tenant_id=cfg.tenant_id, s3_key=s3_key)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{s3_key}' not found")
        return {"deleted": True, "s3_key": s3_key}

    app.include_router(router)
    if base_path:
        app.include_router(router, prefix=base_path, include_in_schema=False)

    return app


app = create_app()

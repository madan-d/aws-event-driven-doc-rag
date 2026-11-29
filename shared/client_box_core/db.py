"""PostgreSQL + pgvector persistence layer with rotation-resilient pooling."""

from __future__ import annotations

import json
import logging
import math
import threading
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from client_box_core.config import SecretsManagerCache, Settings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ChunkRecord:
    """A single embedded document chunk ready for storage."""

    chunk_index: int
    content: str
    embedding: list[float]
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DocumentRecord:
    """Metadata summary for an ingested source document."""

    document_id: str
    tenant_id: str
    s3_bucket: str
    s3_key: str
    content_sha256: str
    file_type: str
    chunk_count: int
    status: str
    updated_at: datetime


@dataclass(slots=True)
class SearchResult:
    """Ranked vector similarity match returned to the RAG generator."""

    document_id: str
    s3_key: str
    chunk_index: int
    content: str
    score: float
    metadata: dict[str, Any]


class VectorStore(ABC):
    """Abstract storage contract implemented by PgVectorStore and InMemoryVectorStore."""

    @abstractmethod
    def ensure_schema(self) -> None:
        """Create tables and vector indexes idempotently."""

    @abstractmethod
    def health_check(self) -> bool:
        """Verify database reachability."""

    @abstractmethod
    def upsert_document(
        self,
        *,
        tenant_id: str,
        s3_bucket: str,
        s3_key: str,
        content_sha256: str,
        file_type: str,
        chunks: Sequence[ChunkRecord],
    ) -> tuple[str, bool]:
        """Idempotently store a document and its chunks.

        Returns `(document_id, skipped_unchanged)`.
        """

    @abstractmethod
    def similarity_search(
        self,
        *,
        query_embedding: Sequence[float],
        tenant_id: str,
        top_k: int = 5,
        min_score: float = 0.0,
        source_prefix: str | None = None,
    ) -> list[SearchResult]:
        """Return top-k chunks ordered by cosine similarity."""

    @abstractmethod
    def list_documents(self, tenant_id: str, limit: int = 50) -> list[DocumentRecord]:
        """List ingested documents for a tenant."""

    @abstractmethod
    def delete_document(self, tenant_id: str, s3_key: str) -> bool:
        """Delete a document and cascade-remove its chunks."""

    @abstractmethod
    def get_chunks_in_range(
        self,
        *,
        tenant_id: str,
        s3_key: str,
        min_chunk_index: int,
        max_chunk_index: int,
    ) -> list[SearchResult]:
        """Return ordered chunks for a document within `[min_chunk_index, max_chunk_index]`."""


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryVectorStore(VectorStore):
    """Thread-safe in-memory vector store for fast unit and FastAPI API tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._docs: dict[tuple[str, str], DocumentRecord] = {}
        self._chunks: dict[str, list[ChunkRecord]] = {}

    def ensure_schema(self) -> None:
        return None

    def health_check(self) -> bool:
        return True

    def upsert_document(
        self,
        *,
        tenant_id: str,
        s3_bucket: str,
        s3_key: str,
        content_sha256: str,
        file_type: str,
        chunks: Sequence[ChunkRecord],
    ) -> tuple[str, bool]:
        key = (tenant_id, s3_key)
        with self._lock:
            existing = self._docs.get(key)
            if (
                existing is not None
                and existing.content_sha256 == content_sha256
                and existing.status == "indexed"
            ):
                return existing.document_id, True

            doc_id = existing.document_id if existing is not None else str(uuid.uuid4())
            self._docs[key] = DocumentRecord(
                document_id=doc_id,
                tenant_id=tenant_id,
                s3_bucket=s3_bucket,
                s3_key=s3_key,
                content_sha256=content_sha256,
                file_type=file_type,
                chunk_count=len(chunks),
                status="indexed",
                updated_at=datetime.now(UTC),
            )
            self._chunks[doc_id] = list(chunks)
            return doc_id, False

    def similarity_search(
        self,
        *,
        query_embedding: Sequence[float],
        tenant_id: str,
        top_k: int = 5,
        min_score: float = 0.0,
        source_prefix: str | None = None,
    ) -> list[SearchResult]:
        results: list[SearchResult] = []
        with self._lock:
            for (doc_tenant, s3_key), doc in self._docs.items():
                if doc_tenant != tenant_id:
                    continue
                if source_prefix and not s3_key.startswith(source_prefix):
                    continue
                for chunk in self._chunks.get(doc.document_id, []):
                    score = _cosine_similarity(query_embedding, chunk.embedding)
                    if score >= min_score:
                        results.append(
                            SearchResult(
                                document_id=doc.document_id,
                                s3_key=s3_key,
                                chunk_index=chunk.chunk_index,
                                content=chunk.content,
                                score=score,
                                metadata=dict(chunk.metadata),
                            )
                        )
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def list_documents(self, tenant_id: str, limit: int = 50) -> list[DocumentRecord]:
        with self._lock:
            docs = [d for (t, _), d in self._docs.items() if t == tenant_id]
        docs.sort(key=lambda d: d.updated_at, reverse=True)
        return docs[:limit]

    def delete_document(self, tenant_id: str, s3_key: str) -> bool:
        with self._lock:
            doc = self._docs.pop((tenant_id, s3_key), None)
            if doc is None:
                return False
            self._chunks.pop(doc.document_id, None)
            return True

    def get_chunks_in_range(
        self,
        *,
        tenant_id: str,
        s3_key: str,
        min_chunk_index: int,
        max_chunk_index: int,
    ) -> list[SearchResult]:
        with self._lock:
            doc = self._docs.get((tenant_id, s3_key))
            if doc is None:
                return []
            chunks = [
                c
                for c in self._chunks.get(doc.document_id, [])
                if min_chunk_index <= c.chunk_index <= max_chunk_index
            ]
        chunks.sort(key=lambda c: c.chunk_index)
        return [
            SearchResult(
                document_id=doc.document_id,
                s3_key=s3_key,
                chunk_index=c.chunk_index,
                content=c.content,
                score=1.0,
                metadata=dict(c.metadata),
            )
            for c in chunks
        ]


class PgVectorStore(VectorStore):
    """PostgreSQL + pgvector store with Secrets Manager rotation recovery."""

    def __init__(self, settings: Settings, secrets_cache: SecretsManagerCache) -> None:
        self._settings = settings
        self._secrets_cache = secrets_cache
        self._pool: Any = None
        self._pool_lock = threading.Lock()

    def _build_pool(self, force_secret_refresh: bool = False) -> Any:
        from psycopg_pool import ConnectionPool

        dsn = self._settings.resolve_database_url(
            self._secrets_cache,
            force_refresh=force_secret_refresh,
        )
        conn_kwargs: dict[str, Any] = {}
        lower_dsn = dsn.lower()
        if "supabase" in lower_dsn and "sslmode=" not in lower_dsn:
            conn_kwargs["sslmode"] = "require"
        # PgBouncer / Supabase Supavisor transaction pooler (:6543) does not support prepared statements
        if "pooler.supabase.com" in lower_dsn or ":6543/" in lower_dsn:
            conn_kwargs["prepare_threshold"] = None

        return ConnectionPool(
            conninfo=dsn,
            min_size=self._settings.db_pool_min_size,
            max_size=self._settings.db_pool_max_size,
            kwargs=conn_kwargs or None,
            open=True,
        )

    def _get_pool(self) -> Any:
        with self._pool_lock:
            if self._pool is None:
                self._pool = self._build_pool(force_secret_refresh=False)
            return self._pool

    def _reset_pool_on_auth_error(self) -> Any:
        logger.warning("Refreshing PostgreSQL pool after credential/connection failure")
        with self._pool_lock:
            if self._pool is not None:
                try:
                    self._pool.close()
                except Exception:
                    logger.debug("Ignoring error while closing stale DB pool", exc_info=True)
                self._pool = None
            if self._settings.db_secret_arn:
                self._secrets_cache.invalidate(self._settings.db_secret_arn)
            self._pool = self._build_pool(force_secret_refresh=True)
            return self._pool

    def _run_with_rotation_retry(self, fn: Any) -> Any:
        import psycopg

        pool = self._get_pool()
        try:
            with pool.connection() as conn:
                return fn(conn)
        except psycopg.OperationalError as exc:
            if not self._settings.db_secret_arn:
                raise
            logger.warning("Retrying DB operation after OperationalError: %s", exc)
            refreshed_pool = self._reset_pool_on_auth_error()
            with refreshed_pool.connection() as conn:
                return fn(conn)

    def close(self) -> None:
        with self._pool_lock:
            if self._pool is not None:
                self._pool.close()
                self._pool = None

    def ensure_schema(self) -> None:
        dim = self._settings.embedding_dim

        def _op(conn: Any) -> None:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        id UUID PRIMARY KEY,
                        tenant_id TEXT NOT NULL,
                        s3_bucket TEXT NOT NULL,
                        s3_key TEXT NOT NULL,
                        content_sha256 TEXT NOT NULL,
                        file_type TEXT NOT NULL,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'indexed',
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        UNIQUE (tenant_id, s3_key)
                    );
                    """
                )
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS document_chunks (
                        id BIGSERIAL PRIMARY KEY,
                        document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                        tenant_id TEXT NOT NULL,
                        s3_key TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        token_count INTEGER NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        embedding vector({dim}) NOT NULL,
                        UNIQUE (document_id, chunk_index)
                    );
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
                    ON document_chunks
                    USING hnsw (embedding vector_cosine_ops);
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_document_chunks_tenant_key
                    ON document_chunks (tenant_id, s3_key);
                    """
                )
            conn.commit()

        self._run_with_rotation_retry(_op)

    def health_check(self) -> bool:
        def _op(conn: Any) -> bool:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                row = cur.fetchone()
                return bool(row and row[0] == 1)

        return bool(self._run_with_rotation_retry(_op))

    @staticmethod
    def _vector_literal(embedding: Sequence[float]) -> str:
        return "[" + ",".join(f"{float(v):.8f}" for v in embedding) + "]"

    def upsert_document(
        self,
        *,
        tenant_id: str,
        s3_bucket: str,
        s3_key: str,
        content_sha256: str,
        file_type: str,
        chunks: Sequence[ChunkRecord],
    ) -> tuple[str, bool]:
        def _op(conn: Any) -> tuple[str, bool]:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id::text, content_sha256, status
                    FROM documents
                    WHERE tenant_id = %s AND s3_key = %s
                    FOR UPDATE;
                    """,
                    (tenant_id, s3_key),
                )
                existing = cur.fetchone()
                if existing and existing[1] == content_sha256 and existing[2] == "indexed":
                    return str(existing[0]), True

                doc_id = str(existing[0]) if existing else str(uuid.uuid4())
                if existing:
                    cur.execute("DELETE FROM document_chunks WHERE document_id = %s::uuid;", (doc_id,))
                    cur.execute(
                        """
                        UPDATE documents
                        SET s3_bucket = %s,
                            content_sha256 = %s,
                            file_type = %s,
                            chunk_count = %s,
                            status = 'indexed',
                            updated_at = NOW()
                        WHERE id = %s::uuid;
                        """,
                        (s3_bucket, content_sha256, file_type, len(chunks), doc_id),
                    )
                else:
                    cur.execute(
                        """
                        INSERT INTO documents (
                            id, tenant_id, s3_bucket, s3_key, content_sha256,
                            file_type, chunk_count, status, updated_at
                        )
                        VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, 'indexed', NOW());
                        """,
                        (doc_id, tenant_id, s3_bucket, s3_key, content_sha256, file_type, len(chunks)),
                    )

                if chunks:
                    cur.executemany(
                        """
                        INSERT INTO document_chunks (
                            document_id, tenant_id, s3_key, chunk_index,
                            content, token_count, metadata, embedding
                        )
                        VALUES (%s::uuid, %s, %s, %s, %s, %s, %s::jsonb, %s::vector);
                        """,
                        [
                            (
                                doc_id,
                                tenant_id,
                                s3_key,
                                chunk.chunk_index,
                                chunk.content,
                                chunk.token_count,
                                json.dumps(chunk.metadata),
                                self._vector_literal(chunk.embedding),
                            )
                            for chunk in chunks
                        ],
                    )
            conn.commit()
            return doc_id, False

        return self._run_with_rotation_retry(_op)

    def similarity_search(
        self,
        *,
        query_embedding: Sequence[float],
        tenant_id: str,
        top_k: int = 5,
        min_score: float = 0.0,
        source_prefix: str | None = None,
    ) -> list[SearchResult]:
        vec = self._vector_literal(query_embedding)

        def _op(conn: Any) -> list[SearchResult]:
            params: list[Any] = [vec, tenant_id]
            prefix_clause = ""
            if source_prefix:
                prefix_clause = "AND s3_key LIKE %s"
                params.append(f"{source_prefix}%")
            params.extend([vec, min_score, vec, top_k])

            sql = f"""
                SELECT
                    document_id::text,
                    s3_key,
                    chunk_index,
                    content,
                    (1 - (embedding <=> %s::vector)) AS score,
                    metadata
                FROM document_chunks
                WHERE tenant_id = %s
                  {prefix_clause}
                  AND (1 - (embedding <=> %s::vector)) >= %s
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s;
            """
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()

            return [
                SearchResult(
                    document_id=row[0],
                    s3_key=row[1],
                    chunk_index=int(row[2]),
                    content=row[3],
                    score=float(row[4]),
                    metadata=row[5] if isinstance(row[5], dict) else json.loads(row[5] or "{}"),
                )
                for row in rows
            ]

        return self._run_with_rotation_retry(_op)

    def list_documents(self, tenant_id: str, limit: int = 50) -> list[DocumentRecord]:
        def _op(conn: Any) -> list[DocumentRecord]:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id::text, tenant_id, s3_bucket, s3_key, content_sha256,
                           file_type, chunk_count, status, updated_at
                    FROM documents
                    WHERE tenant_id = %s
                    ORDER BY updated_at DESC
                    LIMIT %s;
                    """,
                    (tenant_id, limit),
                )
                rows = cur.fetchall()
            return [
                DocumentRecord(
                    document_id=r[0],
                    tenant_id=r[1],
                    s3_bucket=r[2],
                    s3_key=r[3],
                    content_sha256=r[4],
                    file_type=r[5],
                    chunk_count=int(r[6]),
                    status=r[7],
                    updated_at=r[8],
                )
                for r in rows
            ]

        return self._run_with_rotation_retry(_op)

    def delete_document(self, tenant_id: str, s3_key: str) -> bool:
        def _op(conn: Any) -> bool:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM documents WHERE tenant_id = %s AND s3_key = %s;",
                    (tenant_id, s3_key),
                )
                deleted = cur.rowcount > 0
            conn.commit()
            return deleted

        return bool(self._run_with_rotation_retry(_op))

    def get_chunks_in_range(
        self,
        *,
        tenant_id: str,
        s3_key: str,
        min_chunk_index: int,
        max_chunk_index: int,
    ) -> list[SearchResult]:
        def _op(conn: Any) -> list[SearchResult]:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        document_id::text,
                        s3_key,
                        chunk_index,
                        content,
                        metadata
                    FROM document_chunks
                    WHERE tenant_id = %s
                      AND s3_key = %s
                      AND chunk_index BETWEEN %s AND %s
                    ORDER BY chunk_index ASC;
                    """,
                    (tenant_id, s3_key, min_chunk_index, max_chunk_index),
                )
                rows = cur.fetchall()
            return [
                SearchResult(
                    document_id=row[0],
                    s3_key=row[1],
                    chunk_index=int(row[2]),
                    content=row[3],
                    score=1.0,
                    metadata=row[4] if isinstance(row[4], dict) else json.loads(row[4] or "{}"),
                )
                for row in rows
            ]

        return self._run_with_rotation_retry(_op)

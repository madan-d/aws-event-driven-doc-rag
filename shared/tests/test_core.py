"""Unit tests for shared configuration, secrets cache, embeddings, chunking, and store."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from client_box_core import (
    GeminiProvider,
    InMemoryVectorStore,
    LocalDeterministicProvider,
    SecretsManagerCache,
    Settings,
    build_ai_provider,
)
from client_box_core.documents import (
    chunk_text,
    extract_text_from_bytes,
    ingest_document_bytes,
)


class _FakeSecretsClient:
    def __init__(self, payloads: list[dict[str, str]]) -> None:
        self._payloads = payloads
        self.calls = 0

    def get_secret_value(self, SecretId: str) -> dict[str, str]:
        idx = min(self.calls, len(self._payloads) - 1)
        self.calls += 1
        return {"SecretString": json.dumps(self._payloads[idx])}


def test_secrets_cache_ttl_and_invalidation() -> None:
    fake = _FakeSecretsClient(
        [
            {"username": "u1", "password": "p1", "host": "db.internal"},
            {"username": "u1", "password": "p2_rotated", "host": "db.internal"},
        ]
    )
    cache = SecretsManagerCache(region_name="us-east-1", ttl_seconds=300, client=fake)

    first = cache.get_secret_json("arn:aws:secretsmanager:us-east-1:123:secret:db")
    second = cache.get_secret_json("arn:aws:secretsmanager:us-east-1:123:secret:db")
    assert first["password"] == "p1"
    assert second["password"] == "p1"
    assert fake.calls == 1

    cache.invalidate("arn:aws:secretsmanager:us-east-1:123:secret:db")
    rotated = cache.get_secret_json("arn:aws:secretsmanager:us-east-1:123:secret:db")
    assert rotated["password"] == "p2_rotated"
    assert fake.calls == 2


def test_local_embeddings_rank_relevant_text_higher() -> None:
    provider = LocalDeterministicProvider(embedding_dim=256)
    store = InMemoryVectorStore()

    ingest_document_bytes(
        data=b"AWS KMS CMK encrypts S3 buckets and Secrets Manager rotates RDS credentials every 30 days.",
        tenant_id="acme",
        s3_bucket="bkt",
        s3_key="raw/security.txt",
        ai_provider=provider,
        vector_store=store,
    )
    ingest_document_bytes(
        data=b"Company cafeteria lunch menu includes pasta salad and roasted vegetables on Tuesdays.",
        tenant_id="acme",
        s3_bucket="bkt",
        s3_key="raw/cafeteria.txt",
        ai_provider=provider,
        vector_store=store,
    )

    q_vec = provider.embed_query("How does AWS Secrets Manager rotate KMS encrypted credentials?")
    results = store.similarity_search(query_embedding=q_vec, tenant_id="acme", top_k=2, min_score=-1.0)

    assert len(results) == 2
    assert results[0].s3_key == "raw/security.txt"
    assert results[0].score > results[1].score


def test_csv_extraction_and_idempotent_upsert() -> None:
    csv_bytes = b"vendor,sla_minutes,region\nAurora,15,us-east-1\nSentinel,30,us-west-2\n"
    text, file_type, meta = extract_text_from_bytes(csv_bytes, "raw/slas.csv")
    assert file_type == "csv"
    assert meta["row_count"] == 2
    assert "vendor: Aurora" in text

    provider = LocalDeterministicProvider(embedding_dim=128)
    store = InMemoryVectorStore()

    first = ingest_document_bytes(
        data=csv_bytes,
        tenant_id="acme",
        s3_bucket="bkt",
        s3_key="raw/slas.csv",
        ai_provider=provider,
        vector_store=store,
    )
    second = ingest_document_bytes(
        data=csv_bytes,
        tenant_id="acme",
        s3_bucket="bkt",
        s3_key="raw/slas.csv",
        ai_provider=provider,
        vector_store=store,
    )
    assert first["skipped_unchanged"] is False
    assert second["skipped_unchanged"] is True
    assert first["document_id"] == second["document_id"]


def test_chunk_text_respects_boundaries_and_overlap() -> None:
    paragraphs = [f"Paragraph {i}: " + ("enterprise " * 25) for i in range(6)]
    chunks = chunk_text("\n\n".join(paragraphs), chunk_size=350, chunk_overlap=50)
    assert len(chunks) >= 4
    assert all(len(c) <= 400 for c in chunks)


def test_settings_resolves_rds_secret_with_host_fallback() -> None:
    fake = _FakeSecretsClient([{"username": "rag_admin", "password": "pw!"}])
    cache = SecretsManagerCache(region_name="us-east-1", client=fake)
    settings = Settings(
        _env_file=None,
        db_secret_arn="arn:aws:secretsmanager:us-east-1:123:secret:rds",
        db_host="rds.internal",
        db_port=5432,
        db_name="rag_db",
    )
    dsn = settings.resolve_database_url(cache)
    assert dsn == "postgresql://rag_admin:pw%21@rds.internal:5432/rag_db?sslmode=require"


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return self._payload


class _FakeGeminiHttpClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, str], dict[str, object]]] = []

    def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, object],
        timeout: float,
    ) -> _FakeHttpResponse:
        self.calls.append((url, headers, json))
        if url.endswith(":batchEmbedContents"):
            return _FakeHttpResponse({"embeddings": [{"values": [3.0, 4.0]}]})
        return _FakeHttpResponse(
            {"candidates": [{"content": {"parts": [{"text": "Grounded Gemini answer [Source 1]."}]}}]}
        )


def test_gemini_provider_embed_and_generate() -> None:
    fake_http = _FakeGeminiHttpClient()
    provider = GeminiProvider(
        api_key="gem-test-key",
        embedding_model="gemini-embedding-001",
        chat_model="gemini-2.5-flash",
        embedding_dim=2,
        http_client=fake_http,
    )

    vecs = provider.embed_texts(["enterprise vpc"])
    assert len(vecs) == 1
    assert abs(vecs[0][0] - 0.6) < 1e-6
    assert abs(vecs[0][1] - 0.8) < 1e-6

    answer = provider.generate_answer(
        "What is the architecture?",
        [{"source_key": "raw/arch.md", "chunk_index": 0, "content": "Zero-egress VPC."}],
    )
    assert answer == "Grounded Gemini answer [Source 1]."
    assert fake_http.calls[0][1]["x-goog-api-key"] == "gem-test-key"
    assert fake_http.calls[0][0].endswith("/models/gemini-embedding-001:batchEmbedContents")
    assert fake_http.calls[1][0].endswith("/models/gemini-2.5-flash:generateContent")


def test_build_ai_provider_gemini_resolves_secret() -> None:
    fake = _FakeSecretsClient([{"gemini_api_key": "secret-gem-key"}])
    cache = SecretsManagerCache(region_name="us-east-1", client=fake)
    settings = Settings(
        _env_file=None,
        ai_provider="gemini",
        api_secret_arn="arn:aws:secretsmanager:us-east-1:123:secret:api",
    )
    provider = build_ai_provider(settings, cache)
    assert isinstance(provider, GeminiProvider)
    assert provider.provider_name == "gemini:gemini-2.5-flash"


def test_pgvector_store_supabase_pooler_kwargs(monkeypatch) -> None:
    import types

    from client_box_core.db import PgVectorStore

    captured: dict[str, object] = {}

    class _FakePool:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    fake_psycopg_pool = types.SimpleNamespace(ConnectionPool=_FakePool)
    monkeypatch.setitem(sys.modules, "psycopg_pool", fake_psycopg_pool)

    settings = Settings(
        _env_file=None,
        database_url="postgresql://postgres.ref:pw@aws-0-ap-south-1.pooler.supabase.com:6543/postgres",
        db_pool_min_size=1,
        db_pool_max_size=5,
    )
    store = PgVectorStore(settings=settings, secrets_cache=SecretsManagerCache("us-east-1"))
    store._build_pool()

    assert captured["min_size"] == 1
    assert captured["max_size"] == 5
    assert captured["kwargs"] == {"sslmode": "require", "prepare_threshold": None}

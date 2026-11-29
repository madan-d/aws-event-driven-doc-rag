"""FastAPI integration tests covering health, RAG queries, ingestion, and key rotation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared"))
sys.path.insert(0, str(ROOT / "api"))

from app.main import create_app
from client_box_core import (
    InMemoryVectorStore,
    LocalDeterministicProvider,
    SecretsManagerCache,
    Settings,
)


class _RotatingApiSecretClient:
    def __init__(self) -> None:
        self.version = 1

    def get_secret_value(self, SecretId: str) -> dict[str, str]:
        if self.version == 1:
            payload = {"api_key": "key-v1", "previous_api_key": ""}
        else:
            payload = {"api_key": "key-v2", "previous_api_key": "key-v1"}
        return {"SecretString": json.dumps(payload)}


def test_rag_api_end_to_end_and_zero_downtime_key_rotation() -> None:
    rotator = _RotatingApiSecretClient()
    secrets_cache = SecretsManagerCache(region_name="us-east-1", ttl_seconds=300, client=rotator)
    settings = Settings(
        _env_file=None,
        tenant_id="acme-corp",
        environment="test",
        embedding_dim=128,
        require_api_key=True,
        api_secret_arn="arn:aws:secretsmanager:us-east-1:123:secret:api",
    )
    store = InMemoryVectorStore()
    ai = LocalDeterministicProvider(embedding_dim=128)

    app = create_app(
        settings=settings,
        vector_store=store,
        ai_provider=ai,
        secrets_cache=secrets_cache,
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").json()["status"] == "ready"

        # Unauthorized without API key
        unauth = client.get("/v1/documents")
        assert unauth.status_code == 401

        # Ingest document with v1 key
        ingest_resp = client.post(
            "/v1/documents/ingest?s3_key=raw/policy.md",
            headers={"X-API-Key": "key-v1"},
            files={
                "file": (
                    "policy.md",
                    b"ECS Fargate tasks run inside private subnets with zero internet egress.",
                    "text/markdown",
                )
            },
        )
        assert ingest_resp.status_code == 201
        assert ingest_resp.json()["chunk_count"] == 1

        # Rotate secret to v2 while cache still holds v1 -> API refreshes cache automatically!
        rotator.version = 2
        query_v2 = client.post(
            "/v1/query",
            headers={"X-API-Key": "key-v2"},
            json={"question": "Where do ECS Fargate tasks run?", "top_k": 3},
        )
        assert query_v2.status_code == 200
        body = query_v2.json()
        assert len(body["citations"]) == 1
        assert body["citations"][0]["s3_key"] == "raw/policy.md"
        assert "X-Request-ID" in query_v2.headers

        # Previous key (grace window) still works during rotation rollout
        docs_prev = client.get("/v1/documents", headers={"X-API-Key": "key-v1"})
        assert docs_prev.status_code == 200
        assert len(docs_prev.json()) == 1

        # Delete document
        del_resp = client.delete(
            "/v1/documents?s3_key=raw/policy.md",
            headers={"X-API-Key": "key-v2"},
        )
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True

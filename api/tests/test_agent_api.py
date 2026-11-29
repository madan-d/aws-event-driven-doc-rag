"""FastAPI integration tests for Agentic RAG, Web Chat UI, demo seeding, and rate limits."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Self

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared"))
sys.path.insert(0, str(ROOT / "api"))

from app.main import create_app
from client_box_core import (
    InMemoryVectorStore,
    LocalDeterministicProvider,
    Settings,
)
from client_box_core.documents import ingest_document_bytes


def _seed_sample_store(store: InMemoryVectorStore, ai: LocalDeterministicProvider, tenant_id: str) -> None:
    sample_dir = ROOT / "tests" / "load" / "sample_docs"
    for filename in ("enterprise_security_policy.md", "vendor_sla_matrix.csv"):
        ingest_document_bytes(
            data=(sample_dir / filename).read_bytes(),
            tenant_id=tenant_id,
            s3_bucket="client-box-raw-docs",
            s3_key=f"raw/{filename}",
            ai_provider=ai,
            vector_store=store,
        )


def test_agent_query_multihop_guardrails_and_chat_ui() -> None:
    settings = Settings(
        _env_file=None,
        tenant_id="acme-corp",
        environment="test",
        embedding_dim=1024,
        require_api_key=False,
    )
    store = InMemoryVectorStore()
    ai = LocalDeterministicProvider(embedding_dim=1024)
    _seed_sample_store(store, ai, "acme-corp")

    app = create_app(settings=settings, vector_store=store, ai_provider=ai)

    with TestClient(app) as client:
        # 1. GET / serves responsive Chatbox UI
        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "text/html" in ui_resp.headers["content-type"]
        assert "Client-in-a-Box Assistant" in ui_resp.text
        assert "/v1/agent/query" in ui_resp.text

        # 2. Multi-hop query across vendor_sla_matrix.csv + enterprise_security_policy.md
        agent_resp = client.post(
            "/v1/agent/query",
            json={
                "question": "What is the P1 SLA for Tier-1 vendors and how are secrets rotated?",
                "max_steps": 5,
                "top_k": 5,
                "min_score": 0.05,
                "include_trace": True,
            },
        )
        assert agent_resp.status_code == 200
        body = agent_resp.json()
        assert body["stop_reason"] == "answered"
        assert 2 <= body["total_steps"] <= 5
        assert len(body["steps"]) == body["total_steps"]
        tool_names = [s["tool_name"] for s in body["steps"]]
        assert "list_tenant_documents" in tool_names
        assert "search_documents" in tool_names

        cited_keys = {c["s3_key"] for c in body["citations"]}
        assert "raw/vendor_sla_matrix.csv" in cited_keys
        assert "raw/enterprise_security_policy.md" in cited_keys

        # 3. include_trace=False omits step details while preserving total_steps
        no_trace = client.post(
            "/v1/agent/query",
            json={
                "question": "Where do ECS Fargate tasks run?",
                "include_trace": False,
            },
        )
        assert no_trace.status_code == 200
        assert no_trace.json()["steps"] == []
        assert no_trace.json()["total_steps"] >= 2

        # 4. Unanswerable HIPAA guardrail -> insufficient_evidence
        hipaa = client.post(
            "/v1/agent/query",
            json={
                "question": "What is our HIPAA BAA retention policy for patient medical records?",
                "max_steps": 5,
            },
        )
        assert hipaa.status_code == 200
        hipaa_body = hipaa.json()
        assert hipaa_body["stop_reason"] == "insufficient_evidence"
        assert hipaa_body["citations"] == []

        # 5. Tight step budget -> max_steps_reached
        capped = client.post(
            "/v1/agent/query",
            json={
                "question": "What is the P1 SLA for Tier-1 vendors and how are secrets rotated?",
                "max_steps": 1,
            },
        )
        assert capped.status_code == 200
        capped_body = capped.json()
        assert capped_body["stop_reason"] == "max_steps_reached"
        assert capped_body["total_steps"] == 1


def test_demo_seed_auth_rate_limit_and_upload_cap() -> None:
    settings = Settings(
        _env_file=None,
        tenant_id="demo-tenant",
        environment="demo",
        embedding_dim=256,
        require_api_key=True,
        api_key="demo-secret",
        demo_seed_sample_docs=True,
        demo_rate_limit_rpm=2,
        max_upload_bytes=1024,
    )
    store = InMemoryVectorStore()
    ai = LocalDeterministicProvider(embedding_dim=256)
    app = create_app(settings=settings, vector_store=store, ai_provider=ai)

    with TestClient(app) as client:
        # Demo sample docs seeded automatically on startup
        unauth = client.post("/v1/agent/query", json={"question": "What is the P1 SLA?"})
        assert unauth.status_code == 401

        docs_resp = client.get("/v1/documents", headers={"X-API-Key": "demo-secret"})
        assert docs_resp.status_code == 200
        doc_keys = {d["s3_key"] for d in docs_resp.json()}
        assert doc_keys == {
            "raw/enterprise_security_policy.md",
            "raw/vendor_sla_matrix.csv",
        }

        # Oversized upload rejected with 413
        big_resp = client.post(
            "/v1/documents/ingest",
            headers={"X-API-Key": "demo-secret"},
            files={"file": ("huge.txt", b"x" * 2048, "text/plain")},
        )
        assert big_resp.status_code == 413

        # Rate limiter allows 2 requests and blocks 3rd with 429
        r1 = client.post(
            "/v1/query",
            headers={"X-API-Key": "demo-secret"},
            json={"question": "What is the P1 SLA?"},
        )
        assert r1.status_code == 200
        r2 = client.post(
            "/v1/agent/query",
            headers={"X-API-Key": "demo-secret"},
            json={"question": "What is the P1 SLA?"},
        )
        assert r2.status_code == 429


def test_subpath_hosting_memory_store_and_byo_gemini_key(monkeypatch) -> None:
    from client_box_core import embeddings as emb_mod

    class _FakeGeminiResp:
        def __init__(self, payload: dict[str, object]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return self._payload

    class _FakeHttpxClient:
        def __init__(self, timeout: float = 30.0) -> None:
            self.timeout = timeout

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def post(self, url: str, *, headers: dict[str, str], json: dict[str, object]) -> _FakeGeminiResp:
            assert headers["x-goog-api-key"] == "user-byo-gem-key"
            if url.endswith(":batchEmbedContents"):
                reqs = json["requests"]
                return _FakeGeminiResp(
                    {"embeddings": [{"values": [1.0] + [0.0] * 63} for _ in reqs]}
                )
            contents = json["contents"]
            if len(contents) == 1:
                return _FakeGeminiResp(
                    {
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {
                                    "parts": [
                                        {
                                            "functionCall": {
                                                "name": "search_documents",
                                                "args": {"query": "Tier-1 SLA"},
                                            }
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                )
            return _FakeGeminiResp(
                {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "parts": [{"text": "Tier-1 vendors have a 15-minute P1 SLA [Source 1]."}]
                            },
                        }
                    ]
                }
            )

    import httpx

    monkeypatch.setattr(httpx, "Client", _FakeHttpxClient)
    settings = Settings(
        _env_file=None,
        tenant_id="portfolio-demo",
        environment="demo",
        vector_store_backend="memory",
        ai_provider="gemini",
        allow_byo_gemini_key=True,
        gemini_api_key="",
        embedding_dim=64,
        demo_seed_sample_docs=True,
        app_base_path="/agentic-rag",
        cors_allow_origins="https://projects.madan.me",
    )
    app = create_app(settings=settings)
    assert isinstance(emb_mod, object)

    with TestClient(app) as client:
        # Subpath routes work identically to root routes
        ui = client.get("/agentic-rag/")
        assert ui.status_code == 200
        assert "Bring Your Own Gemini API Key" in ui.text

        ready = client.get("/agentic-rag/ready")
        assert ready.status_code == 200
        assert ready.json()["byo_gemini_key_required"] is True

        # Missing BYO key returns helpful 400 JSON
        no_key = client.post("/agentic-rag/v1/agent/query", json={"question": "What is the P1 SLA?"})
        assert no_key.status_code == 400
        assert "Gemini API key required" in no_key.json()["detail"]

        # Valid X-Gemini-API-Key re-embeds seeded docs and completes Gemini tool-calling loop
        ok = client.post(
            "/agentic-rag/v1/agent/query",
            headers={"X-Gemini-API-Key": "user-byo-gem-key"},
            json={"question": "What is the P1 SLA?"},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["stop_reason"] == "answered"
        assert "15-minute P1 SLA" in body["answer"]
        assert len(body["citations"]) >= 1

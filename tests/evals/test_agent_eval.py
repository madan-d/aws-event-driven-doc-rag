"""Golden Agentic RAG evaluation suite covering multi-hop retrieval and guardrails."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared"))

from client_box_core import (
    InMemoryVectorStore,
    LocalDeterministicProvider,
    run_agent_rag,
)
from client_box_core.documents import ingest_document_bytes


@dataclass(frozen=True)
class EvalCase:
    name: str
    question: str
    max_steps: int
    expected_stop_reason: str
    expected_tools: tuple[str, ...]
    expected_citation_keys: tuple[str, ...]


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        name="multihop_tier1_sla_and_secret_rotation",
        question="What is the P1 SLA for Tier-1 vendors and how are secrets rotated?",
        max_steps=5,
        expected_stop_reason="answered",
        expected_tools=("list_tenant_documents", "search_documents", "get_adjacent_chunks"),
        expected_citation_keys=(
            "raw/vendor_sla_matrix.csv",
            "raw/enterprise_security_policy.md",
        ),
    ),
    EvalCase(
        name="multihop_tier2_soc2_and_s3_encryption",
        question="Which Tier-2 vendor is SOC2 Type 2 verified and what encryption is used for S3?",
        max_steps=5,
        expected_stop_reason="answered",
        expected_tools=("list_tenant_documents", "search_documents", "get_adjacent_chunks"),
        expected_citation_keys=(
            "raw/vendor_sla_matrix.csv",
            "raw/enterprise_security_policy.md",
        ),
    ),
    EvalCase(
        name="single_doc_multichunk_vpc_privatelink",
        question="Which PrivateLink interface endpoints are used in air-gapped VPC mode?",
        max_steps=5,
        expected_stop_reason="answered",
        expected_tools=("list_tenant_documents", "search_documents", "get_adjacent_chunks"),
        expected_citation_keys=("raw/enterprise_security_policy.md",),
    ),
    EvalCase(
        name="negative_unanswerable_hipaa_policy",
        question="What is our HIPAA BAA retention policy for patient medical records?",
        max_steps=5,
        expected_stop_reason="insufficient_evidence",
        expected_tools=("list_tenant_documents", "search_documents"),
        expected_citation_keys=(),
    ),
    EvalCase(
        name="negative_unanswerable_crypto_mining",
        question="Does the company allow cryptocurrency mining on Kubernetes GPU nodes?",
        max_steps=5,
        expected_stop_reason="insufficient_evidence",
        expected_tools=("list_tenant_documents", "search_documents"),
        expected_citation_keys=(),
    ),
]


def _build_eval_fixture() -> tuple[InMemoryVectorStore, LocalDeterministicProvider]:
    ai = LocalDeterministicProvider(embedding_dim=1024)
    store = InMemoryVectorStore()
    sample_dir = ROOT / "tests" / "load" / "sample_docs"
    for filename in ("enterprise_security_policy.md", "vendor_sla_matrix.csv"):
        ingest_document_bytes(
            data=(sample_dir / filename).read_bytes(),
            tenant_id="eval-tenant",
            s3_bucket="eval-bucket",
            s3_key=f"raw/{filename}",
            ai_provider=ai,
            vector_store=store,
        )
    return store, ai


@pytest.mark.parametrize("case", EVAL_CASES, ids=[c.name for c in EVAL_CASES])
def test_agent_eval_golden_scenarios(case: EvalCase) -> None:
    store, ai = _build_eval_fixture()
    result = run_agent_rag(
        question=case.question,
        tenant_id="eval-tenant",
        ai_provider=ai,
        vector_store=store,
        max_steps=case.max_steps,
        top_k=5,
        min_score=0.05,
    )

    # Step-budget compliance
    assert result.total_steps == len(result.steps)
    assert result.total_steps <= case.max_steps
    assert result.stop_reason == case.expected_stop_reason

    # Tool-call accuracy
    invoked_tools = {s.tool_name for s in result.steps}
    for expected_tool in case.expected_tools:
        assert expected_tool in invoked_tools, (
            f"[{case.name}] expected tool '{expected_tool}' in {invoked_tools}"
        )

    # Citation recall & negative-case abstention
    cited_keys = {c.s3_key for c in result.citations}
    if case.expected_citation_keys:
        for expected_key in case.expected_citation_keys:
            assert expected_key in cited_keys, (
                f"[{case.name}] expected citation '{expected_key}', got {cited_keys}"
            )
    else:
        assert result.citations == []

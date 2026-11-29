"""Unit tests for Agentic RAG tools, loop guards, citation grounding, and provider tool-calling."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from client_box_core import (
    BedrockProvider,
    GeminiProvider,
    InMemoryVectorStore,
    LocalDeterministicProvider,
    ToolCall,
    ToolTurn,
    get_agent_tool_definitions,
    run_agent_rag,
)
from client_box_core.documents import ingest_document_bytes
from client_box_core.embeddings import AIProvider


def test_agent_tool_definitions_schema() -> None:
    tools = get_agent_tool_definitions()
    names = [t.name for t in tools]
    assert names == ["list_tenant_documents", "search_documents", "get_adjacent_chunks"]
    by_name = {t.name: t for t in tools}
    assert "query" in by_name["search_documents"].parameters["required"]
    assert set(by_name["get_adjacent_chunks"].parameters["required"]) == {"s3_key", "chunk_index"}


def test_in_memory_get_chunks_in_range() -> None:
    provider = LocalDeterministicProvider(embedding_dim=128)
    store = InMemoryVectorStore()
    paragraphs = [f"Section {i}: " + ("security policy " * 18) for i in range(5)]
    ingest_document_bytes(
        data="\n\n".join(paragraphs).encode("utf-8"),
        tenant_id="acme",
        s3_bucket="bkt",
        s3_key="raw/long_policy.md",
        ai_provider=provider,
        vector_store=store,
        chunk_size=260,
        chunk_overlap=40,
    )

    neighbors = store.get_chunks_in_range(
        tenant_id="acme",
        s3_key="raw/long_policy.md",
        min_chunk_index=1,
        max_chunk_index=2,
    )
    assert [c.chunk_index for c in neighbors] == [1, 2]
    assert store.get_chunks_in_range(
        tenant_id="acme",
        s3_key="raw/missing.md",
        min_chunk_index=0,
        max_chunk_index=1,
    ) == []


class _DuplicateLoopProvider(AIProvider):
    """Emits duplicate tool calls twice before synthesizing a grounded answer."""

    def __init__(self, finish_after_duplicates: bool = True) -> None:
        self._embedder = LocalDeterministicProvider(embedding_dim=128)
        self._finish_after_duplicates = finish_after_duplicates
        self.turns = 0

    @property
    def provider_name(self) -> str:
        return "mock-dup"

    def embed_texts(self, texts: Any) -> list[list[float]]:
        return self._embedder.embed_texts(texts)

    def generate_answer(self, question: str, contexts: Any) -> str:
        return ""

    def generate_with_tools(self, messages: Any, tools: Any, system_prompt: str = "") -> ToolTurn:
        self.turns += 1
        if self.turns <= 2 or not self._finish_after_duplicates:
            return ToolTurn(
                text="",
                tool_calls=[
                    ToolCall(
                        id=f"c_{self.turns}",
                        name="search_documents",
                        arguments={"query": "encryption standard"},
                    )
                ],
                stop_reason="tool_use",
            )
        return ToolTurn(
            text="S3 uses SSE-KMS [Source 1].",
            tool_calls=[],
            stop_reason="end_turn",
        )


def test_duplicate_call_guard_and_max_steps_validation() -> None:
    store = InMemoryVectorStore()
    embedder = LocalDeterministicProvider(embedding_dim=128)
    ingest_document_bytes(
        data=b"S3 buckets enforce TLS 1.2+ and SSE-KMS encryption.",
        tenant_id="acme",
        s3_bucket="bkt",
        s3_key="raw/sec.md",
        ai_provider=embedder,
        vector_store=store,
    )

    with pytest.raises(ValueError, match="max_steps"):
        run_agent_rag(
            question="How is S3 encrypted?",
            tenant_id="acme",
            ai_provider=embedder,
            vector_store=store,
            max_steps=9,
        )

    dup_ai = _DuplicateLoopProvider(finish_after_duplicates=True)
    result = run_agent_rag(
        question="How is S3 encrypted?",
        tenant_id="acme",
        ai_provider=dup_ai,
        vector_store=store,
        max_steps=5,
    )
    assert result.stop_reason == "answered"
    assert result.total_steps == 1  # Second identical search was skipped by duplicate guard
    assert len(result.citations) == 1

    infinite_dup_ai = _DuplicateLoopProvider(finish_after_duplicates=False)
    stopped = run_agent_rag(
        question="How is S3 encrypted?",
        tenant_id="acme",
        ai_provider=infinite_dup_ai,
        vector_store=store,
        max_steps=5,
    )
    assert stopped.stop_reason == "max_steps_reached"
    assert stopped.total_steps == 1


class _HallucinatedCitationProvider(AIProvider):
    def __init__(self, final_text: str) -> None:
        self._embedder = LocalDeterministicProvider(embedding_dim=128)
        self._final_text = final_text
        self._calls = 0

    @property
    def provider_name(self) -> str:
        return "mock-hallucinator"

    def embed_texts(self, texts: Any) -> list[list[float]]:
        return self._embedder.embed_texts(texts)

    def generate_answer(self, question: str, contexts: Any) -> str:
        return ""

    def generate_with_tools(self, messages: Any, tools: Any, system_prompt: str = "") -> ToolTurn:
        self._calls += 1
        if self._calls == 1:
            return ToolTurn(
                tool_calls=[
                    ToolCall(id="c1", name="search_documents", arguments={"query": "S3 encryption"})
                ],
                stop_reason="tool_use",
            )
        return ToolTurn(text=self._final_text, tool_calls=[], stop_reason="end_turn")


def test_citation_grounding_rejects_fabricated_references() -> None:
    store = InMemoryVectorStore()
    embedder = LocalDeterministicProvider(embedding_dim=128)
    ingest_document_bytes(
        data=b"S3 buckets enforce SSE-KMS encryption.",
        tenant_id="acme",
        s3_bucket="bkt",
        s3_key="raw/sec.md",
        ai_provider=embedder,
        vector_store=store,
    )

    bad = run_agent_rag(
        question="What is the S3 encryption policy?",
        tenant_id="acme",
        ai_provider=_HallucinatedCitationProvider("S3 uses AES-GCM [Source 99]."),
        vector_store=store,
    )
    assert bad.stop_reason == "insufficient_evidence"
    assert bad.citations == []

    mixed = run_agent_rag(
        question="What is the S3 encryption policy?",
        tenant_id="acme",
        ai_provider=_HallucinatedCitationProvider("S3 uses SSE-KMS [Source 1] and magic [Source 42]."),
        vector_store=store,
    )
    assert mixed.stop_reason == "answered"
    assert "[Source 42]" not in mixed.answer
    assert "[Source 1]" in mixed.answer
    assert len(mixed.citations) == 1

    grouped = run_agent_rag(
        question="What is the S3 encryption policy?",
        tenant_id="acme",
        ai_provider=_HallucinatedCitationProvider("S3 uses SSE-KMS [Source 1, Source 42]."),
        vector_store=store,
    )
    assert grouped.stop_reason == "answered"
    assert "[Source 1]" in grouped.answer
    assert "42" not in grouped.answer
    assert len(grouped.citations) == 1

    bad_tuple = run_agent_rag(
        question="What is the S3 encryption policy?",
        tenant_id="acme",
        ai_provider=_HallucinatedCitationProvider("Confirmed in (raw/fabricated.md, 0)."),
        vector_store=store,
    )
    assert bad_tuple.stop_reason == "insufficient_evidence"
    assert bad_tuple.citations == []


def test_local_agent_synthesizes_full_multiline_pdf_summary() -> None:
    store = InMemoryVectorStore()
    ai = LocalDeterministicProvider(embedding_dim=256)
    resume_text = (
        b"[Page 1]\n"
        b"Madan Durai Venkatachalam\n"
        b"Chennai|madan2464cse@gmail.com|portfolio.madan.me\n"
        b"Professional Summary\n"
        b"Software Engineer with production experience architecting real-time geospatial microservices at Nokia and building\n"
        b"full-stack, cloud-native applications."
    )
    ingest_document_bytes(
        data=resume_text,
        tenant_id="acme",
        s3_bucket="bkt",
        s3_key="raw/Madan_Durai_Resume.txt",
        ai_provider=ai,
        vector_store=store,
    )

    result = run_agent_rag(
        question="who is madan",
        tenant_id="acme",
        ai_provider=ai,
        vector_store=store,
        max_steps=5,
    )
    assert result.stop_reason == "answered"
    assert "Software Engineer" in result.answer
    assert "Nokia" in result.answer
    assert "[Source 1]" in result.answer


class _FakeBedrockClient:
    def __init__(self) -> None:
        self.converse_calls: list[dict[str, Any]] = []
        self._responses = [
            {
                "stopReason": "tool_use",
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "toolUse": {
                                    "toolUseId": "tu_1",
                                    "name": "search_documents",
                                    "input": {"query": "KMS CMK", "top_k": 3},
                                }
                            }
                        ],
                    }
                },
            },
            {
                "stopReason": "end_turn",
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [{"text": "S3 uses SSE-KMS CMKs [Source 1]."}],
                    }
                },
            },
        ]

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        idx = min(len(self.converse_calls), len(self._responses) - 1)
        self.converse_calls.append(kwargs)
        return self._responses[idx]


def test_bedrock_provider_generate_with_tools_payload_and_parsing() -> None:
    fake = _FakeBedrockClient()
    provider = BedrockProvider(
        region_name="us-east-1",
        embedding_model_id="amazon.titan-embed-text-v2:0",
        chat_model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
        client=fake,
    )
    tools = get_agent_tool_definitions()

    turn1 = provider.generate_with_tools(
        messages=[{"role": "user", "content": "How is S3 encrypted?"}],
        tools=tools,
        system_prompt="Use tools carefully.",
    )
    assert turn1.stop_reason == "tool_use"
    assert len(turn1.tool_calls) == 1
    assert turn1.tool_calls[0].id == "tu_1"
    assert turn1.tool_calls[0].name == "search_documents"
    assert turn1.tool_calls[0].arguments == {"query": "KMS CMK", "top_k": 3}

    req1 = fake.converse_calls[0]
    assert req1["system"] == [{"text": "Use tools carefully."}]
    assert len(req1["toolConfig"]["tools"]) == 3
    assert req1["toolConfig"]["tools"][0]["toolSpec"]["name"] == "list_tenant_documents"

    turn2 = provider.generate_with_tools(
        messages=[
            {"role": "user", "content": "How is S3 encrypted?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [turn1.tool_calls[0]],
            },
            {
                "role": "tool",
                "tool_call_id": "tu_1",
                "name": "search_documents",
                "content": json.dumps({"results": [{"source_id": 1, "content": "SSE-KMS"}]}),
            },
        ],
        tools=tools,
        system_prompt="Use tools carefully.",
    )
    assert turn2.stop_reason == "end_turn"
    assert turn2.tool_calls == []
    assert turn2.text == "S3 uses SSE-KMS CMKs [Source 1]."

    req2_msgs = fake.converse_calls[1]["messages"]
    assert req2_msgs[1]["role"] == "assistant"
    assert req2_msgs[1]["content"][0]["toolUse"]["toolUseId"] == "tu_1"
    assert req2_msgs[2]["role"] == "user"
    assert req2_msgs[2]["content"][0]["toolResult"]["toolUseId"] == "tu_1"


class _FakeHttpResp:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


class _FakeGeminiToolHttpClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._responses = [
            {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "list_tenant_documents",
                                        "args": {"limit": 20},
                                    },
                                    "thoughtSignature": "enc_sig_abc",
                                }
                            ]
                        },
                    }
                ]
            },
            {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [{"text": "Found 1 policy file [Source 1]."}]
                        },
                    }
                ]
            },
        ]

    def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> _FakeHttpResp:
        idx = min(len(self.calls), len(self._responses) - 1)
        self.calls.append({"url": url, "headers": headers, "json": json})
        return _FakeHttpResp(self._responses[idx])


def test_gemini_provider_generate_with_tools_payload_and_parsing() -> None:
    fake_http = _FakeGeminiToolHttpClient()
    provider = GeminiProvider(
        api_key="gem-key",
        chat_model="gemini-2.5-flash",
        http_client=fake_http,
    )
    tools = get_agent_tool_definitions()

    turn1 = provider.generate_with_tools(
        messages=[{"role": "user", "content": "What docs exist?"}],
        tools=tools,
        system_prompt="Cite sources.",
    )
    assert turn1.stop_reason == "tool_use"
    assert len(turn1.tool_calls) == 1
    assert turn1.tool_calls[0].name == "list_tenant_documents"
    assert turn1.tool_calls[0].arguments == {"limit": 20}
    assert turn1.tool_calls[0].thought_signature == "enc_sig_abc"

    payload1 = fake_http.calls[0]["json"]
    assert payload1["systemInstruction"] == {"parts": [{"text": "Cite sources."}]}
    decls = payload1["tools"][0]["functionDeclarations"]
    assert len(decls) == 3
    # Gemini REST rejects JSON Schema "default" on functionDeclarations parameters
    assert "default" not in decls[0]["parameters"]["properties"]["limit"]

    turn2 = provider.generate_with_tools(
        messages=[
            {"role": "user", "content": "What docs exist?"},
            {"role": "assistant", "content": "", "tool_calls": [turn1.tool_calls[0]]},
            {
                "role": "tool",
                "tool_call_id": turn1.tool_calls[0].id,
                "name": "list_tenant_documents",
                "content": json.dumps({"documents": [{"s3_key": "raw/policy.md"}], "count": 1}),
            },
        ],
        tools=tools,
        system_prompt="Cite sources.",
    )
    assert turn2.stop_reason == "end_turn"
    assert turn2.text == "Found 1 policy file [Source 1]."

    payload2_contents = fake_http.calls[1]["json"]["contents"]
    assert payload2_contents[1]["role"] == "model"
    assert payload2_contents[1]["parts"][0]["functionCall"]["name"] == "list_tenant_documents"
    assert payload2_contents[1]["parts"][0]["thoughtSignature"] == "enc_sig_abc"
    assert payload2_contents[2]["role"] == "user"
    assert payload2_contents[2]["parts"][0]["functionResponse"]["name"] == "list_tenant_documents"
    assert payload2_contents[2]["parts"][0]["functionResponse"]["response"]["count"] == 1

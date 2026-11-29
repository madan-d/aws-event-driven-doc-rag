"""Agentic RAG tool registry, bounded ReAct loop, and citation grounding verification."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from client_box_core.db import SearchResult, VectorStore
from client_box_core.embeddings import AIProvider, ToolCall, ToolDefinition

AGENT_SYSTEM_PROMPT = (
    "You are an enterprise Agentic RAG assistant operating inside a single-tenant private environment. "
    "Use the available tools to discover tenant documents, run targeted or decomposed searches, and fetch "
    "adjacent chunks if a relevant passage appears truncated. "
    "Answer strictly from tool outputs and cite every claim inline using [Source N] where N is the source_id "
    "from tool results. Never extrapolate beyond the retrieved evidence. If no relevant evidence is found, "
    "explicitly state that there is insufficient evidence."
)

_SOURCE_GROUP_RE = re.compile(
    r"\[((?:Source\s*)?\d+(?:\s*,\s*(?:Source\s*)?\d+)*)\]",
    re.IGNORECASE,
)
_SOURCE_NUM_RE = re.compile(r"(?:Source\s*)?(\d+)", re.IGNORECASE)
_TUPLE_REF_RE = re.compile(
    r"\(([^()\s,;]+\.[a-zA-Z0-9]{1,10})\s*,\s*(?:chunk\s*)?(\d+)\)",
    re.IGNORECASE,
)
_INSUFFICIENT_PHRASES = (
    "insufficient evidence",
    "no relevant",
    "not enough evidence",
    "not enough information",
    "no indexed documents",
    "not mentioned in the",
    "does not contain",
    "do not contain",
    "cannot answer from the",
    "not found in the",
)

StopReason = Literal["answered", "insufficient_evidence", "max_steps_reached"]


class _ListDocsArgs(BaseModel):
    limit: int = Field(default=50, ge=1, le=200)


class _SearchDocsArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.05, ge=0.0, le=1.0)
    source_prefix: str | None = Field(default=None, max_length=512)


class _AdjacentChunksArgs(BaseModel):
    s3_key: str = Field(..., min_length=1, max_length=512)
    chunk_index: int = Field(..., ge=0)
    window: int = Field(default=1, ge=1, le=3)


@dataclass(slots=True)
class AgentStepTrace:
    """Observability trace for a single executed agent tool call."""

    step: int
    tool_name: str
    tool_args: dict[str, Any]
    result_summary: str
    result_count: int
    duration_ms: float


@dataclass(slots=True)
class AgentCitation:
    """Grounded citation verified against tool outputs."""

    document_id: str
    s3_key: str
    chunk_index: int
    score: float
    excerpt: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AgentRunResult:
    """Complete output of an Agentic RAG execution."""

    answer: str
    citations: list[AgentCitation]
    steps: list[AgentStepTrace]
    total_steps: int
    stop_reason: StopReason
    total_ms: float


def get_agent_tool_definitions() -> list[ToolDefinition]:
    """Return the provider-agnostic tool schemas exposed to the Agentic RAG loop."""
    return [
        ToolDefinition(
            name="list_tenant_documents",
            description=(
                "List indexed documents for the current tenant, including s3_key, file_type, "
                "and chunk_count. Call this first to discover available files and prefixes."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of documents to return (1-200).",
                        "default": 50,
                    }
                },
                "required": [],
            },
        ),
        ToolDefinition(
            name="search_documents",
            description=(
                "Run tenant-scoped vector similarity search over indexed document chunks. "
                "Use source_prefix to restrict retrieval to a specific document or folder."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Focused natural-language search query.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Maximum number of chunks to return (1-20).",
                        "default": 5,
                    },
                    "min_score": {
                        "type": "number",
                        "description": "Minimum cosine similarity threshold (0.0-1.0).",
                        "default": 0.05,
                    },
                    "source_prefix": {
                        "type": "string",
                        "description": "Optional s3_key prefix filter (e.g. 'raw/vendor_sla_matrix.csv').",
                    },
                },
                "required": ["query"],
            },
        ),
        ToolDefinition(
            name="get_adjacent_chunks",
            description=(
                "Fetch neighboring chunks [chunk_index - window, chunk_index + window] from the same "
                "document when a search match appears truncated mid-table or mid-policy."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "s3_key": {
                        "type": "string",
                        "description": "Exact s3_key of the document.",
                    },
                    "chunk_index": {
                        "type": "integer",
                        "description": "Center chunk_index to expand around.",
                    },
                    "window": {
                        "type": "integer",
                        "description": "Number of chunks before and after chunk_index to retrieve (1-3).",
                        "default": 1,
                    },
                },
                "required": ["s3_key", "chunk_index"],
            },
        ),
    ]


@dataclass(slots=True)
class _EvidenceEntry:
    source_id: int
    result: SearchResult


class AgentToolRegistry:
    """Tenant-scoped tool registry backed by `VectorStore` and `AIProvider`."""

    def __init__(
        self,
        *,
        vector_store: VectorStore,
        ai_provider: AIProvider,
        tenant_id: str,
        default_top_k: int = 5,
        default_min_score: float = 0.05,
    ) -> None:
        self._store = vector_store
        self._ai = ai_provider
        self._tenant_id = tenant_id
        self._default_top_k = default_top_k
        self._default_min_score = default_min_score
        self._next_source_id = 1
        self.evidence_by_id: dict[int, _EvidenceEntry] = {}
        self.evidence_by_key: dict[tuple[str, int], _EvidenceEntry] = {}

    def _register_chunk(self, match: SearchResult, *, preserve_existing_score: bool = False) -> int:
        key = (match.s3_key, match.chunk_index)
        existing = self.evidence_by_key.get(key)
        if existing is not None:
            if not preserve_existing_score and match.score > existing.result.score:
                existing.result = match
            return existing.source_id

        source_id = self._next_source_id
        self._next_source_id += 1
        entry = _EvidenceEntry(source_id=source_id, result=match)
        self.evidence_by_id[source_id] = entry
        self.evidence_by_key[key] = entry
        return source_id

    @staticmethod
    def _serialize_match(source_id: int, match: SearchResult) -> dict[str, Any]:
        return {
            "source_id": source_id,
            "document_id": match.document_id,
            "s3_key": match.s3_key,
            "chunk_index": match.chunk_index,
            "score": round(match.score, 4),
            "content": match.content,
        }

    def normalize_args(self, tool_name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize arguments without executing the underlying store call."""
        if tool_name == "list_tenant_documents":
            return _ListDocsArgs(**raw_args).model_dump()
        if tool_name == "search_documents":
            merged_args = {
                "top_k": self._default_top_k,
                "min_score": self._default_min_score,
                **raw_args,
            }
            args = _SearchDocsArgs(**merged_args)
            norm = args.model_dump()
            norm["min_score"] = max(args.min_score, self._default_min_score)
            return norm
        if tool_name == "get_adjacent_chunks":
            return _AdjacentChunksArgs(**raw_args).model_dump()
        raise KeyError(f"Unknown tool '{tool_name}'")

    def execute(self, tool_name: str, raw_args: dict[str, Any]) -> tuple[dict[str, Any], str, int, dict[str, Any]]:
        """Validate args and run a registered tool.

        Returns `(payload_dict, summary, result_count, normalized_args)`.
        """
        if tool_name == "list_tenant_documents":
            args = _ListDocsArgs(**raw_args)
            docs = self._store.list_documents(tenant_id=self._tenant_id, limit=args.limit)
            items = [
                {
                    "document_id": d.document_id,
                    "s3_key": d.s3_key,
                    "file_type": d.file_type,
                    "chunk_count": d.chunk_count,
                    "status": d.status,
                }
                for d in docs
            ]
            keys_preview = ", ".join(d["s3_key"] for d in items[:4])
            if len(items) > 4:
                keys_preview += f", +{len(items) - 4} more"
            summary = f"Found {len(items)} document(s)" + (f": {keys_preview}" if items else "")
            return (
                {"documents": items, "count": len(items)},
                summary,
                len(items),
                args.model_dump(),
            )

        if tool_name == "search_documents":
            merged_args = {
                "top_k": self._default_top_k,
                "min_score": self._default_min_score,
                **raw_args,
            }
            args = _SearchDocsArgs(**merged_args)
            # Enforce at least the request's min_score floor
            effective_min_score = max(args.min_score, self._default_min_score)
            query_vec = self._ai.embed_query(args.query)
            matches = self._store.similarity_search(
                query_embedding=query_vec,
                tenant_id=self._tenant_id,
                top_k=args.top_k,
                min_score=effective_min_score,
                source_prefix=args.source_prefix,
            )
            serialized = []
            for m in matches:
                sid = self._register_chunk(m, preserve_existing_score=False)
                serialized.append(self._serialize_match(sid, m))
            top_score = f"{matches[0].score:.3f}" if matches else "n/a"
            prefix_note = f" prefix={args.source_prefix}" if args.source_prefix else ""
            summary = f"Retrieved {len(serialized)} chunk(s){prefix_note} (top_score={top_score})"
            norm = args.model_dump()
            norm["min_score"] = effective_min_score
            return (
                {"results": serialized, "count": len(serialized)},
                summary,
                len(serialized),
                norm,
            )

        if tool_name == "get_adjacent_chunks":
            args = _AdjacentChunksArgs(**raw_args)
            min_idx = max(0, args.chunk_index - args.window)
            max_idx = args.chunk_index + args.window
            chunks = self._store.get_chunks_in_range(
                tenant_id=self._tenant_id,
                s3_key=args.s3_key,
                min_chunk_index=min_idx,
                max_chunk_index=max_idx,
            )
            serialized = []
            for c in chunks:
                sid = self._register_chunk(c, preserve_existing_score=True)
                serialized.append(self._serialize_match(sid, self.evidence_by_id[sid].result))
            summary = (
                f"Fetched {len(serialized)} chunk(s) from {args.s3_key} "
                f"[{min_idx}..{max_idx}]"
            )
            return (
                {"chunks": serialized, "count": len(serialized)},
                summary,
                len(serialized),
                args.model_dump(),
            )

        raise KeyError(f"Unknown tool '{tool_name}'")


def _canonical_call_signature(tool_name: str, args: dict[str, Any]) -> tuple[str, str]:
    return (tool_name, json.dumps(args, sort_keys=True, default=str))


def _to_citation(match: SearchResult) -> AgentCitation:
    return AgentCitation(
        document_id=match.document_id,
        s3_key=match.s3_key,
        chunk_index=match.chunk_index,
        score=round(match.score, 4),
        excerpt=match.content[:320],
        metadata=dict(match.metadata),
    )


def _verify_and_ground_answer(
    raw_answer: str,
    registry: AgentToolRegistry,
    top_k: int,
) -> tuple[str, list[AgentCitation], StopReason]:
    """Validate `[Source N]` and `(s3_key, chunk_index)` references against tool outputs."""
    if not registry.evidence_by_id:
        msg = (
            raw_answer.strip()
            or "Insufficient evidence: no relevant tenant document chunks met the similarity threshold."
        )
        return msg, [], "insufficient_evidence"

    answer_text = raw_answer.strip()
    lower_answer = answer_text.lower()

    source_groups = list(_SOURCE_GROUP_RE.finditer(answer_text))
    tuple_matches = list(_TUPLE_REF_RE.finditer(answer_text))

    valid_entries: list[_EvidenceEntry] = []
    seen_keys: set[tuple[str, int]] = set()
    invalid_source_ids: set[int] = set()
    has_invalid_tuple = False

    for group_match in source_groups:
        for num_match in _SOURCE_NUM_RE.finditer(group_match.group(1)):
            sid = int(num_match.group(1))
            entry = registry.evidence_by_id.get(sid)
            if entry is None:
                invalid_source_ids.add(sid)
            else:
                key = (entry.result.s3_key, entry.result.chunk_index)
                if key not in seen_keys:
                    seen_keys.add(key)
                    valid_entries.append(entry)

    for m in tuple_matches:
        s3_key, chunk_idx = m.group(1), int(m.group(2))
        entry = registry.evidence_by_key.get((s3_key, chunk_idx))
        if entry is None:
            has_invalid_tuple = True
        else:
            if (s3_key, chunk_idx) not in seen_keys:
                seen_keys.add((s3_key, chunk_idx))
                valid_entries.append(entry)

    # Explicit refusal with no valid citations -> insufficient_evidence
    if not valid_entries and any(phrase in lower_answer for phrase in _INSUFFICIENT_PHRASES):
        return answer_text, [], "insufficient_evidence"

    # Model emitted citation markers, but ALL of them were fabricated/out-of-bounds
    if (source_groups or tuple_matches) and not valid_entries:
        return (
            "Insufficient evidence: cited references could not be verified against retrieved tool outputs.",
            [],
            "insufficient_evidence",
        )

    # Strip any hallucinated out-of-bounds [Source N] markers when valid ones also exist
    if invalid_source_ids:
        def _strip_invalid_group(match: re.Match[str]) -> str:
            kept = [
                f"Source {int(nm.group(1))}"
                for nm in _SOURCE_NUM_RE.finditer(match.group(1))
                if int(nm.group(1)) not in invalid_source_ids
            ]
            return f"[{', '.join(kept)}]" if kept else ""

        answer_text = re.sub(
            r"\s*\[((?:Source\s*)?\d+(?:\s*,\s*(?:Source\s*)?\d+)*)\]",
            lambda m: (" " + _strip_invalid_group(m)) if _strip_invalid_group(m) else "",
            answer_text,
            flags=re.IGNORECASE,
        ).strip()

    if has_invalid_tuple and not valid_entries:
        return (
            "Insufficient evidence: cited document references do not exist in retrieved outputs.",
            [],
            "insufficient_evidence",
        )

    # Compact & renumber valid cited sources to [Source 1]..[Source K] matching citations order
    if valid_entries:
        id_remap = {entry.source_id: idx for idx, entry in enumerate(valid_entries, start=1)}

        def _remap_group(match: re.Match[str]) -> str:
            remapped = [
                f"Source {id_remap[int(nm.group(1))]}"
                if int(nm.group(1)) in id_remap
                else nm.group(0)
                for nm in _SOURCE_NUM_RE.finditer(match.group(1))
            ]
            return f"[{', '.join(remapped)}]"

        answer_text = _SOURCE_GROUP_RE.sub(_remap_group, answer_text)
        citations = [_to_citation(entry.result) for entry in valid_entries]
        return answer_text, citations, "answered"

    # Model answered without explicit citation markers; attach top retrieved chunks sorted by score
    ranked = sorted(
        registry.evidence_by_id.values(),
        key=lambda e: e.result.score,
        reverse=True,
    )[:top_k]
    return answer_text, [_to_citation(e.result) for e in ranked], "answered"


def run_agent_rag(
    *,
    question: str,
    tenant_id: str,
    ai_provider: AIProvider,
    vector_store: VectorStore,
    max_steps: int = 5,
    top_k: int = 5,
    min_score: float = 0.05,
) -> AgentRunResult:
    """Execute a bounded ReAct / Plan-and-Verify Agentic RAG loop."""
    if not 1 <= max_steps <= 8:
        raise ValueError("max_steps must be between 1 and 8")

    started = time.perf_counter()
    tools = get_agent_tool_definitions()
    registry = AgentToolRegistry(
        vector_store=vector_store,
        ai_provider=ai_provider,
        tenant_id=tenant_id,
        default_top_k=top_k,
        default_min_score=min_score,
    )

    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    steps: list[AgentStepTrace] = []
    seen_calls: set[tuple[str, str]] = set()
    consecutive_duplicate_turns = 0
    max_llm_turns = max_steps + 2

    for _turn_idx in range(max_llm_turns):
        turn = ai_provider.generate_with_tools(
            messages=messages,
            tools=tools,
            system_prompt=AGENT_SYSTEM_PROMPT,
        )

        if not turn.tool_calls:
            answer, citations, stop_reason = _verify_and_ground_answer(
                turn.text,
                registry=registry,
                top_k=top_k,
            )
            total_ms = (time.perf_counter() - started) * 1000.0
            return AgentRunResult(
                answer=answer,
                citations=citations,
                steps=steps,
                total_steps=len(steps),
                stop_reason=stop_reason,
                total_ms=round(total_ms, 2),
            )

        # Record assistant message with requested tool calls
        messages.append(
            {
                "role": "assistant",
                "content": turn.text,
                "tool_calls": [
                    format_tool_call(tc)
                    for tc in turn.tool_calls
                ],
            }
        )

        turn_had_execution = False
        budget_exhausted = False

        for tc in turn.tool_calls:
            if len(steps) >= max_steps:
                budget_exhausted = True
                break

            raw_sig = _canonical_call_signature(tc.name, tc.arguments)
            norm_sig: tuple[str, str] | None = None
            try:
                norm_preview = registry.normalize_args(tc.name, tc.arguments)
                norm_sig = _canonical_call_signature(tc.name, norm_preview)
            except (ValidationError, KeyError, ValueError, TypeError):
                norm_sig = None

            if raw_sig in seen_calls or (norm_sig is not None and norm_sig in seen_calls):
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(
                            {
                                "error": "duplicate_tool_call",
                                "message": (
                                    "This exact tool call was already executed. "
                                    "Synthesize from existing results or choose different arguments."
                                ),
                            }
                        ),
                    }
                )
                continue

            tool_start = time.perf_counter()
            try:
                payload, summary, result_count, norm_args = registry.execute(tc.name, tc.arguments)
            except (ValidationError, KeyError, ValueError, TypeError) as exc:
                duration_ms = (time.perf_counter() - tool_start) * 1000.0
                seen_calls.add(raw_sig)
                turn_had_execution = True
                steps.append(
                    AgentStepTrace(
                        step=len(steps) + 1,
                        tool_name=tc.name,
                        tool_args=dict(tc.arguments),
                        result_summary=f"Tool error: {exc}",
                        result_count=0,
                        duration_ms=round(duration_ms, 2),
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps({"error": str(exc)}),
                    }
                )
                continue

            norm_sig = _canonical_call_signature(tc.name, norm_args)
            seen_calls.add(raw_sig)
            seen_calls.add(norm_sig)
            turn_had_execution = True
            duration_ms = (time.perf_counter() - tool_start) * 1000.0

            steps.append(
                AgentStepTrace(
                    step=len(steps) + 1,
                    tool_name=tc.name,
                    tool_args=norm_args,
                    result_summary=summary,
                    result_count=result_count,
                    duration_ms=round(duration_ms, 2),
                )
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(payload),
                }
            )

        if budget_exhausted:
            break

        if not turn_had_execution:
            consecutive_duplicate_turns += 1
            if consecutive_duplicate_turns >= 2:
                break
        else:
            consecutive_duplicate_turns = 0

    # Loop exited due to max_steps or repeated duplicate tool calls
    collected_entries = sorted(
        registry.evidence_by_id.values(),
        key=lambda e: e.result.score,
        reverse=True,
    )[:top_k]
    citations = [_to_citation(e.result) for e in collected_entries]
    if citations:
        snippets = [
            f"- ({c.s3_key}, chunk {c.chunk_index}) {c.excerpt.splitlines()[0][:180]} [Source {idx}]"
            for idx, c in enumerate(citations[:3], start=1)
        ]
        partial_answer = (
            f"Reached maximum agent step budget ({max_steps}). Partial retrieved evidence:\n"
            + "\n".join(snippets)
        )
    else:
        partial_answer = (
            f"Reached maximum agent step budget ({max_steps}) without sufficient grounded evidence."
        )

    total_ms = (time.perf_counter() - started) * 1000.0
    return AgentRunResult(
        answer=partial_answer,
        citations=citations,
        steps=steps,
        total_steps=len(steps),
        stop_reason="max_steps_reached",
        total_ms=round(total_ms, 2),
    )


def format_tool_call(tc: ToolCall) -> dict[str, Any]:
    """Serialize a `ToolCall` into message dict format."""
    payload: dict[str, Any] = {"id": tc.id, "name": tc.name, "arguments": dict(tc.arguments)}
    if tc.thought_signature:
        payload["thought_signature"] = tc.thought_signature
    return payload

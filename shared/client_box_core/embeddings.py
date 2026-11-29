"""Pluggable embedding and grounded LLM generation providers."""

from __future__ import annotations

import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from client_box_core.config import SecretsManagerCache, Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_RAG_SYSTEM_PROMPT = (
    "You are an enterprise AI assistant deployed inside a single-tenant private environment. "
    "Answer the user's question strictly using the provided document excerpts. "
    "Cite sources using [Source N]. If the answer is not in the excerpts, state that clearly."
)

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "between",
        "but",
        "by",
        "can",
        "compare",
        "could",
        "describe",
        "did",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "give",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "its",
        "list",
        "may",
        "might",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "shall",
        "should",
        "show",
        "tell",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "those",
        "to",
        "used",
        "using",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "within",
        "would",
        "your",
    }
)


@dataclass(slots=True)
class ToolDefinition:
    """Provider-agnostic JSON Schema tool declaration."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(slots=True)
class ToolCall:
    """Structured tool invocation emitted by an AI provider."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    thought_signature: str | None = None


@dataclass(slots=True)
class ToolTurn:
    """Structured single turn returned by `AIProvider.generate_with_tools`."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"


AgentTurn = ToolTurn


def _normalize_tools(tools: Sequence[ToolDefinition | dict[str, Any]]) -> list[ToolDefinition]:
    normalized: list[ToolDefinition] = []
    for tool in tools:
        if isinstance(tool, ToolDefinition):
            normalized.append(tool)
        else:
            normalized.append(
                ToolDefinition(
                    name=str(tool["name"]),
                    description=str(tool.get("description", "")),
                    parameters=dict(tool.get("parameters", {"type": "object", "properties": {}})),
                )
            )
    return normalized


def _extract_tool_call_fields(
    tc: ToolCall | dict[str, Any],
    fallback_idx: int,
) -> tuple[str, str, dict[str, Any], str | None]:
    if isinstance(tc, ToolCall):
        return tc.id, tc.name, dict(tc.arguments), tc.thought_signature
    return (
        str(tc.get("id") or f"call_{fallback_idx}"),
        str(tc["name"]),
        dict(tc.get("arguments") or {}),
        tc.get("thought_signature"),
    )


def _format_rag_context(contexts: Sequence[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[Source {i} | {c.get('source_key')} | chunk {c.get('chunk_index')}]:\n{c.get('content')}"
        for i, c in enumerate(contexts, start=1)
    )


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        if vec:
            vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


def _content_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2 and t not in _STOPWORDS]


def _token_matches_corpus(qt: str, corpus_tokens: set[str]) -> bool:
    if qt in corpus_tokens:
        return True
    if len(qt) >= 5:
        prefix = qt[:5]
        return any(ct.startswith(prefix) for ct in corpus_tokens)
    if len(qt) == 4:
        return any(ct.startswith(qt) for ct in corpus_tokens)
    return False


class AIProvider(ABC):
    """Unified interface for generating embeddings, RAG answers, and tool-calling turns."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable identifier for observability."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate L2-normalized embedding vectors for one or more texts."""

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a search query."""
        return self.embed_texts([query])[0]

    @abstractmethod
    def generate_answer(self, question: str, contexts: Sequence[dict[str, Any]]) -> str:
        """Synthesize a grounded answer citing only the provided document contexts."""

    @abstractmethod
    def generate_with_tools(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolDefinition | dict[str, Any]],
        system_prompt: str = "",
    ) -> ToolTurn:
        """Run one tool-capable generation turn and return text, tool_calls, and stop_reason."""


class LocalDeterministicProvider(AIProvider):
    """Zero-egress deterministic embedding, extractive answer, and tool-planning provider.

    Uses signed feature hashing over unigrams and character trigrams so
    semantically overlapping enterprise terms cluster reliably in local tests,
    Docker Compose runs, and k6 load benchmarks without external API calls.
    """

    def __init__(self, embedding_dim: int = 1024) -> None:
        self._dim = embedding_dim

    @property
    def provider_name(self) -> str:
        return "local-deterministic"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        features: list[str] = list(tokens)
        for idx in range(len(tokens) - 1):
            features.append(f"{tokens[idx]}_{tokens[idx + 1]}")
        for token in tokens:
            if len(token) >= 4:
                for pos in range(len(token) - 2):
                    features.append(f"#{token[pos : pos + 3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw_int = int.from_bytes(digest, "little")
            bucket = raw_int % self._dim
            sign = 1.0 if ((raw_int >> 63) & 1) == 0 else -1.0
            weight = 1.0 if not feat.startswith("#") else 0.35
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def generate_answer(self, question: str, contexts: Sequence[dict[str, Any]]) -> str:
        if not contexts:
            return (
                "No relevant passages were found in the indexed tenant documents "
                "to answer this question."
            )

        q_tokens = set(_TOKEN_RE.findall(question.lower()))
        highlights: list[str] = []
        for idx, ctx in enumerate(contexts[:3], start=1):
            content = str(ctx.get("content", "")).strip()
            source = ctx.get("source_key", "unknown")
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", content) if s.strip()]
            best_sentence = max(
                sentences or [content],
                key=lambda s: len(q_tokens.intersection(_TOKEN_RE.findall(s.lower()))),
            )
            highlights.append(f"[{idx}] ({source}) {best_sentence}")

        return "Based on the retrieved tenant documents:\n" + "\n".join(highlights)

    @staticmethod
    def _decompose_question(question: str) -> list[str]:
        parts = [
            p.strip(" ?.")
            for p in re.split(r"\s+(?:and|&)\s+|;\s*", question, flags=re.IGNORECASE)
            if p.strip()
        ]
        valid = [p for p in parts if len(_content_tokens(p)) >= 2]
        return valid if len(valid) >= 2 else [question]

    @staticmethod
    def _match_source_prefix(clause: str, docs: Sequence[dict[str, Any]]) -> str | None:
        clause_tokens = _content_tokens(clause)
        if not clause_tokens or len(docs) < 2:
            return None

        best_key: str | None = None
        best_score = 0
        tied = False
        for doc in docs:
            s3_key = str(doc.get("s3_key", ""))
            file_type = str(doc.get("file_type", "")).lower()
            key_tokens = set(_TOKEN_RE.findall(s3_key.lower()))
            if file_type:
                key_tokens.add(file_type)
            score = sum(1 for qt in clause_tokens if _token_matches_corpus(qt, key_tokens))
            if score > best_score:
                best_score = score
                best_key = s3_key
                tied = False
            elif score == best_score and score > 0:
                tied = True

        return best_key if (best_score > 0 and not tied) else None

    @staticmethod
    def _parse_tool_history(
        messages: Sequence[dict[str, Any]],
    ) -> tuple[str, list[tuple[str, dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]], set[str]]:
        question = ""
        called: list[tuple[str, dict[str, Any]]] = []
        listed_docs: list[dict[str, Any]] | None = None
        chunks_by_key: dict[tuple[str, int], dict[str, Any]] = {}
        adjacent_keys: set[str] = set()

        for msg in messages:
            role = msg.get("role")
            if role == "user" and not question and isinstance(msg.get("content"), str):
                question = msg["content"].strip()
            elif role == "assistant":
                for idx, tc in enumerate(msg.get("tool_calls", []), start=1):
                    _, name, args, _ = _extract_tool_call_fields(tc, idx)
                    called.append((name, args))
                    if name == "get_adjacent_chunks" and args.get("s3_key"):
                        adjacent_keys.add(str(args["s3_key"]))
            elif role == "tool":
                tool_name = str(msg.get("name", ""))
                raw_content = msg.get("content", "")
                try:
                    payload = json.loads(raw_content) if isinstance(raw_content, str) else raw_content
                except json.JSONDecodeError:
                    payload = {}
                if not isinstance(payload, dict):
                    continue
                if tool_name == "list_tenant_documents" and "documents" in payload:
                    listed_docs = list(payload["documents"])
                elif tool_name in {"search_documents", "get_adjacent_chunks"}:
                    for item in payload.get("results", payload.get("chunks", [])):
                        if not isinstance(item, dict):
                            continue
                        key = (str(item.get("s3_key", "")), int(item.get("chunk_index", 0)))
                        existing = chunks_by_key.get(key)
                        if existing is None or float(item.get("score", 0.0)) > float(existing.get("score", 0.0)):
                            chunks_by_key[key] = dict(item)

        ordered_chunks = sorted(
            chunks_by_key.values(),
            key=lambda c: int(c.get("source_id", 999999)),
        )
        return question, called, listed_docs if listed_docs is not None else [], ordered_chunks, adjacent_keys

    def generate_with_tools(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolDefinition | dict[str, Any]],
        system_prompt: str = "",
    ) -> ToolTurn:
        del system_prompt
        norm_tools = _normalize_tools(tools)
        tool_names = {t.name for t in norm_tools}
        question, called, listed_docs, chunks, adjacent_keys = self._parse_tool_history(messages)

        has_listed = any(name == "list_tenant_documents" for name, _ in called)
        if "list_tenant_documents" in tool_names and not has_listed:
            return ToolTurn(
                text="",
                tool_calls=[
                    ToolCall(
                        id=f"call_{len(called) + 1}",
                        name="list_tenant_documents",
                        arguments={"limit": 50},
                    )
                ],
                stop_reason="tool_use",
            )

        if has_listed and not listed_docs:
            return ToolTurn(
                text="Insufficient evidence: no indexed documents were found for this tenant.",
                tool_calls=[],
                stop_reason="end_turn",
            )

        # Build deterministic search plan
        sub_clauses = self._decompose_question(question)
        planned_searches: list[dict[str, Any]] = []
        for clause in sub_clauses:
            args: dict[str, Any] = {"query": clause, "top_k": 4}
            matched_prefix = self._match_source_prefix(clause, listed_docs)
            if matched_prefix:
                args["source_prefix"] = matched_prefix
            planned_searches.append(args)

        executed_searches = [args for name, args in called if name == "search_documents"]
        executed_sigs = {json.dumps(a, sort_keys=True) for a in executed_searches}

        if "search_documents" in tool_names:
            for plan_args in planned_searches:
                sig = json.dumps(plan_args, sort_keys=True)
                if sig not in executed_sigs:
                    return ToolTurn(
                        text="",
                        tool_calls=[
                            ToolCall(
                                id=f"call_{len(called) + 1}",
                                name="search_documents",
                                arguments=plan_args,
                            )
                        ],
                        stop_reason="tool_use",
                    )

            # If compound query missed a doc that matches the other clause's tokens, check it explicitly
            retrieved_doc_keys = {str(c.get("s3_key", "")) for c in chunks}
            if len(sub_clauses) >= 2 and len(listed_docs) > len(retrieved_doc_keys) and len(executed_searches) < 3:
                for doc in listed_docs:
                    doc_key = str(doc.get("s3_key", ""))
                    if doc_key in retrieved_doc_keys:
                        continue
                    extra_args = {"query": sub_clauses[-1], "top_k": 3, "source_prefix": doc_key}
                    if json.dumps(extra_args, sort_keys=True) not in executed_sigs:
                        return ToolTurn(
                            text="",
                            tool_calls=[
                                ToolCall(
                                    id=f"call_{len(called) + 1}",
                                    name="search_documents",
                                    arguments=extra_args,
                                )
                            ],
                            stop_reason="tool_use",
                        )

        # Check adjacent chunks if top retrieved hit comes from a multi-chunk document
        if "get_adjacent_chunks" in tool_names and chunks and not adjacent_keys:
            doc_chunk_counts = {
                str(d.get("s3_key", "")): int(d.get("chunk_count", 1))
                for d in listed_docs
            }
            multi_chunk_hits = [
                c for c in chunks if doc_chunk_counts.get(str(c.get("s3_key", "")), 1) > 1
            ]
            if multi_chunk_hits:
                top_hit = max(multi_chunk_hits, key=lambda c: float(c.get("score", 0.0)))
                return ToolTurn(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id=f"call_{len(called) + 1}",
                            name="get_adjacent_chunks",
                            arguments={
                                "s3_key": str(top_hit["s3_key"]),
                                "chunk_index": int(top_hit["chunk_index"]),
                                "window": 1,
                            },
                        )
                    ],
                    stop_reason="tool_use",
                )

        if not chunks:
            return ToolTurn(
                text="Insufficient evidence: no relevant passages met the retrieval threshold.",
                tool_calls=[],
                stop_reason="end_turn",
            )

        # Verify lexical/concept grounding before synthesizing an answer
        q_tokens = _content_tokens(question)
        combined_text = "\n".join(str(c.get("content", "")) for c in chunks)
        corpus_tokens = set(_TOKEN_RE.findall(combined_text.lower()))
        matched_q = sum(1 for qt in q_tokens if _token_matches_corpus(qt, corpus_tokens))
        match_ratio = matched_q / max(1, len(q_tokens))
        if matched_q == 0 or (len(q_tokens) >= 3 and match_ratio < 0.30):
            return ToolTurn(
                text=(
                    "Insufficient evidence in the indexed tenant documents to answer this question "
                    "without extrapolation."
                ),
                tool_calls=[],
                stop_reason="end_turn",
            )

        # Pick best chunk per sub-clause (preferring distinct documents for multi-hop coverage)
        selected: list[tuple[str, dict[str, Any]]] = []
        used_source_ids: set[int] = set()
        for clause in sub_clauses:
            clause_tokens = _content_tokens(clause)
            best_chunk = max(
                chunks,
                key=lambda c: (
                    sum(
                        1
                        for qt in clause_tokens
                        if _token_matches_corpus(qt, set(_TOKEN_RE.findall(str(c.get("content", "")).lower())))
                    ),
                    float(c.get("score", 0.0)),
                ),
            )
            sid = int(best_chunk.get("source_id", 1))
            if sid not in used_source_ids:
                used_source_ids.add(sid)
                selected.append((clause, best_chunk))

        if not selected:
            selected.append((question, chunks[0]))

        lines: list[str] = []
        for clause, chunk in selected:
            clause_tokens = _content_tokens(clause)
            content = str(chunk.get("content", "")).strip()
            excerpt = self._extract_best_excerpt(content, clause_tokens)
            sid = int(chunk.get("source_id", 1))
            lines.append(f"- {excerpt} [Source {sid}]")

        return ToolTurn(
            text="Based on the indexed tenant documents:\n" + "\n".join(lines),
            tool_calls=[],
            stop_reason="end_turn",
        )

    @staticmethod
    def _extract_best_excerpt(content: str, clause_tokens: list[str]) -> str:
        """Extract a complete, readable excerpt around the best-matching segment."""
        raw_lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        if not raw_lines:
            return content[:350]

        # CSV rows are already self-contained single-line records
        if any(re.match(r"^Row\s+\d+\s*\|", ln) for ln in raw_lines):
            scored_rows = sorted(
                raw_lines,
                key=lambda ln: sum(
                    1
                    for qt in clause_tokens
                    if _token_matches_corpus(qt, set(_TOKEN_RE.findall(ln.lower())))
                ),
                reverse=True,
            )
            top_score = sum(
                1
                for qt in clause_tokens
                if _token_matches_corpus(qt, set(_TOKEN_RE.findall(scored_rows[0].lower())))
            )
            matching_rows = [
                r
                for r in scored_rows[:2]
                if sum(
                    1
                    for qt in clause_tokens
                    if _token_matches_corpus(qt, set(_TOKEN_RE.findall(r.lower())))
                )
                >= max(1, top_score)
            ]
            return "; ".join(matching_rows or scored_rows[:1])

        # For PDF/Markdown/plain text, preserve sentence/bullet units and expand short headers
        filtered_lines = [
            ln for ln in raw_lines if not ln.startswith("#") and not re.match(r"^\[Page\s+\d+\]$", ln)
        ]
        if not filtered_lines:
            filtered_lines = raw_lines

        # Join soft-wrapped PDF/prose lines into logical sentences/bullets
        units: list[str] = []
        buf = ""
        for ln in filtered_lines:
            is_new_block = ln.startswith(("- ", "* ")) or (
                bool(buf) and buf.endswith((".", "!", "?"))
            )
            if is_new_block and buf:
                units.append(buf)
                buf = ln
            elif not buf:
                buf = ln
            elif len(buf) < 75 and "|" not in buf and not buf.endswith((".", "!", "?", ":")):
                # Short standalone line (e.g. name or subheading) -> keep separated with " — "
                units.append(buf)
                buf = ln
            else:
                buf = f"{buf} {ln}"
        if buf:
            units.append(buf)

        # Further split long multi-sentence blocks on sentence boundaries
        segments: list[str] = []
        for unit in units:
            parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", unit) if s.strip()]
            segments.extend(parts or [unit])

        if not segments:
            return content[:350]

        best_idx = max(
            range(len(segments)),
            key=lambda idx: sum(
                1
                for qt in clause_tokens
                if _token_matches_corpus(qt, set(_TOKEN_RE.findall(segments[idx].lower())))
            ),
        )

        # Expand forward if the best segment is short (e.g. a person's name or heading)
        chosen: list[str] = [segments[best_idx]]
        total_len = len(chosen[0])
        cursor = best_idx + 1
        while cursor < len(segments) and total_len < 220:
            nxt = segments[cursor]
            if total_len + len(nxt) + 3 > 420:
                break
            chosen.append(nxt)
            total_len += len(nxt) + 3
            cursor += 1
            if chosen[-1].endswith((".", "!", "?")) and total_len >= 140:
                break

        return " — ".join(chosen) if len(chosen) > 1 and len(chosen[0]) < 75 else " ".join(chosen)


class BedrockProvider(AIProvider):
    """AWS Bedrock provider keeping all inference inside the customer's AWS VPC."""

    def __init__(
        self,
        region_name: str,
        embedding_model_id: str,
        chat_model_id: str,
        embedding_dim: int = 1024,
        client: Any = None,
    ) -> None:
        self._region_name = region_name
        self._embedding_model_id = embedding_model_id
        self._chat_model_id = chat_model_id
        self._embedding_dim = embedding_dim
        self._client = client

    @property
    def provider_name(self) -> str:
        return f"aws-bedrock:{self._chat_model_id}"

    def _get_client(self) -> Any:
        if self._client is None:
            import boto3

            self._client = boto3.client("bedrock-runtime", region_name=self._region_name)
        return self._client

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        client = self._get_client()
        vectors: list[list[float]] = []
        for text in texts:
            body = json.dumps(
                {
                    "inputText": text,
                    "dimensions": self._embedding_dim,
                    "normalize": True,
                }
            )
            response = client.invoke_model(
                modelId=self._embedding_model_id,
                contentType="application/json",
                accept="application/json",
                body=body,
            )
            payload = json.loads(response["body"].read())
            vectors.append([float(x) for x in payload["embedding"]])
        return vectors

    def generate_answer(self, question: str, contexts: Sequence[dict[str, Any]]) -> str:
        if not contexts:
            return "No relevant tenant documents were found to answer this question."

        client = self._get_client()
        formatted_context = _format_rag_context(contexts)
        response = client.converse(
            modelId=self._chat_model_id,
            system=[{"text": _RAG_SYSTEM_PROMPT}],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "text": f"Context:\n{formatted_context}\n\nQuestion: {question}",
                        }
                    ],
                }
            ],
            inferenceConfig={"temperature": 0.1, "maxTokens": 700},
        )
        content_blocks = response["output"]["message"]["content"]
        return "".join(block.get("text", "") for block in content_blocks).strip()

    @staticmethod
    def _to_bedrock_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        converse_messages: list[dict[str, Any]] = []
        pending_tool_results: list[dict[str, Any]] = []

        def _flush_tool_results() -> None:
            if pending_tool_results:
                converse_messages.append({"role": "user", "content": list(pending_tool_results)})
                pending_tool_results.clear()

        for msg in messages:
            role = msg.get("role")
            if role == "tool":
                pending_tool_results.append(
                    {
                        "toolResult": {
                            "toolUseId": str(msg.get("tool_call_id", "")),
                            "content": [{"text": str(msg.get("content", ""))}],
                        }
                    }
                )
                continue

            _flush_tool_results()
            if role == "user":
                converse_messages.append(
                    {"role": "user", "content": [{"text": str(msg.get("content", ""))}]}
                )
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"text": str(msg["content"])})
                for idx, tc in enumerate(msg.get("tool_calls", []), start=1):
                    tc_id, tc_name, tc_args, _ = _extract_tool_call_fields(tc, idx)
                    blocks.append(
                        {
                            "toolUse": {
                                "toolUseId": tc_id,
                                "name": tc_name,
                                "input": tc_args,
                            }
                        }
                    )
                if blocks:
                    converse_messages.append({"role": "assistant", "content": blocks})

        _flush_tool_results()
        return converse_messages

    def generate_with_tools(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolDefinition | dict[str, Any]],
        system_prompt: str = "",
    ) -> ToolTurn:
        client = self._get_client()
        norm_tools = _normalize_tools(tools)

        kwargs: dict[str, Any] = {
            "modelId": self._chat_model_id,
            "messages": self._to_bedrock_messages(messages),
            "inferenceConfig": {"temperature": 0.1, "maxTokens": 1024},
        }
        if system_prompt:
            kwargs["system"] = [{"text": system_prompt}]
        if norm_tools:
            kwargs["toolConfig"] = {
                "tools": [
                    {
                        "toolSpec": {
                            "name": t.name,
                            "description": t.description,
                            "inputSchema": {"json": t.parameters},
                        }
                    }
                    for t in norm_tools
                ]
            }

        response = client.converse(**kwargs)
        content_blocks = response.get("output", {}).get("message", {}).get("content", [])

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for idx, block in enumerate(content_blocks, start=1):
            if block.get("text"):
                text_parts.append(str(block["text"]))
            if "toolUse" in block:
                tu = block["toolUse"]
                tool_calls.append(
                    ToolCall(
                        id=str(tu.get("toolUseId") or f"tooluse_{idx}"),
                        name=str(tu["name"]),
                        arguments=dict(tu.get("input") or {}),
                    )
                )

        raw_stop = str(response.get("stopReason", "end_turn"))
        if tool_calls or raw_stop == "tool_use":
            stop_reason = "tool_use"
        elif raw_stop == "max_tokens":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"

        return ToolTurn(
            text="".join(text_parts).strip(),
            tool_calls=tool_calls,
            stop_reason=stop_reason,
        )


class GeminiProvider(AIProvider):
    """Google Gemini REST provider using Secrets Manager or GEMINI_API_KEY."""

    _BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        api_key: str,
        embedding_model: str = "gemini-embedding-001",
        chat_model: str = "gemini-2.5-flash",
        embedding_dim: int = 1024,
        http_client: Any = None,
    ) -> None:
        if not api_key:
            raise ValueError("Gemini API key is required when AI_PROVIDER=gemini")
        self._api_key = api_key
        self._embedding_model = embedding_model.removeprefix("models/")
        self._chat_model = chat_model.removeprefix("models/")
        self._embedding_dim = embedding_dim
        self._http_client = http_client

    @property
    def provider_name(self) -> str:
        return f"gemini:{self._chat_model}"

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

    def _post(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        import httpx

        url = f"{self._BASE_URL}/{path}"
        if self._http_client is not None:
            resp = self._http_client.post(url, headers=self._headers(), json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json()

        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=self._headers(), json=payload)
            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                detail = resp.text[:400]
                raise httpx.HTTPStatusError(
                    f"{exc} | body={detail}",
                    request=exc.request,
                    response=exc.response,
                ) from exc
            return resp.json()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        requests_payload = [
            {
                "model": f"models/{self._embedding_model}",
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": self._embedding_dim,
            }
            for text in texts
        ]
        data = self._post(
            f"models/{self._embedding_model}:batchEmbedContents",
            {"requests": requests_payload},
            timeout=30.0,
        )
        return [
            _l2_normalize([float(x) for x in item["values"]])
            for item in data["embeddings"]
        ]

    def generate_answer(self, question: str, contexts: Sequence[dict[str, Any]]) -> str:
        if not contexts:
            return "No relevant tenant documents were found to answer this question."

        formatted_context = _format_rag_context(contexts)
        payload = {
            "systemInstruction": {"parts": [{"text": _RAG_SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": f"Context:\n{formatted_context}\n\nQuestion: {question}"}],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 700,
            },
        }
        data = self._post(
            f"models/{self._chat_model}:generateContent",
            payload,
            timeout=45.0,
        )
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(part.get("text", "") for part in parts).strip()

    @staticmethod
    def _sanitize_schema(schema: Any) -> Any:
        """Strip JSON Schema keys rejected by Gemini REST OpenAPI-subset Schema."""
        if isinstance(schema, list):
            return [GeminiProvider._sanitize_schema(item) for item in schema]
        if not isinstance(schema, dict):
            return schema

        unsupported = {"default", "$schema", "$defs", "additionalProperties", "minimum", "maximum", "optional"}
        cleaned: dict[str, Any] = {}
        for k, v in schema.items():
            if k in unsupported:
                continue
            if k == "properties" and isinstance(v, dict):
                cleaned[k] = {
                    prop_name: GeminiProvider._sanitize_schema(prop_schema)
                    for prop_name, prop_schema in v.items()
                }
            else:
                cleaned[k] = GeminiProvider._sanitize_schema(v)
        return cleaned

    @staticmethod
    def _to_gemini_contents(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        contents: list[dict[str, Any]] = []
        pending_responses: list[dict[str, Any]] = []

        def _flush_responses() -> None:
            if pending_responses:
                contents.append({"role": "user", "parts": list(pending_responses)})
                pending_responses.clear()

        for msg in messages:
            role = msg.get("role")
            if role == "tool":
                raw_content = msg.get("content", "")
                response_obj: dict[str, Any]
                if isinstance(raw_content, dict):
                    response_obj = raw_content
                else:
                    try:
                        parsed = json.loads(str(raw_content))
                        response_obj = parsed if isinstance(parsed, dict) else {"result": parsed}
                    except json.JSONDecodeError:
                        response_obj = {"result": str(raw_content)}
                pending_responses.append(
                    {
                        "functionResponse": {
                            "name": str(msg.get("name", "")),
                            "response": response_obj,
                        }
                    }
                )
                continue

            _flush_responses()
            if role == "user":
                contents.append(
                    {"role": "user", "parts": [{"text": str(msg.get("content", ""))}]}
                )
            elif role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.get("content"):
                    parts.append({"text": str(msg["content"])})
                for idx, tc in enumerate(msg.get("tool_calls", []), start=1):
                    _, tc_name, tc_args, thought_sig = _extract_tool_call_fields(tc, idx)
                    part_payload: dict[str, Any] = {
                        "functionCall": {"name": tc_name, "args": tc_args}
                    }
                    if thought_sig:
                        part_payload["thoughtSignature"] = thought_sig
                    parts.append(part_payload)
                if parts:
                    contents.append({"role": "model", "parts": parts})

        _flush_responses()
        return contents

    def generate_with_tools(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolDefinition | dict[str, Any]],
        system_prompt: str = "",
    ) -> ToolTurn:
        norm_tools = _normalize_tools(tools)
        payload: dict[str, Any] = {
            "contents": self._to_gemini_contents(messages),
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 1024,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if norm_tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": self._sanitize_schema(t.parameters),
                        }
                        for t in norm_tools
                    ]
                }
            ]

        data = self._post(
            f"models/{self._chat_model}:generateContent",
            payload,
            timeout=45.0,
        )
        candidate = data["candidates"][0]
        parts = candidate.get("content", {}).get("parts", [])

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for idx, part in enumerate(parts, start=1):
            if "text" in part and not part.get("thought"):
                text_parts.append(str(part["text"]))
            if "functionCall" in part:
                fc = part["functionCall"]
                thought_sig = part.get("thoughtSignature") or part.get("thought_signature")
                tool_calls.append(
                    ToolCall(
                        id=str(fc.get("id") or f"call_{idx}"),
                        name=str(fc["name"]),
                        arguments=dict(fc.get("args") or {}),
                        thought_signature=str(thought_sig) if thought_sig else None,
                    )
                )

        finish_reason = str(candidate.get("finishReason", "STOP"))
        if tool_calls:
            stop_reason = "tool_use"
        elif finish_reason == "MAX_TOKENS":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"

        return ToolTurn(
            text="".join(text_parts).strip(),
            tool_calls=tool_calls,
            stop_reason=stop_reason,
        )


class BYOGeminiPlaceholderProvider(AIProvider):
    """Startup placeholder when AI_PROVIDER=gemini runs in BYO-key mode without a server key."""

    def __init__(
        self,
        embedding_model: str = "gemini-embedding-001",
        chat_model: str = "gemini-2.5-flash",
        embedding_dim: int = 1024,
    ) -> None:
        self._embedding_model = embedding_model.removeprefix("models/")
        self._chat_model = chat_model.removeprefix("models/")
        self._embedding_dim = embedding_dim

    @property
    def provider_name(self) -> str:
        return f"gemini-byo:{self._chat_model}"

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        raise ValueError("Gemini API key is required. Provide X-Gemini-API-Key header.")

    def generate_answer(self, question: str, contexts: Sequence[dict[str, Any]]) -> str:
        raise ValueError("Gemini API key is required. Provide X-Gemini-API-Key header.")

    def generate_with_tools(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[ToolDefinition | dict[str, Any]],
        system_prompt: str = "",
    ) -> ToolTurn:
        raise ValueError("Gemini API key is required. Provide X-Gemini-API-Key header.")


def build_ai_provider(settings: Settings, secrets_cache: SecretsManagerCache) -> AIProvider:
    """Instantiate the configured AI provider from settings and secrets."""
    provider = settings.ai_provider.strip().lower()
    if provider == "bedrock":
        return BedrockProvider(
            region_name=settings.aws_region,
            embedding_model_id=settings.bedrock_embedding_model_id,
            chat_model_id=settings.bedrock_chat_model_id,
            embedding_dim=settings.embedding_dim,
        )
    if provider == "gemini":
        api_key = settings.resolve_gemini_api_key(secrets_cache)
        if not api_key and settings.allow_byo_gemini_key:
            return BYOGeminiPlaceholderProvider(
                embedding_model=settings.gemini_embedding_model,
                chat_model=settings.gemini_chat_model,
                embedding_dim=settings.embedding_dim,
            )
        return GeminiProvider(
            api_key=api_key,
            embedding_model=settings.gemini_embedding_model,
            chat_model=settings.gemini_chat_model,
            embedding_dim=settings.embedding_dim,
        )
    if provider == "local":
        return LocalDeterministicProvider(embedding_dim=settings.embedding_dim)
    raise ValueError(f"Unsupported AI_PROVIDER '{settings.ai_provider}'. Expected bedrock|gemini|local.")

"""Pluggable embedding and grounded LLM generation providers."""

from __future__ import annotations

import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from client_box_core.config import SecretsManagerCache, Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_RAG_SYSTEM_PROMPT = (
    "You are an enterprise AI assistant deployed inside a single-tenant private environment. "
    "Answer the user's question strictly using the provided document excerpts. "
    "Cite sources using [Source N]. If the answer is not in the excerpts, state that clearly."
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


class AIProvider(ABC):
    """Unified interface for generating embeddings and grounded RAG answers."""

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


class LocalDeterministicProvider(AIProvider):
    """Zero-egress deterministic embedding + extractive answer provider.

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

        return (
            "Based on the retrieved tenant documents:\n"
            + "\n".join(highlights)
        )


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
            resp.raise_for_status()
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
        return GeminiProvider(
            api_key=settings.resolve_gemini_api_key(secrets_cache),
            embedding_model=settings.gemini_embedding_model,
            chat_model=settings.gemini_chat_model,
            embedding_dim=settings.embedding_dim,
        )
    if provider == "local":
        return LocalDeterministicProvider(embedding_dim=settings.embedding_dim)
    raise ValueError(f"Unsupported AI_PROVIDER '{settings.ai_provider}'. Expected bedrock|gemini|local.")

"""Shared core library for the Client-in-a-Box Enterprise RAG pipeline."""

from client_box_core.config import SecretsManagerCache, Settings, get_settings
from client_box_core.db import (
    ChunkRecord,
    DocumentRecord,
    InMemoryVectorStore,
    PgVectorStore,
    SearchResult,
    VectorStore,
)
from client_box_core.embeddings import (
    AIProvider,
    BedrockProvider,
    GeminiProvider,
    LocalDeterministicProvider,
    build_ai_provider,
)

__all__ = [
    "AIProvider",
    "BedrockProvider",
    "ChunkRecord",
    "DocumentRecord",
    "GeminiProvider",
    "InMemoryVectorStore",
    "LocalDeterministicProvider",
    "PgVectorStore",
    "SearchResult",
    "SecretsManagerCache",
    "Settings",
    "VectorStore",
    "build_ai_provider",
    "get_settings",
]

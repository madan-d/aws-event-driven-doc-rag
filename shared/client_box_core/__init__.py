"""Shared core library for the BastionRAG Enterprise Agentic RAG pipeline."""

from client_box_core.agent import (
    AgentCitation,
    AgentRunResult,
    AgentStepTrace,
    AgentToolRegistry,
    get_agent_tool_definitions,
    run_agent_rag,
)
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
    AgentTurn,
    AIProvider,
    BedrockProvider,
    BYOGeminiPlaceholderProvider,
    GeminiProvider,
    LocalDeterministicProvider,
    ToolCall,
    ToolDefinition,
    ToolTurn,
    build_ai_provider,
)

__all__ = [
    "AIProvider",
    "AgentCitation",
    "AgentRunResult",
    "AgentStepTrace",
    "AgentToolRegistry",
    "AgentTurn",
    "BYOGeminiPlaceholderProvider",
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
    "ToolCall",
    "ToolDefinition",
    "ToolTurn",
    "VectorStore",
    "build_ai_provider",
    "get_agent_tool_definitions",
    "get_settings",
    "run_agent_rag",
]

"""Configuration and rotation-aware AWS Secrets Manager cache."""

from __future__ import annotations

import json
import logging
import threading
import time
from functools import lru_cache
from typing import Any
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class SecretsManagerCache:
    """Thread-safe TTL cache for AWS Secrets Manager JSON payloads.

    Supports explicit invalidation so database connection pools can refresh
    credentials immediately when AWS Secrets Manager rotates a password.
    """

    def __init__(self, region_name: str, ttl_seconds: int = 300, client: Any = None) -> None:
        self._region_name = region_name
        self._ttl_seconds = ttl_seconds
        self._client = client
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _get_client(self) -> Any:
        if self._client is None:
            import boto3

            self._client = boto3.client("secretsmanager", region_name=self._region_name)
        return self._client

    def get_secret_json(self, secret_id: str, force_refresh: bool = False) -> dict[str, Any]:
        """Return parsed JSON secret from cache or fetch from Secrets Manager."""
        if not secret_id:
            return {}

        now = time.monotonic()
        with self._lock:
            if not force_refresh and secret_id in self._cache:
                expires_at, payload = self._cache[secret_id]
                if now < expires_at:
                    return payload

            client = self._get_client()
            response = client.get_secret_value(SecretId=secret_id)
            raw = response.get("SecretString")
            if not raw:
                raise ValueError(f"Secret {secret_id} has no SecretString payload")
            payload = json.loads(raw)
            self._cache[secret_id] = (now + self._ttl_seconds, payload)
            logger.info("Loaded secret from AWS Secrets Manager", extra={"secret_id": secret_id})
            return payload

    def invalidate(self, secret_id: str | None = None) -> None:
        """Evict one or all cached secrets so the next read fetches rotated values."""
        with self._lock:
            if secret_id is None:
                self._cache.clear()
            else:
                self._cache.pop(secret_id, None)


class Settings(BaseSettings):
    """Runtime settings shared across the FastAPI query service and ingestion Lambda."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    environment: str = Field(default="local")
    tenant_id: str = Field(default="acme-corp")
    aws_region: str = Field(default="us-east-1")
    aws_endpoint_url: str | None = Field(default=None)

    # Database & Secrets Manager rotation
    database_url: str = Field(
        default="postgresql://rag_user:rag_local_pass@localhost:5432/rag_db"
    )
    db_secret_arn: str = Field(default="")
    db_host: str = Field(default="localhost")
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str = Field(default="rag_db")
    api_secret_arn: str = Field(default="")
    secret_refresh_ttl_seconds: int = Field(default=300, ge=10)
    db_pool_min_size: int = Field(default=2, ge=1)
    db_pool_max_size: int = Field(default=10, ge=1)

    # Storage & Vector Backend ('pgvector' | 'memory')
    s3_bucket_name: str = Field(default="client-box-raw-docs")
    s3_raw_prefix: str = Field(default="raw/")
    vector_store_backend: str = Field(default="pgvector")

    # AI Provider ('bedrock' | 'gemini' | 'local')
    ai_provider: str = Field(default="local")
    allow_byo_gemini_key: bool = Field(default=False)
    embedding_dim: int = Field(default=1024, ge=64, le=3072)
    bedrock_embedding_model_id: str = Field(default="amazon.titan-embed-text-v2:0")
    bedrock_chat_model_id: str = Field(default="anthropic.claude-3-5-sonnet-20241022-v2:0")
    gemini_api_key: str = Field(default="")
    gemini_embedding_model: str = Field(default="gemini-embedding-001")
    gemini_chat_model: str = Field(default="gemini-2.5-flash")

    # Chunking & Retrieval
    chunk_size: int = Field(default=900, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    default_top_k: int = Field(default=5, ge=1, le=25)
    min_similarity_score: float = Field(default=0.05, ge=0.0, le=1.0)
    agent_default_max_steps: int = Field(default=5, ge=1, le=8)

    # API Security, Subpath Hosting & Live Demo Safety
    api_key: str = Field(default="")
    require_api_key: bool = Field(default=False)
    app_base_path: str = Field(default="")
    cors_allow_origins: str = Field(default="")
    demo_seed_sample_docs: bool = Field(default=False)
    demo_rate_limit_rpm: int = Field(default=0, ge=0, le=10000)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    log_level: str = Field(default="INFO")

    def normalized_base_path(self) -> str:
        """Return normalized leading-slash base path (e.g. '/agentic-rag') or ''."""
        raw = self.app_base_path.strip().strip("/")
        return f"/{raw}" if raw else ""

    def parsed_cors_origins(self) -> list[str]:
        """Return configured CORS origins as a stripped list."""
        return [origin.strip() for origin in self.cors_allow_origins.split(",") if origin.strip()]

    def resolve_database_url(self, secrets_cache: SecretsManagerCache, force_refresh: bool = False) -> str:
        """Build PostgreSQL DSN from Secrets Manager if `db_secret_arn` is set."""
        if not self.db_secret_arn:
            return self.database_url

        secret = secrets_cache.get_secret_json(self.db_secret_arn, force_refresh=force_refresh)
        username = quote_plus(str(secret["username"]))
        password = quote_plus(str(secret["password"]))
        host = secret.get("host") or self.db_host
        port = int(secret.get("port", self.db_port))
        dbname = secret.get("dbname", self.db_name)
        sslmode = secret.get("sslmode", "require")
        return f"postgresql://{username}:{password}@{host}:{port}/{dbname}?sslmode={sslmode}"

    def resolve_api_keys(self, secrets_cache: SecretsManagerCache) -> set[str]:
        """Resolve valid API keys from Secrets Manager (supports active + rotated previous key)."""
        keys: set[str] = set()
        if self.api_key:
            keys.add(self.api_key)
        if self.api_secret_arn:
            secret = secrets_cache.get_secret_json(self.api_secret_arn)
            for field_name in ("api_key", "previous_api_key"):
                val = secret.get(field_name)
                if val:
                    keys.add(str(val))
        return keys

    def resolve_gemini_api_key(self, secrets_cache: SecretsManagerCache) -> str:
        """Resolve Gemini API key from Secrets Manager or environment setting."""
        if self.api_secret_arn:
            secret = secrets_cache.get_secret_json(self.api_secret_arn)
            if secret.get("gemini_api_key"):
                return str(secret["gemini_api_key"])
        return self.gemini_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached process-wide settings instance."""
    return Settings()

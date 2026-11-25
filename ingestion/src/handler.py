"""AWS Lambda handler for EventBridge S3 Object Created / Deleted events."""

from __future__ import annotations

import logging
import os
from typing import Any
from urllib.parse import unquote_plus

from client_box_core import (
    PgVectorStore,
    SecretsManagerCache,
    build_ai_provider,
    get_settings,
)
from client_box_core.documents import ingest_document_bytes

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("LOG_LEVEL", "INFO"))

_SUPPORTED_EXTENSIONS = (".pdf", ".csv", ".txt", ".md", ".json")

_s3_client: Any = None
_vector_store: PgVectorStore | None = None
_ai_provider: Any = None


def _get_runtime() -> tuple[Any, Any, PgVectorStore, Any]:
    global _s3_client, _vector_store, _ai_provider
    settings = get_settings()
    secrets_cache = SecretsManagerCache(
        region_name=settings.aws_region,
        ttl_seconds=settings.secret_refresh_ttl_seconds,
    )
    if _s3_client is None:
        import boto3

        _s3_client = boto3.client(
            "s3",
            region_name=settings.aws_region,
            endpoint_url=settings.aws_endpoint_url,
        )
    if _vector_store is None:
        _vector_store = PgVectorStore(settings=settings, secrets_cache=secrets_cache)
        _vector_store.ensure_schema()
    if _ai_provider is None:
        _ai_provider = build_ai_provider(settings, secrets_cache)
    return settings, _s3_client, _vector_store, _ai_provider


def parse_s3_event(event: dict[str, Any]) -> list[dict[str, str]]:
    """Normalize EventBridge S3 notifications, direct S3 events, or SQS-wrapped events."""
    records: list[dict[str, str]] = []

    # Case 1: EventBridge S3 event (`detail-type`: "Object Created" / "Object Deleted")
    if "detail" in event and isinstance(event["detail"], dict):
        detail = event["detail"]
        bucket = detail.get("bucket", {}).get("name")
        key = detail.get("object", {}).get("key")
        detail_type = event.get("detail-type", "Object Created")
        if bucket and key:
            action = "delete" if "Deleted" in detail_type else "upsert"
            records.append({"action": action, "bucket": bucket, "key": unquote_plus(key)})
        return records

    # Case 2: Standard S3/SQS Records array
    for rec in event.get("Records", []):
        if "s3" in rec:
            bucket = rec["s3"]["bucket"]["name"]
            key = unquote_plus(rec["s3"]["object"]["key"])
            event_name = rec.get("eventName", "ObjectCreated:Put")
            action = "delete" if "ObjectRemoved" in event_name else "upsert"
            records.append({"action": action, "bucket": bucket, "key": key})
        elif "body" in rec:
            import json

            nested = json.loads(rec["body"])
            records.extend(parse_s3_event(nested))

    return records


def process_s3_record(
    *,
    action: str,
    bucket: str,
    key: str,
    s3_client: Any,
    vector_store: Any,
    ai_provider: Any,
    tenant_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    """Process one normalized S3 object event."""
    if not key.lower().endswith(_SUPPORTED_EXTENSIONS):
        logger.info("Skipping unsupported file extension", extra={"s3_key": key})
        return {"s3_key": key, "status": "ignored_extension"}

    if action == "delete":
        deleted = vector_store.delete_document(tenant_id=tenant_id, s3_key=key)
        return {"s3_key": key, "status": "deleted" if deleted else "not_found"}

    obj = s3_client.get_object(Bucket=bucket, Key=key)
    raw_bytes: bytes = obj["Body"].read()
    result = ingest_document_bytes(
        data=raw_bytes,
        tenant_id=tenant_id,
        s3_bucket=bucket,
        s3_key=key,
        ai_provider=ai_provider,
        vector_store=vector_store,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        extra_metadata={"etag": obj.get("ETag", "").strip('"')},
    )
    return {"status": "ingested", **result}


def lambda_handler(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    """AWS Lambda entrypoint triggered by EventBridge S3 notifications."""
    records = parse_s3_event(event)
    if not records:
        logger.warning("Received event with no S3 records", extra={"event_keys": list(event.keys())})
        return {"processed": 0, "results": []}

    settings, s3_client, vector_store, ai_provider = _get_runtime()
    results: list[dict[str, Any]] = []
    for rec in records:
        res = process_s3_record(
            action=rec["action"],
            bucket=rec["bucket"],
            key=rec["key"],
            s3_client=s3_client,
            vector_store=vector_store,
            ai_provider=ai_provider,
            tenant_id=settings.tenant_id,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        results.append(res)
        logger.info("Processed S3 ingestion event", extra=res)

    return {"processed": len(results), "results": results}

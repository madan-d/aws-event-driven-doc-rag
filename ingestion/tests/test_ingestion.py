"""Tests for EventBridge/S3 ingestion event parsing and Lambda processing."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared"))
sys.path.insert(0, str(ROOT / "ingestion"))

from client_box_core import InMemoryVectorStore, LocalDeterministicProvider
from src.handler import parse_s3_event, process_s3_record


class _FakeS3Client:
    def __init__(self, objects: dict[tuple[str, str], bytes]) -> None:
        self._objects = objects

    def get_object(self, Bucket: str, Key: str) -> dict[str, object]:
        return {"Body": io.BytesIO(self._objects[(Bucket, Key)]), "ETag": '"abc123"'}


def test_parse_eventbridge_s3_created_and_deleted() -> None:
    created = {
        "source": "aws.s3",
        "detail-type": "Object Created",
        "detail": {
            "bucket": {"name": "acme-raw-docs"},
            "object": {"key": "raw/q4+security+report.pdf"},
        },
    }
    parsed = parse_s3_event(created)
    assert parsed == [{"action": "upsert", "bucket": "acme-raw-docs", "key": "raw/q4 security report.pdf"}]

    deleted = {
        "source": "aws.s3",
        "detail-type": "Object Deleted",
        "detail": {
            "bucket": {"name": "acme-raw-docs"},
            "object": {"key": "raw/old.csv"},
        },
    }
    assert parse_s3_event(deleted) == [{"action": "delete", "bucket": "acme-raw-docs", "key": "raw/old.csv"}]


def test_parse_sqs_wrapped_s3_event() -> None:
    inner = {
        "Records": [
            {
                "eventName": "ObjectCreated:Put",
                "s3": {
                    "bucket": {"name": "bkt"},
                    "object": {"key": "raw/policy.md"},
                },
            }
        ]
    }
    sqs_event = {"Records": [{"body": json.dumps(inner)}]}
    assert parse_s3_event(sqs_event) == [{"action": "upsert", "bucket": "bkt", "key": "raw/policy.md"}]


def test_process_s3_record_upsert_ignore_and_delete() -> None:
    s3 = _FakeS3Client(
        {
            ("bkt", "raw/guide.md"): b"Zero-egress VPC architecture routes Bedrock calls through PrivateLink.",
        }
    )
    store = InMemoryVectorStore()
    ai = LocalDeterministicProvider(embedding_dim=128)

    ignored = process_s3_record(
        action="upsert",
        bucket="bkt",
        key="raw/archive.zip",
        s3_client=s3,
        vector_store=store,
        ai_provider=ai,
        tenant_id="acme",
        chunk_size=500,
        chunk_overlap=50,
    )
    assert ignored["status"] == "ignored_extension"

    ingested = process_s3_record(
        action="upsert",
        bucket="bkt",
        key="raw/guide.md",
        s3_client=s3,
        vector_store=store,
        ai_provider=ai,
        tenant_id="acme",
        chunk_size=500,
        chunk_overlap=50,
    )
    assert ingested["status"] == "ingested"
    assert ingested["chunk_count"] == 1
    assert len(store.list_documents("acme")) == 1

    deleted = process_s3_record(
        action="delete",
        bucket="bkt",
        key="raw/guide.md",
        s3_client=s3,
        vector_store=store,
        ai_provider=ai,
        tenant_id="acme",
        chunk_size=500,
        chunk_overlap=50,
    )
    assert deleted["status"] == "deleted"
    assert len(store.list_documents("acme")) == 0

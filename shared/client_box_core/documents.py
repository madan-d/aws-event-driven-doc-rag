"""Document parsing, recursive chunking, and idempotent ingestion orchestration."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

from client_box_core.db import ChunkRecord, VectorStore
from client_box_core.embeddings import AIProvider

_WHITESPACE_RE = re.compile(r"[ \t]+")


def extract_text_from_bytes(data: bytes, source_key: str) -> tuple[str, str, dict[str, Any]]:
    """Extract normalized text and metadata from PDF, CSV, JSON, or plain-text bytes."""
    ext = Path(source_key).suffix.lower().lstrip(".")
    if not ext:
        ext = "txt"

    if ext == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages: list[str] = []
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(f"[Page {page_num}]\n{page_text}")
        return "\n\n".join(pages), "pdf", {"page_count": len(reader.pages)}

    if ext == "csv":
        decoded = data.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(decoded))
        rows: list[str] = []
        headers = list(reader.fieldnames or [])
        for row_num, row in enumerate(reader, start=1):
            pairs = [f"{k}: {v}" for k, v in row.items() if k is not None and v not in (None, "")]
            if pairs:
                rows.append(f"Row {row_num} | " + " | ".join(pairs))
        return "\n".join(rows), "csv", {"row_count": len(rows), "columns": headers}

    if ext == "json":
        decoded = data.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(decoded)
            return json.dumps(parsed, indent=2), "json", {}
        except json.JSONDecodeError:
            return decoded, "json", {"malformed_json": True}

    decoded = data.decode("utf-8", errors="replace")
    return decoded, ext, {}


def _split_segment(text: str, separators: tuple[str, ...], chunk_size: int) -> list[str]:
    if len(text) <= chunk_size or not separators:
        return [text]

    sep = separators[0]
    rest = separators[1:]
    parts = text.split(sep) if sep else list(text)

    segments: list[str] = []
    current = ""
    for part in parts:
        candidate = part if not current else f"{current}{sep}{part}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                segments.append(current)
            if len(part) > chunk_size:
                segments.extend(_split_segment(part, rest, chunk_size))
                current = ""
            else:
                current = part
    if current:
        segments.append(current)
    return segments


def chunk_text(text: str, chunk_size: int = 900, chunk_overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks preserving paragraph and sentence boundaries."""
    cleaned_lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in text.replace("\r\n", "\n").splitlines()]
    normalized = "\n".join(cleaned_lines).strip()
    if not normalized:
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    raw_segments = _split_segment(normalized, ("\n\n", "\n", ". ", " "), chunk_size)
    chunks: list[str] = []
    for idx, seg in enumerate(raw_segments):
        seg = seg.strip()
        if not seg:
            continue
        if idx > 0 and chunk_overlap > 0 and chunks:
            tail = chunks[-1][-chunk_overlap:].lstrip()
            combined = f"{tail} {seg}".strip()
            chunks.append(combined[: chunk_size + chunk_overlap])
        else:
            chunks.append(seg)
    return chunks


def ingest_document_bytes(
    *,
    data: bytes,
    tenant_id: str,
    s3_bucket: str,
    s3_key: str,
    ai_provider: AIProvider,
    vector_store: VectorStore,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse, chunk, embed, and idempotently store an enterprise document."""
    content_sha256 = hashlib.sha256(data).hexdigest()
    text, file_type, doc_meta = extract_text_from_bytes(data, s3_key)
    text_chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    if not text_chunks:
        doc_id, skipped = vector_store.upsert_document(
            tenant_id=tenant_id,
            s3_bucket=s3_bucket,
            s3_key=s3_key,
            content_sha256=content_sha256,
            file_type=file_type,
            chunks=[],
        )
        return {
            "document_id": doc_id,
            "s3_key": s3_key,
            "file_type": file_type,
            "chunk_count": 0,
            "skipped_unchanged": skipped,
        }

    embeddings = ai_provider.embed_texts(text_chunks)
    merged_meta = {**doc_meta, **(extra_metadata or {}), "file_type": file_type}

    chunk_records = [
        ChunkRecord(
            chunk_index=idx,
            content=chunk_content,
            embedding=embedding,
            token_count=max(1, len(chunk_content.split())),
            metadata={**merged_meta, "chunk_index": idx},
        )
        for idx, (chunk_content, embedding) in enumerate(zip(text_chunks, embeddings, strict=True))
    ]

    doc_id, skipped = vector_store.upsert_document(
        tenant_id=tenant_id,
        s3_bucket=s3_bucket,
        s3_key=s3_key,
        content_sha256=content_sha256,
        file_type=file_type,
        chunks=chunk_records,
    )
    return {
        "document_id": doc_id,
        "s3_key": s3_key,
        "file_type": file_type,
        "chunk_count": len(chunk_records),
        "skipped_unchanged": skipped,
    }

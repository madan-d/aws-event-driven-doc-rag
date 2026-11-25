"""LocalStack S3 -> EventBridge simulator for Docker Compose parity."""

from __future__ import annotations

import logging
import os
import time

import boto3
from botocore.exceptions import ClientError

from src.handler import lambda_handler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("local-ingest-watcher")


def ensure_bucket(s3: object, bucket: str) -> None:
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError:
        s3.create_bucket(Bucket=bucket)
        logger.info("Created local S3 bucket: %s", bucket)


def main() -> None:
    endpoint = os.getenv("AWS_ENDPOINT_URL", "http://localstack:4566")
    region = os.getenv("AWS_REGION", "us-east-1")
    bucket = os.getenv("S3_BUCKET_NAME", "client-box-raw-docs")
    prefix = os.getenv("S3_RAW_PREFIX", "raw/")
    poll_seconds = float(os.getenv("POLL_INTERVAL_SECONDS", "3"))

    s3 = boto3.client("s3", region_name=region, endpoint_url=endpoint)
    ensure_bucket(s3, bucket)

    seen_etags: dict[str, str] = {}
    logger.info("Watching s3://%s/%s via %s", bucket, prefix, endpoint)

    while True:
        try:
            resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
            current_keys: set[str] = set()
            for item in resp.get("Contents", []):
                key = item["Key"]
                etag = item.get("ETag", "")
                current_keys.add(key)
                if seen_etags.get(key) != etag:
                    event = {
                        "version": "0",
                        "source": "aws.s3",
                        "detail-type": "Object Created",
                        "detail": {
                            "bucket": {"name": bucket},
                            "object": {"key": key, "etag": etag.strip('"')},
                        },
                    }
                    result = lambda_handler(event, None)
                    logger.info("Ingested %s -> %s", key, result)
                    seen_etags[key] = etag

            for removed_key in set(seen_etags.keys()) - current_keys:
                event = {
                    "version": "0",
                    "source": "aws.s3",
                    "detail-type": "Object Deleted",
                    "detail": {
                        "bucket": {"name": bucket},
                        "object": {"key": removed_key},
                    },
                }
                lambda_handler(event, None)
                seen_etags.pop(removed_key, None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Watcher poll error: %s", exc)

        time.sleep(poll_seconds)


if __name__ == "__main__":
    main()

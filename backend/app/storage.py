"""Uploaded PDF storage: local volume in dev, S3 in AWS (with per-job temp files)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from uuid import uuid4

from app.config import settings

TEMP_UPLOAD_DIR = Path("/tmp/crag-uploads")


async def save_object(key: str, data: bytes) -> str:
    if settings.storage_backend == "s3":
        import boto3

        def _put() -> None:
            boto3.client("s3", region_name=settings.aws_region).put_object(
                Bucket=settings.s3_bucket, Key=key, Body=data
            )

        await asyncio.to_thread(_put)
        return key

    root = Path(settings.local_upload_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / Path(key).name
    await asyncio.to_thread(path.write_bytes, data)
    return str(path)


def local_path(storage_key: str) -> str:
    """Return a filesystem path to the PDF; S3 objects are downloaded to unique temp files."""
    if settings.storage_backend == "s3":
        import boto3

        TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        target = TEMP_UPLOAD_DIR / f"{uuid4().hex}.pdf"
        boto3.client("s3", region_name=settings.aws_region).download_file(
            settings.s3_bucket, storage_key, str(target)
        )
        return str(target)
    return storage_key


def cleanup_local_path(path: str) -> None:
    """Delete a downloaded S3 temp file; leave the persistent local upload alone."""
    if settings.storage_backend != "s3":
        return
    try:
        candidate = Path(path).resolve()
    except OSError:
        return
    if candidate.parent != TEMP_UPLOAD_DIR.resolve() or not candidate.name.endswith(".pdf"):
        return
    try:
        os.remove(candidate)
    except OSError:
        pass


async def delete_object(storage_key: str) -> None:
    if settings.storage_backend == "s3":
        import boto3

        await asyncio.to_thread(
            lambda: boto3.client("s3", region_name=settings.aws_region).delete_object(
                Bucket=settings.s3_bucket, Key=storage_key
            )
        )
        return
    try:
        os.remove(storage_key)
    except OSError:
        pass

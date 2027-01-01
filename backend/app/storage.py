"""Uploaded file storage: local volume in dev, S3 in AWS (with per-job temp files)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from uuid import uuid4

from app.config import settings

TEMP_UPLOAD_DIR = Path("/tmp/crag-uploads")


def _local_root() -> Path:
    root = Path(settings.local_upload_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _local_path_for_key(key: str) -> Path:
    """Map a storage key to a local filesystem path (supports nested keys like images/...)."""
    root = _local_root()
    # Preserve relative key structure but never allow path traversal outside the root.
    candidate = (root / key).resolve()
    if root.resolve() not in candidate.parents and candidate != root.resolve():
        candidate = (root / Path(key).name).resolve()
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


async def save_object(key: str, data: bytes, content_type: str | None = None) -> str:
    if settings.storage_backend == "s3":
        import boto3

        def _put() -> None:
            params = {"Bucket": settings.s3_bucket, "Key": key, "Body": data}
            if content_type:
                params["ContentType"] = content_type
            boto3.client("s3", region_name=settings.aws_region).put_object(**params)

        await asyncio.to_thread(_put)
        return key

    path = _local_path_for_key(key)
    await asyncio.to_thread(path.write_bytes, data)
    return str(path)


def read_object(storage_key: str) -> bytes:
    """Read an object (S3 or local). Used for serving extracted images."""
    if settings.storage_backend == "s3":
        import boto3

        resp = boto3.client("s3", region_name=settings.aws_region).get_object(
            Bucket=settings.s3_bucket, Key=storage_key
        )
        return resp["Body"].read()
    with open(storage_key, "rb") as f:
        return f.read()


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


async def delete_objects(storage_keys: list[str]) -> None:
    for key in storage_keys:
        if not key:
            continue
        await delete_object(key)


def delete_objects_sync(storage_keys: list[str]) -> None:
    """Synchronous bulk delete (used by worker thread code)."""
    if not storage_keys:
        return
    if settings.storage_backend == "s3":
        import boto3

        client = boto3.client("s3", region_name=settings.aws_region)
        # S3 DeleteObjects supports up to 1000 keys per request.
        chunk: list[str] = [k for k in storage_keys if k]
        for i in range(0, len(chunk), 1000):
            batch = chunk[i : i + 1000]
            client.delete_objects(
                Bucket=settings.s3_bucket,
                Delete={"Objects": [{"Key": k} for k in batch], "Quiet": True},
            )
        return
    for key in storage_keys:
        if not key:
            continue
        try:
            os.remove(key)
        except OSError:
            pass

"""Uploaded PDF storage: local volume in dev, S3 in AWS."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from app.config import settings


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
    if settings.storage_backend == "s3":
        import boto3

        root = Path("/tmp/crag-uploads")
        root.mkdir(parents=True, exist_ok=True)
        target = root / Path(storage_key).name
        boto3.client("s3", region_name=settings.aws_region).download_file(
            settings.s3_bucket, storage_key, str(target)
        )
        return str(target)
    return storage_key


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

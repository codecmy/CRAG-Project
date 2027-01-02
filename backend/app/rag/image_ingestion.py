"""Extract images from uploaded PDFs and persist them for semantic (CLIP) search."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from uuid import uuid4

from PIL import Image
from pypdf import PdfReader

from app.config import settings
from app.rag.image_vectorstore import add_image_embeddings, delete_document_images
from app.storage import delete_objects_sync, save_object

logger = logging.getLogger("crag.image_ingestion")

# Pillow can raise DecompressionBombWarning/Error for very large images.
Image.MAX_IMAGE_PIXELS = 40_000_000


def _content_type(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    if ext == ".png":
        return "image/png"
    return "image/png"


def _normalize_image(img: Image.Image) -> Image.Image:
    # Normalize to a CLIP-friendly RGB image while keeping alpha flattened.
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[-1])
        return bg.convert("RGB")
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def ingest_pdf_images(
    owner_id: str,
    document_id: str,
    file_path: str | Path,
    filename: str,
    *,
    book_id: str | None = None,
    version_number: int | None = None,
    version_label: str | None = None,
    book_title: str | None = None,
) -> int:
    """Extract embedded images from a PDF, store them, and index CLIP vectors.

    This runs as part of the async ingestion worker (separate from text chunking).
    It is best-effort per image but bounded by strict per-document limits.
    """
    # Idempotent retry: remove any previously indexed images for this document.
    old_keys = delete_document_images(owner_id, document_id)
    if old_keys:
        delete_objects_sync(old_keys)

    reader = PdfReader(str(file_path))
    candidates: list[dict] = []

    for page_index, page in enumerate(reader.pages, start=1):
        page_images = getattr(page, "images", None)
        if not page_images:
            continue
        for image_obj in page_images:
            if len(candidates) >= settings.max_images_per_document:
                break
            try:
                raw = image_obj.data
            except Exception:
                continue
            if not raw or len(raw) > settings.max_image_bytes:
                continue
            try:
                with Image.open(io.BytesIO(raw)) as img:
                    img.load()
                    width, height = img.size
                    if width * height < settings.min_image_pixels:
                        continue
                    norm = _normalize_image(img)
            except Exception:
                # Some embedded formats (e.g. jpx/ccitt) may not be decodable here; skip safely.
                continue

            # Re-encode to PNG for consistent storage/serving.
            buf = io.BytesIO()
            norm.save(buf, format="PNG", optimize=True)
            data = buf.getvalue()
            if not data or len(data) > settings.max_image_bytes:
                continue

            image_id = str(uuid4())
            image_name = f"p{page_index}-{image_id}.png"
            storage_key = save_object_sync(
                f"{owner_id}/images/{document_id}/{image_name}", data
            )
            candidates.append(
                {
                    "image_id": image_id,
                    "filename": filename,
                    "storage_key": storage_key,
                    "content_type": "image/png",
                    "page_number": page_index,
                    "width": width,
                    "height": height,
                    "size_bytes": len(data),
                    "image": norm,
                    "book_id": book_id,
                    "version_number": version_number,
                    "version_label": version_label or (f"v{version_number}" if version_number else None),
                    "book_title": book_title,
                }
            )
        if len(candidates) >= settings.max_images_per_document:
            logger.info(
                "Image extraction cap reached for document %s (%d images)",
                document_id,
                settings.max_images_per_document,
            )
            break

    if not candidates:
        return 0

    # Store assets + CLIP embeddings; on failure, clean up stored image objects.
    try:
        count = add_image_embeddings(owner_id=owner_id, document_id=document_id, rows=candidates)
    except Exception:
        delete_objects_sync([c["storage_key"] for c in candidates])
        # also remove any partial DB rows
        try:
            delete_document_images(owner_id, document_id)
        except Exception:
            pass
        raise
    finally:
        # free PIL images
        for c in candidates:
            try:
                c["image"].close()
            except Exception:
                pass

    logger.info("Indexed %d images for document %s", count, document_id)
    return count


def save_object_sync(key: str, data: bytes) -> str:
    """Synchronous object write (worker runs this inside a thread)."""
    if settings.storage_backend == "s3":
        import boto3

        boto3.client("s3", region_name=settings.aws_region).put_object(
            Bucket=settings.s3_bucket, Key=key, Body=data, ContentType=_content_type(key)
        )
        return key

    root = Path(settings.local_upload_dir)
    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)

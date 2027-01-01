FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/models/huggingface \
    FASTEMBED_CACHE_PATH=/opt/models/fastembed

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake local embedding models into the image so ECS cold starts never download weights.
# BGE is small and required for core text RAG, so always bake it.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"
# CLIP models for semantic image search over images extracted from PDFs.
# Set BAKE_IMAGE_MODELS=0 for faster local dev builds (models download on first use).
ARG BAKE_IMAGE_MODELS=1
RUN if [ "$BAKE_IMAGE_MODELS" = "1" ]; then \
      python -c "from fastembed import TextEmbedding, ImageEmbedding; TextEmbedding('Qdrant/clip-ViT-B-32-text'); ImageEmbedding('Qdrant/clip-ViT-B-32-vision')"; \
    else \
      echo "Skipping CLIP image-model bake (BAKE_IMAGE_MODELS=$BAKE_IMAGE_MODELS); will download on first use"; \
    fi

COPY alembic.ini ./alembic.ini
COPY migrations ./migrations
COPY app ./app

RUN useradd --create-home --uid 10001 crag && \
    mkdir -p /data/uploads /opt/models && \
    chown -R crag:crag /app /data /opt/models
USER crag

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

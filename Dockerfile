FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache \
    ROUTER_ALLOW_MODEL_DOWNLOAD=false

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY intent_router ./intent_router
COPY scripts/download_models.py ./scripts/download_models.py

ARG PRELOAD_MODEL=true
RUN if [ "$PRELOAD_MODEL" = "true" ]; then python scripts/download_models.py; fi

RUN useradd --create-home --shell /bin/sh appuser \
    && mkdir -p /app/.cache/embeddings \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "intent_router.main:app", "--host", "0.0.0.0", "--port", "8000"]

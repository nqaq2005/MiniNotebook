FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    DATA_DIR=/app/data

RUN groupadd -g 1000 appgroup && \
    useradd -u 1000 -g appgroup -s /bin/sh -m appuser

WORKDIR /app

# Cài phụ thuộc trước để tận dụng Docker layer cache
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy mã nguồn và Web UI (README.md & LICENSE cần cho metadata pyproject.toml)
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY web ./web

# Cài editable để __file__ nằm dưới /app/src (PROJECT_ROOT=/app, DEFAULT_WEB_DIR=/app/web)
RUN pip install --no-cache-dir --no-deps -e .

RUN mkdir -p /app/data && \
    chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)" || exit 1

CMD ["uvicorn", "mininotebook.api.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

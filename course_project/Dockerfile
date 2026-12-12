# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1: Build React 19 + TypeScript + Vite SPA (web/dist)
# ==============================================================================
FROM node:20-alpine AS web-builder

WORKDIR /build/web

COPY web/package.json web/package-lock.json ./
RUN npm ci

COPY web/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Minimal Python 3.12 Runtime (ENGINE=onnx torch-free | ENGINE=pytorch)
# ==============================================================================
FROM python:3.12-slim AS runtime

ARG ENGINE=onnx

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OBSERVATORY_ENGINE=${ENGINE} \
    OBSERVATORY_MAX_CACHED_SESSIONS=2

WORKDIR /app

COPY requirements-runtime.txt ./

RUN if [ "${ENGINE}" = "pytorch" ]; then \
        pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0,<3.0.0" && \
        pip install --no-cache-dir -r requirements-runtime.txt; \
    elif [ "${ENGINE}" = "onnx" ]; then \
        pip install --no-cache-dir -r requirements-runtime.txt; \
    else \
        echo "Unsupported ENGINE=${ENGINE}. Expected 'onnx' or 'pytorch'." >&2; \
        exit 1; \
    fi

# Copy strict Stage-2 dependency closure (no checkpoints, no ONNX binaries, no data/)
COPY src/ ./src/
COPY configs/ ./configs/
COPY training_loop.py train_baseline.py utils_metrics.py ./
COPY docs/reports/WP04_Summary_261123_2140.md ./docs/reports/WP04_Summary_261123_2140.md
COPY outputs/reports/ ./outputs/reports/
COPY outputs/ablation/ ./outputs/ablation/
COPY --from=web-builder /build/web/dist ./web/dist

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/api/health', timeout=3).status == 200 else 1)"]

CMD ["uvicorn", "src.app.api:app", "--host", "0.0.0.0", "--port", "8501", "--workers", "1", "--limit-concurrency", "16", "--timeout-keep-alive", "5"]

# ==============================================================================
# Dockerfile — Dự án Dự báo PM2.5 Bắc Kinh (DL-PM25-BJ / BPM25_T0503)
# Build: docker build -t dl-pm25-bj:latest .
# Run:   docker run --rm -p 8501:8501 --env-file .env dl-pm25-bj:latest
# ==============================================================================
FROM python:3.12-slim

ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    PORT=8501 \
    MPLBACKEND=Agg \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    AUTO_DVC_PULL=true \
    DVC_PULL_ALL=false

WORKDIR /app

# Cài đặt thư viện hệ thống tối thiểu (git cho DVC/MLflow, curl cho healthcheck, libgomp1 cho PyTorch/SHAP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Cài đặt thư viện Python trước để tận dụng Docker layer cache
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install --extra-index-url "${TORCH_INDEX_URL}" -r /app/requirements.txt

# Sao chép mã nguồn & metadata DVC (dữ liệu nặng & secret đã bị loại bỏ bởi .dockerignore)
COPY . /app

# Đảm bảo định dạng LF & quyền thực thi cho entrypoint (tránh lỗi CRLF khi build từ Windows)
RUN sed -i 's/\r$//' /app/scripts/docker_entrypoint.sh && \
    chmod +x /app/scripts/docker_entrypoint.sh && \
    useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT}/_stcore/health" || exit 1

ENTRYPOINT ["/app/scripts/docker_entrypoint.sh"]

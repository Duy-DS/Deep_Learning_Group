#!/usr/bin/env bash
# ==============================================================================
# Docker Entrypoint cho dự án DL-PM25-BJ (BPM25_T0503)
# - Tự động nạp cấu hình DagsHub DVC lúc runtime từ biến môi trường (không lưu
#   secret trong Docker image).
# - Tự động kéo StandardScaler + Champion checkpoint nếu bật AUTO_DVC_PULL=true.
# - Khởi chạy FastAPI Observatory Server (WP05) hoặc thực thi lệnh tùy biến được truyền.
# ==============================================================================
set -euo pipefail

APP_PORT="${PORT:-8501}"
AUTO_PULL="${AUTO_DVC_PULL:-true}"
DVC_PULL_ALL="${DVC_PULL_ALL:-false}"

if [[ -n "${DAGSHUB_OWNER:-}" && -n "${DAGSHUB_REPO:-}" && ( -n "${DAGSHUB_USER_TOKEN:-}" || -n "${DAGSHUB_TOKEN:-}" ) ]]; then
    echo "[ENTRYPOINT] Phát hiện thông tin xác thực DagsHub -> Cấu hình DVC S3 remote..."
    python -c "from pathlib import Path; from src.mlops.config import MLOpsConfig; from src.mlops.dvc_setup import DagsHubDVCConfigurator; cfg = MLOpsConfig.from_yaml_and_env('configs/default.yaml'); DagsHubDVCConfigurator(cfg, Path('.')).apply()" || echo "[WARN] Cấu hình DVC remote chưa hoàn tất, tiếp tục ở chế độ local."

    if [[ "${AUTO_PULL}" == "true" ]]; then
        if [[ "${DVC_PULL_ALL}" == "true" ]]; then
            echo "[ENTRYPOINT] Đang kéo toàn bộ dữ liệu & checkpoint từ DagsHub S3 (dvc pull)..."
            dvc pull || echo "[WARN] dvc pull thất bại, ứng dụng sẽ fallback sang ArtifactResolver."
        else
            echo "[ENTRYPOINT] Đang kéo scaler + checkpoint Champion từ DagsHub S3..."
            TARGETS=$(python - <<'PY'
import json
from pathlib import Path

targets = ["outputs/checkpoints/global/scaler_12stations_multivariate.joblib"]
reg_path = Path("outputs/reports/champion_registry.json")
if reg_path.exists():
    try:
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        for key in ("multivariate_H24", "multivariate_H48", "multivariate_H96", "multivariate_H192"):
            entry = reg.get(key) or {}
            ckpt = entry.get("checkpoint_path")
            if ckpt:
                targets.append(str(ckpt).replace("\\", "/"))
    except Exception:
        pass
print(" ".join(dict.fromkeys(targets)))
PY
)
            if [[ -n "${TARGETS}" ]]; then
                # shellcheck disable=SC2086
                dvc pull ${TARGETS} || echo "[WARN] Không kéo được một phần artifact qua DVC; ArtifactResolver sẽ tự fallback."
            fi
        fi
    fi
else
    echo "[ENTRYPOINT] Không có biến môi trường DAGSHUB_USER_TOKEN -> Chạy ở chế độ local/offline."
fi

# Nếu người dùng truyền lệnh tùy chỉnh (vd: pytest, sync_dagshub.py, shap_explainer), thực thi trực tiếp
if [[ $# -gt 0 ]]; then
    exec "$@"
fi

# Mặc định: chạy FastAPI Observatory Server (WP05)
if python -c "import src.app.api"; then
    echo "[ENTRYPOINT] Khởi chạy FastAPI Observatory Server tại http://0.0.0.0:${APP_PORT}"
    exec uvicorn src.app.api:app --host 0.0.0.0 --port "${APP_PORT}" --workers 1 --limit-concurrency 16 --timeout-keep-alive 5
else
    echo "[ENTRYPOINT] CẢNH BÁO: Không thể import src.app.api (WP05 FastAPI backend chưa sẵn sàng)."
    echo "[ENTRYPOINT] Bạn có thể chạy CLI trực tiếp, ví dụ:"
    echo "    docker run --rm --env-file .env dl-pm25-bj pytest -v"
    echo "    docker run --rm --env-file .env dl-pm25-bj python scripts/sync_dagshub.py --dry-run"
    exit 0
fi

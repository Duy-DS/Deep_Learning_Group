#!/usr/bin/env bash
# ==============================================================================
# Kịch bản triển khai Beijing PM2.5 Atmospheric Observatory lên Live VPS Ubuntu
# (Đóng gói Torch-Free ONNX Runtime, systemd cgroup giới hạn RAM, Nginx + Certbot)
# ==============================================================================
# Ranh giới bảo vệ:
# - Tuyệt đối KHÔNG đụng chạm `cpa.joiboi.app` (:8317) hay `monitor.joiboi.app` (:8090).
# - Tuyệt đối KHÔNG cài đặt Docker hay Node.js lên VPS 837 MiB RAM.
# - Chỉ cài đặt `requirements-runtime.txt` (0% torch) vào Python 3.12 `.venv`.
#
# Rollback tức thời khi cần:
#   sudo rm -f /etc/nginx/sites-enabled/pm25 && sudo nginx -t && \
#   sudo systemctl reload nginx && sudo systemctl disable --now pm25-observatory
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COURSE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

VPS_HOST="${VPS_HOST:-azureuser@20.48.29.172}"
SSH_KEY="${SSH_KEY:-}"
DOMAIN="${DOMAIN:-pm25.joiboi.app}"
EXPECTED_IP="${EXPECTED_IP:-}"
REMOTE_DIR="${REMOTE_DIR:-/opt/beijing-pm25-observatory}"
SERVICE_NAME="${SERVICE_NAME:-pm25-observatory}"
FORCE_NGINX_CONF=0
SKIP_CERTBOT=0
REBUILD_WEB=0

usage() {
  cat <<EOF
Cách dùng: $(basename "$0") [tùy chọn]
  --host USER@IP          Địa chỉ SSH tới VPS (mặc định: ${VPS_HOST})
  --ssh-key PATH          Đường dẫn khóa riêng SSH (.pem)
  --domain DOMAIN         Tên miền đích (mặc định: ${DOMAIN})
  --expected-ip IP        IPv4 VPS kỳ vọng để kiểm tra DNS trước Certbot (mặc định suy từ --host)
  --remote-dir PATH       Thư mục cài đặt trên VPS (mặc định: ${REMOTE_DIR})
  --force-nginx-conf      Ghi đè /etc/nginx/sites-available/pm25 ngay cả khi đã có SSL Certbot
  --skip-certbot          Bỏ qua bước cấp/kiểm tra chứng chỉ TLS Certbot
  --rebuild-web           Chạy npm run build trong web/ trước khi đóng gói
  -h, --help              Hiển thị hướng dẫn
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      if [[ $# -lt 2 ]]; then
        echo "[LỖI] Thiếu giá trị cho tham số $1" >&2
        usage >&2
        exit 1
      fi
      VPS_HOST="$2"
      shift 2
      ;;
    --ssh-key)
      if [[ $# -lt 2 ]]; then
        echo "[LỖI] Thiếu giá trị cho tham số $1" >&2
        usage >&2
        exit 1
      fi
      SSH_KEY="$2"
      shift 2
      ;;
    --domain)
      if [[ $# -lt 2 ]]; then
        echo "[LỖI] Thiếu giá trị cho tham số $1" >&2
        usage >&2
        exit 1
      fi
      DOMAIN="$2"
      shift 2
      ;;
    --expected-ip)
      if [[ $# -lt 2 ]]; then
        echo "[LỖI] Thiếu giá trị cho tham số $1" >&2
        usage >&2
        exit 1
      fi
      EXPECTED_IP="$2"
      shift 2
      ;;
    --remote-dir)
      if [[ $# -lt 2 ]]; then
        echo "[LỖI] Thiếu giá trị cho tham số $1" >&2
        usage >&2
        exit 1
      fi
      REMOTE_DIR="$2"
      shift 2
      ;;
    --force-nginx-conf)
      FORCE_NGINX_CONF=1
      shift
      ;;
    --skip-certbot)
      SKIP_CERTBOT=1
      shift
      ;;
    --rebuild-web)
      REBUILD_WEB=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[LỖI] Tham số không hợp lệ: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

PYTHON_LOCAL="python3"
if ! command -v "${PYTHON_LOCAL}" >/dev/null 2>&1; then
  PYTHON_LOCAL="python"
fi

COURSE_DIR_PY="${COURSE_DIR}"
if command -v cygpath >/dev/null 2>&1; then
  COURSE_DIR_PY="$(cygpath -m "${COURSE_DIR}")"
fi

if [[ "${REBUILD_WEB}" -eq 1 ]]; then
  echo "[1/7] Đang build lại frontend React (web/dist/)..."
  (cd "${COURSE_DIR}/web" && npm run build)
else
  echo "[1/7] Kiểm tra tài sản đầu vào và cổng phát hành Informer..."
fi

EXPECTED_SERVABLE_COUNT="$("${PYTHON_LOCAL}" "${COURSE_DIR_PY}/scripts/deploy_checks.py" check-manifest --manifest "${COURSE_DIR_PY}/outputs/onnx/onnx_manifest.json")"
if [[ -z "${EXPECTED_IP}" ]]; then
  EXPECTED_IP="$("${PYTHON_LOCAL}" - "${VPS_HOST}" "${COURSE_DIR_PY}/scripts" <<'PY'
import sys
sys.path.insert(0, sys.argv[2])
from deploy_checks import DeployReadinessValidator
ip = DeployReadinessValidator.extract_ipv4_from_ssh_host(sys.argv[1])
print(ip or "")
PY
)"
fi

"${PYTHON_LOCAL}" - "${COURSE_DIR_PY}" "${EXPECTED_SERVABLE_COUNT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected_count = int(sys.argv[2])
manifest_path = root / "outputs" / "onnx" / "onnx_manifest.json"
if not manifest_path.is_file():
    raise SystemExit(f"[LỖI] Thiếu onnx_manifest.json tại: {manifest_path}")

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
gate = manifest.get("release_gate_summary", {})
if gate.get("passed") is not True or manifest.get("informer_release_blocked") is True:
    raise SystemExit(
        "[LỖI] Cổng phát hành Informer/ONNX chưa đạt "
        f"(passed={gate.get('passed')}, blocked={manifest.get('informer_release_blocked')})."
    )

onnx_files = list((root / "outputs" / "onnx").glob("*.onnx"))
if len(onnx_files) != expected_count:
    raise SystemExit(f"[LỖI] Kỳ vọng {expected_count} tệp .onnx nhưng thấy {len(onnx_files)} tệp.")

required_paths = [
    root / "web" / "dist" / "index.html",
    root / "src" / "app" / "api.py",
    root / "scripts" / "deploy_checks.py",
    root / "configs" / "default.yaml",
    root / "configs" / "stations_wgs84.json",
    root / "docs" / "reports" / "WP04_Summary_261123_2140.md",
    root / "requirements-runtime.txt",
    root / "deploy" / "nginx-pm25.conf",
    root / "deploy" / "pm25-observatory.service",
    root / "outputs" / "web_cache" / "telemetry_test.parquet",
    root / "outputs" / "web_cache" / "smog_episodes.json",
    root / "outputs" / "web_cache" / "imputation_stats_wp01.json",
    root / "outputs" / "web_cache" / "xai_interactive.json",
    root / "data" / "preprocess" / "standard_scaler.pkl",
    root / "outputs" / "checkpoints" / "global" / "scaler_12stations_multivariate.joblib",
    root / "outputs" / "checkpoints" / "global" / "scaler_12stations_univariate.joblib",
    root / "data" / "raw" / "PRSA_Data_Dongsi_20130301-20170228.csv",
]
for req in required_paths:
    if not req.exists():
        raise SystemExit(f"[LỖI] Thiếu tệp bắt buộc trước khi deploy: {req}")

print(
    f"[OK] Manifest verified: {len(onnx_files)} ONNX models (expected={expected_count}), "
    f"adapter={manifest.get('selected_informer_adapter')}, "
    f"informer_release_blocked={manifest.get('informer_release_blocked')}"
)
PY

STAGING_DIR="$(mktemp -d)"
BUNDLE_PATH="${STAGING_DIR}/pm25_vps_bundle.tar.gz"
STAGE_ROOT="${STAGING_DIR}/bundle"
cleanup() {
  rm -rf "${STAGING_DIR}"
}
trap cleanup EXIT

echo "[2/7] Đóng gói bundle triển khai gọn nhẹ (0% checkpoints .pt, 0% data/train)..."
mkdir -p \
  "${STAGE_ROOT}/src" \
  "${STAGE_ROOT}/configs" \
  "${STAGE_ROOT}/docs/reports" \
  "${STAGE_ROOT}/outputs/reports" \
  "${STAGE_ROOT}/outputs/ablation" \
  "${STAGE_ROOT}/web_dist" \
  "${STAGE_ROOT}/assets/onnx" \
  "${STAGE_ROOT}/assets/web_cache" \
  "${STAGE_ROOT}/assets/scalers" \
  "${STAGE_ROOT}/assets/samples" \
  "${STAGE_ROOT}/deploy_meta"

# Tạo src/__init__.py rỗng để gói src.app luôn hợp lệ trên mọi cấu hình Python
: > "${STAGE_ROOT}/src/__init__.py"
cp -R "${COURSE_DIR}/src/app" "${STAGE_ROOT}/src/"
find "${STAGE_ROOT}/src" -type d -name "__pycache__" -prune -exec rm -rf {} +
find "${STAGE_ROOT}/src" -type f -name "*.py[cod]" -delete

cp "${COURSE_DIR}/configs/default.yaml" "${STAGE_ROOT}/configs/"
cp "${COURSE_DIR}/configs/stations_wgs84.json" "${STAGE_ROOT}/configs/"
cp "${COURSE_DIR}/docs/reports/WP04_Summary_261123_2140.md" "${STAGE_ROOT}/docs/reports/"
cp -R "${COURSE_DIR}/outputs/reports/." "${STAGE_ROOT}/outputs/reports/"
cp -R "${COURSE_DIR}/outputs/ablation/." "${STAGE_ROOT}/outputs/ablation/"
cp "${COURSE_DIR}/requirements-runtime.txt" "${STAGE_ROOT}/requirements-runtime.txt"
cp -R "${COURSE_DIR}/web/dist/." "${STAGE_ROOT}/web_dist/"

cp "${COURSE_DIR}/outputs/onnx/"*.onnx "${STAGE_ROOT}/assets/onnx/"
cp "${COURSE_DIR}/outputs/onnx/onnx_manifest.json" "${STAGE_ROOT}/assets/onnx/"
cp "${COURSE_DIR}/outputs/web_cache/telemetry_test.parquet" "${STAGE_ROOT}/assets/web_cache/"
cp "${COURSE_DIR}/outputs/web_cache/smog_episodes.json" "${STAGE_ROOT}/assets/web_cache/"
cp "${COURSE_DIR}/outputs/web_cache/imputation_stats_wp01.json" "${STAGE_ROOT}/assets/web_cache/"
cp "${COURSE_DIR}/outputs/web_cache/xai_interactive.json" "${STAGE_ROOT}/assets/web_cache/"

cp "${COURSE_DIR}/data/preprocess/standard_scaler.pkl" "${STAGE_ROOT}/assets/scalers/"
cp "${COURSE_DIR}/outputs/checkpoints/global/scaler_12stations_multivariate.joblib" "${STAGE_ROOT}/assets/scalers/"
cp "${COURSE_DIR}/outputs/checkpoints/global/scaler_12stations_univariate.joblib" "${STAGE_ROOT}/assets/scalers/"
cp "${COURSE_DIR}/data/raw/PRSA_Data_Dongsi_20130301-20170228.csv" "${STAGE_ROOT}/assets/samples/"

# Bảo đảm chuẩn kết thúc dòng LF cho cấu hình Linux (Nginx, systemd & deploy_checks)
tr -d '\r' < "${COURSE_DIR}/deploy/nginx-pm25.conf" > "${STAGE_ROOT}/deploy_meta/nginx-pm25.conf"
tr -d '\r' < "${COURSE_DIR}/deploy/pm25-observatory.service" > "${STAGE_ROOT}/deploy_meta/pm25-observatory.service"
tr -d '\r' < "${COURSE_DIR}/scripts/deploy_checks.py" > "${STAGE_ROOT}/deploy_meta/deploy_checks.py"

tar -C "${STAGE_ROOT}" -czf "${BUNDLE_PATH}" .
BUNDLE_SIZE_MB="$(du -m "${BUNDLE_PATH}" | awk '{print $1}')"
echo "[OK] Đã tạo bundle nén: ${BUNDLE_SIZE_MB} MiB"

SSH_OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new)
if [[ -n "${SSH_KEY}" ]]; then
  SSH_OPTS+=(-i "${SSH_KEY}")
fi

echo "[3/7] Tải bundle lên ${VPS_HOST}:/tmp/pm25_vps_bundle.tar.gz..."
scp "${SSH_OPTS[@]}" "${BUNDLE_PATH}" "${VPS_HOST}:/tmp/pm25_vps_bundle.tar.gz"

echo "[4/7] Giải nén vào ${REMOTE_DIR}, khởi tạo Python 3.12 .venv torch-free & bật systemd..."
ssh "${SSH_OPTS[@]}" "${VPS_HOST}" \
  "sudo bash -s -- '${REMOTE_DIR}' '${SERVICE_NAME}' '${DOMAIN}' '${FORCE_NGINX_CONF}' '${SKIP_CERTBOT}' '${EXPECTED_SERVABLE_COUNT}' '${EXPECTED_IP}'" <<'REMOTE_SCRIPT'
set -euo pipefail

REMOTE_DIR="$1"
SERVICE_NAME="$2"
DOMAIN="$3"
FORCE_NGINX_CONF="$4"
SKIP_CERTBOT="$5"
EXPECTED_SERVABLE_COUNT="$6"
EXPECTED_IP="$7"
BUNDLE="/tmp/pm25_vps_bundle.tar.gz"

mkdir -p "${REMOTE_DIR}"
rm -rf "${REMOTE_DIR}/src" "${REMOTE_DIR}/web_dist" "${REMOTE_DIR}/outputs/reports" "${REMOTE_DIR}/outputs/ablation" "${REMOTE_DIR}/assets" "${REMOTE_DIR}/deploy_meta"
tar -xzf "${BUNDLE}" -C "${REMOTE_DIR}"
rm -f "${BUNDLE}"

chown -R root:www-data "${REMOTE_DIR}"
chmod -R u+rwX,go+rX,go-w "${REMOTE_DIR}"
chmod 0444 "${REMOTE_DIR}/assets/samples/PRSA_Data_Dongsi_20130301-20170228.csv"

if command -v dpkg >/dev/null 2>&1 && ! dpkg -s python3.12-venv >/dev/null 2>&1; then
  echo "[INFO] Cài đặt python3.12-venv trên Ubuntu/Debian..."
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12-venv
fi

if [[ ! -x "${REMOTE_DIR}/.venv/bin/pip" ]]; then
  rm -rf "${REMOTE_DIR}/.venv"
  python3.12 -m venv "${REMOTE_DIR}/.venv"
fi

"${REMOTE_DIR}/.venv/bin/pip" install --upgrade pip --quiet
"${REMOTE_DIR}/.venv/bin/pip" install --no-cache-dir -r "${REMOTE_DIR}/requirements-runtime.txt"
chown -R root:www-data "${REMOTE_DIR}/.venv"
chmod -R u+rwX,go+rX,go-w "${REMOTE_DIR}/.venv"

if "${REMOTE_DIR}/.venv/bin/pip" freeze | grep -qiE '^torch(==|$)'; then
  echo "[LỖI] Phát hiện gói torch bị cài đặt trong ${REMOTE_DIR}/.venv!" >&2
  exit 1
fi

PYTHONPATH="${REMOTE_DIR}" \
OBSERVATORY_ENGINE=onnx \
OBSERVATORY_ASSETS_DIR="${REMOTE_DIR}/assets" \
OBSERVATORY_MAX_CACHED_SESSIONS=2 \
"${REMOTE_DIR}/.venv/bin/python" -c "import sys, src.app.api; raise SystemExit(1 if 'torch' in sys.modules else 0)"
echo "[OK] Xác minh torch-free trong .venv thành công (torch not in sys.modules)."

install -m 0644 "${REMOTE_DIR}/deploy_meta/pm25-observatory.service" "/etc/systemd/system/${SERVICE_NAME}.service"
systemctl daemon-reload
systemctl enable "${SERVICE_NAME}"
systemctl restart "${SERVICE_NAME}"

READY=0
for _ in $(seq 1 30); do
  if "${REMOTE_DIR}/.venv/bin/python" "${REMOTE_DIR}/deploy_meta/deploy_checks.py" \
    check-health --url "http://127.0.0.1:8501/api/health" \
    --expected-count "${EXPECTED_SERVABLE_COUNT}" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

if [[ "${READY}" -ne 1 ]]; then
  echo "[LỖI] Dịch vụ ${SERVICE_NAME} không đạt kiểm định readiness /api/health (ONNX, manifest_verified=true, live_inference=true, count=${EXPECTED_SERVABLE_COUNT})." >&2
  "${REMOTE_DIR}/.venv/bin/python" "${REMOTE_DIR}/deploy_meta/deploy_checks.py" \
    check-health --url "http://127.0.0.1:8501/api/health" \
    --expected-count "${EXPECTED_SERVABLE_COUNT}" >&2 || true
  systemctl status "${SERVICE_NAME}" --no-pager -l >&2 || true
  exit 1
fi
echo "[OK] Backend uvicorn ONNX vượt qua kiểm định readiness đầy đủ trên 127.0.0.1:8501 (${EXPECTED_SERVABLE_COUNT} models)."

CERT_FULLCHAIN="/etc/letsencrypt/live/${DOMAIN}/fullchain.pem"
NGINX_AVAIL="/etc/nginx/sites-available/pm25"
NGINX_ENAB="/etc/nginx/sites-enabled/pm25"
CERTBOT_BIN="$(command -v certbot || echo /snap/bin/certbot)"
NGINX_REPLACED=0

if [[ ! -f "${NGINX_AVAIL}" ]] || [[ ! -f "${CERT_FULLCHAIN}" ]] || [[ "${FORCE_NGINX_CONF}" -eq 1 ]]; then
  install -m 0644 "${REMOTE_DIR}/deploy_meta/nginx-pm25.conf" "${NGINX_AVAIL}"
  NGINX_REPLACED=1
  echo "[OK] Đã cài đặt ${NGINX_AVAIL}."
else
  echo "[GIỮ NGUYÊN] Chứng chỉ Certbot đã tồn tại tại ${CERT_FULLCHAIN}; giữ nguyên khối TLS Nginx."
fi

ln -sfn "${NGINX_AVAIL}" "${NGINX_ENAB}"
nginx -t

if [[ "${SKIP_CERTBOT}" -eq 0 ]] && [[ ! -f "${CERT_FULLCHAIN}" ]]; then
  systemctl reload nginx
  if [[ -z "${EXPECTED_IP}" ]]; then
    echo "[LỖI] Cần truyền --expected-ip IPv4 của VPS để đối chiếu DNS trước khi gọi Certbot." >&2
    exit 1
  fi
  RAW_DNS="$(getent ahostsv4 "${DOMAIN}" || true)"
  MATCHED_IP="$(printf '%s\n' "${RAW_DNS}" | "${REMOTE_DIR}/.venv/bin/python" "${REMOTE_DIR}/deploy_meta/deploy_checks.py" \
    check-dns --domain "${DOMAIN}" --expected-ip "${EXPECTED_IP}" --resolved-stdin)"
  echo "[OK] DNS ${DOMAIN} khớp chính xác IPv4 VPS kỳ vọng: ${MATCHED_IP}"
  "${CERTBOT_BIN}" --nginx -d "${DOMAIN}" --non-interactive --agree-tos --register-unsafely-without-email --redirect
  nginx -t
  systemctl reload nginx
  echo "[OK] Đã cấp chứng chỉ TLS Let's Encrypt và kích hoạt HTTPS redirect cho ${DOMAIN}."
elif [[ "${SKIP_CERTBOT}" -eq 0 ]] && [[ -f "${CERT_FULLCHAIN}" ]] && [[ "${NGINX_REPLACED}" -eq 1 ]]; then
  "${CERTBOT_BIN}" install --nginx --cert-name "${DOMAIN}" -d "${DOMAIN}" --redirect --non-interactive
  nginx -t
  systemctl reload nginx
  echo "[OK] Đã khôi phục khối TLS (443 ssl) & redirect HTTPS từ chứng chỉ hiện hữu cho ${DOMAIN}."
else
  if [[ "${SKIP_CERTBOT}" -eq 1 ]] && [[ -f "${CERT_FULLCHAIN}" ]] && [[ "${NGINX_REPLACED}" -eq 1 ]]; then
    echo "[CẢNH BÁO] --force-nginx-conf đi kèm --skip-certbot; khối TLS trong ${NGINX_AVAIL} chưa được khôi phục." >&2
  fi
  systemctl reload nginx
  echo "[OK] Nginx đã kiểm tra cú pháp và reload an toàn."
fi

"${REMOTE_DIR}/.venv/bin/python" "${REMOTE_DIR}/deploy_meta/deploy_checks.py" \
  check-health --url "http://127.0.0.1:8501/api/health" \
  --expected-count "${EXPECTED_SERVABLE_COUNT}"
REMOTE_SCRIPT

echo "[5/7] Xác minh HTTPS và payload readiness trực tiếp cho https://${DOMAIN}/api/health..."
if [[ -n "${EXPECTED_IP}" ]]; then
  "${PYTHON_LOCAL}" "${COURSE_DIR_PY}/scripts/deploy_checks.py" \
    check-dns --domain "${DOMAIN}" --expected-ip "${EXPECTED_IP}" >/dev/null
  echo "[OK] DNS công khai ${DOMAIN} khớp IPv4 VPS ${EXPECTED_IP}."
fi
curl -fsS "https://${DOMAIN}/api/health" | "${PYTHON_LOCAL}" "${COURSE_DIR_PY}/scripts/deploy_checks.py" \
  check-health --json-stdin --expected-count "${EXPECTED_SERVABLE_COUNT}"

echo "[6/7] Xác minh các dịch vụ hiện hữu trên VPS không bị ảnh hưởng (cpa & monitor)..."
CPA_CODE="$(curl -sS -o /dev/null -w '%{http_code}' "https://cpa.joiboi.app/management.html")"
MONITOR_CODE="$(curl -sS -o /dev/null -w '%{http_code}' "https://monitor.joiboi.app")"
echo "[OK] cpa.joiboi.app/management.html -> HTTP ${CPA_CODE}; monitor.joiboi.app -> HTTP ${MONITOR_CODE}"

if [[ "${CPA_CODE}" != "200" ]] || [[ "${MONITOR_CODE}" != "200" ]]; then
  echo "[LỖI] Phát hiện dịch vụ hiện hữu bị ảnh hưởng!" >&2
  exit 1
fi

echo "[7/7] Hoàn tất triển khai Live VPS cho https://${DOMAIN}."

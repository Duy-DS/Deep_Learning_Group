"""Kịch bản CLI thiết lập nhanh DVC remote trỏ tới kho DagsHub riêng cho course_project.

Cách dùng:
    1. Sao chép `.env.example` thành `.env` và điền DAGSHUB_OWNER, DAGSHUB_REPO, DAGSHUB_USER_TOKEN.
    2. Chạy: `python scripts/setup_dagshub_dvc.py` (hoặc thêm `--dry-run` để xem trước lệnh).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mlops.config import MLOpsConfig
from src.mlops.dvc_setup import DagsHubDVCConfigurator, resolve_dvc_executable


def main() -> None:
    """Thực thi cấu hình DVC remote và xác nhận URI MLflow cho kho DagsHub riêng."""
    parser = argparse.ArgumentParser(
        description="Cấu hình DVC remote kết nối kho DagsHub riêng (lưu token an toàn ở .dvc/config.local)."
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/default.yaml")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ hiển thị chuỗi lệnh cấu hình (đã ẩn token), không ghi vào .dvc/.",
    )
    args = parser.parse_args()

    cfg = MLOpsConfig.from_yaml_and_env(config_path=args.config, env_path=args.env_file)
    dvc_bin = resolve_dvc_executable()
    configurator = DagsHubDVCConfigurator(config=cfg, project_root=PROJECT_ROOT)
    configurator.apply(dry_run=args.dry_run, dvc_bin=dvc_bin)

    print(f"[INFO] MLflow Tracking URI: {cfg.resolved_remote_tracking_uri}")
    if not cfg.dagshub_token:
        print(
            "[CẢNH BÁO] Chưa phát hiện DAGSHUB_USER_TOKEN trong `.env`. "
            "Hãy bổ sung token trước khi chạy `dvc push` hoặc đồng bộ MLflow lên DagsHub."
        )


if __name__ == "__main__":
    main()

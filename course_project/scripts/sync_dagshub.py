"""Kịch bản 1 lệnh đồng bộ toàn trình sau khi gộp mô hình mới từ nhánh khác.

Cách dùng chuẩn sau khi đồng đội train lại xong và gộp vào nhánh hiện tại:
    python scripts/sync_dagshub.py

Chuỗi thực thi mặc định:
    1. DVC/MLflow chỉ chạy khi người dùng yêu cầu trong môi trường phù hợp.
    2. Không thực hiện Git push; thao tác Git chỉ bật bằng --enable-git-push.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mlops.config import MLOpsConfig
from src.mlops.dagshub_sync import DagsHubPipelinePublisher


def main() -> None:
    """Điểm vào CLI cho quy trình đồng bộ một lệnh lên DagsHub."""
    parser = argparse.ArgumentParser(
        description="Đồng bộ 1 lệnh: DVC commit/push -> MLflow sync -> Champion gate -> DagsHub Git."
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/default.yaml")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--branch", type=str, default=None, help="Ghi đè tên nhánh đích trên DagsHub.")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in kế hoạch thực thi, không ghi/đẩy.")
    parser.add_argument("--skip-dvc", action="store_true", help="Bỏ qua bước dvc commit & push.")
    parser.add_argument("--skip-mlflow", action="store_true", help="Bỏ qua bước đồng bộ MLflow.")
    parser.add_argument("--skip-promote", action="store_true", help="Bỏ qua bước xét thăng hạng champion.")
    parser.add_argument("--skip-git", action="store_true", help="Bỏ qua bước mirror Git lên DagsHub.")
    parser.add_argument("--force-sync", action="store_true", help="Buộc đẩy lại mọi run lên MLflow.")
    parser.add_argument("--force-promote", action="store_true", help="Buộc ghi đè champion hiện tại.")
    parser.add_argument(
        "--enable-git-push",
        action="store_true",
        help="Cho phép mirror Git lên nhánh DagsHub; nhánh main luôn bị cấm.",
    )
    parser.add_argument(
        "--run-owner",
        type=str,
        default=None,
        help="Định danh người chạy (vd: vy, duy, toan) để tách riêng experiment & alias.",
    )
    parser.add_argument(
        "--scope",
        choices=["official", "personal"],
        default=None,
        help="Phạm vi đẩy: 'personal' (ngăn riêng để debug, chặn champion) hoặc 'official' (bảng chính thức).",
    )
    args = parser.parse_args()

    cfg = MLOpsConfig.from_yaml_and_env(config_path=args.config, env_path=args.env_file)
    if args.run_owner is not None:
        cfg.run_owner = args.run_owner
    if args.scope is not None:
        cfg.experiment_scope = args.scope
    publisher = DagsHubPipelinePublisher(
        config=cfg,
        project_root=PROJECT_ROOT,
        output_dir=args.output_dir,
    )
    result = publisher.run(
        branch=args.branch,
        dry_run=args.dry_run,
        skip_dvc=args.skip_dvc,
        skip_mlflow=args.skip_mlflow,
        skip_promote=args.skip_promote,
        skip_git=args.skip_git,
        force_sync=args.force_sync,
        force_promote=args.force_promote,
        enable_git_push=args.enable_git_push,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

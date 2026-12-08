"""Cổng kiểm định và tự động thăng hạng mô hình tốt nhất (`champion`) cho DL-PM25-BJ.

So sánh các kiến trúc (`LSTM`, `DLinear`, `Informer`, `Informer_NoProbSparse`, `PatchTST`)
theo từng cấu hình `(mode, horizon)` dựa trên `test_mse_mean`:
- Chỉ thăng hạng lên `champion` khi chưa có champion hoặc mô hình mới có `mse_mean`
  THẤP HƠN rõ rệt so với champion hiện tại (Strict Improvement Gate).
- Cập nhật đồng thời tệp `outputs/reports/champion_registry.json` (Git-tracked)
  và gán alias `champion` / tag `promotion_status=champion` trên MLflow Model Registry.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from mlflow.exceptions import MlflowException

from src.mlops.config import MLOpsConfig
from src.mlops.sync_experiments import CONTRACT_NAME_MAP
from src.mlops.tracker import DagsHubMLflowTracker


class ChampionPromoter:
    """Lớp đánh giá đối chứng và tự động thăng hạng mô hình `champion` theo từng Horizon."""

    def __init__(
        self,
        tracker: DagsHubMLflowTracker,
        project_root: Path | str = ".",
        output_dir: Path | str = "outputs",
        registry_filename: str = "champion_registry.json",
    ) -> None:
        """Khởi tạo bộ kiểm định thăng hạng mô hình.

        Tham số:
            tracker: Trình kết nối `DagsHubMLflowTracker` (DagsHub hoặc cục bộ).
            project_root: Thư mục gốc của `course_project`.
            output_dir: Thư mục chứa `reports/` và `checkpoints/`.
            registry_filename: Tên tệp JSON lưu bảng champion hiện hành trong `outputs/reports/`.
        """
        self.tracker = tracker
        self.project_root = Path(project_root).resolve()
        out_path = Path(output_dir)
        self.output_dir = (
            out_path if out_path.is_absolute() else (self.project_root / out_path)
        ).resolve()
        self.report_dir = self.output_dir / "reports"
        self.global_ckpt_dir = self.output_dir / "checkpoints" / "global"
        self.registry_path = self.report_dir / registry_filename

    def _get_git_commit(self) -> str:
        """Lấy mã commit Git ngắn hiện tại để gắn nhãn truy vết."""
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=self.project_root,
                capture_output=True,
                text=True,
                check=True,
            )
            return proc.stdout.strip() or "unknown"
        except Exception:
            return "unknown"

    def _safe_float(self, value: Any) -> Optional[float]:
        """Chuyển đổi an toàn giá trị sang kiểu `float` hữu hạn."""
        if value is None:
            return None
        try:
            num = float(value)
            return num if math.isfinite(num) else None
        except (TypeError, ValueError):
            return None

    def _to_rel_posix(self, path_val: Any) -> str:
        """Chuẩn hóa đường dẫn lưu vào JSON sang dạng tương đối POSIX để dùng đa nền tảng."""
        if not path_val:
            return ""
        p = Path(str(path_val))
        try:
            return p.resolve().relative_to(self.project_root).as_posix()
        except ValueError:
            return p.as_posix()

    def load_registry(self) -> Dict[str, Dict[str, Any]]:
        """Nạp bảng `champion_registry.json` hiện có (nếu chưa có trả về dict rỗng)."""
        if not self.registry_path.exists():
            return {}
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _promote_in_mlflow_registry(
        self,
        registered_name: str,
        mse_mean: float,
        git_commit: str,
    ) -> Optional[str]:
        """Gán alias `champion` và tag kiểm định cho phiên bản mới nhất trên MLflow Registry."""
        reg_cfg = self.tracker.config.registry
        if not reg_cfg.enabled:
            return None

        client = self.tracker.get_client()
        try:
            versions = client.search_model_versions(f"name='{registered_name}'")
        except MlflowException:
            return None

        if not versions:
            return None

        latest = max(versions, key=lambda v: int(v.version))
        version_str = str(latest.version)

        if reg_cfg.champion_alias:
            try:
                client.set_registered_model_alias(
                    name=registered_name,
                    alias=reg_cfg.champion_alias,
                    version=version_str,
                )
            except MlflowException:
                pass

        for tag_k, tag_v in (
            ("promotion_status", "champion"),
            ("champion_mse_mean", f"{mse_mean:.6f}"),
            ("promoted_git_commit", git_commit),
            (
                "promoted_by",
                self.tracker.config.normalized_run_owner or self.tracker.config.auth_username or "unknown",
            ),
        ):
            try:
                client.set_model_version_tag(
                    name=registered_name,
                    version=version_str,
                    key=tag_k,
                    value=tag_v,
                )
            except MlflowException:
                pass

        return version_str

    def promote_all(self, force: bool = False) -> Dict[str, Any]:
        """Quét toàn bộ bảng `global_pretrain_summary_*` và thực thi cổng thăng hạng `champion`.

        Khi `experiment_scope == "personal"` và `force=False`, cổng tự động CHẶN việc
        ghi đè `champion` trên DagsHub Registry và `champion_registry.json` để bảo vệ
        bảng chính thức trong lúc nhiều thành viên đang debug riêng.

        Tham số:
            force: Nếu True, buộc ghi đè champion hiện hành ngay cả khi MSE không giảm hoặc đang ở scope personal.

        Trả về:
            Dict ánh xạ từng khóa `{mode}_H{horizon}` tới quyết định thăng hạng (hoặc trạng thái skipped).
        """
        cfg = self.tracker.config
        if cfg.experiment_scope == "personal" and not force:
            return {
                "skipped": True,
                "reason": "personal_scope_blocks_champion_promotion",
                "run_owner": cfg.normalized_run_owner,
                "experiment_scope": cfg.experiment_scope,
            }

        self.tracker.configure()
        existing_registry = self.load_registry()
        updated_registry: Dict[str, Dict[str, Any]] = dict(existing_registry)
        results: Dict[str, Dict[str, Any]] = {}
        git_commit = self._get_git_commit()
        reg_prefix = cfg.registry.model_prefix
        promoted_by = cfg.normalized_run_owner or cfg.auth_username or "unknown"

        summary_files = sorted(self.report_dir.glob("global_pretrain_summary_*_H*.csv"))
        for summary_csv in summary_files:
            df = pd.read_csv(summary_csv)
            if df.empty or "mse_mean" not in df.columns:
                continue

            match = re.match(
                r"global_pretrain_summary_(multivariate|univariate)_H(\d+)\.csv$",
                summary_csv.name,
            )
            file_mode = match.group(1) if match else "multivariate"
            file_horizon = int(match.group(2)) if match else 24

            df_valid = df[df["mse_mean"].notna()].copy()
            if df_valid.empty:
                continue

            best_idx = df_valid["mse_mean"].astype(float).idxmin()
            best_row = df_valid.loc[best_idx]

            model_name = str(best_row["model"]).strip().lower()
            mode = str(best_row.get("mode", file_mode))
            horizon = int(best_row.get("horizon", file_horizon))
            key = f"{mode}_H{horizon}"

            best_mse = float(best_row["mse_mean"])
            best_rmse = self._safe_float(best_row.get("rmse_mean"))
            best_mae = self._safe_float(best_row.get("mae_mean"))
            canonical = CONTRACT_NAME_MAP.get(model_name, model_name)
            registered_name = f"{reg_prefix}_{canonical}_{mode}_H{horizon}"

            ckpt_raw = best_row.get("checkpoint_path")
            ckpt_rel = (
                self._to_rel_posix(ckpt_raw)
                if pd.notna(ckpt_raw)
                else f"outputs/checkpoints/global/{model_name}_{mode}_H{horizon}_pretrained.pt"
            )
            scaler_rel = f"outputs/checkpoints/global/scaler_12stations_{mode}.joblib"

            prev_entry = existing_registry.get(key)
            prev_mse = self._safe_float(prev_entry.get("mse_mean")) if prev_entry else None

            should_promote = (
                force
                or prev_entry is None
                or prev_mse is None
                or (best_mse < prev_mse - 1e-9)
            )

            if should_promote:
                version_str = self._promote_in_mlflow_registry(
                    registered_name=registered_name,
                    mse_mean=best_mse,
                    git_commit=git_commit,
                )
                entry: Dict[str, Any] = {
                    "model": model_name,
                    "contract_model_name": canonical,
                    "registered_model_name": registered_name,
                    "registered_version": version_str,
                    "mode": mode,
                    "horizon": horizon,
                    "mse_mean": round(best_mse, 6),
                    "rmse_mean": round(best_rmse, 6) if best_rmse is not None else None,
                    "mae_mean": round(best_mae, 6) if best_mae is not None else None,
                    "checkpoint_path": ckpt_rel,
                    "scaler_path": scaler_rel,
                    "previous_mse_mean": round(prev_mse, 6) if prev_mse is not None else None,
                    "git_commit": git_commit,
                    "promoted_by": promoted_by,
                    "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                updated_registry[key] = entry
                results[key] = {**entry, "promoted": True}
            else:
                kept = dict(prev_entry or {})
                results[key] = {
                    **kept,
                    "promoted": False,
                    "candidate_model": model_name,
                    "candidate_mse_mean": round(best_mse, 6),
                    "reason": "candidate_not_better_than_champion",
                }

        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(
            json.dumps(updated_registry, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return results


def main() -> None:
    """Điểm vào CLI chạy cổng kiểm định và thăng hạng mô hình `champion`."""
    parser = argparse.ArgumentParser(
        description="Đánh giá các mô hình theo từng Horizon và tự động thăng hạng `champion`."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--force",
        action="store_true",
        help="Buộc ghi đè champion hiện hành theo bảng summary mới nhất.",
    )
    parser.add_argument(
        "--run-owner",
        type=str,
        default=None,
        help="Ghi đè định danh người chạy (vd: vy, duy, toan).",
    )
    parser.add_argument(
        "--scope",
        choices=["official", "personal"],
        default=None,
        help="Ghi đè phạm vi đồng bộ ('personal' sẽ tự chặn ghi đè champion trừ khi truyền --force).",
    )
    args = parser.parse_args()

    cfg = MLOpsConfig.from_yaml_and_env(config_path=args.config, env_path=args.env_file)
    if args.run_owner is not None:
        cfg.run_owner = args.run_owner
    if args.scope is not None:
        cfg.experiment_scope = args.scope
    tracker = DagsHubMLflowTracker(config=cfg, project_root=Path.cwd())
    promoter = ChampionPromoter(
        tracker=tracker, project_root=Path.cwd(), output_dir=args.output_dir
    )
    res = promoter.promote_all(force=args.force)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

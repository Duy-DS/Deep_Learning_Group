"""Bộ đồng bộ kết quả thực nghiệm (Post-Run Sync) lên MLflow trên DagsHub.

Thiết kế theo kiến trúc tách rời (Zero-Conflict) giúp đồng bộ mượt mà mọi
kết quả huấn luyện từ nhánh khác của thành viên nhóm mà không cần can thiệp
trực tiếp vào vòng lặp huấn luyện `training_loop.py` hay `fine_tune.py`:
- Đọc bảng tổng hợp `mean ± std`, lịch sử từng epoch từ `outputs/logs/*.csv`,
  hợp đồng `ExperimentMetricsContract`, kết quả Fine-tuning, Ablation và XAI.
- Đóng gói cặp đồng bộ `(checkpoint .pt + scaler .joblib + bundle_manifest.json)`
  và đăng ký lên MLflow Model Registry trên DagsHub.
- Bảo đảm tính lũy đẳng (idempotent) qua dấu vân tay `sync_fingerprint`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException

from src.mlops.config import MLOpsConfig
from src.mlops.tracker import DagsHubMLflowTracker

CONTRACT_NAME_MAP: Dict[str, str] = {
    "lstm": "LSTM",
    "dlinear": "DLinear",
    "informer": "Informer",
    "informer_full": "Informer_NoProbSparse",
    "patchtst": "PatchTST",
}


class ExperimentSyncer:
    """Lớp đồng bộ hóa toàn bộ thực nghiệm, logs, biểu đồ và Model Registry lên MLflow."""

    def __init__(
        self,
        tracker: DagsHubMLflowTracker,
        project_root: Path | str = ".",
        output_dir: Path | str = "outputs",
    ) -> None:
        """Khởi tạo trình đồng bộ hóa thực nghiệm.

        Tham số:
            tracker: Thể hiện `DagsHubMLflowTracker` đã gắn cấu hình DagsHub/local.
            project_root: Thư mục gốc của `course_project`.
            output_dir: Thư mục chứa đầu ra (`checkpoints/`, `logs/`, `reports/`, `ablation/`).
        """
        self.tracker = tracker
        self.project_root = Path(project_root).resolve()
        out_path = Path(output_dir)
        self.output_dir = (
            out_path if out_path.is_absolute() else (self.project_root / out_path)
        ).resolve()
        self.report_dir = self.output_dir / "reports"
        self.log_dir = self.output_dir / "logs"
        self.ablation_dir = self.output_dir / "ablation"
        self.global_ckpt_dir = self.output_dir / "checkpoints" / "global"
        self.station_ckpt_dir = self.output_dir / "checkpoints" / "stations"

    def _get_git_commit(self) -> str:
        """Lấy mã commit Git ngắn hiện tại để gắn nhãn truy vết nguồn gốc."""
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

    def _compute_fingerprint(
        self, files: Sequence[Optional[Path]], meta: Dict[str, Any]
    ) -> str:
        """Tính mã băm SHA-256 đại diện cho tập tệp kết quả và siêu dữ liệu để tránh đẩy trùng."""
        hasher = hashlib.sha256()
        hasher.update(json.dumps(meta, sort_keys=True, default=str).encode("utf-8"))
        for fpath in files:
            if fpath is not None and fpath.exists() and fpath.is_file():
                hasher.update(fpath.name.encode("utf-8"))
                with fpath.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(65536), b""):
                        hasher.update(chunk)
        return hasher.hexdigest()[:16]

    def _fingerprint_exists(self, experiment_id: str, fingerprint: str) -> bool:
        """Kiểm tra dấu vân tay `sync_fingerprint` đã được đồng bộ hoàn tất trước đó chưa."""
        client = self.tracker.get_client()
        runs = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=f"tags.sync_fingerprint = '{fingerprint}'",
            max_results=5,
        )
        return any(r.info.status == "FINISHED" for r in runs)

    def _resolve_path(self, raw_path: Any) -> Optional[Path]:
        """Phân giải đường dẫn tệp (tương đối hoặc tuyệt đối) thành đối tượng `Path` hợp lệ."""
        if raw_path is None or (isinstance(raw_path, float) and math.isnan(raw_path)):
            return None
        candidate = Path(str(raw_path))
        if candidate.exists():
            return candidate
        rel_candidate = self.project_root / candidate
        if rel_candidate.exists():
            return rel_candidate
        return None

    def _safe_float(self, value: Any) -> Optional[float]:
        """Chuyển đổi an toàn giá trị sang kiểu `float` hữu hạn (bỏ qua NaN/Inf)."""
        if value is None:
            return None
        try:
            num = float(value)
            return num if math.isfinite(num) else None
        except (TypeError, ValueError):
            return None

    def _log_epoch_csv(self, csv_path: Path) -> None:
        """Đọc tệp log CSV theo từng epoch và ghi toàn bộ đường cong metrics vào MLflow."""
        if not csv_path.exists():
            return
        df = pd.read_csv(csv_path)
        if df.empty or "epoch" not in df.columns:
            return

        epoch_col_map = {
            "train_loss": "epoch_train_loss",
            "train_mse": "epoch_train_mse",
            "train_dev_mse": "epoch_train_dev_mse",
            "train_dev_rmse": "epoch_train_dev_rmse",
            "train_dev_mae": "epoch_train_dev_mae",
            "dev_mse": "epoch_dev_mse",
            "dev_rmse": "epoch_dev_rmse",
            "dev_mae": "epoch_dev_mae",
            "lr": "epoch_lr",
        }
        for _, row in df.iterrows():
            step_val = self._safe_float(row.get("epoch"))
            if step_val is None:
                continue
            step = int(step_val)
            metrics_at_step: Dict[str, float] = {}
            for src_col, dst_metric in epoch_col_map.items():
                if src_col in df.columns:
                    val = self._safe_float(row.get(src_col))
                    if val is not None:
                        metrics_at_step[dst_metric] = val
            if metrics_at_step:
                mlflow.log_metrics(metrics_at_step, step=step)

    def _log_model_bundle_and_register(
        self,
        run_id: str,
        model_name: str,
        mode: str,
        horizon: int,
        ckpt_path: Optional[Path],
        scaler_path: Optional[Path],
        fingerprint: str,
        git_commit: str,
        summary_metrics: Dict[str, float],
    ) -> Optional[str]:
        """Đóng gói cặp `(checkpoint + scaler + manifest)` lên MLflow và đăng ký Model Registry."""
        reg_cfg = self.tracker.config.registry
        if not reg_cfg.log_checkpoint_artifact or ckpt_path is None or not ckpt_path.exists():
            return None

        manifest = {
            "model_name": model_name,
            "mode": mode,
            "horizon": horizon,
            "checkpoint_filename": ckpt_path.name,
            "scaler_filename": scaler_path.name if (scaler_path and scaler_path.exists()) else None,
            "git_commit": git_commit,
            "sync_fingerprint": fingerprint,
            "synced_at_utc": datetime.now(timezone.utc).isoformat(),
            "metrics": summary_metrics,
        }

        with tempfile.TemporaryDirectory(prefix="bpm25_bundle_") as tmp_dir:
            bundle_dir = Path(tmp_dir)
            shutil.copy2(ckpt_path, bundle_dir / ckpt_path.name)
            if scaler_path is not None and scaler_path.exists():
                shutil.copy2(scaler_path, bundle_dir / scaler_path.name)
            (bundle_dir / "bundle_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            mlflow.log_artifacts(str(bundle_dir), artifact_path="model_bundle")

        if not reg_cfg.enabled:
            return None

        canonical = CONTRACT_NAME_MAP.get(model_name.lower(), model_name)
        registered_name = f"{reg_cfg.model_prefix}_{canonical}_{mode}_H{horizon}"
        client = self.tracker.get_client()

        try:
            client.get_registered_model(registered_name)
        except MlflowException:
            client.create_registered_model(
                name=registered_name,
                description=f"Gói mô hình & scaler chuẩn hóa dự báo PM2.5 Bắc Kinh ({canonical}, {mode}, H={horizon}).",
            )

        run_info = client.get_run(run_id).info
        model_source = f"{run_info.artifact_uri}/model_bundle"
        mv = client.create_model_version(
            name=registered_name,
            source=model_source,
            run_id=run_id,
            tags={
                "git_commit": git_commit,
                "sync_fingerprint": fingerprint,
                "mode": mode,
                "horizon": str(horizon),
            },
        )

        if reg_cfg.default_alias:
            try:
                client.set_registered_model_alias(
                    name=registered_name,
                    alias=reg_cfg.default_alias,
                    version=mv.version,
                )
            except MlflowException:
                # Một số máy chủ MLflow cũ không hỗ trợ alias; vẫn giữ version hợp lệ.
                pass

        return f"{registered_name}:v{mv.version}"

    def sync_pretraining(self, force: bool = False) -> Dict[str, Any]:
        """Đồng bộ toàn bộ kết quả Global Pre-training (Parent 3-seed + Nested Epoch Runs).

        Tham số:
            force: Nếu True, buộc đồng bộ lại kể cả khi `sync_fingerprint` đã tồn tại.

        Trả về:
            Dict chứa số lượng run đã đồng bộ (`synced`), bỏ qua (`skipped`) và danh sách model đã đăng ký.
        """
        exp_id = self.tracker.ensure_experiment(self.tracker.config.experiments.pretrain)
        git_commit = self._get_git_commit()
        summary_files = sorted(self.report_dir.glob("global_pretrain_summary_*_H*.csv"))

        synced = 0
        skipped = 0
        registered_models: List[str] = []

        for summary_csv in summary_files:
            df_summary = pd.read_csv(summary_csv)
            if df_summary.empty:
                continue

            match = re.match(
                r"global_pretrain_summary_(multivariate|univariate)_H(\d+)\.csv$",
                summary_csv.name,
            )
            file_mode = match.group(1) if match else "multivariate"
            file_horizon = int(match.group(2)) if match else 24

            runs_csv = self.report_dir / f"global_pretrain_runs_{file_mode}_H{file_horizon}.csv"
            contracts_json = (
                self.report_dir / f"global_pretrain_contracts_{file_mode}_H{file_horizon}.json"
            )
            df_runs = pd.read_csv(runs_csv) if runs_csv.exists() else pd.DataFrame()
            scaler_path = self.global_ckpt_dir / f"scaler_12stations_{file_mode}.joblib"

            for _, row in df_summary.iterrows():
                model_name = str(row["model"]).strip().lower()
                mode = str(row.get("mode", file_mode))
                horizon = int(row.get("horizon", file_horizon))

                ckpt_path = self._resolve_path(row.get("checkpoint_path"))
                if ckpt_path is None:
                    fallback_ckpt = (
                        self.global_ckpt_dir / f"{model_name}_{mode}_H{horizon}_pretrained.pt"
                    )
                    ckpt_path = fallback_ckpt if fallback_ckpt.exists() else None

                fingerprint = self._compute_fingerprint(
                    files=[summary_csv, ckpt_path, scaler_path if scaler_path.exists() else None],
                    meta={
                        "stage": "pretrain",
                        "model": model_name,
                        "mode": mode,
                        "horizon": horizon,
                        "mse_mean": self._safe_float(row.get("mse_mean")),
                        "mae_mean": self._safe_float(row.get("mae_mean")),
                    },
                )
                if not force and self._fingerprint_exists(exp_id, fingerprint):
                    skipped += 1
                    continue

                run_name = f"pretrain_{model_name}_{mode}_H{horizon}"
                with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as parent_run:
                    mlflow.set_tags(
                        {
                            "pipeline_stage": "global_pretraining",
                            "model_name": model_name,
                            "mode": mode,
                            "horizon": str(horizon),
                            "git_commit": git_commit,
                            "sync_fingerprint": fingerprint,
                        }
                    )

                    params: Dict[str, Any] = {
                        "model": model_name,
                        "mode": mode,
                        "horizon": horizon,
                    }
                    for p_col in ("in_features", "num_seeds", "seeds", "trainable_params"):
                        if p_col in df_summary.columns and pd.notna(row.get(p_col)):
                            params[p_col] = row[p_col]
                    mlflow.log_params(params)

                    metric_map = {
                        "train_mse_mean": "train_mse_mean",
                        "train_rmse_mean": "train_rmse_mean",
                        "train_dev_mse_mean": "train_dev_mse_mean",
                        "dev_mse_mean": "dev_mse_mean",
                        "dev_rmse_mean": "dev_rmse_mean",
                        "mse_mean": "test_mse_mean",
                        "mse_std": "test_mse_std",
                        "rmse_mean": "test_rmse_mean",
                        "rmse_std": "test_rmse_std",
                        "mae_mean": "test_mae_mean",
                        "mae_std": "test_mae_std",
                        "train_time_mean_sec": "train_time_mean_sec",
                        "peak_vram_max_mb": "peak_vram_max_mb",
                    }
                    logged_metrics: Dict[str, float] = {}
                    for src_col, dst_key in metric_map.items():
                        if src_col in df_summary.columns:
                            val = self._safe_float(row.get(src_col))
                            if val is not None:
                                logged_metrics[dst_key] = val
                    if logged_metrics:
                        mlflow.log_metrics(logged_metrics)

                    mlflow.log_artifact(str(summary_csv), artifact_path="reports")
                    if contracts_json.exists():
                        mlflow.log_artifact(str(contracts_json), artifact_path="reports")

                    reg_id = self._log_model_bundle_and_register(
                        run_id=parent_run.info.run_id,
                        model_name=model_name,
                        mode=mode,
                        horizon=horizon,
                        ckpt_path=ckpt_path,
                        scaler_path=scaler_path if scaler_path.exists() else None,
                        fingerprint=fingerprint,
                        git_commit=git_commit,
                        summary_metrics=logged_metrics,
                    )
                    if reg_id:
                        registered_models.append(reg_id)

                    # Ghi các Nested Child Runs theo từng Random Seed kèm lịch sử từng epoch
                    if not df_runs.empty and "model" in df_runs.columns:
                        seed_df = df_runs[df_runs["model"].astype(str).str.lower() == model_name]
                        for _, s_row in seed_df.iterrows():
                            seed_val = int(s_row["seed"])
                            child_name = f"{run_name}_seed{seed_val}"
                            with mlflow.start_run(
                                experiment_id=exp_id, run_name=child_name, nested=True
                            ):
                                mlflow.set_tags(
                                    {
                                        "pipeline_stage": "global_pretraining_seed",
                                        "model_name": model_name,
                                        "mode": mode,
                                        "horizon": str(horizon),
                                        "seed": str(seed_val),
                                        "git_commit": git_commit,
                                    }
                                )
                                mlflow.log_params(
                                    {
                                        "model": model_name,
                                        "mode": mode,
                                        "horizon": horizon,
                                        "seed": seed_val,
                                        "best_epoch": int(s_row.get("best_epoch", 0)),
                                    }
                                )
                                seed_metrics: Dict[str, float] = {}
                                for col in (
                                    "best_dev_loss",
                                    "train_mse",
                                    "train_dev_mse",
                                    "dev_mse",
                                    "test_mse",
                                    "test_rmse",
                                    "test_mae",
                                    "train_time_sec",
                                    "peak_vram_mb",
                                ):
                                    if col in seed_df.columns:
                                        v = self._safe_float(s_row.get(col))
                                        if v is not None:
                                            seed_metrics[col] = v
                                if seed_metrics:
                                    mlflow.log_metrics(seed_metrics)

                                seed_log_csv = (
                                    self.log_dir
                                    / f"pretrain_{model_name}_{mode}_H{horizon}_seed{seed_val}.csv"
                                )
                                self._log_epoch_csv(seed_log_csv)
                                if seed_log_csv.exists():
                                    mlflow.log_artifact(str(seed_log_csv), artifact_path="logs")

                synced += 1

        return {
            "synced": synced,
            "skipped": skipped,
            "registered_models": registered_models,
        }

    def sync_finetuning(self, force: bool = False) -> Dict[str, Any]:
        """Đồng bộ kết quả Station-Specific Fine-tuning (Parent theo mô hình + Nested 12 trạm)."""
        exp_id = self.tracker.ensure_experiment(self.tracker.config.experiments.finetune)
        git_commit = self._get_git_commit()
        model_files = sorted(self.report_dir.glob("before_vs_after_by_model*_H*.csv"))

        synced = 0
        skipped = 0

        for model_csv in model_files:
            df_model = pd.read_csv(model_csv)
            if df_model.empty:
                continue

            station_csv = self.report_dir / model_csv.name.replace(
                "before_vs_after_by_model", "before_vs_after_by_station"
            )
            df_station = pd.read_csv(station_csv) if station_csv.exists() else pd.DataFrame()

            for _, row in df_model.iterrows():
                model_name = str(row["model"]).strip().lower()
                mode = str(row.get("mode", "multivariate"))
                horizon = int(row.get("horizon", 24))
                ckpt_source = str(row.get("ckpt_source", "wp03")).strip().lower()

                fingerprint = self._compute_fingerprint(
                    files=[model_csv, station_csv if station_csv.exists() else None],
                    meta={
                        "stage": "finetune",
                        "ckpt_source": ckpt_source,
                        "model": model_name,
                        "mode": mode,
                        "horizon": horizon,
                        "mean_after_mse": self._safe_float(row.get("mean_after_mse")),
                    },
                )
                if not force and self._fingerprint_exists(exp_id, fingerprint):
                    skipped += 1
                    continue

                run_name = f"finetune_{model_name}_{ckpt_source}_{mode}_H{horizon}"
                with mlflow.start_run(experiment_id=exp_id, run_name=run_name):
                    mlflow.set_tags(
                        {
                            "pipeline_stage": "station_finetuning",
                            "ckpt_source": ckpt_source,
                            "model_name": model_name,
                            "mode": mode,
                            "horizon": str(horizon),
                            "git_commit": git_commit,
                            "sync_fingerprint": fingerprint,
                        }
                    )
                    mlflow.log_params(
                        {
                            "model": model_name,
                            "ckpt_source": ckpt_source,
                            "mode": mode,
                            "horizon": horizon,
                            "freeze_backbone": str(row.get("freeze_backbone", True)),
                            "stations_improved": str(row.get("stations_improved", "")),
                        }
                    )

                    ft_metrics: Dict[str, float] = {}
                    for col in (
                        "mean_before_mse",
                        "mean_after_mse",
                        "avg_mse_gain_pct",
                        "mean_before_rmse",
                        "mean_after_rmse",
                        "avg_rmse_gain_pct",
                        "mean_before_mae",
                        "mean_after_mae",
                        "avg_mae_gain_pct",
                        "total_finetune_time_sec",
                        "peak_vram_max_mb",
                    ):
                        if col in df_model.columns:
                            val = self._safe_float(row.get(col))
                            if val is not None:
                                ft_metrics[col] = val
                    if ft_metrics:
                        mlflow.log_metrics(ft_metrics)

                    mlflow.log_artifact(str(model_csv), artifact_path="reports")
                    if station_csv.exists():
                        mlflow.log_artifact(str(station_csv), artifact_path="reports")

                    if not df_station.empty and "model" in df_station.columns:
                        st_sub = df_station[df_station["model"].astype(str).str.lower() == model_name]
                        for _, st_row in st_sub.iterrows():
                            station = str(st_row["station"])
                            with mlflow.start_run(
                                experiment_id=exp_id,
                                run_name=f"{run_name}_{station}",
                                nested=True,
                            ):
                                mlflow.set_tags(
                                    {
                                        "pipeline_stage": "station_finetuning_detail",
                                        "model_name": model_name,
                                        "station": station,
                                        "mode": mode,
                                        "horizon": str(horizon),
                                    }
                                )
                                mlflow.log_params(
                                    {
                                        "station": station,
                                        "best_epoch": int(st_row.get("best_epoch", 0)),
                                    }
                                )
                                st_metrics: Dict[str, float] = {}
                                for col in (
                                    "before_mse",
                                    "after_mse",
                                    "mse_improvement_pct",
                                    "before_rmse",
                                    "after_rmse",
                                    "rmse_improvement_pct",
                                    "before_mae",
                                    "after_mae",
                                    "mae_improvement_pct",
                                ):
                                    if col in st_sub.columns:
                                        v = self._safe_float(st_row.get(col))
                                        if v is not None:
                                            st_metrics[col] = v
                                if st_metrics:
                                    mlflow.log_metrics(st_metrics)

                                st_log = (
                                    self.log_dir
                                    / f"finetune_{model_name}_{ckpt_source}_{station}_{mode}_H{horizon}.csv"
                                )
                                self._log_epoch_csv(st_log)

                synced += 1

        return {"synced": synced, "skipped": skipped}

    def sync_ablation_and_xai(self, force: bool = False) -> Dict[str, Any]:
        """Đồng bộ toàn bộ báo cáo Ablation Studies (RQ1/RQ2) và kết quả XAI SHAP/IG (RQ3)."""
        exp_id = self.tracker.ensure_experiment(self.tracker.config.experiments.ablation_xai)
        git_commit = self._get_git_commit()

        ablation_files = (
            sorted(p for p in self.ablation_dir.iterdir() if p.is_file())
            if self.ablation_dir.exists()
            else []
        )
        xai_files = (
            sorted(
                p
                for p in self.report_dir.iterdir()
                if p.is_file() and p.name.startswith(("shap_", "ig_", "rq3_"))
            )
            if self.report_dir.exists()
            else []
        )

        all_files = ablation_files + xai_files
        if not all_files:
            return {"synced": 0, "skipped": 0}

        fingerprint = self._compute_fingerprint(
            files=all_files,
            meta={"stage": "ablation_and_xai", "num_files": len(all_files)},
        )
        if not force and self._fingerprint_exists(exp_id, fingerprint):
            return {"synced": 0, "skipped": 1}

        with mlflow.start_run(experiment_id=exp_id, run_name="ablation_and_xai_snapshot"):
            mlflow.set_tags(
                {
                    "pipeline_stage": "ablation_and_xai",
                    "git_commit": git_commit,
                    "sync_fingerprint": fingerprint,
                }
            )
            mlflow.log_params(
                {
                    "num_ablation_files": len(ablation_files),
                    "num_xai_files": len(xai_files),
                }
            )

            summary_metrics: Dict[str, float] = {}

            shap_json = self.report_dir / "shap_global_importance.json"
            if shap_json.exists():
                shap_data = json.loads(shap_json.read_text(encoding="utf-8"))
                top_feats = shap_data.get("top_features", {})
                if isinstance(top_feats, dict) and top_feats:
                    first_val = self._safe_float(next(iter(top_feats.values())))
                    if first_val is not None:
                        summary_metrics["xai_shap_top1_score"] = first_val

            ig_json = self.report_dir / "ig_smog_spikes_attribution.json"
            if ig_json.exists():
                ig_data = json.loads(ig_json.read_text(encoding="utf-8"))
                delta_v = self._safe_float(ig_data.get("mean_convergence_delta"))
                if delta_v is not None:
                    summary_metrics["xai_ig_mean_convergence_delta"] = delta_v

            ab3_csv = self.ablation_dir / "ablation3_informer_probsparse_vs_full.csv"
            if ab3_csv.exists():
                df_ab3 = pd.read_csv(ab3_csv)
                for _, row in df_ab3.iterrows():
                    h = int(row["horizon"])
                    vram_saved = self._safe_float(row.get("vram_saved_pct"))
                    if vram_saved is not None:
                        summary_metrics[f"ablation3_H{h}_vram_saved_pct"] = vram_saved

            if summary_metrics:
                mlflow.log_metrics(summary_metrics)

            for fpath in ablation_files:
                mlflow.log_artifact(str(fpath), artifact_path="ablation")
            for fpath in xai_files:
                mlflow.log_artifact(str(fpath), artifact_path="xai")

        return {"synced": 1, "skipped": 0}

    def sync_all(
        self,
        force: bool = False,
        only: str = "all",
        summary_out: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Điều phối đồng bộ toàn bộ hoặc từng phần thực nghiệm và xuất tệp tóm tắt JSON."""
        uri = self.tracker.configure()
        result: Dict[str, Any] = {
            "tracking_uri": uri,
            "is_remote": self.tracker.is_remote,
            "git_commit": self._get_git_commit(),
            "synced_at_utc": datetime.now(timezone.utc).isoformat(),
            "stages": {},
        }

        if only in {"all", "pretrain"}:
            result["stages"]["pretrain"] = self.sync_pretraining(force=force)
        if only in {"all", "finetune"}:
            result["stages"]["finetune"] = self.sync_finetuning(force=force)
        if only in {"all", "ablation_xai"}:
            result["stages"]["ablation_xai"] = self.sync_ablation_and_xai(force=force)

        if summary_out is not None:
            summary_out.parent.mkdir(parents=True, exist_ok=True)
            summary_out.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        return result


def main() -> None:
    """Điểm vào CLI đồng bộ kết quả thực nghiệm lên MLflow (DagsHub hoặc cục bộ)."""
    parser = argparse.ArgumentParser(
        description="Đồng bộ kết quả huấn luyện, Fine-tuning, Ablation và XAI lên MLflow trên DagsHub."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--only",
        choices=["all", "pretrain", "finetune", "ablation_xai"],
        default="all",
        help="Chọn nhóm thực nghiệm cần đồng bộ.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Buộc đẩy lại ngay cả khi sync_fingerprint đã tồn tại trên MLflow.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("outputs/reports/mlops_sync_summary.json"),
        help="Đường dẫn lưu tóm tắt kết quả đồng bộ JSON.",
    )
    args = parser.parse_args()

    cfg = MLOpsConfig.from_yaml_and_env(config_path=args.config, env_path=args.env_file)
    tracker = DagsHubMLflowTracker(config=cfg, project_root=Path.cwd())
    syncer = ExperimentSyncer(
        tracker=tracker, project_root=Path.cwd(), output_dir=args.output_dir
    )
    summary = syncer.sync_all(force=args.force, only=args.only, summary_out=args.summary_out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

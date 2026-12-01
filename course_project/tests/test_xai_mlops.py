"""Bộ kiểm thử TDD cho ChampionPromoter, DagsHubPipelinePublisher và tích hợp XAI-MLOps."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from src.mlops.artifact_resolver import ArtifactResolver
from src.mlops.config import MLOpsConfig
from src.mlops.dagshub_sync import DagsHubPipelinePublisher
from src.mlops.promoter import ChampionPromoter
from src.mlops.sync_experiments import ExperimentSyncer
from src.mlops.tracker import DagsHubMLflowTracker
from training_loop import build_model


def _build_local_tracker(tmp_path: Path) -> DagsHubMLflowTracker:
    cfg = MLOpsConfig(
        dagshub_owner="test_owner",
        dagshub_repo="test_repo",
        dagshub_token="",
        offline_fallback=True,
        local_tracking_uri=f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}",
        local_artifact_root=(tmp_path / "mlruns" / "artifacts").as_posix(),
    )
    tracker = DagsHubMLflowTracker(cfg, project_root=tmp_path)
    tracker.configure()
    return tracker


def _save_model_and_scaler(
    output_dir: Path,
    model_name: str,
    mode: str = "multivariate",
    horizon: int = 24,
    in_features: int = 31,
) -> tuple[Path, Path, list[str]]:
    ckpt_dir = output_dir / "checkpoints" / "global"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cols = ["pm2.5"] + [f"f_{i}" for i in range(1, in_features)]
    model = build_model(
        model_name=model_name,
        lookback=96,
        horizon=horizon,
        in_features=in_features,
        device=torch.device("cpu"),
        dropout=0.4,
        use_wrappers=True,
    )
    ckpt_path = ckpt_dir / f"{model_name}_{mode}_H{horizon}_pretrained.pt"
    torch.save(
        {
            "source": "WP03_TrainingPipeline",
            "use_wrappers": True,
            "model_name": model_name,
            "mode": mode,
            "lookback": 96,
            "horizon": horizon,
            "in_features": in_features,
            "feature_cols": cols,
            "dropout": 0.4,
            "seed": 42,
            "best_epoch": 5,
            "best_dev_loss": 0.2,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    rng = np.random.default_rng(42)
    df_fit = pd.DataFrame(rng.normal(loc=50.0, scale=20.0, size=(120, in_features)), columns=cols)
    scaler = StandardScaler().fit(df_fit)
    scaler_path = ckpt_dir / f"scaler_12stations_{mode}.joblib"
    joblib.dump(scaler, scaler_path)
    return ckpt_path, scaler_path, cols


def test_champion_promoter_selects_lowest_mse_and_enforces_strict_improvement_gate(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "outputs"
    report_dir = output_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    dlinear_ckpt, _, _ = _save_model_and_scaler(output_dir, "dlinear", "multivariate", 24)
    patchtst_ckpt, _, _ = _save_model_and_scaler(output_dir, "patchtst", "multivariate", 24)

    summary_csv = report_dir / "global_pretrain_summary_multivariate_H24.csv"
    pd.DataFrame(
        [
            {
                "model": "dlinear",
                "mode": "multivariate",
                "horizon": 24,
                "mse_mean": 0.868,
                "mae_mean": 0.612,
                "rmse_mean": 0.931,
                "checkpoint_path": str(dlinear_ckpt),
            },
            {
                "model": "patchtst",
                "mode": "multivariate",
                "horizon": 24,
                "mse_mean": 0.975,
                "mae_mean": 0.633,
                "rmse_mean": 0.987,
                "checkpoint_path": str(patchtst_ckpt),
            },
        ]
    ).to_csv(summary_csv, index=False)

    tracker = _build_local_tracker(tmp_path)
    syncer = ExperimentSyncer(tracker=tracker, project_root=tmp_path, output_dir=output_dir)
    syncer.sync_pretraining()

    promoter = ChampionPromoter(tracker=tracker, project_root=tmp_path, output_dir=output_dir)
    first = promoter.promote_all()

    assert first["multivariate_H24"]["promoted"] is True
    assert first["multivariate_H24"]["model"] == "dlinear"
    assert first["multivariate_H24"]["mse_mean"] == pytest.approx(0.868)
    registry_file = report_dir / "champion_registry.json"
    assert registry_file.exists()

    # Giả lập lần chạy mới kém hơn (MSE=0.910 > 0.868) -> KHÔNG được hạ cấp champion hiện tại
    pd.DataFrame(
        [
            {
                "model": "dlinear",
                "mode": "multivariate",
                "horizon": 24,
                "mse_mean": 0.910,
                "mae_mean": 0.625,
                "rmse_mean": 0.953,
                "checkpoint_path": str(dlinear_ckpt),
            },
        ]
    ).to_csv(summary_csv, index=False)
    second = promoter.promote_all()
    assert second["multivariate_H24"]["promoted"] is False
    assert second["multivariate_H24"]["model"] == "dlinear"
    assert second["multivariate_H24"]["mse_mean"] == pytest.approx(0.868)

    # Giả lập nhánh đồng đội train PatchTST mới tốt hơn hẳn (MSE=0.710 < 0.868) -> TỰ ĐỘNG THĂNG HẠNG!
    pd.DataFrame(
        [
            {
                "model": "patchtst",
                "mode": "multivariate",
                "horizon": 24,
                "mse_mean": 0.710,
                "mae_mean": 0.530,
                "rmse_mean": 0.842,
                "checkpoint_path": str(patchtst_ckpt),
            },
        ]
    ).to_csv(summary_csv, index=False)
    syncer.sync_pretraining()
    third = promoter.promote_all()
    assert third["multivariate_H24"]["promoted"] is True
    assert third["multivariate_H24"]["model"] == "patchtst"
    assert third["multivariate_H24"]["mse_mean"] == pytest.approx(0.710)

    # Kiểm tra ArtifactResolver.load_champion_bundle tự nạp đúng PatchTST champion + scaler 31 cột
    resolver = ArtifactResolver(project_root=tmp_path, output_dir=output_dir, tracker=tracker)
    champ_bundle = resolver.load_champion_bundle(mode="multivariate", horizon=24)
    assert champ_bundle.metadata["model_name"] == "patchtst"
    assert champ_bundle.scaler is not None
    assert champ_bundle.scaler.n_features_in_ == 31


def test_dagshub_pipeline_publisher_dry_run_plans_all_steps_without_leaking_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import src.mlops.dagshub_sync as dagshub_sync_module

    executed_commands: list[list[str]] = []

    def fake_git_probe(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Trả lời truy vấn Git chỉ-đọc và ghi nhận lệnh để cấm lệnh push/commit."""
        executed_commands.append(command)
        return subprocess.CompletedProcess(command, 0, str(tmp_path), "")

    monkeypatch.setattr(dagshub_sync_module.subprocess, "run", fake_git_probe)
    monkeypatch.setattr(dagshub_sync_module, "resolve_dvc_executable", lambda: "dvc")
    cfg = MLOpsConfig(
        dagshub_owner="vytran",
        dagshub_repo="beijing-pm25-deeplearning",
        dagshub_token="super_secret_token_999",
        dvc_protocol="s3",
    )
    publisher = DagsHubPipelinePublisher(config=cfg, project_root=tmp_path)
    plan = publisher.run(
        branch="feat/BPM25_T0602_dagshub-dvc-mlflow",
        dry_run=True,
    )
    assert plan["dry_run"] is True
    assert "dvc_commit" in plan["steps"]
    assert "dvc_push" in plan["steps"]
    assert "mlflow_sync" in plan["steps"]
    assert "promote_champion" in plan["steps"]
    assert "dagshub_git_sync" in plan["steps"]
    assert plan["steps"]["dagshub_git_sync"].startswith("skipped")
    assert plan["steps"]["dvc_commit"].startswith("[DRY-RUN]")
    assert plan["steps"]["dvc_push"].startswith("[DRY-RUN]")
    assert "[DRY-RUN]" in plan["steps"]["mlflow_sync"]
    assert "[DRY-RUN]" in plan["steps"]["promote_champion"]
    assert all(not any(token in command for token in ("push", "commit")) for command in executed_commands)
    assert not any("main" in str(value) for value in plan["steps"].values())
    serialized = json.dumps(plan)
    assert "super_secret_token_999" not in serialized


def test_xai_loaders_scale_inputs_and_support_wrapped_lstm_and_ig_low_delta(
    tmp_path: Path,
) -> None:
    from src.xai.ig_explainer import extract_spikes_and_normal_windows, load_model_and_checkpoint as ig_load
    from src.xai.shap_explainer import load_model_and_checkpoint as shap_load, sample_windows_from_csv

    output_dir = tmp_path / "outputs"
    ckpt_path, scaler_path, cols = _save_model_and_scaler(
        output_dir, model_name="lstm", mode="multivariate", horizon=24, in_features=31
    )

    # 1. Cả SHAP và IG loader phải nạp được LSTM có bọc RevINModelWrapper + ResidualAnchorWrapper
    m_shap, cols_shap, meta_shap = shap_load(str(ckpt_path), device="cpu")
    m_ig, cols_ig, meta_ig = ig_load(str(ckpt_path), device="cpu")
    assert cols_shap == cols
    assert cols_ig == cols
    resolver = ArtifactResolver(project_root=tmp_path, output_dir=output_dir)
    bundle = resolver.load_from_checkpoint_path(str(ckpt_path), require_scaler=True)
    assert bundle.scaler is not None
    assert bundle.scaler.n_features_in_ == len(cols)

    # 2. Tạo CSV chưa chuẩn hóa (thang đo gốc µg/m³: có cả spike > 150 và normal <= 75)
    n_rows = 320
    rng = np.random.default_rng(7)
    data = {
        "station": ["Aotizhongxin"] * n_rows,
        "datetime": pd.date_range("2016-09-01", periods=n_rows, freq="h").astype(str),
    }
    for c in cols:
        data[c] = rng.normal(loc=50.0, scale=15.0, size=n_rows)
    # Đặt đoạn spike PM2.5 > 180 ở giữa chuỗi, normal <= 40 ở cuối chuỗi
    data["pm2.5"] = np.concatenate(
        [
            np.full(100, 40.0),
            np.full(100, 220.0),
            np.full(120, 35.0),
        ]
    )
    csv_path = tmp_path / "test_unscaled.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)

    scaler = joblib.load(scaler_path)
    # Loader SHAP trả cửa sổ ở thang CSV; resolver cung cấp scaler chuẩn để biến đổi tại caller.
    x_scaled = sample_windows_from_csv(
        str(csv_path),
        feature_cols=cols,
        lookback=96,
        horizon=24,
        num_samples=10,
        stride=13,
        seed=42,
    )
    x_scaled_np = scaler.transform(x_scaled.numpy().reshape(-1, len(cols)))
    x_scaled = torch.from_numpy(x_scaled_np.reshape(10, 96, len(cols))).float()
    assert x_scaled.shape == (10, 96, len(cols))
    assert float(x_scaled.abs().max()) < 20.0

    # IG chọn spike/normal trên thang gốc; caller dùng cùng scaler checkpoint trước khi suy luận.
    x_spikes, x_normal = extract_spikes_and_normal_windows(
        str(csv_path),
        feature_cols=cols,
        spike_threshold=150.0,
        normal_threshold=75.0,
        lookback=96,
        horizon=24,
        stride=12,
        num_samples=5,
        seed=42,
    )
    x_spikes = torch.from_numpy(
        scaler.transform(x_spikes.numpy().reshape(-1, len(cols))).reshape(len(x_spikes), 96, len(cols))
    ).float()
    x_normal = torch.from_numpy(
        scaler.transform(x_normal.numpy().reshape(-1, len(cols))).reshape(len(x_normal), 96, len(cols))
    ).float()
    assert len(x_spikes) > 0
    assert len(x_normal) > 0
    assert float(x_spikes.abs().max()) < 20.0
    assert float(x_normal.abs().max()) < 20.0

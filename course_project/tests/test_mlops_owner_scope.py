"""Bộ kiểm thử TDD cho cơ chế tách luồng 2 người quản lý trên DagsHub.

Xác minh:
1. `MLOpsConfig` nạp `RUN_OWNER`, `MLOPS_SCOPE`, `DAGSHUB_USERNAME` từ env/`.env`,
   tự động sinh tên Experiment riêng ở chế độ `personal` và giữ nguyên bảng chuẩn ở `official`.
2. `DagsHubMLflowTracker` ưu tiên `DAGSHUB_USERNAME` khi collaborator dùng token cá nhân riêng.
3. `ExperimentSyncer` tách riêng run của 2 người (ví dụ `vy` vs `duy`) vào 2 Experiment độc lập,
   gắn đúng tag `bpm25.owner`, tiền tố tên run `[vy]` / `[duy]` và alias `candidate_vy` / `candidate_duy`.
4. `ChampionPromoter` tự động CHẶN ghi đè `champion` & `champion_registry.json` khi đang ở chế độ `personal`,
   và chỉ cho phép thăng hạng ở chế độ `official`.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from src.mlops.config import MLOpsConfig
from src.mlops.promoter import ChampionPromoter
from src.mlops.sync_experiments import ExperimentSyncer
from src.mlops.tracker import DagsHubMLflowTracker
from training_loop import build_model


def _create_dummy_pretrain_artifacts(output_dir: Path) -> None:
    ckpt_dir = output_dir / "checkpoints" / "global"
    rep_dir = output_dir / "reports"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    cols = ["pm2.5"] + [f"f_{i}" for i in range(1, 31)]
    model = build_model("dlinear", 96, 24, 31, torch.device("cpu"), use_wrappers=False)
    ckpt_path = ckpt_dir / "dlinear_multivariate_H24_pretrained.pt"
    torch.save(
        {
            "model_name": "dlinear",
            "mode": "multivariate",
            "lookback": 96,
            "horizon": 24,
            "in_features": 31,
            "feature_cols": cols,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    rng = np.random.default_rng(42)
    scaler = StandardScaler().fit(pd.DataFrame(rng.normal(size=(60, 31)), columns=cols))
    joblib.dump(scaler, ckpt_dir / "scaler_12stations_multivariate.joblib")

    pd.DataFrame(
        [
            {
                "model": "dlinear",
                "mode": "multivariate",
                "horizon": 24,
                "mse_mean": 0.790,
                "rmse_mean": 0.888,
                "mae_mean": 0.590,
                "checkpoint_path": str(ckpt_path),
            }
        ]
    ).to_csv(rep_dir / "global_pretrain_summary_multivariate_H24.csv", index=False)


def test_mlops_config_resolves_personal_vs_official_namespace_and_collaborator_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm tra tách Experiment riêng theo RUN_OWNER và phân biệt chủ repo vs tài khoản xác thực."""
    monkeypatch.setenv("DAGSHUB_OWNER", "tranchivy2005official")
    monkeypatch.setenv("DAGSHUB_REPO", "beijing-pm25-deeplearning")
    monkeypatch.setenv("DAGSHUB_USERNAME", "duy_collab")
    monkeypatch.setenv("DAGSHUB_USER_TOKEN", "tok_duy_123")
    monkeypatch.setenv("RUN_OWNER", "Duy DS")
    monkeypatch.setenv("MLOPS_SCOPE", "personal")

    cfg = MLOpsConfig.from_yaml_and_env(
        config_path=tmp_path / "missing.yaml", env_path=None, load_kaggle_secrets=False
    )
    assert cfg.dagshub_owner == "tranchivy2005official"
    assert cfg.auth_username == "duy_collab"
    assert cfg.normalized_run_owner == "duy-ds"
    assert cfg.experiment_scope == "personal"
    assert cfg.resolve_experiment_name("pretrain") == "BPM25_duy-ds_Global_Pretraining"
    assert cfg.resolve_experiment_name("finetune") == "BPM25_duy-ds_Station_Finetuning"
    assert cfg.resolve_experiment_name("ablation_xai") == "BPM25_duy-ds_Ablation_And_XAI"
    assert cfg.resolve_candidate_alias() == "candidate_duy-ds"
    assert cfg.format_run_name("pretrain_patchtst") == "[duy-ds] pretrain_patchtst"

    # Khi chuyển sang official: dùng đúng 3 bảng chính thức nhưng vẫn giữ tiền tố & tag owner
    monkeypatch.setenv("MLOPS_SCOPE", "official")
    cfg_off = MLOpsConfig.from_yaml_and_env(
        config_path=tmp_path / "missing.yaml", env_path=None, load_kaggle_secrets=False
    )
    assert cfg_off.resolve_experiment_name("pretrain") == "BPM25_Global_Pretraining"
    assert cfg_off.format_run_name("pretrain_patchtst") == "[duy-ds] pretrain_patchtst"


def test_experiment_syncer_isolates_two_owners_and_blocks_champion_promotion_in_personal_scope(
    tmp_path: Path,
) -> None:
    """Hai người (vy và duy) ở scope personal phải vào 2 experiment riêng và không đụng champion."""
    output_dir = tmp_path / "outputs"
    _create_dummy_pretrain_artifacts(output_dir)
    db_uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    art_root = (tmp_path / "mlruns" / "artifacts").as_posix()

    cfg_vy = MLOpsConfig(
        dagshub_owner="owner",
        dagshub_repo="repo",
        dagshub_token="",
        run_owner="vy",
        experiment_scope="personal",
        offline_fallback=True,
        local_tracking_uri=db_uri,
        local_artifact_root=art_root,
    )
    cfg_duy = MLOpsConfig(
        dagshub_owner="owner",
        dagshub_repo="repo",
        dagshub_token="",
        run_owner="duy",
        experiment_scope="personal",
        offline_fallback=True,
        local_tracking_uri=db_uri,
        local_artifact_root=art_root,
    )

    tracker_vy = DagsHubMLflowTracker(cfg_vy, project_root=tmp_path)
    tracker_vy.configure()
    syncer_vy = ExperimentSyncer(tracker=tracker_vy, project_root=tmp_path, output_dir=output_dir)
    res_vy = syncer_vy.sync_pretraining()
    assert res_vy["synced"] == 1

    tracker_duy = DagsHubMLflowTracker(cfg_duy, project_root=tmp_path)
    tracker_duy.configure()
    syncer_duy = ExperimentSyncer(tracker=tracker_duy, project_root=tmp_path, output_dir=output_dir)
    res_duy = syncer_duy.sync_pretraining()
    assert res_duy["synced"] == 1

    client = tracker_vy.get_client()
    exp_vy = client.get_experiment_by_name("BPM25_vy_Global_Pretraining")
    exp_duy = client.get_experiment_by_name("BPM25_duy_Global_Pretraining")
    assert exp_vy is not None
    assert exp_duy is not None
    assert exp_vy.experiment_id != exp_duy.experiment_id

    runs_vy = client.search_runs([exp_vy.experiment_id])
    runs_duy = client.search_runs([exp_duy.experiment_id])
    assert len(runs_vy) == 1
    assert len(runs_duy) == 1
    assert runs_vy[0].data.tags.get("bpm25.owner") == "vy"
    assert runs_vy[0].data.tags.get("bpm25.scope") == "personal"
    assert runs_vy[0].info.run_name.startswith("[vy] ")
    assert runs_duy[0].data.tags.get("bpm25.owner") == "duy"
    assert runs_duy[0].info.run_name.startswith("[duy] ")

    # Kiểm tra alias tách riêng trong Model Registry
    mv_vy = client.get_model_version_by_alias("BPM25_DLinear_multivariate_H24", "candidate_vy")
    mv_duy = client.get_model_version_by_alias("BPM25_DLinear_multivariate_H24", "candidate_duy")
    assert mv_vy.version != mv_duy.version

    # Ở scope personal: ChampionPromoter PHẢI chặn thăng hạng champion và không tạo champion_registry.json
    promoter_personal = ChampionPromoter(
        tracker=tracker_vy, project_root=tmp_path, output_dir=output_dir
    )
    blocked = promoter_personal.promote_all()
    assert blocked.get("skipped") is True
    assert blocked.get("reason") == "personal_scope_blocks_champion_promotion"
    assert not (output_dir / "reports" / "champion_registry.json").exists()

    # Khi chuyển sang official: ChampionPromoter thăng hạng bình thường và lưu promoted_by
    cfg_official = MLOpsConfig(
        dagshub_owner="owner",
        dagshub_repo="repo",
        dagshub_token="",
        run_owner="vy",
        experiment_scope="official",
        offline_fallback=True,
        local_tracking_uri=db_uri,
        local_artifact_root=art_root,
    )
    tracker_off = DagsHubMLflowTracker(cfg_official, project_root=tmp_path)
    tracker_off.configure()
    promoter_off = ChampionPromoter(
        tracker=tracker_off, project_root=tmp_path, output_dir=output_dir
    )
    promoted = promoter_off.promote_all()
    assert promoted["multivariate_H24"]["promoted"] is True
    assert promoted["multivariate_H24"]["promoted_by"] == "vy"
    assert (output_dir / "reports" / "champion_registry.json").exists()

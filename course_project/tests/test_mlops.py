"""Bộ kiểm thử đơn vị và tích hợp (TDD) cho phân hệ MLOps (DagsHub + DVC + MLflow).

Kiểm chứng toàn bộ hành vi thật của:
- MLOpsConfig (nạp YAML + .env, xác thực giao thức DVC, sinh URI DagsHub).
- DagsHubMLflowTracker (cấu hình remote URI, Basic Auth, fallback local an toàn).
- ExperimentSyncer (đồng bộ Pre-training 3 seeds + epoch curves, Fine-tuning 12 trạm,
  Ablation & XAI, Model Registry và tính lũy đẳng idempotent).
- ArtifactResolver (nạp đồng bộ checkpoint + scaler, kiểm tra lệch số chiều đặc trưng,
  hỗ trợ cả RevINModelWrapper và ResidualAnchorWrapper, fallback DVC pull).
- DagsHubDVCConfigurator (tạo lệnh cấu hình DVC remote S3/HTTPS tách biệt bí mật).
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.preprocessing import StandardScaler

from src.mlops.artifact_resolver import ArtifactResolver
from src.mlops.config import MLOpsConfig
from src.mlops.dvc_setup import DagsHubDVCConfigurator, resolve_dvc_executable
from src.mlops.sync_experiments import ExperimentSyncer
from src.mlops.tracker import DagsHubMLflowTracker
from training_loop import build_model


@pytest.fixture(autouse=True)
def isolate_mlflow_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cô lập test local khỏi Kaggle/DagsHub credentials và URI của tiến trình cha."""
    for key in (
        "DAGSHUB_OWNER",
        "DAGSHUB_REPO",
        "DAGSHUB_TOKEN",
        "DAGSHUB_USER_TOKEN",
        "MLFLOW_TRACKING_URI",
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
    ):
        monkeypatch.delenv(key, raising=False)
    import src.utils.exp_backup as exp_backup

    monkeypatch.setattr(exp_backup, "load_env_file", lambda *args, **kwargs: {})


def _make_sample_config(tmp_path: Path) -> Path:
    cfg = {
        "paths": {
            "data_dir": str(tmp_path / "data/preprocess"),
            "output_dir": str(tmp_path / "outputs"),
        },
        "mlops": {
            "dagshub_owner": "yaml_owner",
            "dagshub_repo": "yaml_repo",
            "dvc_remote_name": "dagshub",
            "dvc_protocol": "s3",
            "tracking_uri": "",
            "offline_fallback": True,
            "local_tracking_uri": f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}",
            "local_artifact_root": (tmp_path / "mlruns" / "artifacts").as_posix(),
            "experiments": {
                "pretrain": "BPM25_Global_Pretraining",
                "finetune": "BPM25_Station_Finetuning",
                "ablation_xai": "BPM25_Ablation_And_XAI",
            },
            "registry": {
                "enabled": True,
                "model_prefix": "BPM25",
                "default_alias": "candidate",
                "champion_alias": "champion",
                "log_checkpoint_artifact": True,
                "nested_runs": True,
            },
        },
    }
    cfg_path = tmp_path / "default.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def _create_fake_checkpoint_and_scaler(
    output_dir: Path,
    model_name: str = "dlinear",
    mode: str = "multivariate",
    horizon: int = 24,
    in_features: int = 31,
    scaler_features: int = 31,
) -> tuple[Path, Path, list[str]]:
    ckpt_dir = output_dir / "checkpoints" / "global"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    feature_cols = ["pm2.5"] + [f"f_{i}" for i in range(1, in_features)]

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
            "feature_cols": feature_cols,
            "dropout": 0.4,
            "seed": 42,
            "best_epoch": 3,
            "best_dev_loss": 0.25,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    scaler_cols = ["pm2.5"] + [f"f_{i}" for i in range(1, scaler_features)]
    df_fit = pd.DataFrame(
        np.random.default_rng(42).normal(size=(50, scaler_features)),
        columns=scaler_cols,
    )
    scaler = StandardScaler().fit(df_fit)
    scaler_path = ckpt_dir / f"scaler_12stations_{mode}.joblib"
    joblib.dump(scaler, scaler_path)
    return ckpt_path, scaler_path, feature_cols


def test_mlops_config_loads_yaml_and_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = _make_sample_config(tmp_path)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DAGSHUB_OWNER=env_user\nDAGSHUB_REPO=pm25_dagshub\nDAGSHUB_USER_TOKEN=secret_tok_123\nDAGSHUB_DVC_PROTOCOL=https\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("DAGSHUB_OWNER", raising=False)
    monkeypatch.delenv("DAGSHUB_REPO", raising=False)
    monkeypatch.delenv("DAGSHUB_USER_TOKEN", raising=False)
    monkeypatch.delenv("DAGSHUB_DVC_PROTOCOL", raising=False)

    cfg = MLOpsConfig.from_yaml_and_env(config_path=cfg_path, env_path=env_file)

    assert cfg.dagshub_owner == "env_user"
    assert cfg.dagshub_repo == "pm25_dagshub"
    assert cfg.dagshub_token == "secret_tok_123"
    assert cfg.dvc_protocol == "https"
    assert cfg.resolved_remote_tracking_uri == "https://dagshub.com/env_user/pm25_dagshub.mlflow"
    assert cfg.dvc_remote_url == "https://dagshub.com/env_user/pm25_dagshub.dvc"


def test_mlops_config_builds_s3_dvc_endpoint_and_rejects_bad_protocol(tmp_path: Path) -> None:
    cfg = MLOpsConfig(
        dagshub_owner="alice",
        dagshub_repo="pm25-repo",
        dvc_protocol="s3",
    )
    assert cfg.dvc_remote_url == "s3://dvc"
    assert cfg.dvc_s3_endpoint_url == "https://dagshub.com/alice/pm25-repo.s3"

    with pytest.raises(ValueError):
        MLOpsConfig(dagshub_owner="alice", dagshub_repo="pm25-repo", dvc_protocol="ftp")  # type: ignore[arg-type]


def test_tracker_falls_back_to_local_when_token_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = _make_sample_config(tmp_path)
    monkeypatch.delenv("DAGSHUB_USER_TOKEN", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)

    cfg = MLOpsConfig.from_yaml_and_env(config_path=cfg_path, env_path=tmp_path / "missing.env")
    tracker = DagsHubMLflowTracker(cfg)
    active_uri = tracker.configure()

    assert tracker.is_remote is False
    assert active_uri.startswith("sqlite:///")
    assert mlflow.get_tracking_uri() == active_uri


def test_tracker_raises_without_token_when_fallback_disabled(tmp_path: Path) -> None:
    cfg = MLOpsConfig(
        dagshub_owner="alice",
        dagshub_repo="pm25-repo",
        dagshub_token="",
        offline_fallback=False,
    )
    tracker = DagsHubMLflowTracker(cfg)
    with pytest.raises(ValueError, match="DAGSHUB_USER_TOKEN"):
        tracker.configure()


def test_tracker_configures_remote_dagshub_uri_and_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.mlops.tracker as tracker_module

    class FakeMlflowClient:
        """Client giả lập để kiểm tra cấu hình remote mà không gọi mạng thật."""

        def __init__(self, tracking_uri: str) -> None:
            self.tracking_uri = tracking_uri

        def search_experiments(self, max_results: int) -> list[object]:
            """Xác nhận probe remote thành công trong kiểm thử cô lập."""
            assert self.tracking_uri == "https://dagshub.com/alice/pm25-repo.mlflow"
            assert max_results == 1
            return []

    monkeypatch.setattr(tracker_module, "MlflowClient", FakeMlflowClient)
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "")

    cfg = MLOpsConfig(
        dagshub_owner="alice",
        dagshub_repo="pm25-repo",
        dagshub_token="tok_abc_999",
        offline_fallback=True,
    )
    tracker = DagsHubMLflowTracker(cfg)
    active_uri = tracker.configure()

    assert tracker.is_remote is True
    assert active_uri == "https://dagshub.com/alice/pm25-repo.mlflow"
    assert os.environ["MLFLOW_TRACKING_USERNAME"] == "alice"
    assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "tok_abc_999"


def test_kaggle_secrets_load_without_exposing_values(monkeypatch: pytest.MonkeyPatch) -> None:
    secrets = {
        "DAGSHUB_TOKEN": "kaggle-secret-token",
        "DAGSHUB_OWNER": "kaggle-owner",
        "DAGSHUB_REPO": "kaggle-repo",
    }

    class FakeUserSecretsClient:
        """Client giả lập Kaggle Secrets cho kiểm thử không cần runtime Kaggle."""

        def get_secret(self, name: str) -> str:
            """Trả bí mật giả lập hoặc báo thiếu khóa."""
            if name not in secrets:
                raise KeyError(name)
            return secrets[name]

    monkeypatch.setitem(
        sys.modules,
        "kaggle_secrets",
        types.SimpleNamespace(UserSecretsClient=FakeUserSecretsClient),
    )
    for key in ("DAGSHUB_TOKEN", "DAGSHUB_USER_TOKEN", "DAGSHUB_OWNER", "DAGSHUB_REPO"):
        monkeypatch.delenv(key, raising=False)

    loaded = MLOpsConfig.load_kaggle_secrets()

    assert os.environ["DAGSHUB_TOKEN"] == "kaggle-secret-token"
    assert os.environ["DAGSHUB_USER_TOKEN"] == "kaggle-secret-token"
    assert os.environ["DAGSHUB_OWNER"] == "kaggle-owner"
    assert os.environ["DAGSHUB_REPO"] == "kaggle-repo"
    assert all(value == "present" for value in loaded.values())
    assert "kaggle-secret-token" not in repr(loaded)


@pytest.mark.parametrize(
    "remote_error",
    [ConnectionError("network dropped"), MlflowException("authentication failed")],
    ids=["connection-drop", "authentication-error"],
)
def test_tracker_retries_locally_after_remote_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    remote_error: Exception,
) -> None:
    import src.mlops.tracker as tracker_module

    class FakeMlflowClient:
        """Client MLflow giả lập bắt tay remote thành công mà không dùng mạng."""

        def __init__(self, tracking_uri: str) -> None:
            self.tracking_uri = tracking_uri

        def search_experiments(self, max_results: int) -> list[object]:
            """Giả lập truy vấn kiểm tra kết nối remote thành công."""
            return []

    monkeypatch.setattr(tracker_module, "MlflowClient", FakeMlflowClient)
    cfg = MLOpsConfig(
        dagshub_owner="offline-owner",
        dagshub_repo="offline-repo",
        dagshub_token="test-token",
        local_tracking_uri=f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}",
        local_artifact_root=(tmp_path / "mlruns" / "artifacts").as_posix(),
        offline_fallback=True,
    )
    tracker = DagsHubMLflowTracker(cfg, project_root=tmp_path)
    tracker.configure()
    attempts = 0

    def operation() -> str:
        """Mô phỏng lỗi mạng một lần rồi đọc URI sau fallback local."""
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise remote_error
        return mlflow.get_tracking_uri()

    result = tracker.run_with_fallback(operation)

    assert attempts == 2
    assert result.startswith("sqlite:/")
    assert tracker.is_remote is False
    assert tracker.active_tracking_uri == result


def test_publisher_requires_opt_in_and_never_pushes_main(tmp_path: Path) -> None:
    from src.mlops.dagshub_sync import DagsHubPipelinePublisher

    cfg = MLOpsConfig(
        dagshub_owner="owner",
        dagshub_repo="repo",
        dagshub_token="token",
    )
    publisher = DagsHubPipelinePublisher(config=cfg, project_root=tmp_path)
    report = publisher.run(
        branch="feat/test",
        skip_dvc=True,
        skip_mlflow=True,
        skip_promote=True,
        enable_git_push=False,
    )
    assert report["steps"]["dagshub_git_sync"].startswith("skipped")

    with pytest.raises(ValueError, match="Từ chối push Git lên nhánh main"):
        publisher._sync_course_project_tree_to_dagshub(branch="refs/heads/Main")


def test_experiment_syncer_logs_pretrain_nested_seeds_registry_and_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DAGSHUB_USER_TOKEN", raising=False)
    cfg_path = _make_sample_config(tmp_path)
    output_dir = tmp_path / "outputs"
    report_dir = output_dir / "reports"
    log_dir = output_dir / "logs"
    report_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path, _, _ = _create_fake_checkpoint_and_scaler(
        output_dir, model_name="dlinear", mode="multivariate", horizon=24
    )

    summary_df = pd.DataFrame(
        [
            {
                "model": "dlinear",
                "mode": "multivariate",
                "horizon": 24,
                "in_features": 31,
                "num_seeds": 3,
                "seeds": "42,1024,2026",
                "trainable_params": 4700,
                "train_mse_mean": 0.55,
                "dev_mse_mean": 0.22,
                "mse_mean": 0.868776,
                "mse_std": 0.030116,
                "rmse_mean": 0.931987,
                "rmse_std": 0.016236,
                "mae_mean": 0.612120,
                "mae_std": 0.009809,
                "train_time_mean_sec": 26.7,
                "peak_vram_max_mb": 44.15,
                "checkpoint_path": str(ckpt_path),
            }
        ]
    )
    summary_df.to_csv(report_dir / "global_pretrain_summary_multivariate_H24.csv", index=False)

    runs_rows = []
    for seed, mse_v, mae_v in [(42, 0.88, 0.61), (1024, 0.87, 0.62), (2026, 0.85, 0.60)]:
        runs_rows.append(
            {
                "model": "dlinear",
                "mode": "multivariate",
                "horizon": 24,
                "seed": seed,
                "best_epoch": 2,
                "best_dev_loss": 0.21,
                "train_mse": 0.55,
                "train_dev_mse": 0.64,
                "dev_mse": 0.21,
                "test_mse": mse_v,
                "test_rmse": mse_v**0.5,
                "test_mae": mae_v,
                "train_time_sec": 25.0,
                "peak_vram_mb": 44.0,
                "checkpoint_path": str(ckpt_path),
            }
        )
        pd.DataFrame(
            [
                {"epoch": 1, "train_loss": 0.70, "train_dev_mse": 0.68, "dev_mse": 0.25, "dev_mae": 0.35, "lr": 5e-4},
                {"epoch": 2, "train_loss": 0.55, "train_dev_mse": 0.64, "dev_mse": 0.21, "dev_mae": 0.31, "lr": 2e-4},
            ]
        ).to_csv(log_dir / f"pretrain_dlinear_multivariate_H24_seed{seed}.csv", index=False)
    pd.DataFrame(runs_rows).to_csv(report_dir / "global_pretrain_runs_multivariate_H24.csv", index=False)

    cfg = MLOpsConfig.from_yaml_and_env(config_path=cfg_path, env_path=tmp_path / "none.env")
    tracker = DagsHubMLflowTracker(cfg)
    syncer = ExperimentSyncer(tracker=tracker, project_root=tmp_path, output_dir=output_dir)

    res1 = syncer.sync_pretraining()
    assert res1["synced"] == 1
    assert res1["skipped"] == 0

    client = MlflowClient(tracking_uri=tracker.active_tracking_uri)
    exp = client.get_experiment_by_name("BPM25_Global_Pretraining")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    parent_runs = [r for r in runs if "mlflow.parentRunId" not in r.data.tags]
    child_runs = [r for r in runs if "mlflow.parentRunId" in r.data.tags]

    assert len(parent_runs) == 1
    assert len(child_runs) == 3
    parent = parent_runs[0]
    assert parent.data.metrics["test_mse_mean"] == pytest.approx(0.868776)
    assert "sync_fingerprint" in parent.data.tags

    # Kiểm tra log lịch sử loss theo từng epoch ở nested child run
    dev_history = client.get_metric_history(child_runs[0].info.run_id, "epoch_dev_mse")
    assert [m.step for m in dev_history] == [1, 2]

    # Kiểm tra artifact bundle (checkpoint + scaler + manifest) đã được lưu trong parent run
    bundle_files = [a.path for a in client.list_artifacts(parent.info.run_id, "model_bundle")]
    assert any(p.endswith(".pt") for p in bundle_files)
    assert any(p.endswith(".joblib") for p in bundle_files)
    assert any(p.endswith("bundle_manifest.json") for p in bundle_files)

    # Kiểm tra đã đăng ký vào Model Registry
    versions = client.search_model_versions("name='BPM25_DLinear_multivariate_H24'")
    assert len(versions) == 1

    # Kiểm tra tính idempotent: chạy lại lần 2 sẽ skip
    res2 = syncer.sync_pretraining()
    assert res2["synced"] == 0
    assert res2["skipped"] == 1

    # Chạy với force=True sẽ đẩy bản mới
    res3 = syncer.sync_pretraining(force=True)
    assert res3["synced"] == 1


def test_experiment_syncer_logs_finetuning_ablation_and_xai(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DAGSHUB_USER_TOKEN", raising=False)
    cfg_path = _make_sample_config(tmp_path)
    output_dir = tmp_path / "outputs"
    report_dir = output_dir / "reports"
    ablation_dir = output_dir / "ablation"
    log_dir = output_dir / "logs"
    for d in (report_dir, ablation_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {
                "ckpt_source": "wp03",
                "model": "patchtst",
                "mode": "multivariate",
                "horizon": 24,
                "freeze_backbone": True,
                "mean_before_mse": 0.9517,
                "mean_after_mse": 0.9438,
                "avg_mse_gain_pct": 0.802,
                "mean_before_mae": 0.625,
                "mean_after_mae": 0.624,
                "avg_mae_gain_pct": 0.118,
                "stations_improved": "12/12",
            }
        ]
    ).to_csv(report_dir / "before_vs_after_by_model_multivariate_H24.csv", index=False)

    pd.DataFrame(
        [
            {
                "ckpt_source": "wp03",
                "model": "patchtst",
                "station": "Aotizhongxin",
                "mode": "multivariate",
                "horizon": 24,
                "best_epoch": 2,
                "before_mse": 0.90,
                "after_mse": 0.88,
                "mse_improvement_pct": 2.22,
                "before_mae": 0.60,
                "after_mae": 0.59,
                "mae_improvement_pct": 1.67,
            }
        ]
    ).to_csv(report_dir / "before_vs_after_by_station_multivariate_H24.csv", index=False)

    (ablation_dir / "ablation_report_summary.md").write_text("# Summary\nOK", encoding="utf-8")
    (ablation_dir / "ablation_contracts.json").write_text("[]", encoding="utf-8")
    (report_dir / "shap_global_importance.json").write_text(
        json.dumps({"top_features": {"pm2.5": 1.05, "dewp": 0.02}}), encoding="utf-8"
    )
    (report_dir / "ig_smog_spikes_attribution.json").write_text(
        json.dumps({"mean_convergence_delta": 0.03, "top_attributions": {"pm2.5": 2.1}}),
        encoding="utf-8",
    )
    (report_dir / "shap_global_importance.png").write_bytes(b"PNG_FAKE")

    cfg = MLOpsConfig.from_yaml_and_env(config_path=cfg_path, env_path=tmp_path / "none.env")
    tracker = DagsHubMLflowTracker(cfg)
    syncer = ExperimentSyncer(tracker=tracker, project_root=tmp_path, output_dir=output_dir)

    ft_res = syncer.sync_finetuning()
    ab_res = syncer.sync_ablation_and_xai()

    assert ft_res["synced"] == 1
    assert ab_res["synced"] == 1

    client = MlflowClient(tracking_uri=tracker.active_tracking_uri)
    ft_exp = client.get_experiment_by_name("BPM25_Station_Finetuning")
    ab_exp = client.get_experiment_by_name("BPM25_Ablation_And_XAI")
    assert ft_exp is not None and ab_exp is not None
    assert len(client.search_runs([ft_exp.experiment_id])) == 2  # 1 parent + 1 station
    ab_runs = client.search_runs([ab_exp.experiment_id])
    assert len(ab_runs) == 1
    assert ab_runs[0].data.metrics["xai_ig_mean_convergence_delta"] == pytest.approx(0.03)


def test_artifact_resolver_loads_wrapped_models_and_validates_scaler(tmp_path: Path) -> None:
    output_dir = tmp_path / "outputs"
    _create_fake_checkpoint_and_scaler(
        output_dir, model_name="dlinear", mode="multivariate", horizon=24, in_features=31, scaler_features=31
    )
    _create_fake_checkpoint_and_scaler(
        output_dir, model_name="lstm", mode="multivariate", horizon=24, in_features=31, scaler_features=31
    )

    resolver = ArtifactResolver(project_root=tmp_path, output_dir=output_dir)

    for m_name in ("dlinear", "lstm"):
        bundle = resolver.load_model_bundle(model_name=m_name, mode="multivariate", horizon=24)
        assert bundle.source == "local"
        assert bundle.scaler is not None
        assert bundle.scaler.n_features_in_ == 31
        assert len(bundle.feature_cols) == 31
        with torch.no_grad():
            out = bundle.model(torch.randn(2, 96, 31))
        assert out.shape == (2, 24, 1)


def test_artifact_resolver_rejects_mismatched_scaler_dimensions(tmp_path: Path) -> None:
    output_dir = tmp_path / "outputs"
    _create_fake_checkpoint_and_scaler(
        output_dir, model_name="dlinear", mode="multivariate", horizon=24, in_features=31, scaler_features=30
    )
    resolver = ArtifactResolver(project_root=tmp_path, output_dir=output_dir)

    with pytest.raises(ValueError, match="Số đặc trưng"):
        resolver.load_model_bundle(model_name="dlinear", mode="multivariate", horizon=24)


def test_artifact_resolver_invokes_dvc_pull_when_local_missing(tmp_path: Path) -> None:
    output_dir = tmp_path / "outputs"
    called_targets: list[str] = []

    def fake_dvc_pull(target: Path) -> bool:
        called_targets.append(str(target))
        _create_fake_checkpoint_and_scaler(
            output_dir, model_name="dlinear", mode="multivariate", horizon=24, in_features=31, scaler_features=31
        )
        return True

    resolver = ArtifactResolver(
        project_root=tmp_path, output_dir=output_dir, dvc_pull_fn=fake_dvc_pull
    )
    bundle = resolver.load_model_bundle(model_name="dlinear", mode="multivariate", horizon=24)

    assert len(called_targets) >= 1
    assert bundle.source == "dvc"


def test_artifact_resolver_station_seed42_vs_legacy_and_explicit_seed_isolation(
    tmp_path: Path,
) -> None:
    """Kiểm tra phân giải đường dẫn checkpoint trạm: v3 seed42 mặc định, fallback legacy chỉ cho seed=42."""
    output_dir = tmp_path / "outputs"
    station_dir = output_dir / "checkpoints" / "stations" / "Dongsi"
    resolver = ArtifactResolver(project_root=tmp_path, output_dir=output_dir)

    seed42_path = station_dir / "patchtst_wp03_multivariate_H24_seed42_finetuned.pt"
    seed1024_path = station_dir / "patchtst_wp03_multivariate_H24_seed1024_finetuned.pt"
    legacy_path = station_dir / "patchtst_wp03_multivariate_H24_finetuned.pt"

    # 1. Fresh clone (chưa có tệp nào trên đĩa): seed=None phải nhắm canonical v3 _seed42_finetuned.pt
    assert (
        resolver._resolve_checkpoint_path(
            "patchtst", "multivariate", 24, station="Dongsi", seed=None
        )
        == seed42_path
    )
    assert (
        resolver._resolve_checkpoint_path(
            "patchtst", "multivariate", 24, station="Dongsi", seed=42
        )
        == seed42_path
    )
    assert (
        resolver._resolve_checkpoint_path(
            "patchtst", "multivariate", 24, station="Dongsi", seed=1024
        )
        == seed1024_path
    )

    # 2. Chỉ có tệp legacy trên đĩa: seed=None và seed=42 fallback sang legacy; seed=1024 tuyệt đối KHÔNG fallback
    station_dir.mkdir(parents=True, exist_ok=True)
    legacy_path.write_bytes(b"legacy-v2")
    assert (
        resolver._resolve_checkpoint_path(
            "patchtst", "multivariate", 24, station="Dongsi", seed=None
        )
        == legacy_path
    )
    assert (
        resolver._resolve_checkpoint_path(
            "patchtst", "multivariate", 24, station="Dongsi", seed=42
        )
        == legacy_path
    )
    assert (
        resolver._resolve_checkpoint_path(
            "patchtst", "multivariate", 24, station="Dongsi", seed=1024
        )
        == seed1024_path
    )

    # 3. Khi cả seed42 và legacy đều tồn tại: seed=None và seed=42 ưu tiên seed42; seed=1024 vẫn nghiêm ngặt seed1024
    seed42_path.write_bytes(b"v3-seed42")
    assert (
        resolver._resolve_checkpoint_path(
            "patchtst", "multivariate", 24, station="Dongsi", seed=None
        )
        == seed42_path
    )
    assert (
        resolver._resolve_checkpoint_path(
            "patchtst", "multivariate", 24, station="Dongsi", seed=42
        )
        == seed42_path
    )
    assert (
        resolver._resolve_checkpoint_path(
            "patchtst", "multivariate", 24, station="Dongsi", seed=1024
        )
        == seed1024_path
    )


def test_dvc_configurator_generates_secret_safe_commands() -> None:
    cfg_s3 = MLOpsConfig(
        dagshub_owner="vytran",
        dagshub_repo="pm25-mlops",
        dagshub_token="tok_secret",
        dvc_protocol="s3",
    )
    conf = DagsHubDVCConfigurator(cfg_s3)
    cmds = conf.build_remote_commands()
    joined = [" ".join(c) for c in cmds]

    assert any("remote add -f -d dagshub s3://dvc" in s for s in joined)
    assert any("endpointurl https://dagshub.com/vytran/pm25-mlops.s3" in s for s in joined)
    # Bí mật CHỈ được phép đi kèm cờ --local
    for cmd_str in joined:
        if "tok_secret" in cmd_str:
            assert "--local" in cmd_str

    cfg_https = MLOpsConfig(
        dagshub_owner="vytran",
        dagshub_repo="pm25-mlops",
        dagshub_token="tok_secret",
        dvc_protocol="https",
    )
    cmds_https = [" ".join(c) for c in DagsHubDVCConfigurator(cfg_https).build_remote_commands()]
    assert any("https://dagshub.com/vytran/pm25-mlops.dvc" in s for s in cmds_https)
    for cmd_str in cmds_https:
        if "tok_secret" in cmd_str:
            assert "--local" in cmd_str


def test_resolve_dvc_executable_finds_venv_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import src.mlops.dvc_setup as dvc_setup
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / ("dvc.exe" if os.name == "nt" else "dvc")
    executable.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "executable", str(bin_dir / "python"))
    monkeypatch.setattr(dvc_setup.shutil, "which", lambda _: None)
    assert dvc_setup.resolve_dvc_executable() == str(executable)


def test_gdrive_upload_skips_without_noninteractive_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Thiếu credentials thì bỏ qua upload và không khởi tạo OAuth tương tác."""
    import builtins
    import src.utils.exp_backup as exp_backup

    for key in (
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "GDRIVE_SERVICE_ACCOUNT_JSON",
        "GDRIVE_OAUTH_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)
    def fail_if_input_called(*args: object, **kwargs: object) -> None:
        pytest.fail("Backup Google Drive không được yêu cầu nhập dữ liệu tương tác.")

    monkeypatch.setattr(builtins, "input", fail_if_input_called)
    manager = exp_backup.ExperimentBackupManager(
        project_root=tmp_path,
        mlruns_dir=tmp_path / "mlruns_test",
        output_dir=tmp_path / "outputs_test",
        backup_dir=tmp_path / "backups_test",
    )
    result = manager.upload_to_gdrive([tmp_path / "backup.zip"])

    assert result == []
    assert "[SKIP] Không tìm thấy Google Drive non-interactive credentials" in capsys.readouterr().out


def test_gdrive_upload_refreshes_oauth_token_without_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OAuth refresh token phải refresh qua Request mà không gọi luồng trình duyệt."""
    import sys
    import types
    import src.utils.exp_backup as exp_backup
    monkeypatch.setattr(exp_backup, "load_env_file", lambda *args, **kwargs: {})

    for key in ("GDRIVE_SERVICE_ACCOUNT_JSON", "GDRIVE_OAUTH_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GDRIVE_CLIENT_ID", "client-id")
    monkeypatch.setenv("GDRIVE_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("GDRIVE_REFRESH_TOKEN", "refresh-token")

    calls: dict[str, object] = {}

    class FakeCredentials:
        def __init__(self, **kwargs: object) -> None:
            calls["credential_kwargs"] = kwargs

        def refresh(self, request: object) -> None:
            calls["refresh_request"] = request

    class FakeRequest:
        pass

    class FakeMediaFileUpload:
        def __init__(self, path: str, **kwargs: object) -> None:
            calls["media_path"] = path

    class FakeFiles:
        def create(self, **kwargs: object) -> "FakeFiles":
            calls["create_kwargs"] = kwargs
            return self

        def execute(self) -> dict[str, str]:
            return {"id": "uploaded-id"}

    class FakeDriveService:
        def files(self) -> FakeFiles:
            return FakeFiles()

    def fake_build(*args: object, **kwargs: object) -> FakeDriveService:
        calls["build_kwargs"] = kwargs
        return FakeDriveService()

    google_module = types.ModuleType("google")
    google_module.__path__ = []  # type: ignore[attr-defined]
    auth_module = types.ModuleType("google.auth")
    auth_module.__path__ = []  # type: ignore[attr-defined]
    transport_module = types.ModuleType("google.auth.transport")
    transport_module.__path__ = []  # type: ignore[attr-defined]
    requests_module = types.ModuleType("google.auth.transport.requests")
    requests_module.Request = FakeRequest  # type: ignore[attr-defined]
    oauth2_module = types.ModuleType("google.oauth2")
    oauth2_module.__path__ = []  # type: ignore[attr-defined]
    credentials_module = types.ModuleType("google.oauth2.credentials")
    credentials_module.Credentials = FakeCredentials  # type: ignore[attr-defined]
    service_account_module = types.ModuleType("google.oauth2.service_account")
    service_account_module.Credentials = types.SimpleNamespace()  # type: ignore[attr-defined]
    googleapiclient_module = types.ModuleType("googleapiclient")
    googleapiclient_module.__path__ = []  # type: ignore[attr-defined]
    discovery_module = types.ModuleType("googleapiclient.discovery")
    discovery_module.build = fake_build  # type: ignore[attr-defined]
    http_module = types.ModuleType("googleapiclient.http")
    http_module.MediaFileUpload = FakeMediaFileUpload  # type: ignore[attr-defined]
    fake_modules = {
        "google": google_module,
        "google.auth": auth_module,
        "google.auth.transport": transport_module,
        "google.auth.transport.requests": requests_module,
        "google.oauth2": oauth2_module,
        "google.oauth2.credentials": credentials_module,
        "google.oauth2.service_account": service_account_module,
        "googleapiclient": googleapiclient_module,
        "googleapiclient.discovery": discovery_module,
        "googleapiclient.http": http_module,
    }
    for key, module in fake_modules.items():
        monkeypatch.setitem(sys.modules, key, module)

    backup_file = tmp_path / "backup.zip"
    backup_file.write_bytes(b"zip-test")
    manager = exp_backup.ExperimentBackupManager(project_root=tmp_path)

    uploaded = manager.upload_to_gdrive([backup_file])

    assert uploaded == ["uploaded-id"]
    assert isinstance(calls["refresh_request"], FakeRequest)
    credential_kwargs = calls["credential_kwargs"]
    assert credential_kwargs["refresh_token"] == "refresh-token"  # type: ignore[index]
    assert calls["build_kwargs"]["cache_discovery"] is False  # type: ignore[index]
    assert "google.colab.auth" not in sys.modules
    assert "kaggle_secrets" not in sys.modules


@pytest.mark.parametrize("credential_kind", ["service_account_json", "service_account_path", "access_token"])
def test_gdrive_upload_supports_noninteractive_service_account_and_access_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    credential_kind: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Service Account JSON/path và access token khởi tạo client mà không mở OAuth prompt."""
    import sys
    import types
    import json as json_module
    import src.utils.exp_backup as exp_backup

    for key in (
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "GDRIVE_SERVICE_ACCOUNT_JSON",
        "GDRIVE_OAUTH_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)

    service_account_payload = json_module.dumps(
        {"type": "service_account", "project_id": "unit-test"}
    )
    if credential_kind == "service_account_json":
        monkeypatch.setenv("GDRIVE_SERVICE_ACCOUNT_JSON", service_account_payload)
    elif credential_kind == "service_account_path":
        credentials_path = tmp_path / "service-account.json"
        credentials_path.write_text(service_account_payload, encoding="utf-8")
        monkeypatch.setenv("GDRIVE_SERVICE_ACCOUNT_JSON", str(credentials_path))
    else:
        monkeypatch.setenv("GDRIVE_OAUTH_TOKEN", "unit-test-access-token")

    calls: dict[str, object] = {}

    class FakeCredentials:
        def __init__(self, **kwargs: object) -> None:
            calls["oauth_credentials"] = kwargs

    class FakeServiceAccountCredentials:
        @staticmethod
        def from_service_account_info(info: dict[str, object], **kwargs: object) -> object:
            calls["service_account_info"] = info
            return FakeServiceAccountCredential()

        @staticmethod
        def from_service_account_file(path: str, **kwargs: object) -> object:
            calls["service_account_path"] = path
            return FakeServiceAccountCredential()

    class FakeServiceAccountCredential:
        def refresh(self, request: object) -> None:
            calls["service_account_refresh_request"] = request

    class FakeRequest:
        pass

    class FakeMediaFileUpload:
        def __init__(self, path: str, **kwargs: object) -> None:
            calls["media_path"] = path

    class FakeFiles:
        def create(self, **kwargs: object) -> "FakeFiles":
            return self

        def execute(self) -> dict[str, str]:
            return {"id": "noninteractive-id"}

    class FakeDriveService:
        def files(self) -> FakeFiles:
            return FakeFiles()

    def fake_build(*args: object, **kwargs: object) -> FakeDriveService:
        calls["build_credentials"] = kwargs["credentials"]
        return FakeDriveService()

    modules = {
        "google": types.ModuleType("google"),
        "google.auth": types.ModuleType("google.auth"),
        "google.auth.transport": types.ModuleType("google.auth.transport"),
        "google.auth.transport.requests": types.SimpleNamespace(Request=FakeRequest),
        "google.oauth2": types.ModuleType("google.oauth2"),
        "google.oauth2.credentials": types.SimpleNamespace(Credentials=FakeCredentials),
        "google.oauth2.service_account": types.SimpleNamespace(
            Credentials=FakeServiceAccountCredentials
        ),
        "googleapiclient": types.ModuleType("googleapiclient"),
        "googleapiclient.discovery": types.SimpleNamespace(build=fake_build),
        "googleapiclient.http": types.SimpleNamespace(MediaFileUpload=FakeMediaFileUpload),
    }
    for module_name in ("google", "google.auth", "google.auth.transport", "google.oauth2", "googleapiclient"):
        modules[module_name].__path__ = []  # type: ignore[attr-defined]
    for module_name, module in modules.items():
        monkeypatch.setitem(sys.modules, module_name, module)

    backup_file = tmp_path / "backup.zip"
    backup_file.write_bytes(b"zip-test")
    manager = exp_backup.ExperimentBackupManager(project_root=tmp_path)
    uploaded = manager.upload_to_gdrive([backup_file])

    assert uploaded == ["noninteractive-id"]
    assert calls["build_credentials"] is not None
    assert "accounts.google.com/o/oauth2/auth" not in capsys.readouterr().out
    if credential_kind == "service_account_json":
        assert calls["service_account_info"]["project_id"] == "unit-test"  # type: ignore[index]
    elif credential_kind == "service_account_path":
        assert calls["service_account_path"] == str(credentials_path)
    else:
        assert calls["oauth_credentials"]["token"] == "unit-test-access-token"  # type: ignore[index]
    if credential_kind.startswith("service_account"):
        assert isinstance(calls["service_account_refresh_request"], FakeRequest)


def test_gdrive_upload_swallows_refresh_and_upload_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refresh/lỗi quyền hoặc mạng phải skip êm và không làm hỏng backup cục bộ."""
    import sys
    import types
    import src.utils.exp_backup as exp_backup

    for key in ("GDRIVE_SERVICE_ACCOUNT_JSON", "GDRIVE_OAUTH_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GDRIVE_CLIENT_ID", "client-id")
    monkeypatch.setenv("GDRIVE_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("GDRIVE_REFRESH_TOKEN", "refresh-token")

    class BrokenCredentials:
        def __init__(self, **kwargs: object) -> None:
            pass

        def refresh(self, request: object) -> None:
            raise TimeoutError("simulated refresh timeout")

    modules = {
        "google": types.ModuleType("google"),
        "google.auth": types.ModuleType("google.auth"),
        "google.auth.transport": types.ModuleType("google.auth.transport"),
        "google.auth.transport.requests": types.SimpleNamespace(Request=object),
        "google.oauth2": types.ModuleType("google.oauth2"),
        "google.oauth2.credentials": types.SimpleNamespace(Credentials=BrokenCredentials),
        "google.oauth2.service_account": types.SimpleNamespace(Credentials=object),
        "googleapiclient": types.ModuleType("googleapiclient"),
        "googleapiclient.discovery": types.SimpleNamespace(build=lambda *a, **k: None),
        "googleapiclient.http": types.SimpleNamespace(MediaFileUpload=object),
    }
    for module_name in ("google", "google.auth", "google.auth.transport", "google.oauth2", "googleapiclient"):
        modules[module_name].__path__ = []  # type: ignore[attr-defined]
    for module_name, module in modules.items():
        monkeypatch.setitem(sys.modules, module_name, module)

    manager = exp_backup.ExperimentBackupManager(project_root=tmp_path)
    assert manager.upload_to_gdrive([tmp_path / "missing.zip"]) == []
    assert "[SKIP]" in capsys.readouterr().out


def test_gdrive_upload_swallows_api_http_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Lỗi HTTP từ Drive được cảnh báo, không truyền ngược làm hỏng backup."""
    import sys
    import types
    import src.utils.exp_backup as exp_backup

    monkeypatch.setenv("GDRIVE_OAUTH_TOKEN", "unit-test-token")

    class FakeCredentials:
        def __init__(self, **kwargs: object) -> None:
            pass

    class FakeDriveService:
        def files(self) -> "FakeDriveService":
            return self

        def create(self, **kwargs: object) -> "FakeDriveService":
            return self

        def execute(self) -> None:
            raise RuntimeError("simulated HTTP 403")

    modules = {
        "google": types.ModuleType("google"),
        "google.auth": types.ModuleType("google.auth"),
        "google.auth.transport": types.ModuleType("google.auth.transport"),
        "google.auth.transport.requests": types.SimpleNamespace(Request=object),
        "google.oauth2": types.ModuleType("google.oauth2"),
        "google.oauth2.credentials": types.SimpleNamespace(Credentials=FakeCredentials),
        "google.oauth2.service_account": types.SimpleNamespace(Credentials=object),
        "googleapiclient": types.ModuleType("googleapiclient"),
        "googleapiclient.discovery": types.SimpleNamespace(
            build=lambda *args, **kwargs: FakeDriveService()
        ),
        "googleapiclient.http": types.SimpleNamespace(MediaFileUpload=object),
    }
    for module_name in ("google", "google.auth", "google.auth.transport", "google.oauth2", "googleapiclient"):
        modules[module_name].__path__ = []  # type: ignore[attr-defined]
    for module_name, module in modules.items():
        monkeypatch.setitem(sys.modules, module_name, module)

    source_file = tmp_path / "backup.zip"
    source_file.write_bytes(b"zip-test")
    manager = exp_backup.ExperimentBackupManager(project_root=tmp_path)
    assert manager.upload_to_gdrive([source_file]) == []
    assert "[SKIP]" in capsys.readouterr().out


def test_gdrive_upload_does_not_use_environment_file_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Timeout gate: credential trong .env không bật upload khi process env trống."""
    import src.utils.exp_backup as exp_backup

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "GDRIVE_OAUTH_TOKEN=env-only-token\n", encoding="utf-8"
    )
    for key in (
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "GDRIVE_SERVICE_ACCOUNT_JSON",
        "GDRIVE_OAUTH_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)

    manager = exp_backup.ExperimentBackupManager(
        project_root=tmp_path,
        mlruns_dir=tmp_path / "mlruns_test",
        output_dir=tmp_path / "outputs_test",
        backup_dir=tmp_path / "backups_test",
    )
    assert "GDRIVE_OAUTH_TOKEN" not in os.environ
    assert manager.upload_to_gdrive([]) == []
    assert "[SKIP] Không tìm thấy Google Drive non-interactive credentials" in capsys.readouterr().out


def test_experiment_syncer_compact_mode_logs_single_run_with_epoch_curve_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DAGSHUB_USER_TOKEN", raising=False)
    cfg_path = _make_sample_config(tmp_path)
    output_dir = tmp_path / "outputs"
    report_dir = output_dir / "reports"
    log_dir = output_dir / "logs"
    report_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path, _, _ = _create_fake_checkpoint_and_scaler(
        output_dir, model_name="dlinear", mode="multivariate", horizon=24
    )
    pd.DataFrame(
        [
            {
                "model": "dlinear",
                "mode": "multivariate",
                "horizon": 24,
                "in_features": 31,
                "num_seeds": 3,
                "seeds": "42,1024,2026",
                "mse_mean": 0.86,
                "mae_mean": 0.61,
                "checkpoint_path": str(ckpt_path),
            }
        ]
    ).to_csv(report_dir / "global_pretrain_summary_multivariate_H24.csv", index=False)
    pd.DataFrame(
        [
            {"model": "dlinear", "seed": 42, "best_dev_loss": 0.20, "test_mse": 0.85, "test_mae": 0.60},
            {"model": "dlinear", "seed": 1024, "best_dev_loss": 0.25, "test_mse": 0.87, "test_mae": 0.62},
        ]
    ).to_csv(report_dir / "global_pretrain_runs_multivariate_H24.csv", index=False)
    pd.DataFrame(
        [
            {"epoch": 1, "train_loss": 0.7, "dev_mse": 0.30},
            {"epoch": 2, "train_loss": 0.5, "dev_mse": 0.20},
        ]
    ).to_csv(log_dir / "pretrain_dlinear_multivariate_H24_seed42.csv", index=False)

    cfg = MLOpsConfig.from_yaml_and_env(config_path=cfg_path, env_path=tmp_path / "none.env")
    cfg.registry.nested_runs = False
    cfg.registry.log_checkpoint_artifact = False
    tracker = DagsHubMLflowTracker(cfg)
    syncer = ExperimentSyncer(tracker=tracker, project_root=tmp_path, output_dir=output_dir)

    res = syncer.sync_pretraining()
    assert res["synced"] == 1

    client = MlflowClient(tracking_uri=tracker.active_tracking_uri)
    exp = client.get_experiment_by_name("BPM25_Global_Pretraining")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1  # Chế độ gọn chỉ tạo 1 run duy nhất
    assert runs[0].data.metrics["seed42_test_mse"] == pytest.approx(0.85)
    hist = client.get_metric_history(runs[0].info.run_id, "epoch_dev_mse")
    assert [m.step for m in hist] == [1, 2]
    bundle_files = [a.path for a in client.list_artifacts(runs[0].info.run_id, "model_bundle")]
    assert any(p.endswith("bundle_manifest.json") for p in bundle_files)
    assert any(p.endswith(".joblib") for p in bundle_files)
    assert not any(p.endswith(".pt") for p in bundle_files)

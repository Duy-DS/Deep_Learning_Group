"""Bộ kiểm thử đơn vị cho ArtifactResolver (`model_kwargs`) và mô-đun quỹ đạo / ma trận nhầm lẫn."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.evaluation.trajectory_and_confusion import (
    ConfusionMatrixEvaluator,
    EvaluationDataset,
    ModelInferenceRunner,
    TrajectoryPlotter,
)
from src.mlops.artifact_resolver import ArtifactResolver
from training_loop import build_model


def test_artifact_resolver_loads_custom_model_kwargs_strictly(tmp_path: Path) -> None:
    """Kiểm tra ArtifactResolver truyền đủ `model_kwargs` khi nạp PatchTST cấu hình SOTA."""
    output_dir = tmp_path / "outputs"
    ckpt_dir = output_dir / "checkpoints" / "global"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cols = ["pm2.5"] + [f"f_{i}" for i in range(1, 31)]
    custom_kwargs = {
        "patch_len": 12,
        "stride": 6,
        "d_model": 128,
        "n_heads": 4,
        "e_layers": 3,
        "d_ff": 256,
        "dropout": 0.30,
        "target_idx": 0,
        "num_continuous_features": 11,
        "min_std": 0.1,
        "use_revin": False,
        "use_revin_wrapper": False,
    }
    model = build_model(
        model_name="patchtst",
        lookback=96,
        horizon=24,
        in_features=31,
        device=torch.device("cpu"),
        dropout=0.30,
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=False,
        model_kwargs=custom_kwargs,
    )
    ckpt_path = ckpt_dir / "patchtst_multivariate_H24_pretrained.pt"
    torch.save(
        {
            "source": "WP03_TrainingPipeline",
            "use_wrappers": True,
            "use_residual_anchor": False,
            "use_revin_wrapper": False,
            "model_name": "patchtst",
            "model_kwargs": custom_kwargs,
            "mode": "multivariate",
            "lookback": 96,
            "horizon": 24,
            "in_features": 31,
            "feature_cols": cols,
            "dropout": 0.30,
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    scaler = StandardScaler().fit(np.random.default_rng(42).normal(50.0, 15.0, size=(32, 31)))
    joblib.dump(scaler, ckpt_dir / "scaler_12stations_multivariate.joblib")

    resolver = ArtifactResolver(project_root=tmp_path, output_dir=output_dir)
    bundle = resolver.load_model_bundle(
        model_name="patchtst", mode="multivariate", horizon=24, require_scaler=True
    )
    assert bundle.scaler is not None
    assert bundle.model.patch_len == 12
    assert len(bundle.model.encoder_layers) == 3

    bundle_direct = resolver.load_from_checkpoint_path(ckpt_path, require_scaler=True)
    assert bundle_direct.model.patch_len == 12
    assert len(bundle_direct.model.encoder_layers) == 3


def test_confusion_matrix_evaluator_binary_and_aqi4_exact_counts(tmp_path: Path) -> None:
    """Kiểm tra ConfusionMatrixEvaluator tính đúng 100% TP/FP/FN/TN, F1 và AQI 4x4 cho 6h/12h/24h."""
    evaluator = ConfusionMatrixEvaluator(models=("lstm", "dlinear"), horizon_slices=(6, 12, 24))

    # Tạo 1 mẫu x 24h có phân bố rõ cả 4 lớp AQI:
    # 0..5 (6h đầu): 20, 40, 80, 160, 200, 10  -> binary true: [0,0,0,1,1,0]
    # 6..11 (6h giữa): 160, 160, 50, 50, 100, 20 -> binary true: [1,1,0,0,0,0]
    # 12..23 (12h cuối): toàn 20 (<35)
    y_true = np.array(
        [[20, 40, 80, 160, 200, 10, 160, 160, 50, 50, 100, 20] + [20] * 12], dtype=np.float32
    )
    # LSTM dự đoán lệch 1 điểm ở 6h (FN ở index 4 = 120, FP ở index 2 = 155)
    y_lstm = y_true.copy()
    y_lstm[0, 4] = 120.0
    y_lstm[0, 2] = 155.0
    # DLinear dự đoán chính xác nhãn 100%
    y_dlinear = y_true.copy()

    cm_bin_6h = evaluator.compute_confusion_matrix(
        evaluator.to_binary_smog(y_true[:, :6]),
        evaluator.to_binary_smog(y_lstm[:, :6]),
        num_classes=2,
    )
    m_6h = evaluator.compute_binary_metrics(cm_bin_6h)
    # Tại 6h: true=[0,0,0,1,1,0], pred=[0,0,1,1,0,0] => TN=3, FP=1, FN=1, TP=1
    assert (m_6h["tn"], m_6h["fp"], m_6h["fn"], m_6h["tp"]) == (3, 1, 1, 1)
    assert np.isclose(m_6h["precision"], 0.5)
    assert np.isclose(m_6h["recall"], 0.5)
    assert np.isclose(m_6h["f1"], 0.5)

    cm_4_dlinear = evaluator.compute_confusion_matrix(
        evaluator.to_aqi_4class(y_true), evaluator.to_aqi_4class(y_dlinear), num_classes=4
    )
    m_aqi = evaluator.compute_multiclass_metrics(cm_4_dlinear)
    assert m_aqi["accuracy"] == 1.0
    assert m_aqi["macro_f1"] == 1.0


def test_plotters_render_valid_png_artifacts(tmp_path: Path) -> None:
    """Kiểm tra TrajectoryPlotter và ConfusionMatrixEvaluator xuất đủ các tệp PNG & CSV hợp lệ."""
    rng = np.random.default_rng(7)
    n_samples = 6
    hist = rng.uniform(30.0, 220.0, size=(n_samples, 96)).astype(np.float32)
    hist[1, -1] = 180.0
    y_true = rng.uniform(40.0, 360.0, size=(n_samples, 24)).astype(np.float32)
    y_true[0, 16] = 762.0
    y_true[1, 10] = 340.0

    preds = {
        m: np.clip(y_true + rng.normal(0.0, 15.0, size=y_true.shape), 0.0, None).astype(np.float32)
        for m in ("lstm", "dlinear", "informer", "patchtst")
    }
    dataset = EvaluationDataset(
        X_scaled=np.zeros((n_samples, 96, 31), dtype=np.float32),
        history_pm25_ugm3=hist,
        y_true_ugm3=y_true,
        stations=np.array(["Shunyi"] * n_samples, dtype=object),
        anchor_datetimes=np.array([f"2016-12-0{i+1} 12:00:00" for i in range(n_samples)], dtype=object),
        target_mean=80.0,
        target_scale=80.0,
        feature_cols=["pm2.5"] + [f"f_{i}" for i in range(1, 31)],
    )

    report_dir = tmp_path / "reports"
    traj_info = TrajectoryPlotter().render_all(
        dataset=dataset, preds_ugm3=preds, report_dir=report_dir, preferred_station="Shunyi"
    )
    cm_info = ConfusionMatrixEvaluator().evaluate_and_render(
        y_true_ugm3=y_true, preds_ugm3=preds, report_dir=report_dir
    )

    expected_files = [
        report_dir / "trajectory_6h_all_models.png",
        report_dir / "trajectory_12h_all_models.png",
        report_dir / "trajectory_24h_all_models.png",
        report_dir / "trajectory_active_smog_6h_12h_24h.png",
        report_dir / "confusion_matrix_heavy_smog_150.png",
        report_dir / "confusion_matrix_aqi_4class.png",
        report_dir / "confusion_matrix_by_horizon_6h_12h_24h.png",
        report_dir / "trajectory_and_confusion_summary.csv",
    ]
    for fpath in expected_files:
        assert fpath.exists(), f"Thiếu tệp đầu ra: {fpath}"
        assert fpath.stat().st_size > 1000

    assert traj_info["extreme_window"]["station"] == "Shunyi"
    assert len(cm_info["summary_table"]) == 12


def test_is_partially_scaled_dataframe_detects_mixed_wp01_scaling() -> None:
    """Kiểm tra phát hiện đúng CSV có `pm2.5` thang gốc nhưng `pres` đã z-score sẵn."""
    import pandas as pd

    feature_cols = ["pm2.5", "pres"]
    train_raw = pd.DataFrame({"pm2.5": [60.0, 100.0, 80.0], "pres": [1005.0, 1015.0, 1010.0]})
    scaler = StandardScaler().fit(train_raw[feature_cols])

    df_partial = pd.DataFrame({"pm2.5": [75.0, 95.0, 110.0], "pres": [-0.5, 0.4, 0.8]})
    df_unscaled = pd.DataFrame({"pm2.5": [75.0, 95.0, 110.0], "pres": [1008.0, 1012.0, 1018.0]})

    assert (
        ModelInferenceRunner._is_partially_scaled_dataframe(df_partial, scaler, feature_cols)
        is True
    )
    assert (
        ModelInferenceRunner._is_partially_scaled_dataframe(df_unscaled, scaler, feature_cols)
        is False
    )

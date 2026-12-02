"""Kiểm thử phục hồi test metrics từ các báo cáo thực nghiệm đã đóng gói."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.restore_backup import MLflowRecoveryExporter


def test_restore_maps_finetune_test_metrics_and_pretrain_comparison(tmp_path: Path) -> None:
    """Khôi phục đúng test metrics legacy, metrics đối chiếu và bảng tổng hợp."""
    reports = tmp_path / "outputs" / "reports"
    reports.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "model": "lstm",
                "mode": "multivariate",
                "horizon": 24,
                "seed": 42,
                "dev_mse": 0.2,
                "test_mse": 0.9,
                "test_mae": 0.6,
            }
        ]
    ).to_csv(reports / "global_pretrain_runs_multivariate_H24.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": "lstm",
                "station": "Station-A",
                "mode": "multivariate",
                "horizon": 24,
                "before_mse": 1.0,
                "after_mse": 0.64,
                "before_mae": 0.8,
                "after_mae": 0.5,
                "after_dev_mse": 0.25,
            }
        ]
    ).to_csv(reports / "before_vs_after_by_station_multivariate_H24.csv", index=False)

    exporter = MLflowRecoveryExporter(tmp_path)
    recovered = exporter._recover_from_csv_reports()
    finetune = recovered.loc[recovered["params.stage"] == "finetune"].iloc[0]
    comparison = exporter.print_pretrain_finetune_test_comparison(recovered)

    assert finetune["metrics.test_mse"] == pytest.approx(0.64)
    assert finetune["metrics.test_mae"] == pytest.approx(0.5)
    assert finetune["metrics.test_rmse"] == pytest.approx(0.8)
    assert finetune["metrics.pre_test_mse"] == pytest.approx(1.0)
    assert finetune["metrics.pre_test_mae"] == pytest.approx(0.8)
    assert finetune["metrics.delta_test_mse"] == pytest.approx(-0.36)
    assert comparison.loc[0, "Pre-train Test MSE (mean seeds)"] == pytest.approx(0.9)
    assert comparison.loc[0, "Fine-tune Test MSE (mean 12 stations)"] == pytest.approx(0.64)


def test_restore_splits_ablation_configurations_and_uses_numeric_metrics(tmp_path: Path) -> None:
    """Tách cấu hình Ablation 1/3 và lấy dev MSE từ pre-train tương ứng."""
    outputs = tmp_path / "outputs"
    reports = outputs / "reports"
    ablation = outputs / "ablation"
    reports.mkdir(parents=True)
    ablation.mkdir(parents=True)
    pd.DataFrame(
        [
            {"model": "lstm", "mode": "multivariate", "horizon": 24, "seed": 42, "dev_mse": 0.21},
            {"model": "lstm", "mode": "univariate", "horizon": 24, "seed": 42, "dev_mse": 0.19},
            {"model": "informer", "mode": "multivariate", "horizon": 96, "seed": 42, "dev_mse": 0.28},
            {"model": "informer_full", "mode": "multivariate", "horizon": 96, "seed": 42, "dev_mse": 0.30},
        ]
    ).to_csv(reports / "global_pretrain_runs_multivariate_H24.csv", index=False)
    # Bao gồm horizon dài để tra cứu dev MSE của Informer ở Ablation 3.
    pd.DataFrame(
        [
            {"model": "informer", "mode": "multivariate", "horizon": 96, "seed": 42, "dev_mse": 0.28},
            {"model": "informer_full", "mode": "multivariate", "horizon": 96, "seed": 42, "dev_mse": 0.30},
        ]
    ).to_csv(reports / "global_pretrain_runs_multivariate_H96.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": "lstm",
                "horizon": 24,
                "multivariate_mse": "1.20 ± 0.10",
                "univariate_mse": "0.90 ± 0.05",
                "multivariate_mae": "0.70 ± 0.02",
                "univariate_mae": "0.60 ± 0.01",
                "multivariate_rmse": "1.09 ± 0.04",
                "univariate_rmse": "0.95 ± 0.03",
            }
        ]
    ).to_csv(ablation / "ablation1_multivariate_vs_univariate_H24.csv", index=False)
    pd.DataFrame(
        [
            {
                "horizon": 96,
                "probsparse_mse": "1.50 ± 0.10",
                "full_attn_mse": "1.70 ± 0.20",
                "probsparse_mae": "0.80 ± 0.02",
                "full_attn_mae": "0.90 ± 0.03",
                "probsparse_rmse": "1.22 ± 0.05",
                "full_attn_rmse": "1.30 ± 0.08",
            }
        ]
    ).to_csv(ablation / "ablation3_informer_probsparse_vs_full.csv", index=False)

    recovered = MLflowRecoveryExporter(tmp_path)._recover_from_csv_reports()
    ablation_rows = recovered.loc[recovered["params.stage"] == "ablation"]
    mode_rows = ablation_rows.loc[ablation_rows["params.ablation_comparison"] == "multivariate_vs_univariate"]
    attention_rows = ablation_rows.loc[ablation_rows["params.ablation_comparison"] == "probsparse_vs_full"]

    assert set(mode_rows["params.mode"]) == {"multivariate", "univariate"}
    assert mode_rows["metrics.test_mse"].notna().all()
    assert mode_rows["metrics.test_mae"].notna().all()
    assert mode_rows["metrics.dev_mse"].notna().all()
    assert set(attention_rows["params.model"]) == {"informer", "informer_full"}
    assert attention_rows["metrics.test_mse"].notna().all()
    assert attention_rows["metrics.test_mae"].notna().all()
    assert attention_rows["metrics.dev_mse"].notna().all()
    assert set(attention_rows["metrics.test_mse"]) == {1.5, 1.7}
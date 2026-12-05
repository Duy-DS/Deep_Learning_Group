"""Bộ kiểm thử TDD cho nhật ký tiến hóa 3 đời và phân tích XAI đa mô hình (`BPM25_T0403`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.xai.error_analysis import (
    CleanDatasetBuilder,
    LogicalFeatureMapper,
    ModelXAIResult,
    SmogSpikeErrorAnalyzer,
    map_column_to_logical_variable,
)
from src.xai.evolution_tracker import ThreeGenerationEvolutionTracker


def test_logical_feature_mapper_aggregates_and_preserves_direction() -> None:
    """Kiểm chứng gộp 16 cột hướng gió + chu kỳ thời gian và tính đúng chiều tác động (+/-)."""
    cols = ["pm2.5", "dewp", "wspm", "wd_NW", "wd_SE", "hour_sin", "hour_cos"]
    mapper = LogicalFeatureMapper(cols)
    assert map_column_to_logical_variable("wd_NW") == "wd"
    assert map_column_to_logical_variable("hour_sin") == "hour_cycle"
    assert map_column_to_logical_variable("month_cos") == "month_cycle"

    rng = np.random.default_rng(42)
    inputs = rng.normal(size=(16, 12, len(cols))).astype(np.float32)
    # Làm cho `pm2.5` tác động dương mạnh (+) và `wspm` tác động âm mạnh (-)
    attrs = np.zeros_like(inputs)
    attrs[:, :, 0] = 3.0 * inputs[:, :, 0]
    attrs[:, :, 2] = -2.0 * inputs[:, :, 2]
    attrs[:, :, 3] = -0.5 * np.abs(inputs[:, :, 3])
    attrs[:, :, 4] = 0.6 * np.abs(inputs[:, :, 4])

    logical_df, feature_df, wind_df = mapper.aggregate_attributions(attrs, inputs)

    assert len(feature_df) == len(cols)
    assert pytest.approx(logical_df["importance_share_pct"].sum(), abs=1e-4) == 100.0
    pm25_row = logical_df[logical_df["variable"] == "pm2.5"].iloc[0]
    wspm_row = logical_df[logical_df["variable"] == "wspm"].iloc[0]
    assert pm25_row["signed_corr"] > 0.9
    assert "(+)" in pm25_row["direction_label"]
    assert wspm_row["signed_corr"] < -0.9
    assert "(-)" in wspm_row["direction_label"]
    assert len(wind_df) == 2


def test_smog_spike_error_analyzer_metrics_and_confusion_matrix() -> None:
    """Kiểm chứng 4 chế độ ô nhiễm, 4 cơ chế lỗi, AQI 4x4 và suy giảm <24h vs =24h."""
    rng = np.random.default_rng(7)
    n_win, horizon = 20, 24
    targets = np.full((n_win, horizon), 40.0, dtype=np.float32)
    preds = np.full((n_win, horizon), 42.0, dtype=np.float32)

    # 5 cửa sổ Moderate (75..150)
    targets[4:9, 10] = 110.0
    preds[4:9, 10] = 105.0
    # 5 cửa sổ Heavy Smog (150..250): 3 bắt trúng, 2 tụt sâu (<75%)
    targets[9:14, 15] = 200.0
    preds[9:12, 15] = 185.0
    preds[12:14, 15] = 110.0
    # 6 cửa sổ Severe Haze (>=250): bắt được 4, bỏ lọt 2
    targets[14:20, 23] = 320.0
    preds[14:18, 23] = 260.0
    preds[18:20, 23] = 90.0

    ig_df = pd.DataFrame(
        [
            {"variable": "pm2.5", "importance_share_pct": 45.0},
            {"variable": "dewp", "importance_share_pct": 25.0},
            {"variable": "wd", "importance_share_pct": 15.0},
            {"variable": "wspm", "importance_share_pct": 10.0},
            {"variable": "pm10", "importance_share_pct": 5.0},
        ]
    )
    sh_df = pd.DataFrame(
        [
            {"variable": "pm2.5", "importance_share_pct": 48.0},
            {"variable": "dewp", "importance_share_pct": 22.0},
            {"variable": "wd", "importance_share_pct": 16.0},
            {"variable": "wspm", "importance_share_pct": 9.0},
            {"variable": "pm10", "importance_share_pct": 5.0},
        ]
    )
    res = ModelXAIResult(
        model_label="PATCHTST",
        model_name="patchtst",
        generation="Gen3",
        mode="multivariate",
        predictions_ugm3=preds,
        targets_ugm3=targets,
        stations=np.array(["Shunyi"] * n_win),
        ig_logical_df=ig_df,
        shap_logical_df=sh_df,
    )

    analyzer = SmogSpikeErrorAnalyzer(spike_threshold=150.0, horizon=24)
    out = analyzer.analyze(res)

    assert out.shap_vs_ig_agreement["spearman_rho"] == pytest.approx(1.0)
    assert out.confusion_matrix_4x4.sum() == n_win
    # Trong 11 ca >= 150 (indices 9..19), có 7 ca dự báo >= 150 -> recall = 7/11 = 63.64%
    assert out.aqi_warning_summary["Smog_Hit_Rate_Recall_%"] == pytest.approx(7 / 11 * 100.0, abs=0.05)
    assert len(out.regime_metrics_df) == 4
    assert len(out.hourly_curve_df) == 24
    assert out.sub24_vs_24_summary["MAE_=24h_Exact"] > out.sub24_vs_24_summary["MAE_1_6h"]


def test_clean_dataset_builder_detects_partially_scaled_dataframe() -> None:
    """Kiểm chứng phát hiện chính xác DataFrame bị z-score sẵn cột `pres`."""
    cols = ["pm2.5", "pres"]
    df_fit = pd.DataFrame({"pm2.5": [80.0, 120.0, 60.0], "pres": [1005.0, 1010.0, 1015.0]})
    scaler = StandardScaler().fit(df_fit)

    df_partial = pd.DataFrame({"pm2.5": [80.0, 120.0], "pres": [-0.5, 0.5]})
    df_raw = pd.DataFrame({"pm2.5": [80.0, 120.0], "pres": [1008.0, 1012.0]})

    assert CleanDatasetBuilder.is_partially_scaled_dataframe(df_partial, scaler, cols) is True
    assert CleanDatasetBuilder.is_partially_scaled_dataframe(df_raw, scaler, cols) is False


def test_three_generation_evolution_tracker_loads_all_three_generations() -> None:
    """Kiểm chứng đọc đầy đủ dữ liệu 3 đời Toàn -> Trí -> Vỹ cho 4 mô hình x 4 chân trời."""
    tracker = ThreeGenerationEvolutionTracker(".")
    changelog = tracker.get_changelog_df()
    assert len(changelog) == 3

    long_df, wide_df = tracker.get_pretrain_evolution_df()
    assert len(wide_df) == 16
    assert set(long_df["gen_id"].unique()) == {"gen1_toan", "gen2_tri", "gen3_vy"}

    # Xác nhận Informer H48 Đời 3 Vỹ cải thiện rõ so với Đời 2 Trí
    inf48 = wide_df[(wide_df["Horizon"] == 48) & (wide_df["Model"] == "INFORMER")].iloc[0]
    assert inf48["G3_Vy_MSE"] < inf48["G2_Tri_MSE"]

    ft_h24, ft_multi_h, ft_bench = tracker.get_finetune_evolution_dfs()
    assert not ft_h24.empty
    assert not ft_multi_h.empty
    assert not ft_bench.empty

"""
Kiểm thử đơn vị cho cổng sẵn sàng suy luận nhân quả (`InferenceReadinessGate`)
và bộ tiền xử lý nhân quả chống rò rỉ dữ liệu (`CausalInferencePreprocessor` -
`prep_v1_wp01_causal_upload`, cổng xác minh `V2` & Review Focus #2).
"""

from __future__ import annotations

import ast
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

COURSE_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(COURSE_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(COURSE_PROJECT_DIR))

from src.app.asset_registry import (
    S1_EXPECTED_FEATURES,
    S2_EXPECTED_FEATURES,
    S2_UNI_EXPECTED_FEATURES,
    AssetRegistry,
    LightweightStandardScaler,
    ScalerBundle,
)
from src.app.config import ObservatoryConfig
from src.app.csv_validator import PRSAValidator
from src.app.preprocessing_service import (
    CausalInferencePreprocessor,
    InferenceReadinessGate,
    PreparedInferenceWindow,
    PreprocessingContractError,
)
from src.app.schemas import InferenceReadinessReport


def _build_synthetic_scalers() -> ScalerBundle:
    """Tạo bộ 3 scaler chuẩn tổng hợp (s1 30 cột, s2 31 cột, s2_uni 1 cột) khi chưa kéo DVC."""
    s1 = LightweightStandardScaler()
    s1.feature_names_in_ = np.asarray(S1_EXPECTED_FEATURES, dtype=object)
    s1.n_features_in_ = len(S1_EXPECTED_FEATURES)
    s1.mean_ = np.zeros(len(S1_EXPECTED_FEATURES), dtype=np.float64)
    s1.scale_ = np.ones(len(S1_EXPECTED_FEATURES), dtype=np.float64)
    s1.var_ = np.ones(len(S1_EXPECTED_FEATURES), dtype=np.float64)

    s2 = LightweightStandardScaler()
    s2.feature_names_in_ = np.asarray(S2_EXPECTED_FEATURES, dtype=object)
    s2.n_features_in_ = len(S2_EXPECTED_FEATURES)
    s2_mean = np.zeros(len(S2_EXPECTED_FEATURES), dtype=np.float64)
    s2_scale = np.ones(len(S2_EXPECTED_FEATURES), dtype=np.float64)
    s2_mean[0] = ObservatoryConfig.S2_PM25_MEAN
    s2_scale[0] = ObservatoryConfig.S2_PM25_SCALE
    s2.mean_ = s2_mean
    s2.scale_ = s2_scale
    s2.var_ = s2_scale**2

    s2_uni = LightweightStandardScaler()
    s2_uni.feature_names_in_ = np.asarray(S2_UNI_EXPECTED_FEATURES, dtype=object)
    s2_uni.n_features_in_ = 1
    s2_uni.mean_ = np.array([ObservatoryConfig.S2_PM25_MEAN], dtype=np.float64)
    s2_uni.scale_ = np.array([ObservatoryConfig.S2_PM25_SCALE], dtype=np.float64)
    s2_uni.var_ = s2_uni.scale_**2

    return ScalerBundle(
        s1=s1,
        s2=s2,
        s2_uni=s2_uni,
        s1_features=S1_EXPECTED_FEATURES,
        s2_features=S2_EXPECTED_FEATURES,
        s2_uni_features=S2_UNI_EXPECTED_FEATURES,
        pm25_mean=ObservatoryConfig.S2_PM25_MEAN,
        pm25_scale=ObservatoryConfig.S2_PM25_SCALE,
    )


@pytest.fixture(scope="module")
def real_scalers() -> ScalerBundle:
    """Nạp bộ 3 scaler thực tế (s1, s2, s2_uni); fallback bộ scaler tổng hợp chuẩn khi chưa chạy dvc pull."""
    registry = AssetRegistry(ObservatoryConfig())
    try:
        return registry.load_scalers()
    except FileNotFoundError:
        return _build_synthetic_scalers()


@pytest.fixture()
def fixture_imputation_stats() -> Dict[str, Any]:
    """
    Bộ thống kê điền khuyết mẫu theo chuẩn WP01 (station_medians, global_medians, station_wd_mode)
    để kiểm thử độc lập trước khi chạy Task 5 sinh tệp imputation_stats_wp01.json.
    """
    dongsi_medians: Dict[str, float] = {
        "pm2.5": 61.0,
        "pm10": 95.0,
        "so2": 12.0,
        "no2": 45.0,
        "co": 1000.0,
        "o3": 50.0,
        "temp": 14.0,
        "pres": 1012.0,
        "dewp": 2.0,
        "rain": 0.0,
        "wspm": 1.8,
    }
    aotizhongxin_medians: Dict[str, Optional[float]] = {
        "pm2.5": 59.0,
        "pm10": None,  # Kiểm tra fallback từng cột từ station_medians sang global_medians
        "so2": 14.0,
        "no2": 48.0,
        "co": 1100.0,
        "o3": 48.0,
        "temp": 13.0,
        "pres": 1013.0,
        "dewp": 1.5,
        "rain": 0.0,
        "wspm": 1.6,
    }
    global_medians: Dict[str, float] = {
        "pm2.5": 56.5,
        "pm10": 88.5,
        "so2": 11.0,
        "no2": 42.0,
        "co": 950.0,
        "o3": 52.0,
        "temp": 13.5,
        "pres": 1012.5,
        "dewp": 1.8,
        "rain": 0.0,
        "wspm": 1.7,
    }
    station_wd_mode: Dict[str, str] = {
        "Dongsi": "ENE",
        "Aotizhongxin": "NE",
    }
    return {
        "station_medians": {
            "Dongsi": dongsi_medians,
            "Aotizhongxin": aotizhongxin_medians,
        },
        "global_medians": global_medians,
        "station_wd_mode": station_wd_mode,
    }


def _make_hourly_multivariate_df(
    hours: int = 110,
    station: str = "Dongsi",
    start_iso: str = "2016-10-01 00:00:00+08:00",
    freq: str = "1h",
    include_exogenous: bool = True,
) -> pd.DataFrame:
    """Tạo DataFrame chuỗi thời gian đa biến hoặc đơn biến chuẩn để phục vụ kiểm thử V2."""
    timestamps = pd.date_range(start=pd.Timestamp(start_iso), periods=hours, freq=freq)
    rows: List[Dict[str, Any]] = []
    for idx, ts in enumerate(timestamps):
        row: Dict[str, Any] = {
            "station": station,
            "datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "pm2.5": float(35.0 + (idx % 40)),
        }
        if include_exogenous:
            row.update(
                {
                    "pm10": float(70.0 + (idx % 30)),
                    "so2": float(10.0 + (idx % 10)),
                    "no2": float(35.0 + (idx % 20)),
                    "co": float(800.0 + (idx % 100)),
                    "o3": float(45.0 + (idx % 25)),
                    "temp": float(12.0 + (idx % 8)),
                    "pres": float(1014.0 + (idx % 5)),
                    "dewp": float(3.0 + (idx % 6)),
                    "rain": 0.0,
                    "wspm": float(2.0 + (idx % 3) * 0.5),
                    "wd": ObservatoryConfig.WIND_DIRECTIONS[idx % 16],
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def test_codex_four_counterexamples_rejected() -> None:
    """
    Kiểm tra đủ 4 phản ví dụ Codex trong cổng V2:
    (1) 1 dòng/ngày (96 dòng, trượt observed_pm25_hours < 72).
    (2) 1 dòng/15 phút (trượt INVALID_HOURLY_CADENCE).
    (3) Toàn bộ PM2.5 là NaN (trượt observed_pm25_hours == 0 < 72).
    (4) Toàn bộ PM2.5 là ±Infinity (trượt NON_FINITE_IN_WINDOW).
    """
    gate = InferenceReadinessGate()

    # (1) 1 dòng/ngày (96 dòng tổng cộng -> chỉ có 4 điểm rơi vào lưới 96 giờ [t₀-95h..t₀])
    df_daily = _make_hourly_multivariate_df(
        hours=96, station="Dongsi", start_iso="2016-01-01 00:00:00+08:00", freq="24h"
    )
    origin_daily = df_daily["datetime"].iloc[-1]
    rep_daily, _ = gate.evaluate(
        df=df_daily, station="Dongsi", origin_iso=origin_daily, requested_horizon=24
    )
    assert rep_daily.inference_ready is False
    assert rep_daily.feature_mode == "blocked"
    assert rep_daily.observed_pm25_hours < 72
    assert rep_daily.error_code == "INSUFFICIENT_PM25_COVERAGE"

    # (2) 1 dòng/15 phút (120 dòng) -> INVALID_HOURLY_CADENCE
    df_15min = _make_hourly_multivariate_df(
        hours=120, station="Dongsi", start_iso="2016-10-01 00:00:00+08:00", freq="15min"
    )
    origin_15min = df_15min["datetime"].iloc[-1]
    rep_15min, _ = gate.evaluate(
        df=df_15min, station="Dongsi", origin_iso=origin_15min, requested_horizon=24
    )
    assert rep_15min.inference_ready is False
    assert rep_15min.feature_mode == "blocked"
    assert rep_15min.error_code == "INVALID_HOURLY_CADENCE"

    # (3) Toàn bộ PM2.5 là NaN -> INSUFFICIENT_PM25_COVERAGE
    df_nan = _make_hourly_multivariate_df(hours=100, station="Dongsi")
    df_nan["pm2.5"] = np.nan
    origin_nan = df_nan["datetime"].iloc[-1]
    rep_nan, _ = gate.evaluate(
        df=df_nan, station="Dongsi", origin_iso=origin_nan, requested_horizon=24
    )
    assert rep_nan.inference_ready is False
    assert rep_nan.feature_mode == "blocked"
    assert rep_nan.observed_pm25_hours == 0
    assert rep_nan.pm25_observed_at_origin is False
    assert rep_nan.error_code == "INSUFFICIENT_PM25_COVERAGE"

    # (4) Toàn bộ PM2.5 là ±Infinity -> NON_FINITE_IN_WINDOW
    df_inf = _make_hourly_multivariate_df(hours=100, station="Dongsi")
    df_inf["pm2.5"] = np.inf
    df_inf.loc[df_inf.index[:20], "pm2.5"] = -np.inf
    origin_inf = df_inf["datetime"].iloc[-1]
    rep_inf, _ = gate.evaluate(
        df=df_inf, station="Dongsi", origin_iso=origin_inf, requested_horizon=24
    )
    assert rep_inf.inference_ready is False
    assert rep_inf.feature_mode == "blocked"
    assert rep_inf.error_code == "NON_FINITE_IN_WINDOW"


def test_off_grid_timestamp_and_duplicate_timestamp_le_t0_rejected() -> None:
    """Mốc lệch giờ (:30) hoặc trùng (station, timestamp) trong phạm vi <= t₀ phải bị từ chối với INVALID_HOURLY_CADENCE."""
    gate = InferenceReadinessGate()

    # Mốc lệch giờ :30 <= t₀
    df_offgrid = _make_hourly_multivariate_df(hours=105, station="Dongsi")
    origin_iso = df_offgrid["datetime"].iloc[100]
    ts_bad = pd.Timestamp(df_offgrid["datetime"].iloc[50]) + pd.Timedelta(minutes=30)
    df_offgrid.loc[50, "datetime"] = ts_bad.strftime("%Y-%m-%d %H:%M:%S")

    rep_offgrid, _ = gate.evaluate(
        df=df_offgrid, station="Dongsi", origin_iso=origin_iso, requested_horizon=24
    )
    assert rep_offgrid.inference_ready is False
    assert rep_offgrid.feature_mode == "blocked"
    assert rep_offgrid.error_code == "INVALID_HOURLY_CADENCE"

    # Bản ghi trùng timestamp <= t₀
    df_dup = _make_hourly_multivariate_df(hours=105, station="Dongsi")
    dup_row = df_dup.iloc[[40]].copy()
    df_dup = pd.concat([df_dup, dup_row], ignore_index=True)
    rep_dup, _ = gate.evaluate(
        df=df_dup, station="Dongsi", origin_iso=origin_iso, requested_horizon=24
    )
    assert rep_dup.inference_ready is False
    assert rep_dup.feature_mode == "blocked"
    assert rep_dup.error_code == "INVALID_HOURLY_CADENCE"


def test_invalid_wd_token_le_t0_strictly_rejected_no_univariate_fallback() -> None:
    """
    Token hướng gió lạ ('UNKNOWN_WIND') trong phạm vi <= t₀ phải bị từ chối dứt khoát
    (inference_ready == False, error_code == 'INVALID_WIND_TOKEN'), tuyệt đối không fallback sang Univariate.
    """
    gate = InferenceReadinessGate()
    df = _make_hourly_multivariate_df(hours=105, station="Dongsi")
    origin_iso = df["datetime"].iloc[100]
    df.loc[80, "wd"] = "UNKNOWN_WIND"

    rep, _ = gate.evaluate(df=df, station="Dongsi", origin_iso=origin_iso, requested_horizon=48)
    assert rep.inference_ready is False
    assert rep.feature_mode == "blocked"
    assert rep.error_code == "INVALID_WIND_TOKEN"


def test_pre_boundary_infinity_isolation_carries_finite_value_not_inf(
    real_scalers: ScalerBundle,
    fixture_imputation_stats: Dict[str, Any],
) -> None:
    """
    Cách ly ±Infinity trước biên 96h:
    - t₀ - 97h = 42.0
    - t₀ - 96h = +inf (ngay sát trái biên cửa sổ 96h)
    - t₀ - 95h = NaN (điểm đầu tiên của cửa sổ 96h [t₀ - 95h .. t₀])
    Phải loại +inf khỏi ứng viên ffill (pre_boundary_non_finite_excluded_count == 1),
    mồi giá trị 42.0 từ t₀ - 97h sang t₀ - 95h, và xuất tensor (1, 96, 31) hữu hạn 100%.
    """
    gate = InferenceReadinessGate()
    preprocessor = CausalInferencePreprocessor(
        scalers=real_scalers, imputation_stats=fixture_imputation_stats
    )

    # Tạo 100 giờ: index 0..99, đặt t₀ tại index 99 -> cửa sổ 96h là index 4..99 ([t₀-95h .. t₀])
    # Khi đó: t₀ - 95h là index 4; t₀ - 96h là index 3; t₀ - 97h là index 2.
    df = _make_hourly_multivariate_df(hours=100, station="Dongsi")
    origin_iso = df["datetime"].iloc[99]

    df.loc[2, "pm2.5"] = 42.0  # t₀ - 97h
    df.loc[3, "pm2.5"] = np.inf  # t₀ - 96h (trước biên)
    df.loc[4, "pm2.5"] = np.nan  # t₀ - 95h (biên trái của cửa sổ 96h)

    readiness, df_le_t0 = gate.evaluate(
        df=df, station="Dongsi", origin_iso=origin_iso, requested_horizon=24
    )
    assert readiness.inference_ready is True
    assert readiness.feature_mode == "multivariate"
    assert readiness.pre_boundary_non_finite_excluded_count == 1
    assert "pm2.5" in readiness.left_boundary_carryover_cols
    assert len(readiness.warnings) >= 1

    window = preprocessor.build_inference_tensor(
        df_le_t0=df_le_t0,
        readiness=readiness,
        station="Dongsi",
        origin_iso=origin_iso,
    )
    assert isinstance(window, PreparedInferenceWindow)
    assert window.tensor.shape == (1, 96, 31)
    assert window.tensor.dtype == np.float32
    assert np.isfinite(window.tensor).all()
    assert window.preprocessing_version == "prep_v1_wp01_causal_upload"

    # Kiểm tra giá trị PM2.5 tại t₀ - 95h (bước 0 của cửa sổ 96h) nhận đúng 42.0 từ t₀ - 97h
    expected_z0 = (42.0 - real_scalers.pm25_mean) / real_scalers.pm25_scale
    assert float(window.tensor[0, 0, 0]) == pytest.approx(expected_z0, rel=1e-5)
    assert window.history_pm25_raw[0] is None
    assert window.history_pm25_imputed[0] == pytest.approx(42.0)


def test_left_boundary_carryover_from_t0_minus_96h(
    real_scalers: ScalerBundle,
    fixture_imputation_stats: Dict[str, Any],
) -> None:
    """
    Kế thừa biên trái: quan trắc hợp lệ tại t₀ - 96h phải điền cho ô thiếu tại t₀ - 95h
    nhờ pre-slice ffill() trước khi cắt cửa sổ 96 giờ.
    """
    gate = InferenceReadinessGate()
    preprocessor = CausalInferencePreprocessor(
        scalers=real_scalers, imputation_stats=fixture_imputation_stats
    )

    # 98 giờ: index 0..97, t₀ tại index 97 -> cửa sổ 96h là index 2..97 (t₀ - 95h là index 2, t₀ - 96h là index 1)
    df = _make_hourly_multivariate_df(hours=98, station="Dongsi")
    origin_iso = df["datetime"].iloc[97]

    df.loc[1, "pm2.5"] = 128.0
    df.loc[1, "temp"] = 6.5
    df.loc[1, "wd"] = "SE"

    # Làm khuyết tại t₀ - 95h (index 2) và t₀ - 94h (index 3)
    df.loc[2:3, "pm2.5"] = np.nan
    df.loc[2:3, "temp"] = np.nan
    df.loc[2:3, "wd"] = np.nan

    readiness, df_le_t0 = gate.evaluate(
        df=df, station="Dongsi", origin_iso=origin_iso, requested_horizon=48
    )
    assert readiness.inference_ready is True
    assert readiness.pre_boundary_non_finite_excluded_count == 0
    assert set(readiness.left_boundary_carryover_cols) >= {"pm2.5", "temp", "wd"}

    window = preprocessor.build_inference_tensor(
        df_le_t0=df_le_t0,
        readiness=readiness,
        station="Dongsi",
        origin_iso=origin_iso,
    )
    assert window.tensor.shape == (1, 96, 31)
    assert np.isfinite(window.tensor).all()
    assert window.history_pm25_imputed[0] == pytest.approx(128.0)
    assert window.history_pm25_imputed[1] == pytest.approx(128.0)
    expected_z = (128.0 - real_scalers.pm25_mean) / real_scalers.pm25_scale
    assert float(window.tensor[0, 0, 0]) == pytest.approx(expected_z, rel=1e-5)
    assert float(window.tensor[0, 1, 0]) == pytest.approx(expected_z, rel=1e-5)


def test_unknown_external_station_fallback_uses_global_medians_and_nw(
    real_scalers: ScalerBundle,
    fixture_imputation_stats: Dict[str, Any],
) -> None:
    """
    Trạm ngoại lai chưa từng có trong tập huấn luyện phải dùng global_medians
    và hướng gió mặc định đúng bằng 'NW' (khớp WP01 preprocess.py:126).
    """
    gate = InferenceReadinessGate()
    preprocessor = CausalInferencePreprocessor(
        scalers=real_scalers, imputation_stats=fixture_imputation_stats
    )

    # Tạo đúng 96 giờ (không có lịch sử trước t₀ - 95h) cho trạm lạ 'ExternalStation_Alpha'
    df = _make_hourly_multivariate_df(hours=96, station="ExternalStation_Alpha")
    origin_iso = df["datetime"].iloc[-1]

    # Để 3 giờ đầu tiên [t₀ - 95h .. t₀ - 93h] bị thiếu hoàn toàn PM2.5, TEMP và wd
    df.loc[0:2, "pm2.5"] = np.nan
    df.loc[0:2, "temp"] = np.nan
    df.loc[0:2, "wd"] = np.nan
    # Đặt hướng gió tại t₀ cũng là NaN sau một chuỗi wd=NaN? Không, đặt tất cả wd=NaN để kiểm tra tại t₀ nhận 'NW'
    df["wd"] = np.nan

    readiness, df_le_t0 = gate.evaluate(
        df=df,
        station="ExternalStation_Alpha",
        origin_iso=origin_iso,
        requested_horizon=24,
    )
    assert readiness.inference_ready is True
    assert readiness.feature_mode == "multivariate"

    window = preprocessor.build_inference_tensor(
        df_le_t0=df_le_t0,
        readiness=readiness,
        station="ExternalStation_Alpha",
        origin_iso=origin_iso,
    )
    assert window.tensor.shape == (1, 96, 31)
    assert np.isfinite(window.tensor).all()

    # 3 giờ đầu tiên của PM2.5 phải nhận global_medians["pm2.5"] == 56.5
    global_pm25 = fixture_imputation_stats["global_medians"]["pm2.5"]
    assert window.history_pm25_imputed[0] == pytest.approx(global_pm25)
    assert window.history_pm25_imputed[1] == pytest.approx(global_pm25)
    assert window.history_pm25_imputed[2] == pytest.approx(global_pm25)

    # Hướng gió điền khuyết cho trạm lạ phải là 'NW'
    assert window.meteorology_at_origin["wd"] == "NW"


def test_perturbation_invariance_with_fixed_t0_for_report_and_tensor(
    real_scalers: ScalerBundle,
    fixture_imputation_stats: Dict[str, Any],
) -> None:
    """
    Kiểm thử bất biến nhiễu loạn tương lai với mốc t₀ cố định:
    Thêm mốc lệch giờ (:30), trùng giờ, ±Infinity, giá trị cực đoan và token wd lạ
    ở các dòng có timestamp > t₀ tuyệt đối KHÔNG làm thay đổi InferenceReadinessReport
    LẪN tensor đầu vào [1, 96, 31] / [1, 96, 1] (khớp bit-exact 100%).
    """
    gate = InferenceReadinessGate()
    preprocessor = CausalInferencePreprocessor(
        scalers=real_scalers, imputation_stats=fixture_imputation_stats
    )

    df_clean = _make_hourly_multivariate_df(hours=130, station="Dongsi")
    # Làm khuyết vài ô trước t₀ để kích hoạt cả nhánh ffill và carry-over
    df_clean.loc[4, "pm2.5"] = np.nan
    df_clean.loc[20:22, "pm2.5"] = np.nan
    fixed_origin_iso = df_clean["datetime"].iloc[99]  # t₀ cố định tại dòng 99

    rep_clean, df_le_clean = gate.evaluate(
        df=df_clean, station="Dongsi", origin_iso=fixed_origin_iso, requested_horizon=48
    )
    win_clean = preprocessor.build_inference_tensor(
        df_le_t0=df_le_clean,
        readiness=rep_clean,
        station="Dongsi",
        origin_iso=fixed_origin_iso,
    )

    # Tạo bản dữ liệu bị phá hủy nặng nề ở mọi dòng > t₀ (từ index 100 trở đi)
    df_corrupted = df_clean.copy()
    df_corrupted.loc[100:105, "pm2.5"] = np.inf
    df_corrupted.loc[106:110, "pm2.5"] = -np.inf
    df_corrupted.loc[111:115, "pm10"] = 999999.0
    df_corrupted.loc[116:120, "wd"] = "UNKNOWN_FUTURE_WIND"
    # Chèn mốc lệch giờ :30 sau t₀
    df_corrupted.loc[121, "datetime"] = "2016-10-06 01:30:00"
    # Nhân bản tạo trùng lặp timestamp sau t₀
    extra_future_dup = df_corrupted.iloc[[125]].copy()
    df_corrupted = pd.concat([df_corrupted, extra_future_dup], ignore_index=True)

    rep_corrupted, df_le_corrupted = gate.evaluate(
        df=df_corrupted,
        station="Dongsi",
        origin_iso=fixed_origin_iso,
        requested_horizon=48,
    )
    win_corrupted = preprocessor.build_inference_tensor(
        df_le_t0=df_le_corrupted,
        readiness=rep_corrupted,
        station="Dongsi",
        origin_iso=fixed_origin_iso,
    )

    assert rep_clean.model_dump() == rep_corrupted.model_dump()
    assert np.array_equal(win_clean.tensor, win_corrupted.tensor)
    assert win_clean.history_timestamps == win_corrupted.history_timestamps
    assert win_clean.history_pm25_raw == win_corrupted.history_pm25_raw
    assert win_clean.history_pm25_imputed == win_corrupted.history_pm25_imputed


def test_univariate_fallback_path_with_four_missing_cells(
    real_scalers: ScalerBundle,
    fixture_imputation_stats: Dict[str, Any],
) -> None:
    """
    Đường fallback Univariate: CSV chỉ có PM2.5 + thời gian và 4 ô thiếu <= t₀ ->
    feature_mode == 'univariate_fallback', effective_horizon == 24, tensor (1, 96, 1) hữu hạn,
    điền khuyết bằng ffill() nhân quả + median tập train WP01.
    """
    gate = InferenceReadinessGate()
    preprocessor = CausalInferencePreprocessor(
        scalers=real_scalers, imputation_stats=fixture_imputation_stats
    )

    df_uni = _make_hourly_multivariate_df(
        hours=96, station="Dongsi", include_exogenous=False
    )
    origin_iso = df_uni["datetime"].iloc[-1]

    # Tạo 4 ô thiếu <= t₀: 2 ô đầu chuỗi (index 0, 1) và 2 ô giữa chuỗi (index 10, 11)
    df_uni.loc[0:1, "pm2.5"] = np.nan
    df_uni.loc[9, "pm2.5"] = 80.0
    df_uni.loc[10:11, "pm2.5"] = np.nan

    readiness, df_le_t0 = gate.evaluate(
        df=df_uni, station="Dongsi", origin_iso=origin_iso, requested_horizon=96
    )
    assert readiness.inference_ready is True
    assert readiness.feature_mode == "univariate_fallback"
    assert readiness.requested_horizon == 96
    assert readiness.effective_horizon == 24
    assert readiness.observed_pm25_hours == 92
    assert readiness.max_consecutive_pm25_gap_hours == 2
    assert readiness.pm25_observed_at_origin is True
    assert len(readiness.missing_or_sparse_covariates) == 11

    window = preprocessor.build_inference_tensor(
        df_le_t0=df_le_t0,
        readiness=readiness,
        station="Dongsi",
        origin_iso=origin_iso,
    )
    assert window.tensor.shape == (1, 96, 1)
    assert window.tensor.dtype == np.float32
    assert np.isfinite(window.tensor).all()
    assert window.feature_mode == "univariate_fallback"
    assert window.effective_horizon == 24

    # 2 ô đầu chuỗi (index 0, 1) phải được điền bằng median trạm Dongsi (61.0)
    dongsi_median_pm25 = fixture_imputation_stats["station_medians"]["Dongsi"]["pm2.5"]
    assert window.history_pm25_imputed[0] == pytest.approx(dongsi_median_pm25)
    assert window.history_pm25_imputed[1] == pytest.approx(dongsi_median_pm25)

    # 2 ô giữa chuỗi (index 10, 11) phải được ffill từ index 9 (80.0)
    assert window.history_pm25_imputed[10] == pytest.approx(80.0)
    assert window.history_pm25_imputed[11] == pytest.approx(80.0)


def test_bom_mixed_case_crlf_csv_parses_cleanly_as_multivariate_d31(
    real_scalers: ScalerBundle,
    fixture_imputation_stats: Dict[str, Any],
) -> None:
    """
    Review Focus #2: Tệp CSV có UTF-8 BOM ('\\ufeff'), tên cột hoa/thường lẫn lộn
    ('Year,Month,Day,Hour,Pm2.5,Pm10,...,WD') và xuống dòng '\\r\\n' CRLF
    phải chuẩn hóa sạch qua PRSAValidator và InferenceReadinessGate ở chế độ multivariate D=31.
    """
    timestamps = pd.date_range("2016-11-01 00:00:00", periods=100, freq="1h")
    header = (
        "\ufeffYear,Month,Day,Hour,Pm2.5,Pm10,So2,No2,Co,O3,Temp,Pres,Dewp,Rain,WD,Wspm,Station"
    )
    lines = [header]
    for idx, ts in enumerate(timestamps):
        wd_tok = ObservatoryConfig.WIND_DIRECTIONS[idx % 16]
        line = (
            f"{ts.year},{ts.month},{ts.day},{ts.hour},"
            f"{45.0 + idx % 20},{80.0},{11.0},{40.0},{900.0},{55.0},"
            f"{10.5},{1016.0},{1.2},{0.0},{wd_tok},{2.4},Dongsi"
        )
        lines.append(line)
    raw_csv_bytes = "\r\n".join(lines).encode("utf-8")

    # 1. Kiểm tra qua PRSAValidator
    validator = PRSAValidator(lookback=96)
    val_report = validator.validate_bytes(raw_csv_bytes, source_name="bom_mixed_crlf.csv")
    assert val_report.is_valid is True

    # 2. Kiểm tra đọc trực tiếp bằng pd.read_csv (ngay cả khi cột đầu tiên dính \ufeffYear)
    df_raw_direct = pd.read_csv(io.BytesIO(raw_csv_bytes), encoding="utf-8")
    origin_iso = "2016-11-05 03:00:00+08:00"

    gate = InferenceReadinessGate()
    readiness, df_le_t0 = gate.evaluate(
        df=df_raw_direct,
        station="Dongsi",
        origin_iso=origin_iso,
        requested_horizon=48,
    )
    assert readiness.inference_ready is True
    assert readiness.feature_mode == "multivariate"
    assert readiness.effective_horizon == 48
    assert readiness.missing_or_sparse_covariates == []

    preprocessor = CausalInferencePreprocessor(
        scalers=real_scalers, imputation_stats=fixture_imputation_stats
    )
    window = preprocessor.build_inference_tensor(
        df_le_t0=df_le_t0,
        readiness=readiness,
        station="Dongsi",
        origin_iso=origin_iso,
    )
    assert window.tensor.shape == (1, 96, 31)
    assert np.isfinite(window.tensor).all()


def test_no_assert_and_no_torch_in_preprocessing_service_and_contract_error(
    real_scalers: ScalerBundle,
    fixture_imputation_stats: Dict[str, Any],
) -> None:
    """
    Quét AST xác nhận src/app/preprocessing_service.py có 0 câu lệnh assert, 0 import torch,
    và ném PreprocessingContractError có cấu trúc khi dữ liệu vi phạm hợp đồng.
    """
    module_path = COURSE_PROJECT_DIR / "src" / "app" / "preprocessing_service.py"
    source = module_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert len(assert_nodes) == 0, "Phát hiện câu lệnh assert trong src/app/preprocessing_service.py"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("torch")

    # Kiểm tra PreprocessingContractError chứa error_code và details rõ ràng
    preprocessor = CausalInferencePreprocessor(
        scalers=real_scalers, imputation_stats=fixture_imputation_stats
    )
    blocked_report = InferenceReadinessReport(
        inference_ready=False,
        station="Dongsi",
        origin_iso="2016-10-05T00:00:00+08:00",
        requested_horizon=24,
        effective_horizon=24,
        feature_mode="blocked",
        error_code="INVALID_WIND_TOKEN",
        errors=["Token hướng gió không hợp lệ."],
    )
    with pytest.raises(PreprocessingContractError) as exc_info:
        preprocessor.build_inference_tensor(
            df_le_t0=pd.DataFrame(),
            readiness=blocked_report,
            station="Dongsi",
            origin_iso="2016-10-05T00:00:00+08:00",
        )
    assert exc_info.value.error_code == "INVALID_WIND_TOKEN"
    assert isinstance(exc_info.value.details, dict)


def test_evaluate_preserves_caller_dataframe_unchanged() -> None:
    """
    Xác minh việc chuyển `normalize_dataframe_columns` sang bản sao nông (shallow copy)
    tuyệt đối KHÔNG làm biến đổi DataFrame gốc của người gọi (tên cột BOM, station, hay số dòng).
    """
    timestamps = pd.date_range("2016-10-01 00:00:00", periods=105, freq="1h")
    rows: List[Dict[str, Any]] = []
    for idx, ts in enumerate(timestamps):
        rows.append(
            {
                "\ufeffYear": int(ts.year),
                "Month": int(ts.month),
                "Day": int(ts.day),
                "Hour": int(ts.hour),
                "Station": " Dongsi ",
                "PM2.5": float(40.0 + idx % 20),
            }
        )
    caller_df = pd.DataFrame(rows)
    original_columns = list(caller_df.columns)
    original_stations = caller_df["Station"].tolist()
    original_len = len(caller_df)

    gate = InferenceReadinessGate()
    origin_iso = "2016-10-05 04:00:00+08:00"
    rep, df_le_t0 = gate.evaluate(
        df=caller_df, station="Dongsi", origin_iso=origin_iso, requested_horizon=24
    )
    assert rep.inference_ready is True
    assert not df_le_t0.empty
    assert list(caller_df.columns) == original_columns
    assert caller_df["Station"].tolist() == original_stations
    assert len(caller_df) == original_len
    assert "_ts" not in caller_df.columns


def test_asset_registry_resolves_seed42_and_legacy_station_checkpoint_names(
    tmp_path: Path,
) -> None:
    """
    Xác minh `AssetRegistry.resolve_pytorch_checkpoint_path` cho checkpoint fine-tune theo trạm:
    1. Ưu tiên `stations/<station>/<model>_wp03_<mode>_H<H>_seed42_finetuned.pt` khi tồn tại
       (kể cả khi tồn tại đồng thời tệp legacy).
    2. Fallback sang `<model>_wp03_<mode>_H<H>_finetuned.pt` khi chỉ có tệp legacy.
    3. Fallback sang `<model>_<mode>_H<H>_finetuned.pt` khi không có tiền tố `wp03`.
    """
    station_dir = tmp_path / "outputs" / "checkpoints" / "stations" / "Dongsi"
    station_dir.mkdir(parents=True, exist_ok=True)

    seed42_ckpt = station_dir / "patchtst_wp03_multivariate_H24_seed42_finetuned.pt"
    legacy_wp03_ckpt = station_dir / "patchtst_wp03_multivariate_H24_finetuned.pt"
    legacy_plain_ckpt = station_dir / "patchtst_multivariate_H24_finetuned.pt"

    cfg = ObservatoryConfig(course_project_dir=tmp_path)
    registry = AssetRegistry(cfg)

    # 1. Chỉ có tệp _seed42_finetuned.pt (định dạng v3 từ fine_tune.py trên group/main)
    seed42_ckpt.write_bytes(b"seed42-v3-checkpoint")
    resolved_seed42 = registry.resolve_pytorch_checkpoint_path(
        model="patchtst",
        mode="multivariate",
        horizon=24,
        variant="finetuned",
        station="Dongsi",
    )
    assert resolved_seed42 == seed42_ckpt

    # 2. Tồn tại đồng thời cả _seed42 và legacy -> vẫn ưu tiên _seed42
    legacy_wp03_ckpt.write_bytes(b"legacy-wp03-checkpoint")
    resolved_prefer_seed42 = registry.resolve_pytorch_checkpoint_path(
        model="patchtst",
        mode="multivariate",
        horizon=24,
        variant="finetuned",
        station="Dongsi",
    )
    assert resolved_prefer_seed42 == seed42_ckpt

    # 3. Xóa _seed42, chỉ còn legacy wp03 -> fallback đúng tệp legacy wp03
    seed42_ckpt.unlink()
    resolved_legacy_wp03 = registry.resolve_pytorch_checkpoint_path(
        model="patchtst",
        mode="multivariate",
        horizon=24,
        variant="finetuned",
        station="Dongsi",
    )
    assert resolved_legacy_wp03 == legacy_wp03_ckpt

    # 4. Xóa legacy wp03, chỉ còn legacy không có wp03 -> fallback đúng tệp legacy cuối
    legacy_wp03_ckpt.unlink()
    legacy_plain_ckpt.write_bytes(b"legacy-plain-checkpoint")
    resolved_legacy_plain = registry.resolve_pytorch_checkpoint_path(
        model="patchtst",
        mode="multivariate",
        horizon=24,
        variant="finetuned",
        station="Dongsi",
    )
    assert resolved_legacy_plain == legacy_plain_ckpt

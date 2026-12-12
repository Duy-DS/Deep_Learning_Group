"""
Kiểm thử đơn vị cho AssetRegistry, TelemetryRepository, SmogEpisodeCatalog,
ArenaMetricsRepository và XAIRepository (Task 2 - WP05/WP06).
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import List

import joblib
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
    ManifestStatus,
    ResolvedAssetPaths,
    ScalerBundle,
)
from src.app.config import ObservatoryConfig
from src.app.data_repository import (
    ArenaMetricsRepository,
    SmogEpisodeCatalog,
    SmogEpisodesResponse,
    StationWindowBundle,
    TelemetryRepository,
    XAIRepository,
)


def _build_synthetic_telemetry_df(
    hours: int = 360,
    stations: List[str] | None = None,
    base_pm25: float = 40.0,
) -> pd.DataFrame:
    """Tạo DataFrame telemetry tổng hợp 12 trạm theo giờ phục vụ kiểm thử đơn vị."""
    station_list = stations if stations is not None else list(ObservatoryConfig.PRSA_STATIONS)
    start_ts = pd.Timestamp("2016-09-01 00:00:00+08:00")
    timestamps = pd.date_range(start=start_ts, periods=hours, freq="1h")

    records = []
    for st in station_list:
        for ts in timestamps:
            row = {
                "station": st,
                "timestamp": ts,
                "pm2.5": np.float32(base_pm25),
                "pm25_ugm3": np.float32(base_pm25),
                "pm25_is_observed": True,
                "temp_c": np.float32(15.0),
                "dewp_c": np.float32(5.0),
                "pres_hpa": np.float32(1015.0),
                "rain_mm": np.float32(0.0),
                "wspm_ms": np.float32(2.0),
                "wd": "NW",
            }
            for feat in S1_EXPECTED_FEATURES:
                row[feat] = np.float32(0.0)
            row["wd_NW"] = np.float32(1.0)
            records.append(row)
    return pd.DataFrame(records)


def test_zero_mount_tier_0_capabilities(tmp_path: Path) -> None:
    """
    Mô phỏng Cấp 0 (Zero-mount): tmp_path không có onnx/, web_cache/, scalers/, data/.
    Xác nhận csv_audit=True, arena_metrics=True, xai_archived_summary=True và 5 cờ còn lại False.
    """
    cfg = ObservatoryConfig(course_project_dir=tmp_path, assets_dir=tmp_path / "empty_assets")
    registry = AssetRegistry(cfg)
    caps, missing_assets = registry.compute_capabilities()

    assert caps.csv_audit is True
    assert caps.arena_metrics is True
    assert caps.xai_archived_summary is True
    assert caps.map_replay is False
    assert caps.live_inference is False
    assert caps.observed_gt_kpi is False
    assert caps.xai_interactive_matrix is False
    assert caps.csv_sample_available is False
    assert len(missing_assets) > 0


def test_real_scalers_feature_order_and_bit_exact_stats() -> None:
    """Xác minh 3 scaler thực tế s1 (30 cột la bàn), s2 (31 cột chữ cái), s2_uni (1 cột)."""
    cfg = ObservatoryConfig()
    registry = AssetRegistry(cfg)
    paths = registry.resolve_paths()
    if not (
        paths.s1_scaler_path.exists()
        and paths.s2_scaler_path.exists()
        and paths.s2_uni_scaler_path.exists()
    ):
        pytest.skip(
            "Cần chạy dvc pull để có 3 tệp scaler thật (standard_scaler.pkl, scaler_12stations_*.joblib)."
        )
    bundle = registry.load_scalers()

    assert isinstance(bundle, ScalerBundle)
    assert len(bundle.s1_features) == 30
    assert bundle.s1_features == S1_EXPECTED_FEATURES
    assert bundle.s1_features[-16:] == tuple(f"wd_{w}" for w in ObservatoryConfig.WIND_DIRECTIONS)

    assert len(bundle.s2_features) == 31
    assert bundle.s2_features == S2_EXPECTED_FEATURES
    assert bundle.s2_features[0] == "pm2.5"
    assert bundle.s2_features[-16:] == tuple(
        f"wd_{w}" for w in ObservatoryConfig.WIND_DIRECTIONS_ALPHABETICAL
    )

    assert bundle.s2_uni_features == ("pm2.5",)
    assert bundle.s2_uni_features == S2_UNI_EXPECTED_FEATURES
    assert bundle.pm25_mean == pytest.approx(82.1941994449807, rel=1e-12)
    assert bundle.pm25_scale == pytest.approx(80.6958469228471, rel=1e-12)
    assert float(bundle.s2.mean_[0]) == float(bundle.s2_uni.mean_[0])
    assert float(bundle.s2.scale_[0]) == float(bundle.s2_uni.scale_[0])


def test_manifest_integrity_and_blocked_informer_allowlist(tmp_path: Path) -> None:
    """
    Kiểm tra xác thực mã băm SHA-256 của onnx_manifest.json và cổng chặn allowlist
    khi Informer bị đánh dấu blocked_no_common_adapter.
    """
    onnx_dir = tmp_path / "outputs" / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    dummy_onnx_file = onnx_dir / "patchtst_multivariate_H24_pretrained.onnx"
    dummy_bytes = b"dummy-onnx-model-payload-v1"
    dummy_onnx_file.write_bytes(dummy_bytes)
    real_sha256 = hashlib.sha256(dummy_bytes).hexdigest()

    patchtst_key = ObservatoryConfig.make_model_key("patchtst", "multivariate", 24, "pretrained")
    informer_key = ObservatoryConfig.make_model_key("informer", "multivariate", 24, "pretrained")

    manifest_data = {
        "schema_version": "1.0",
        "informer_release_blocked": True,
        "selected_informer_adapter": None,
        "release_gate_summary": {
            "passed": True,
            "expected_keys": [patchtst_key],
            "attempted_keys": [patchtst_key],
            "passed_keys": [patchtst_key],
            "failed_keys": [],
            "missing_keys": [],
            "skipped_keys": [],
        },
        "models": {
            patchtst_key: {
                "model_key": patchtst_key,
                "model": "patchtst",
                "mode": "multivariate",
                "horizon": 24,
                "variant": "pretrained",
                "station": None,
                "servable": True,
                "release_status": "passed",
                "drift_status": "not_applicable",
                "parity_status": "passed",
                "onnx_path": dummy_onnx_file.name,
                "onnx_sha256": real_sha256,
            },
            informer_key: {
                "model_key": informer_key,
                "model": "informer",
                "mode": "multivariate",
                "horizon": 24,
                "variant": "pretrained",
                "station": None,
                "servable": False,
                "release_status": "blocked_no_common_adapter",
                "drift_status": "failed_no_common_adapter",
                "parity_status": "skipped",
                "onnx_path": None,
                "onnx_sha256": None,
            },
        },
    }

    manifest_path = onnx_dir / "onnx_manifest.json"
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    cfg = ObservatoryConfig(course_project_dir=tmp_path)
    registry = AssetRegistry(cfg)

    status_ok = registry.verify_manifest()
    assert isinstance(status_ok, ManifestStatus)
    assert status_ok.verified is True
    assert status_ok.servable_models_count == 1
    assert registry.is_model_servable("patchtst", "multivariate", 24, "pretrained") == (
        True,
        None,
    )
    assert registry.is_model_servable("informer", "multivariate", 24, "pretrained") == (
        False,
        "blocked_no_common_adapter",
    )

    # Giả mạo nội dung tệp ONNX -> verify_manifest() bắt buộc thất bại
    dummy_onnx_file.write_bytes(b"tampered-onnx-payload")
    status_tampered = registry.verify_manifest()
    assert status_tampered.verified is False
    assert len(status_tampered.errors) >= 1


def test_smog_episode_selection_edge_cases_and_zero_observed_frame(tmp_path: Path) -> None:
    """
    Kiểm tra toàn bộ trường hợp biên của SmogEpisodeCatalog & TelemetryRepository.get_frame:
    - Loại bỏ mốc có < 9/12 trạm quan trắc thật.
    - Loại bỏ t_peak < test_start + 144h và t_peak > test_end - 24h.
    - Đồng hạng (tie-break) chọn mốc thời gian sớm hơn.
    - Khoảng cách tối thiểu >= 168h; chỉ có 2 đỉnh hợp lệ -> actual_episode_count=2, target=6.
    - Mỗi đợt có đúng 73 khung hình [t_peak - 48h .. t_peak + 24h].
    - Khung giờ có 0/12 trạm quan trắc thật trả về regional_mean_pm25 is None, mean_wind is None.
    """
    # Tạo 400 giờ từ 2016-09-01 00:00+08:00 (test_start + 144h = giờ 144; test_end - 24h = giờ 375)
    df = _build_synthetic_telemetry_df(hours=400, base_pm25=30.0)
    start_ts = pd.Timestamp("2016-09-01 00:00:00+08:00")

    # Mọi giờ mặc định chỉ cho 5/12 trạm quan trắc để chỉ các đỉnh kiểm thử mới có >= 9/12 trạm
    first_five = set(ObservatoryConfig.PRSA_STATIONS[:5])
    df["pm25_is_observed"] = df["station"].isin(first_five)

    # 1. Đỉnh nằm ngoài biên trái: t = test_start + 100h (< 144h) với PM2.5 = 600 (12/12 trạm) -> BỊ LOẠI
    ts_early_invalid = start_ts + pd.Timedelta(hours=100)
    df.loc[df["timestamp"] == ts_early_invalid, "pm25_is_observed"] = True
    df.loc[df["timestamp"] == ts_early_invalid, "pm25_ugm3"] = np.float32(600.0)

    # 2. Đỉnh nằm ngoài biên phải: t = test_end - 10h (> test_end - 24h) với PM2.5 = 650 (12/12 trạm) -> BỊ LOẠI
    ts_late_invalid = start_ts + pd.Timedelta(hours=389)
    df.loc[df["timestamp"] == ts_late_invalid, "pm25_is_observed"] = True
    df.loc[df["timestamp"] == ts_late_invalid, "pm25_ugm3"] = np.float32(650.0)

    # 3. Đỉnh có < 9/12 trạm quan trắc (8/12 trạm) tại giờ 160 với PM2.5 = 550 -> BỊ LOẠI
    ts_low_obs = start_ts + pd.Timedelta(hours=160)
    eight_stations = set(ObservatoryConfig.PRSA_STATIONS[:8])
    df.loc[df["timestamp"] == ts_low_obs, "pm25_is_observed"] = df.loc[
        df["timestamp"] == ts_low_obs, "station"
    ].isin(eight_stations)
    df.loc[df["timestamp"] == ts_low_obs, "pm25_ugm3"] = np.float32(550.0)

    # 4. Hai đỉnh đồng hạng (PM2.5 = 420.0, 12/12 trạm) tại giờ 150 và giờ 155 (cách nhau 5h < 168h)
    # -> Tie-break bắt buộc chọn giờ 150 (sớm hơn) và loại giờ 155 do cách < 168h
    ts_tie_earlier = start_ts + pd.Timedelta(hours=150)
    ts_tie_later = start_ts + pd.Timedelta(hours=155)
    for ts_tie in (ts_tie_earlier, ts_tie_later):
        df.loc[df["timestamp"] == ts_tie, "pm25_is_observed"] = True
        df.loc[df["timestamp"] == ts_tie, "pm25_ugm3"] = np.float32(420.0)

    # 5. Đỉnh hợp lệ thứ 2 tại giờ 150 + 168 = 318 (cách đúng 168h, PM2.5 = 310.0, 10/12 trạm)
    ts_second_valid = start_ts + pd.Timedelta(hours=318)
    ten_stations = set(ObservatoryConfig.PRSA_STATIONS[:10])
    df.loc[df["timestamp"] == ts_second_valid, "pm25_is_observed"] = df.loc[
        df["timestamp"] == ts_second_valid, "station"
    ].isin(ten_stations)
    df.loc[df["timestamp"] == ts_second_valid, "pm25_ugm3"] = np.float32(310.0)

    # 6. Khung giờ có 0/12 trạm quan trắc thật tại giờ 200
    ts_zero_obs = start_ts + pd.Timedelta(hours=200)
    df.loc[df["timestamp"] == ts_zero_obs, "pm25_is_observed"] = False

    selected = SmogEpisodeCatalog.select_episodes_from_df(df, target_count=6)
    assert selected["target_episode_count"] == 6
    assert selected["actual_episode_count"] == 2
    assert len(selected["episodes"]) == 2

    ep1 = selected["episodes"][0]
    ep2 = selected["episodes"][1]
    assert pd.Timestamp(ep1["peak_iso"]) == ts_tie_earlier
    assert ep1["frame_count"] == 73
    assert pd.Timestamp(ep1["start_iso"]) == ts_tie_earlier - pd.Timedelta(hours=48)
    assert pd.Timestamp(ep1["end_iso"]) == ts_tie_earlier + pd.Timedelta(hours=24)

    assert pd.Timestamp(ep2["peak_iso"]) == ts_second_valid
    assert ep2["observed_station_count_at_peak"] == 10
    assert ep2["frame_count"] == 73

    # Lưu parquet & smog_episodes.json vào tmp_path để kiểm tra get_frame và get_episode_frames
    web_cache_dir = tmp_path / "outputs" / "web_cache"
    web_cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(web_cache_dir / "telemetry_test.parquet", index=False)
    (web_cache_dir / "smog_episodes.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8"
    )

    cfg = ObservatoryConfig(course_project_dir=tmp_path)
    registry = AssetRegistry(cfg)
    telemetry_repo = TelemetryRepository(registry)
    catalog = SmogEpisodeCatalog(registry)

    episodes_resp = catalog.list_episodes()
    assert isinstance(episodes_resp, SmogEpisodesResponse)
    assert episodes_resp.actual_episode_count == 2
    assert episodes_resp.target_episode_count == 6

    ep_frames_resp = telemetry_repo.get_episode_frames("ep01")
    assert len(ep_frames_resp.frames) == 73
    assert pd.Timestamp(ep_frames_resp.frames[0].timestamp_iso) == ts_tie_earlier - pd.Timedelta(
        hours=48
    )
    assert pd.Timestamp(ep_frames_resp.frames[-1].timestamp_iso) == ts_tie_earlier + pd.Timedelta(
        hours=24
    )

    zero_frame = telemetry_repo.get_frame(ts_zero_obs.isoformat())
    assert zero_frame.observed_station_count == 0
    assert zero_frame.regional_mean_pm25 is None
    assert zero_frame.mean_wind is None
    assert zero_frame.mean_wind_u is None
    assert zero_frame.mean_wind_v is None


def test_boundary_origins_start_plus_95h_and_test_end(tmp_path: Path) -> None:
    """
    Review Focus #3: Kiểm tra biên t₀ = test_start + 95h (đúng 96 điểm lịch sử)
    và t₀ = test_end (ground_truth == [], observed_gt_count == 0, observed_mask_available == True).
    """
    df = _build_synthetic_telemetry_df(hours=150, base_pm25=55.0)
    web_cache_dir = tmp_path / "outputs" / "web_cache"
    web_cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(web_cache_dir / "telemetry_test.parquet", index=False)

    cfg = ObservatoryConfig(course_project_dir=tmp_path)
    registry = AssetRegistry(cfg)
    repo = TelemetryRepository(registry)

    start_ts = pd.Timestamp("2016-09-01 00:00:00+08:00")
    end_ts = start_ts + pd.Timedelta(hours=149)

    # Biên trái hợp lệ đầu tiên: test_start + 95h
    origin_start_boundary = (start_ts + pd.Timedelta(hours=95)).isoformat()
    bundle_start = repo.get_station_window_and_gt(
        station="Dongsi", origin_iso=origin_start_boundary, horizon=24
    )
    assert isinstance(bundle_start, StationWindowBundle)
    assert len(bundle_start.history) == 96
    assert pd.Timestamp(bundle_start.history[0].timestamp_iso) == start_ts
    assert pd.Timestamp(bundle_start.history[-1].timestamp_iso) == start_ts + pd.Timedelta(hours=95)
    assert bundle_start.scaled_input_31.shape[-2:] == (96, 31)
    assert bundle_start.observed_mask_available is True
    assert len(bundle_start.ground_truth) == 24
    assert bundle_start.observed_gt_count == 24

    # Biên phải: test_end -> ground_truth rỗng, observed_gt_count == 0
    bundle_end = repo.get_station_window_and_gt(
        station="Dongsi", origin_iso=end_ts.isoformat(), horizon=24
    )
    assert len(bundle_end.history) == 96
    assert bundle_end.ground_truth == []
    assert bundle_end.observed_mask_available is True
    assert bundle_end.observed_gt_count == 0
    assert bundle_end.kpi_unavailable_reason == "no_observed_ground_truth_in_window"


def test_tier2_missing_mask_honesty_when_only_test_csv_mounted(tmp_path: Path) -> None:
    """
    Kiểm tra tính trung thực ở Cấp 2 khi thiếu cả telemetry_test.parquet lẫn data/raw/
    (chỉ mount data/preprocess/test.csv): observed_mask_available == False và mọi is_observed is None.
    """
    preprocess_dir = tmp_path / "data" / "preprocess"
    preprocess_dir.mkdir(parents=True, exist_ok=True)

    # Tạo tệp test.csv thu nhỏ (140 giờ cho trạm Dongsi) với 33 cột chuẩn của WP01 test.csv
    start_ts = pd.Timestamp("2016-09-01 00:00:00")
    timestamps = pd.date_range(start=start_ts, periods=140, freq="1h")
    rows = []
    for ts in timestamps:
        row = {
            "station": "Dongsi",
            "datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "pm2.5": 88.0,
        }
        for feat in S1_EXPECTED_FEATURES:
            row[feat] = 0.0
        row["wd_NW"] = 1.0
        rows.append(row)
    pd.DataFrame(rows).to_csv(preprocess_dir / "test.csv", index=False)

    # Sao chép 3 scaler thật nếu đã dvc pull; nếu clone sạch thì xuất 3 LightweightStandardScaler tổng hợp chuẩn
    real_cfg = ObservatoryConfig()
    global_ckpt_dir = tmp_path / "outputs" / "checkpoints" / "global"
    global_ckpt_dir.mkdir(parents=True, exist_ok=True)
    real_s1 = real_cfg.preprocess_data_dir / "standard_scaler.pkl"
    real_s2 = real_cfg.global_ckpt_dir / "scaler_12stations_multivariate.joblib"
    real_s2_uni = real_cfg.global_ckpt_dir / "scaler_12stations_univariate.joblib"

    if real_s1.exists() and real_s2.exists() and real_s2_uni.exists():
        shutil.copy2(real_s1, preprocess_dir / "standard_scaler.pkl")
        shutil.copy2(real_s2, global_ckpt_dir / "scaler_12stations_multivariate.joblib")
        shutil.copy2(real_s2_uni, global_ckpt_dir / "scaler_12stations_univariate.joblib")
    else:
        s1_syn = LightweightStandardScaler()
        s1_syn.feature_names_in_ = np.asarray(S1_EXPECTED_FEATURES, dtype=object)
        s1_syn.n_features_in_ = len(S1_EXPECTED_FEATURES)
        s1_syn.mean_ = np.zeros(len(S1_EXPECTED_FEATURES), dtype=np.float64)
        s1_syn.scale_ = np.ones(len(S1_EXPECTED_FEATURES), dtype=np.float64)
        s1_syn.var_ = np.ones(len(S1_EXPECTED_FEATURES), dtype=np.float64)

        s2_syn = LightweightStandardScaler()
        s2_syn.feature_names_in_ = np.asarray(S2_EXPECTED_FEATURES, dtype=object)
        s2_syn.n_features_in_ = len(S2_EXPECTED_FEATURES)
        s2_mean = np.zeros(len(S2_EXPECTED_FEATURES), dtype=np.float64)
        s2_scale = np.ones(len(S2_EXPECTED_FEATURES), dtype=np.float64)
        s2_mean[0] = ObservatoryConfig.S2_PM25_MEAN
        s2_scale[0] = ObservatoryConfig.S2_PM25_SCALE
        s2_syn.mean_ = s2_mean
        s2_syn.scale_ = s2_scale
        s2_syn.var_ = s2_scale**2

        s2_uni_syn = LightweightStandardScaler()
        s2_uni_syn.feature_names_in_ = np.asarray(S2_UNI_EXPECTED_FEATURES, dtype=object)
        s2_uni_syn.n_features_in_ = 1
        s2_uni_syn.mean_ = np.array([ObservatoryConfig.S2_PM25_MEAN], dtype=np.float64)
        s2_uni_syn.scale_ = np.array([ObservatoryConfig.S2_PM25_SCALE], dtype=np.float64)
        s2_uni_syn.var_ = s2_uni_syn.scale_**2

        joblib.dump(s1_syn, preprocess_dir / "standard_scaler.pkl")
        joblib.dump(s2_syn, global_ckpt_dir / "scaler_12stations_multivariate.joblib")
        joblib.dump(s2_uni_syn, global_ckpt_dir / "scaler_12stations_univariate.joblib")

    cfg = ObservatoryConfig(course_project_dir=tmp_path)
    registry = AssetRegistry(cfg)
    repo = TelemetryRepository(registry)

    origin_iso = (
        pd.Timestamp("2016-09-01 00:00:00+08:00") + pd.Timedelta(hours=100)
    ).isoformat()
    bundle = repo.get_station_window_and_gt(station="Dongsi", origin_iso=origin_iso, horizon=24)

    assert bundle.observed_mask_available is False
    assert bundle.observed_gt_count is None
    assert bundle.kpi_unavailable_reason == "observed_mask_source_unavailable"
    assert len(bundle.ground_truth) == 24
    assert all(pt.is_observed is None for pt in bundle.ground_truth)
    assert all(pt.is_observed is None for pt in bundle.history)


def test_arena_metrics_repository_five_keys_and_series_metadata() -> None:
    """
    Kiểm tra ArenaMetricsRepository:
    - Đủ 5 khóa REST cố định.
    - ablation1 tách riêng series multivariate (s2) và univariate (s2_uni).
    - ablation3 tách riêng wp03_stochastic_probsparse_training và wp03_full_attention_training.
    - Đơn vị vật lý của MSE là '(µg/m³)²'.
    - finetune_by_model và finetune_by_station có n_seeds == 1 và supports_error_bars == False.
    """
    cfg = ObservatoryConfig()
    registry = AssetRegistry(cfg)
    arena_repo = ArenaMetricsRepository(registry)
    metrics = arena_repo.get_metrics()

    dumped = metrics.model_dump()
    assert set(dumped.keys()) == {
        "ablation1_multivar_vs_univar",
        "ablation2_multi_horizon",
        "ablation3_probsparse_vs_full",
        "finetune_by_model",
        "finetune_by_station",
    }

    # Ablation 1: multivariate (s2) vs univariate (s2_uni)
    ab1_modes = {s.feature_mode: s for s in metrics.ablation1_multivar_vs_univar.series}
    assert "multivariate" in ab1_modes
    assert "univariate" in ab1_modes
    assert ab1_modes["multivariate"].scaler_ref == "s2"
    assert ab1_modes["univariate"].scaler_ref == "s2_uni"
    assert ab1_modes["multivariate"].mse_physical_unit == "(µg/m³)²"
    assert ab1_modes["multivariate"].n_seeds == 3
    assert ab1_modes["multivariate"].supports_error_bars is True

    # Ablation 3: wp03_stochastic_probsparse_training vs wp03_full_attention_training
    ab3_variants = {s.model_variant for s in metrics.ablation3_probsparse_vs_full.series}
    assert "wp03_stochastic_probsparse_training" in ab3_variants
    assert "wp03_full_attention_training" in ab3_variants
    for s in metrics.ablation3_probsparse_vs_full.series:
        assert s.mse_physical_unit == "(µg/m³)²"
        assert s.n_seeds == 3
        assert s.supports_error_bars is True

    # Fine-tune groups: n_seeds == 1, supports_error_bars == False
    for group in (metrics.finetune_by_model, metrics.finetune_by_station):
        assert len(group.series) >= 1
        for s in group.series:
            assert s.n_seeds == 1
            assert s.supports_error_bars is False
            assert s.mse_physical_unit == "(µg/m³)²"


def test_xai_repository_rq3_table_provenance_and_path_traversal() -> None:
    """
    Review Focus #5: Kiểm tra XAIRepository đọc bảng RQ3 4 dòng (H=1,6,12,24, +7.13% tại H=12h bản v3)
    trực tiếp từ docs/reports/WP04_Summary_261123_2140.md, provenance archived_wp04_input_mismatch
    và chặn tuyệt đối Path Traversal qua resolve_whitelisted_figure().
    """
    cfg = ObservatoryConfig()
    registry = AssetRegistry(cfg)
    xai_repo = XAIRepository(registry)

    summary = xai_repo.get_summary()
    assert summary.archived_provenance.validation_status == "archived_wp04_input_mismatch"
    assert summary.archived_provenance.wp04_seed == 42
    assert summary.archived_provenance.serving_canonical_patchtst_h24_seed == 1024
    ig_json = json.loads(
        (cfg.reports_dir / "ig_smog_spikes_attribution.json").read_text(encoding="utf-8")
    )
    expected_delta = float(ig_json["mean_convergence_delta"])
    assert math.isclose(
        summary.archived_provenance.convergence_delta_raw, expected_delta, rel_tol=1e-9
    )
    assert math.isfinite(summary.archived_provenance.convergence_delta_raw)

    rq3_rows = summary.rq3_smog_spikes_table
    assert len(rq3_rows) == 4
    horizons = [r["horizon"] for r in rq3_rows]
    assert horizons == [1, 6, 12, 24]

    row_h12 = next(r for r in rq3_rows if r["horizon"] == 12)
    assert row_h12["mae_improvement_str"] == "+7.13%"
    assert row_h12["mae_improvement_pct"] == pytest.approx(7.13)
    assert row_h12["multivariate_mae"] == pytest.approx(75.65)
    assert row_h12["univariate_mae"] == pytest.approx(81.47)

    # Kiểm tra whitelist ảnh hợp lệ
    valid_fig = xai_repo.resolve_whitelisted_figure("shap_global_importance.png")
    assert valid_fig.exists()
    assert valid_fig.name == "shap_global_importance.png"

    # Kiểm tra chặn Path Traversal trước khi chạm filesystem
    for malicious_name in (
        "../../configs/default.yaml",
        "%2e%2e/default.yaml",
        "%2e%2e%2fconfigs%2fdefault.yaml",
        "../WP04_Summary_261123_2140.md",
        "not_in_whitelist.png",
        "subdir/shap_global_importance.png",
    ):
        with pytest.raises(KeyError):
            xai_repo.resolve_whitelisted_figure(malicious_name)


def test_torch_free_and_zero_asserts_in_task2_modules() -> None:
    """Đảm bảo asset_registry.py và data_repository.py không có câu lệnh assert và không import torch."""
    for module_rel in ("src/app/asset_registry.py", "src/app/data_repository.py"):
        source = (COURSE_PROJECT_DIR / module_rel).read_text(encoding="utf-8")
        tree = ast.parse(source)
        assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert len(assert_nodes) == 0, f"Phát hiện câu lệnh assert trong {module_rel}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"Import torch trong {module_rel}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("torch"), f"From torch import trong {module_rel}"


def test_sha256_cache_single_key_lookup_and_tamper_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Xác minh I2:
    - Bộ đệm SHA-256 tránh băm lại đĩa khi stat (st_size, st_mtime_ns) không đổi.
    - is_model_servable / get_model_manifest_entry / resolve_onnx_model_path chỉ băm duy nhất
      mô hình được hỏi, không quét toàn bộ mô hình khác trong manifest.
    - Giả mạo nội dung (khác size hoặc cùng size + invalidate_sha256_cache) vẫn bị chặn tức thì.
    """
    onnx_dir = tmp_path / "outputs" / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    payload_p = b"patchtst-onnx-payload-alpha-v1"
    payload_d = b"dlinear-onnx-payload-beta-v1"
    file_p = onnx_dir / "patchtst_multivariate_H24_pretrained.onnx"
    file_d = onnx_dir / "dlinear_multivariate_H24_pretrained.onnx"
    file_p.write_bytes(payload_p)
    file_d.write_bytes(payload_d)

    sha_p = hashlib.sha256(payload_p).hexdigest()
    sha_d = hashlib.sha256(payload_d).hexdigest()
    key_p = ObservatoryConfig.make_model_key("patchtst", "multivariate", 24, "pretrained")
    key_d = ObservatoryConfig.make_model_key("dlinear", "multivariate", 24, "pretrained")

    manifest_data = {
        "schema_version": "1.0",
        "informer_release_blocked": True,
        "selected_informer_adapter": None,
        "models": {
            key_p: {
                "model_key": key_p,
                "model": "patchtst",
                "mode": "multivariate",
                "horizon": 24,
                "variant": "pretrained",
                "servable": True,
                "onnx_path": file_p.name,
                "onnx_sha256": sha_p,
            },
            key_d: {
                "model_key": key_d,
                "model": "dlinear",
                "mode": "multivariate",
                "horizon": 24,
                "variant": "pretrained",
                "servable": True,
                "onnx_path": file_d.name,
                "onnx_sha256": sha_d,
            },
        },
    }
    (onnx_dir / "onnx_manifest.json").write_text(
        json.dumps(manifest_data), encoding="utf-8"
    )

    registry = AssetRegistry(ObservatoryConfig(course_project_dir=tmp_path))
    hash_calls: List[str] = []
    orig_compute = AssetRegistry._compute_file_sha256

    def _counting_sha256(path: Path) -> str:
        hash_calls.append(path.name)
        return orig_compute(path)

    monkeypatch.setattr(registry, "_compute_file_sha256", _counting_sha256)

    # 1. Single-key check chỉ băm đúng patchtst, không băm dlinear
    assert registry.is_model_servable("patchtst", "multivariate", 24, "pretrained") == (
        True,
        None,
    )
    assert hash_calls == [file_p.name]

    # 2. Gọi lại nhiều lần -> hit cache, 0 lần đọc đĩa mới
    assert registry.is_model_servable("patchtst", "multivariate", 24, "pretrained") == (
        True,
        None,
    )
    entry = registry.get_model_manifest_entry("patchtst", "multivariate", 24, "pretrained")
    assert entry is not None and entry["onnx_sha256"] == sha_p
    assert registry.resolve_onnx_model_path(key_p, entry=entry) == file_p
    assert hash_calls == [file_p.name]

    # 3. verify_manifest chỉ băm dlinear vì patchtst đã nằm trong cache
    st1 = registry.verify_manifest()
    assert st1.verified is True
    assert hash_calls == [file_p.name, file_d.name]

    # 4. verify_manifest lần hai dùng hoàn toàn cache
    st2 = registry.verify_manifest()
    assert st2.verified is True
    assert hash_calls == [file_p.name, file_d.name]

    # 5. Giả mạo kích thước tệp -> cache miss theo st_size và chặn ngay
    file_p.write_bytes(b"tampered-different-len")
    assert registry.is_model_servable("patchtst", "multivariate", 24, "pretrained") == (
        False,
        "artifact_integrity_failed",
    )
    assert registry.verify_manifest().verified is False

    # 6. Giả mạo đúng bằng độ dài cũ + invalidate_sha256_cache -> vẫn phát hiện
    same_len_tamper = b"X" * len(payload_p)
    file_p.write_bytes(same_len_tamper)
    registry.invalidate_sha256_cache(file_p)
    assert registry.is_model_servable("patchtst", "multivariate", 24, "pretrained") == (
        False,
        "artifact_integrity_failed",
    )


def test_concurrent_lazy_init_scalers_and_telemetry_repo() -> None:
    """
    Xác minh I3: Khởi tạo lười đồng thời trên nhiều luồng cho AssetRegistry.load_scalers()
    và TelemetryRepository đảm bảo an toàn khóa, giữ đúng thứ tự cờ _observed_mask_available.
    """
    import concurrent.futures
    import threading

    registry = AssetRegistry(ObservatoryConfig())
    paths = registry.resolve_paths()
    has_scalers = (
        paths.s1_scaler_path.exists()
        and paths.s2_scaler_path.exists()
        and paths.s2_uni_scaler_path.exists()
    )
    has_telemetry_with_mask = paths.telemetry_parquet_path.exists() or (
        paths.test_csv_path.exists()
        and paths.raw_data_dir.exists()
        and any(paths.raw_data_dir.rglob("*.csv"))
    )
    if not (has_scalers and has_telemetry_with_mask):
        pytest.skip(
            "Cần chạy dvc pull / prepare_observatory_assets.py để có 3 scaler và dữ liệu telemetry thật."
        )
    repo = TelemetryRepository(registry)
    barrier = threading.Barrier(8)

    def _worker(_idx: int) -> tuple[int, bool, int]:
        barrier.wait(timeout=5.0)
        bundle_s = registry.load_scalers()
        has_mask = repo.has_observed_mask()
        win = repo.get_station_window_and_gt(
            station="Dongsi",
            origin_iso="2016-12-15T12:00:00+08:00",
            horizon=24,
        )
        return id(bundle_s), bool(has_mask and win.observed_mask_available), len(win.history)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))

    assert len({r[0] for r in results}) == 1
    assert all(r[1] is True and r[2] == 96 for r in results)


def test_lightweight_scaler_parity_and_zero_sklearn_import() -> None:
    """
    Xác minh LightweightStandardScaler + _ScalerShimNumpyUnpickler:
    - Nạp bộ 3 scaler thật qua AssetRegistry.load_scalers() mà KHÔNG nạp sklearn hay scipy.
    - Cho kết quả biến đổi khớp bit-exact (max abs diff == 0.0) so với sklearn.preprocessing.StandardScaler.
    """
    import subprocess

    paths_probe = AssetRegistry(ObservatoryConfig()).resolve_paths()
    if not (
        paths_probe.s1_scaler_path.exists()
        and paths_probe.s2_scaler_path.exists()
        and paths_probe.s2_uni_scaler_path.exists()
    ):
        pytest.skip(
            "Cần chạy dvc pull để có 3 tệp scaler sklearn thật (standard_scaler.pkl, scaler_12stations_*.joblib)."
        )

    # 1. Xác minh tiến trình cô lập không import sklearn / scipy khi nạp 3 scaler thật
    probe_code = (
        "import sys; "
        f"sys.path.insert(0, {str(COURSE_PROJECT_DIR)!r}); "
        "from src.app.asset_registry import AssetRegistry, LightweightStandardScaler; "
        "from src.app.config import ObservatoryConfig; "
        "bundle = AssetRegistry(ObservatoryConfig()).load_scalers(); "
        "assert isinstance(bundle.s1, LightweightStandardScaler); "
        "assert isinstance(bundle.s2, LightweightStandardScaler); "
        "assert isinstance(bundle.s2_uni, LightweightStandardScaler); "
        "assert 'sklearn' not in sys.modules, f'sklearn leaked: {list(sys.modules)}'; "
        "assert 'scipy' not in sys.modules, f'scipy leaked: {list(sys.modules)}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Scaler isolation failed: {proc.stderr}"

    # 2. So sánh bit-exact với sklearn.preprocessing.StandardScaler (nếu scikit-learn có cài trong venv)
    import importlib.util

    if importlib.util.find_spec("sklearn") is None:
        return

    cfg = ObservatoryConfig()
    registry = AssetRegistry(cfg)
    bundle = registry.load_scalers()
    paths = registry.resolve_paths()
    rng = np.random.default_rng(42)

    for lw_scaler, path, cols in (
        (bundle.s1, paths.s1_scaler_path, S1_EXPECTED_FEATURES),
        (bundle.s2, paths.s2_scaler_path, S2_EXPECTED_FEATURES),
        (bundle.s2_uni, paths.s2_uni_scaler_path, S2_UNI_EXPECTED_FEATURES),
    ):
        sk_scaler = joblib.load(path)
        sample_df = pd.DataFrame(
            rng.normal(loc=10.0, scale=25.0, size=(32, len(cols))),
            columns=list(cols),
            dtype=np.float64,
        )
        out_lw = lw_scaler.transform(sample_df)
        out_sk = sk_scaler.transform(sample_df)
        assert out_lw.dtype == np.float64
        assert float(np.max(np.abs(out_lw - out_sk))) == 0.0

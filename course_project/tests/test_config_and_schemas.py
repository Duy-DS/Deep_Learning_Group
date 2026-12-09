"""Kiểm thử đơn vị cho ObservatoryConfig, bảng tọa độ WGS84 12 trạm và các hợp đồng Pydantic v2."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import pytest
import yaml

COURSE_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(COURSE_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(COURSE_PROJECT_DIR))

from src.app.config import (
    AppConstants,
    ObservatoryConfig,
    classify_pm25_severity_band,
    load_station_registry,
    wind_direction_to_degrees,
    wind_to_uv,
)
from src.app.schemas import (
    ApiErrorDetail,
    ArenaMetricGroup,
    ArenaMetricsResponse,
    ArenaSeriesMetadata,
    CapabilitiesSchema,
    CsvAuditResponse,
    CsvForecastResponse,
    EpisodeFramesResponse,
    ForecastPoint,
    GroundTruthPoint,
    HealthResponse,
    InferenceReadinessReport,
    MapFrameResponse,
    MapStationPoint,
    ModelForecastSeries,
    SmogEpisodeSummary,
    StationForecastRequest,
    StationForecastResponse,
    StationInfoResponse,
    StationMetadata,
    StationTestStats,
    XAIArchivedProvenance,
    XAIReconstructionProvenance,
    XAISummaryResponse,
)


def test_stations_wgs84_registry_matches_default_yaml_and_bounds() -> None:
    """Xác nhận configs/stations_wgs84.json khớp 12 trạm trong default.yaml, thuộc khung Bắc Kinh và đủ provenance."""
    default_yaml_path = COURSE_PROJECT_DIR / "configs" / "default.yaml"
    with default_yaml_path.open("r", encoding="utf-8") as handle:
        cfg_yaml = yaml.safe_load(handle)

    expected_stations = list(cfg_yaml["data"]["stations"])
    assert len(expected_stations) == 12

    stations_path = COURSE_PROJECT_DIR / "configs" / "stations_wgs84.json"
    assert stations_path.exists(), "Thiếu tệp configs/stations_wgs84.json"

    stations = load_station_registry(stations_path)
    assert len(stations) == 12
    assert [s.station_id for s in stations] == expected_stations

    for st in stations:
        assert isinstance(st, StationMetadata)
        assert st.crs == "EPSG:4326"
        assert 39.4 <= st.lat <= 41.1, f"Vĩ độ trạm {st.station_id} ngoài khung Bắc Kinh: {st.lat}"
        assert 115.4 <= st.lon <= 117.5, f"Kinh độ trạm {st.station_id} ngoài khung Bắc Kinh: {st.lon}"
        assert st.zone.strip() != ""
        assert st.verification_status in {"verified", "unverified_approximate"}
        assert st.source_name.strip() != ""
        assert st.source_record_id.strip() != ""
        if st.verification_status == "unverified_approximate":
            assert st.verified_date is None


def test_classify_pm25_severity_band_half_open_boundaries() -> None:
    """Kiểm tra ranh giới nửa mở [0, 35), [35, 75), [75, 115), [115, 150), [150, 250), [250, +inf)."""
    assert classify_pm25_severity_band(0.0) == "good"
    assert classify_pm25_severity_band(34.99) == "good"
    assert classify_pm25_severity_band(35.0) == "moderate"
    assert classify_pm25_severity_band(74.99) == "moderate"
    assert classify_pm25_severity_band(75.0) == "elevated"
    assert classify_pm25_severity_band(114.99) == "elevated"
    assert classify_pm25_severity_band(115.0) == "high"
    assert classify_pm25_severity_band(149.99) == "high"
    assert classify_pm25_severity_band(150.0) == "smog_spike"
    assert classify_pm25_severity_band(249.99) == "smog_spike"
    assert classify_pm25_severity_band(250.0) == "severe_spike"
    assert classify_pm25_severity_band(600.0) == "severe_spike"


def test_wind_physics_source_flow_and_uv_circular_average() -> None:
    """Kiểm tra chuyển đổi góc nguồn/dòng chảy hướng gió và trung bình vector (u, v) qua mốc 0 độ."""
    wd_source_deg, wd_flow_deg = wind_direction_to_degrees("NW")
    assert wd_source_deg == pytest.approx(315.0)
    assert wd_flow_deg == pytest.approx(135.0)

    u_se, v_se = wind_to_uv(2.0, 135.0)
    assert u_se == pytest.approx(math.sqrt(2.0), rel=1e-6)
    assert v_se == pytest.approx(-math.sqrt(2.0), rel=1e-6)
    assert u_se > 0.0
    assert v_se < 0.0

    # Trung bình hai luồng gió 359° và 1° qua vector (u, v) phải xấp xỉ 0° (Bắc), tuyệt đối không ra 180°
    u1, v1 = wind_to_uv(5.0, 359.0)
    u2, v2 = wind_to_uv(5.0, 1.0)
    u_mean = 0.5 * (u1 + u2)
    v_mean = 0.5 * (v1 + v2)
    mean_flow_deg = (math.degrees(math.atan2(u_mean, v_mean)) + 360.0) % 360.0
    if mean_flow_deg > 180.0:
        mean_flow_deg -= 360.0
    assert abs(mean_flow_deg) < 1e-6
    assert v_mean > 4.99


def test_canonical_model_key_and_app_constants_compatibility() -> None:
    """Kiểm tra quy ước khóa mô hình canonical và tính tương thích ngược với AppConstants."""
    global_key = ObservatoryConfig.make_model_key("PatchTST", "multivariate", 24, "pretrained")
    assert global_key == "patchtst_multivariate_H24_pretrained"

    station_key = ObservatoryConfig.make_model_key(
        "Informer", "multivariate", 24, "finetuned", station="Dongsi"
    )
    assert station_key == "informer_multivariate_H24_finetuned_Dongsi"

    assert ObservatoryConfig.LOOKBACK_HOURS == 96
    assert ObservatoryConfig.HORIZONS == (24, 48, 96, 192)
    assert ObservatoryConfig.MAX_UPLOAD_BYTES == 5 * 1024 * 1024
    assert ObservatoryConfig.MAX_ROWS == 50_000
    assert ObservatoryConfig.MAX_COLS == 40
    assert ObservatoryConfig.MAX_CELL_CHARS == 64
    assert AppConstants.LOOKBACK_HOURS == 96
    assert len(AppConstants.PRSA_STATIONS) == 12


def test_health_and_station_forecast_schemas_and_zero_asserts() -> None:
    """Kiểm tra HealthResponse với 8 cờ CapabilitiesSchema và StationForecastResponse khi thiếu nguồn mask."""
    caps = CapabilitiesSchema(
        map_replay=False,
        live_inference=True,
        observed_gt_kpi=False,
        xai_archived_summary=True,
        xai_interactive_matrix=False,
        arena_metrics=True,
        csv_audit=True,
        csv_sample_available=False,
    )
    cap_dump = caps.model_dump()
    assert set(cap_dump.keys()) == {
        "map_replay",
        "live_inference",
        "observed_gt_kpi",
        "xai_archived_summary",
        "xai_interactive_matrix",
        "arena_metrics",
        "csv_audit",
        "csv_sample_available",
    }

    health = HealthResponse(
        status="ok",
        engine="pytorch",
        tier="tier_2_pytorch",
        manifest_verified=True,
        capabilities=caps,
        missing_assets=["telemetry_test.parquet", "data/raw"],
    )
    assert health.capabilities.live_inference is True
    assert health.capabilities.map_replay is False

    # Hợp đồng Cấp 2 khi thiếu nguồn mặt nạ quan trắc thô
    forecast_resp = StationForecastResponse(
        station="Dongsi",
        origin_iso="2016-12-16T12:00:00+08:00",
        horizon=24,
        variant="pretrained",
        feature_mode="multivariate",
        engine="pytorch",
        history=[
            GroundTruthPoint(
                timestamp_iso="2016-12-16T12:00:00+08:00",
                pm25_ugm3=185.0,
                is_observed=None,
            )
        ],
        forecasts=[
            ModelForecastSeries(
                model="patchtst",
                model_key="patchtst_multivariate_H24_pretrained",
                serving_variant="PatchTST_CanonicalServing",
                latency_ms=12.4,
                points=[
                    ForecastPoint(
                        step=1,
                        timestamp_iso="2016-12-16T13:00:00+08:00",
                        pm25_ugm3=190.2,
                        severity_band="smog_spike",
                    )
                ],
                mae=None,
                rmse=None,
            )
        ],
        ground_truth=[
            GroundTruthPoint(
                timestamp_iso="2016-12-16T13:00:00+08:00",
                pm25_ugm3=188.0,
                is_observed=None,
            )
        ],
        observed_mask_available=False,
        observed_gt_count=None,
        mae=None,
        rmse=None,
        kpi_unavailable_reason="observed_mask_source_unavailable",
    )
    assert forecast_resp.observed_mask_available is False
    assert forecast_resp.observed_gt_count is None
    assert forecast_resp.mae is None
    assert forecast_resp.kpi_unavailable_reason == "observed_mask_source_unavailable"
    assert forecast_resp.ground_truth[0].is_observed is None

    # Đảm bảo toàn bộ 24 schema được định nghĩa hợp lệ và config.py/schemas.py có 0 câu lệnh assert
    all_schemas = [
        CapabilitiesSchema,
        HealthResponse,
        StationMetadata,
        StationTestStats,
        StationInfoResponse,
        SmogEpisodeSummary,
        MapStationPoint,
        MapFrameResponse,
        EpisodeFramesResponse,
        ForecastPoint,
        GroundTruthPoint,
        ModelForecastSeries,
        StationForecastRequest,
        StationForecastResponse,
        InferenceReadinessReport,
        CsvAuditResponse,
        CsvForecastResponse,
        XAIArchivedProvenance,
        XAIReconstructionProvenance,
        XAISummaryResponse,
        ArenaSeriesMetadata,
        ArenaMetricGroup,
        ArenaMetricsResponse,
        ApiErrorDetail,
    ]
    assert len(all_schemas) == 24

    for module_rel in ("src/app/config.py", "src/app/schemas.py"):
        source = (COURSE_PROJECT_DIR / module_rel).read_text(encoding="utf-8")
        tree = ast.parse(source)
        assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert len(assert_nodes) == 0, f"Phát hiện câu lệnh assert trong {module_rel}"

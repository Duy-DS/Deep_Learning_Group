"""Kiểm thử đơn vị cho bộ xác thực CSV PRSA (Mode A) và biểu đồ Plotly (cổng G0)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import pytest

COURSE_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(COURSE_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(COURSE_PROJECT_DIR))

from src.app.chart_builder import ForecastChartBuilder
from src.app.config import AppConstants, TOKENS
from src.app.csv_validator import PRSAValidator
from src.app.fixture_provider import FixtureScenarioProvider


def _make_sample_prsa_csv(
    rows: int = 120,
    station: str = "Aotizhongxin",
    include_pm25: bool = True,
    include_time: bool = True,
    duplicate_last: bool = False,
) -> bytes:
    """Tạo nội dung CSV mẫu theo đúng cấu trúc PRSA để phục vụ unit test."""
    dates = pd.date_range("2015-01-01 00:00", periods=rows, freq="1h")
    data: dict[str, object] = {}
    if include_time:
        data["year"] = dates.year
        data["month"] = dates.month
        data["day"] = dates.day
        data["hour"] = dates.hour
    if include_pm25:
        data["PM2.5"] = [50.0 + (i % 30) for i in range(rows)]
    data["TEMP"] = [2.0 for _ in range(rows)]
    data["PRES"] = [1020.0 for _ in range(rows)]
    data["DEWP"] = [-10.0 for _ in range(rows)]
    data["wd"] = ["NW" for _ in range(rows)]
    data["WSPM"] = [3.2 for _ in range(rows)]
    data["station"] = [station for _ in range(rows)]

    df = pd.DataFrame(data)
    if duplicate_last:
        df = pd.concat([df, df.iloc[[-1]]], ignore_index=True)

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_validator_rejects_empty_and_missing_columns() -> None:
    """Từ chối rõ ràng file rỗng, thiếu cột PM2.5 hoặc thiếu cột thời gian."""
    validator = PRSAValidator(lookback=96)

    empty_rep = validator.validate_bytes(b"", "empty.csv")
    assert not empty_rep.is_valid
    assert empty_rep.errors

    no_pm_rep = validator.validate_bytes(
        _make_sample_prsa_csv(include_pm25=False), "no_pm.csv"
    )
    assert not no_pm_rep.is_valid
    assert any("PM2.5" in err for err in no_pm_rep.errors)

    no_time_rep = validator.validate_bytes(
        _make_sample_prsa_csv(include_time=False), "no_time.csv"
    )
    assert not no_time_rep.is_valid
    assert any("thời gian" in err.lower() for err in no_time_rep.errors)


def test_validator_rejects_short_series_and_reports_duplicates() -> None:
    """Chặn chuỗi < 96 giờ và đếm chính xác bản ghi trùng timestamp."""
    validator = PRSAValidator(lookback=96)

    short_rep = validator.validate_bytes(_make_sample_prsa_csv(rows=50), "short.csv")
    assert not short_rep.is_valid
    assert any("96" in err for err in short_rep.errors)

    dup_rep = validator.validate_bytes(
        _make_sample_prsa_csv(rows=110, duplicate_last=True), "dup.csv"
    )
    assert dup_rep.is_valid
    assert dup_rep.duplicate_count == 1
    assert dup_rep.row_count == 110


def test_validator_causal_window_ignores_future_rows() -> None:
    """Thay đổi dữ liệu sau t₀ tuyệt đối không làm thay đổi cửa sổ lịch sử tại t₀."""
    csv_a = _make_sample_prsa_csv(rows=130)
    df_b = pd.read_csv(io.BytesIO(csv_a))
    df_b.loc[105:, "PM2.5"] = 999.0
    csv_b = df_b.to_csv(index=False).encode("utf-8")

    val_a = PRSAValidator(lookback=96)
    rep_a = val_a.validate_bytes(csv_a, "a.csv")
    assert rep_a.is_valid

    val_b = PRSAValidator(lookback=96)
    rep_b = val_b.validate_bytes(csv_b, "b.csv")
    assert rep_b.is_valid

    origins = val_a.get_valid_origins("Aotizhongxin")
    target_origin = origins[5]  # nằm trước vị trí dòng 105 bị chỉnh sửa

    win_a = val_a.extract_history_window("Aotizhongxin", target_origin)
    win_b = val_b.extract_history_window("Aotizhongxin", target_origin)

    assert win_a.timestamps == win_b.timestamps
    assert win_a.pm25_values == win_b.pm25_values
    assert len(win_a.timestamps) == 96


def test_validator_reads_real_raw_prsa_station_readonly() -> None:
    """Đọc được file PRSA thực tế trong data/raw/ và xuất cửa sổ 96 giờ hợp lệ."""
    raw_files = AppConstants.list_raw_csv_files()
    if not raw_files:
        pytest.skip("Không tìm thấy data/raw/*.csv trong môi trường kiểm thử.")

    validator = PRSAValidator(lookback=96)
    report = validator.validate_path(raw_files[0])
    assert report.is_valid
    assert report.row_count > 1000
    assert len(report.stations) == 1

    origins = validator.get_valid_origins(report.stations[0], max_items=50)
    assert origins
    window_slice = validator.extract_history_window(report.stations[0], origins[-1])
    assert len(window_slice.timestamps) == 96
    assert window_slice.last_observed_pm25 is not None


def test_chart_builder_traces_and_scientific_honesty() -> None:
    """Biểu đồ Mode B có trace nét liền/đứt, ngưỡng 150, watermark; Mode A không vẽ dự báo."""
    provider = FixtureScenarioProvider()
    builder = ForecastChartBuilder()

    # Mode B Fixture
    fix = provider.build_fixture_scenario("Aotizhongxin", "LSTM", 48)
    fig_fix = builder.build_figure(fix)
    assert len(fig_fix.data) == 3  # History, Forecast, Origin marker
    assert fig_fix.data[0].line.color == TOKENS.ink
    assert fig_fix.data[0].line.dash == "solid"
    assert fig_fix.data[0].line.shape == "linear"
    assert fig_fix.data[0].connectgaps is False
    assert fig_fix.data[1].line.color == TOKENS.primary
    assert fig_fix.data[1].line.dash == "dash"
    assert any("MINH HỌA UI" in str(ann.text) for ann in fig_fix.layout.annotations)
    assert any("150 µg/m³" in str(ann.text) for ann in fig_fix.layout.annotations)
    assert any(str(ann.text) == "t₀" for ann in fig_fix.layout.annotations)

    # Mode A Exploration
    validator = PRSAValidator(lookback=96)
    rep = validator.validate_bytes(_make_sample_prsa_csv(rows=110), "sample.csv")
    origin = validator.get_valid_origins("Aotizhongxin")[-1]
    win = validator.extract_history_window("Aotizhongxin", origin)
    exp = provider.build_exploration_scenario(win, rep, 24)
    fig_exp = builder.build_figure(exp)
    assert len(fig_exp.data) == 2  # Chỉ History + Origin marker, không có forecast giả
    assert any("CHƯA CÓ DỰ BÁO" in str(ann.text) for ann in fig_exp.layout.annotations)

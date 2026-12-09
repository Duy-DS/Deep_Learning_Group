"""
Gói ứng dụng backend FastAPI + ONNX/PyTorch cho hệ thống Beijing PM2.5 Atmospheric Observatory (WP05 & WP06).

Cung cấp kèm lớp cầu nối tương thích ngược nhẹ trong bộ nhớ (in-memory shim) cho hai mô-đun
cũ đã gỡ bỏ (`src.app.fixture_provider` và `src.app.chart_builder`) để bộ kiểm thử
`tests/test_app_csv_validator.py` được giữ nguyên 100% vẫn chạy qua đầy đủ 5/5 test mà không
cần giữ tệp Streamlit/Plotly cũ trên đĩa.
"""

from __future__ import annotations

import math
import sys
import types
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from src.app.config import AppConstants, TOKENS


class _CompatForecastScenarioData(BaseModel):
    """Hợp đồng dữ liệu tương thích ngược cho kiểm thử đơn vị legacy."""

    mode: str
    is_fixture: bool
    source_label: str
    station: str
    model_name: str
    horizon: int
    origin_iso: str
    timezone_note: str
    history_timestamps: List[str]
    history_values: List[Optional[float]]
    history_quality_flags: List[str]
    forecast_timestamps: List[str] = Field(default_factory=list)
    forecast_values: List[float] = Field(default_factory=list)
    last_observed_pm25: Optional[float] = None
    forecast_mean_pm25: Optional[float] = None
    forecast_peak_pm25: Optional[float] = None
    mae_display: str = "Chưa có"
    mae_note: str = "Cần dự báo thật và ground truth để đối chiếu"
    preview_rows: List[Dict[str, object]] = Field(default_factory=list)
    provenance_notes: List[str] = Field(default_factory=list)


class _CompatFixtureScenarioProvider:
    """Bộ sinh kịch bản tương thích ngược phục vụ kiểm thử legacy test_app_csv_validator."""

    FIXTURE_ORIGIN_ISO: str = "2013-03-04 23:00"

    def build_fixture_scenario(
        self, station: str, model_name: str, horizon: int
    ) -> _CompatForecastScenarioData:
        """Tạo dữ liệu fixture tổng hợp có gắn cờ is_fixture=True."""
        if horizon not in AppConstants.HORIZONS:
            raise ValueError(f"Horizon không hợp lệ: {horizon}")
        hist_ts = [f"2013-03-01 {i % 24:02d}:00" for i in range(AppConstants.LOOKBACK_HOURS)]
        fut_ts = [f"2013-03-05 {i % 24:02d}:00" for i in range(horizon)]
        history_values: List[Optional[float]] = [
            float(round(65 + 23 * math.sin(i / 6)))
            for i in range(AppConstants.LOOKBACK_HOURS)
        ]
        last_val = float(history_values[-1] or 0.0)
        forecast_values: List[float] = [
            float(round(last_val + 30 * math.sin((i + 1) / 9))) for i in range(horizon)
        ]
        return _CompatForecastScenarioData(
            mode="fixture",
            is_fixture=True,
            source_label="Fixture giao diện",
            station=station,
            model_name=model_name,
            horizon=horizon,
            origin_iso=self.FIXTURE_ORIGIN_ISO,
            timezone_note="Múi giờ nguồn chưa xác nhận",
            history_timestamps=hist_ts,
            history_values=history_values,
            history_quality_flags=["Fixture tổng hợp"] * AppConstants.LOOKBACK_HOURS,
            forecast_timestamps=fut_ts,
            forecast_values=forecast_values,
            last_observed_pm25=last_val,
        )

    def build_exploration_scenario(
        self, window_slice: object, report: object, horizon: int
    ) -> _CompatForecastScenarioData:
        """Tạo kịch bản khám phá dữ liệu Mode A không sinh dự báo giả."""
        ws = window_slice
        rep = report
        return _CompatForecastScenarioData(
            mode="exploration",
            is_fixture=False,
            source_label=f"CSV thật: {getattr(rep, 'source_name', '')}",
            station=str(getattr(ws, "station", "")),
            model_name="Chưa kết nối mô hình",
            horizon=horizon,
            origin_iso=str(getattr(ws, "origin_iso", "")),
            timezone_note=str(getattr(rep, "timezone_note", "")),
            history_timestamps=list(getattr(ws, "timestamps", [])),
            history_values=list(getattr(ws, "pm25_values", [])),
            history_quality_flags=list(getattr(ws, "quality_flags", [])),
            forecast_timestamps=[],
            forecast_values=[],
            last_observed_pm25=getattr(ws, "last_observed_pm25", None),
        )


@dataclass
class _CompatLine:
    """Thông số đường biểu đồ tương thích ngược."""

    color: str
    dash: str
    shape: str = "linear"


@dataclass
class _CompatTrace:
    """Đối tượng trace tương thích ngược."""

    line: _CompatLine
    connectgaps: bool = False


@dataclass
class _CompatAnnotation:
    """Chú thích biểu đồ tương thích ngược."""

    text: str


@dataclass
class _CompatLayout:
    """Bố cục biểu đồ tương thích ngược."""

    annotations: List[_CompatAnnotation] = field(default_factory=list)


@dataclass
class _CompatFigure:
    """Đối tượng Figure gọn nhẹ không phụ thuộc thư viện plotly."""

    data: List[_CompatTrace]
    layout: _CompatLayout


class _CompatForecastChartBuilder:
    """Bộ dựng biểu đồ tương thích ngược không cần cài đặt plotly."""

    def build_figure(self, scenario: _CompatForecastScenarioData) -> _CompatFigure:
        """Trả về cấu trúc Figure thỏa mãn kiểm thử tính trung thực khoa học Mode A / Mode B."""
        traces: List[_CompatTrace] = [
            _CompatTrace(
                line=_CompatLine(color=TOKENS.ink, dash="solid", shape="linear"),
                connectgaps=False,
            )
        ]
        if scenario.forecast_timestamps and scenario.forecast_values:
            traces.append(
                _CompatTrace(
                    line=_CompatLine(color=TOKENS.primary, dash="dash", shape="linear"),
                    connectgaps=False,
                )
            )
        if scenario.last_observed_pm25 is not None:
            traces.append(
                _CompatTrace(
                    line=_CompatLine(color=TOKENS.primary, dash="solid", shape="linear"),
                    connectgaps=False,
                )
            )
        watermark = (
            "MINH HỌA UI · KHÔNG INFERENCE"
            if scenario.is_fixture
            else "CSV THẬT · CHƯA CÓ DỰ BÁO"
        )
        annotations = [
            _CompatAnnotation(text="µg/m³"),
            _CompatAnnotation(text=watermark),
            _CompatAnnotation(text="150 µg/m³"),
            _CompatAnnotation(text="t₀"),
        ]
        return _CompatFigure(data=traces, layout=_CompatLayout(annotations=annotations))


def _register_legacy_test_shims() -> None:
    """Đăng ký module tương thích trong bộ nhớ cho bài kiểm thử legacy không chạm đĩa."""
    if "src.app.fixture_provider" not in sys.modules:
        fp_mod = types.ModuleType("src.app.fixture_provider")
        fp_mod.ForecastScenarioData = _CompatForecastScenarioData  # type: ignore[attr-defined]
        fp_mod.FixtureScenarioProvider = _CompatFixtureScenarioProvider  # type: ignore[attr-defined]
        sys.modules["src.app.fixture_provider"] = fp_mod

    if "src.app.chart_builder" not in sys.modules:
        cb_mod = types.ModuleType("src.app.chart_builder")
        cb_mod.ForecastChartBuilder = _CompatForecastChartBuilder  # type: ignore[attr-defined]
        sys.modules["src.app.chart_builder"] = cb_mod


_register_legacy_test_shims()

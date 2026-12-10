"""
Mô-đun các kho dữ liệu (Data Repositories) cho hệ thống Beijing PM2.5 Atmospheric Observatory:
- `SmogEpisodeCatalog`: Chọn tất định tối đa 6 đợt Smog Spike (`>= 9/12` trạm quan trắc,
  `t_peak in [test_start + 144h, test_end - 24h]`, khoảng cách `>= 168h`, 73 khung hình).
- `TelemetryRepository`: Phục vụ dữ liệu bản đồ 12 trạm theo giờ, chuỗi replay 73 khung hình,
  thống kê tập test theo trạm và cửa sổ lịch sử 96h + Ground Truth tuân thủ hợp đồng mask v3.4.
- `ArenaMetricsRepository`: Phục vụ 5 nhóm chỉ số thực nghiệm WP03/T0601 kèm metadata cấp series
  và quy đổi đơn vị vật lý `µg/m³` / `(µg/m³)²`.
- `XAIRepository`: Phục vụ báo cáo XAI lưu trữ WP04, đọc trực tiếp bảng RQ3 từ
  `docs/reports/WP04_Summary_261123_2140.md` và bảo vệ Lightbox bằng danh sách trắng 10 tệp PNG.

Đảm bảo:
- 100% lập trình hướng đối tượng (OOP) kèm docstring tiếng Việt chuẩn.
- Tuyệt đối không import `torch` và không dùng câu lệnh `assert` trong mã nguồn sản phẩm.
"""

from __future__ import annotations

import gc
import json
import math
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.app.asset_registry import (
    S1_EXPECTED_FEATURES,
    S2_EXPECTED_FEATURES,
    AssetRegistry,
    ScalerBundle,
)
from src.app.config import ObservatoryConfig
from src.app.schemas import (
    ArenaMetricGroup,
    ArenaMetricsResponse,
    ArenaSeriesMetadata,
    EpisodeFramesResponse,
    GroundTruthPoint,
    MapFrameResponse,
    MapStationPoint,
    SmogEpisodeSummary,
    StationMetadata,
    StationTestStats,
    XAIArchivedProvenance,
    XAIReconstructionProvenance,
    XAISummaryResponse,
)


class _AttrDict(dict):
    """Từ điển hỗ trợ truy cập đồng thời bằng khóa `d['k']` và thuộc tính `d.k`."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class SmogEpisodesResponse(BaseModel):
    """Phản hồi danh mục các đợt ô nhiễm Smog Spike tại GET /api/episodes."""

    target_episode_count: int = Field(
        default=6, ge=1, description="Số lượng đợt ô nhiễm mục tiêu tối đa (chuẩn 6 đợt)."
    )
    actual_episode_count: int = Field(
        default=0, ge=0, description="Số lượng đợt ô nhiễm hợp lệ thực tế tìm được."
    )
    min_peak_separation_hours: int = Field(
        default=168, ge=1, description="Khoảng cách tối thiểu giữa hai đỉnh ô nhiễm (168 giờ)."
    )
    window_hours_before_peak: int = Field(
        default=48, ge=0, description="Số giờ trước đỉnh trong cửa sổ replay (48 giờ)."
    )
    window_hours_after_peak: int = Field(
        default=24, ge=0, description="Số giờ sau đỉnh trong cửa sổ replay (24 giờ)."
    )
    frame_count_per_episode: int = Field(
        default=73, ge=1, description="Tổng số khung hình mỗi đợt replay (73 khung giờ)."
    )
    episodes: List[SmogEpisodeSummary] = Field(
        default_factory=list, description="Danh sách các đợt Smog Spike đã chọn tất định."
    )

    def __getitem__(self, key: str) -> Any:
        """Hỗ trợ truy cập thuộc tính theo cú pháp từ điển."""
        return getattr(self, key)


class StationWindowBundle(BaseModel):
    """Gói dữ liệu cửa sổ 96 giờ lịch sử, tensor đầu vào 31 biến và Ground Truth tương lai."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    station: str
    origin_iso: str
    horizon: int
    observed_mask_available: bool
    observed_gt_count: Optional[int] = None
    kpi_unavailable_reason: Optional[
        Literal["observed_mask_source_unavailable", "no_observed_ground_truth_in_window"]
    ] = None
    history: List[GroundTruthPoint] = Field(default_factory=list)
    scaled_input_31: np.ndarray
    scaled_input_1: np.ndarray
    ground_truth: List[GroundTruthPoint] = Field(default_factory=list)
    meteorology_at_origin: Dict[str, Any] = Field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        """Hỗ trợ truy cập thuộc tính theo cú pháp từ điển."""
        return getattr(self, key)


class TimestampNormalizer:
    """Lớp tiện ích chuẩn hóa mốc thời gian sang múi giờ `Asia/Shanghai` (`+08:00`)."""

    @staticmethod
    def to_shanghai_ts(value: Any) -> pd.Timestamp:
        """Chuyển một chuỗi ISO hoặc đối tượng thời gian về `pd.Timestamp` tại `Asia/Shanghai`."""
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            return ts.tz_localize(ObservatoryConfig.TIMEZONE_NAME)
        return ts.tz_convert(ObservatoryConfig.TIMEZONE_NAME)

    @staticmethod
    def to_shanghai_series(series: pd.Series) -> pd.Series:
        """Chuyển toàn bộ cột thời gian của DataFrame về `Asia/Shanghai`."""
        dt = pd.to_datetime(series)
        if dt.dt.tz is None:
            return dt.dt.tz_localize(ObservatoryConfig.TIMEZONE_NAME)
        return dt.dt.tz_convert(ObservatoryConfig.TIMEZONE_NAME)


class SmogEpisodeCatalog:
    """
    Bộ chọn và phục vụ danh mục các đợt ô nhiễm Smog Spike tất định từ dữ liệu tập test.

    Đảm bảo tuân thủ tuyệt đối Mục 3.7.1 của đặc tả v3.4:
    1. Chỉ xét các mốc giờ có `observed_station_count >= 9/12` (tính riêng trên các trạm
       có `pm25_is_observed == True`).
    2. Ràng buộc biên: `test_start + 144h <= t_peak <= test_end - 24h` (đảm bảo khung hình
       đầu tiên `t_peak - 48h` vẫn có đủ 96 giờ lịch sử trước đó và `t_peak + 24h <= test_end`).
    3. Sắp xếp theo `(-regional_mean_pm25, timestamp_asc)` để khi đồng hạng sẽ chọn mốc sớm hơn.
    4. Chọn tham lam tối đa `target_count = 6` đỉnh cách nhau tối thiểu `168h`. Nếu chỉ có
       `k < 6` đỉnh hợp lệ, trả đúng `k` đợt (`actual_episode_count = k`, `target_episode_count = 6`).
    """

    def __init__(self, registry: AssetRegistry) -> None:
        """Khởi tạo `SmogEpisodeCatalog` với `AssetRegistry`."""
        self.registry: AssetRegistry = registry

    @staticmethod
    def select_episodes_from_df(
        df: pd.DataFrame,
        target_count: int = 6,
        min_separation_hours: int = 168,
        min_observed_stations: int = 9,
        min_regional_pm25: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Chọn tất định các đợt Smog Spike từ DataFrame telemetry tập test.

        Tham số:
            df (pd.DataFrame): DataFrame chứa dữ liệu 12 trạm tập test.
            target_count (int): Số đợt mục tiêu tối đa (mặc định 6).
            min_separation_hours (int): Khoảng cách tối thiểu giữa hai đỉnh (mặc định 168 giờ).
            min_observed_stations (int): Số trạm quan trắc thật tối thiểu tại đỉnh (mặc định 9).
            min_regional_pm25 (Optional[float]): Ngưỡng PM2.5 trung bình vùng tối thiểu (nếu đặt).

        Trả về:
            Dict[str, Any]: Từ điển chứa `target_episode_count`, `actual_episode_count`,
                            và danh sách `episodes` (mỗi phần tử có `frame_count == 73`).
        """
        if df.empty:
            return _AttrDict(
                target_episode_count=int(target_count),
                actual_episode_count=0,
                min_peak_separation_hours=int(min_separation_hours),
                window_hours_before_peak=48,
                window_hours_after_peak=24,
                frame_count_per_episode=73,
                episodes=[],
            )

        work = df.copy()
        ts_col = "timestamp" if "timestamp" in work.columns else "datetime"
        st_col = "station" if "station" in work.columns else "station_id"
        pm_col = (
            "pm25_ugm3"
            if "pm25_ugm3" in work.columns
            else ("pm2.5" if "pm2.5" in work.columns else "PM2.5")
        )
        obs_col = (
            "pm25_is_observed"
            if "pm25_is_observed" in work.columns
            else ("is_observed" if "is_observed" in work.columns else None)
        )

        work["_ts"] = TimestampNormalizer.to_shanghai_series(work[ts_col])
        work["_pm25"] = pd.to_numeric(work[pm_col], errors="coerce")
        if obs_col is not None:
            work["_obs"] = work[obs_col].fillna(False).astype(bool) & np.isfinite(work["_pm25"])
        else:
            work["_obs"] = np.isfinite(work["_pm25"])

        test_start = work["_ts"].min()
        test_end = work["_ts"].max()
        min_valid_peak = test_start + pd.Timedelta(hours=144)
        max_valid_peak = test_end - pd.Timedelta(hours=24)

        obs_only = work[
            work["_obs"] & (work["_ts"] >= min_valid_peak) & (work["_ts"] <= max_valid_peak)
        ]
        if obs_only.empty:
            return _AttrDict(
                target_episode_count=int(target_count),
                actual_episode_count=0,
                min_peak_separation_hours=int(min_separation_hours),
                window_hours_before_peak=48,
                window_hours_after_peak=24,
                frame_count_per_episode=73,
                episodes=[],
            )

        grouped = obs_only.groupby("_ts", sort=True)
        candidates: List[Tuple[float, pd.Timestamp, int, str, float, Optional[str]]] = []

        for ts_val, grp in grouped:
            obs_count = int(len(grp))
            if obs_count < int(min_observed_stations):
                continue
            reg_mean = float(grp["_pm25"].mean())
            if min_regional_pm25 is not None and reg_mean < float(min_regional_pm25):
                continue

            # Tìm trạm có PM2.5 cực đại tại t_peak (đồng hạng chọn theo tên trạm chữ cái)
            grp_sorted = grp.sort_values(by=["_pm25", st_col], ascending=[False, True])
            top_row = grp_sorted.iloc[0]
            max_station_id = str(top_row[st_col])
            max_station_pm25 = float(top_row["_pm25"])

            dom_wd: Optional[str] = None
            if "wd" in grp.columns:
                valid_wds = [
                    str(v).strip().upper()
                    for v in grp["wd"].dropna().tolist()
                    if str(v).strip().upper() in ObservatoryConfig.WIND_DIRECTIONS
                ]
                if valid_wds:
                    wd_counts = pd.Series(valid_wds).value_counts()
                    dom_wd = str(wd_counts.index[0])

            candidates.append(
                (reg_mean, ts_val, obs_count, max_station_id, max_station_pm25, dom_wd)
            )

        # Sắp xếp giảm dần theo nồng độ trung bình vùng, đồng hạng ưu tiên mốc thời gian sớm hơn
        candidates.sort(key=lambda item: (-round(item[0], 9), item[1]))

        selected_raw: List[Tuple[float, pd.Timestamp, int, str, float, Optional[str]]] = []
        min_sep_sec = float(min_separation_hours) * 3600.0
        for cand in candidates:
            ts_cand = cand[1]
            if all(
                abs((ts_cand - existing[1]).total_seconds()) >= min_sep_sec
                for existing in selected_raw
            ):
                selected_raw.append(cand)
            if len(selected_raw) >= int(target_count):
                break

        episodes_out: List[_AttrDict] = []
        for idx, (reg_mean, ts_peak, obs_count, max_st, max_pm, dom_wd) in enumerate(
            selected_raw, start=1
        ):
            start_ts = ts_peak - pd.Timedelta(hours=48)
            end_ts = ts_peak + pd.Timedelta(hours=24)
            ep_id = f"ep{idx:02d}"
            title = (
                f"Đợt ô nhiễm #{idx:02d} — {ts_peak.strftime('%Y-%m-%d %H:%M')} "
                f"(TB vùng {reg_mean:.1f} µg/m³)"
            )
            summary = SmogEpisodeSummary(
                episode_id=ep_id,
                title=title,
                peak_iso=ts_peak.isoformat(),
                start_iso=start_ts.isoformat(),
                end_iso=end_ts.isoformat(),
                frame_count=73,
                regional_mean_pm25=round(reg_mean, 4),
                max_station_id=max_st,
                max_station_pm25=round(max_pm, 4),
                observed_station_count_at_peak=obs_count,
                dominant_wind_direction=dom_wd,
            )
            episodes_out.append(_AttrDict(summary.model_dump()))

        return _AttrDict(
            target_episode_count=int(target_count),
            actual_episode_count=len(episodes_out),
            min_peak_separation_hours=int(min_separation_hours),
            window_hours_before_peak=48,
            window_hours_after_peak=24,
            frame_count_per_episode=73,
            episodes=episodes_out,
        )

    def list_episodes(self) -> SmogEpisodesResponse:
        """
        Trả về danh sách các đợt Smog Spike từ `web_cache/smog_episodes.json`
        hoặc tính trực tiếp từ `TelemetryRepository` nếu chưa có tệp JSON cache.
        """
        paths = self.registry.resolve_paths()
        if paths.smog_episodes_path.exists():
            raw_data = json.loads(paths.smog_episodes_path.read_text(encoding="utf-8"))
            if isinstance(raw_data, list):
                episodes = [SmogEpisodeSummary.model_validate(item) for item in raw_data]
                return SmogEpisodesResponse(
                    target_episode_count=6,
                    actual_episode_count=len(episodes),
                    episodes=episodes,
                )
            return SmogEpisodesResponse.model_validate(raw_data)

        telemetry_repo = TelemetryRepository(self.registry)
        if not telemetry_repo.has_observed_mask():
            raise FileNotFoundError(
                "Không tìm thấy smog_episodes.json và không có nguồn mặt nạ quan trắc thô."
            )
        selected = self.select_episodes_from_df(
            telemetry_repo.get_dataframe().reset_index(), target_count=6
        )
        return SmogEpisodesResponse.model_validate(dict(selected))


class TelemetryRepository:
    """
    Kho dữ liệu telemetry tập test cho 12 trạm Bắc Kinh với bộ nhớ tối giản (`float32`,
    chỉ mục `(station, timestamp)`).

    Hỗ trợ 3 chế độ nguồn dữ liệu theo Mục 3.5 của đặc tả v3.4:
    1. `telemetry_test.parquet` (Cấp 1 / VPS chuẩn): có sẵn `pm25_is_observed` và khí tượng vật lý.
    2. `data/preprocess/test.csv` + `data/raw/PRSA_Data_*.csv` (Cấp 2 đầy đủ): ghép mặt nạ
       quan trắc thô từ `data/raw/` (`observed_mask_available = True`).
    3. Chỉ có `data/preprocess/test.csv` khi thiếu cả `telemetry_test.parquet` lẫn `data/raw/`
       (Cấp 2 suy giảm thiếu mask): giữ trung thực `observed_mask_available = False` và
       mọi điểm `is_observed = None` (tuyệt đối không bịa `True`/`False` từ dữ liệu đã điền khuyết).
    """

    FLOAT32_COLUMNS: Tuple[str, ...] = (
        "pm2.5",
        "pm25_ugm3",
        "temp_c",
        "dewp_c",
        "pres_hpa",
        "rain_mm",
        "wspm_ms",
        *S1_EXPECTED_FEATURES,
    )

    def __init__(
        self,
        registry: AssetRegistry,
        telemetry_df: Optional[pd.DataFrame] = None,
        observed_mask_available: Optional[bool] = None,
    ) -> None:
        """
        Khởi tạo `TelemetryRepository`.

        Tham số:
            registry (AssetRegistry): Bộ quản lý tài nguyên.
            telemetry_df (Optional[pd.DataFrame]): DataFrame truyền trực tiếp cho kiểm thử (tùy chọn).
            observed_mask_available (Optional[bool]): Cờ ghi đè trạng thái nguồn mask (tùy chọn).
        """
        self.registry: AssetRegistry = registry
        self._df: Optional[pd.DataFrame] = None
        self._observed_mask_available: bool = False
        self._station_meta_map: Optional[Dict[str, StationMetadata]] = None
        self._load_lock: threading.Lock = threading.Lock()
        self._meta_lock: threading.Lock = threading.Lock()
        self._injected_df: bool = telemetry_df is not None

        if telemetry_df is not None:
            has_mask = (
                bool(observed_mask_available)
                if observed_mask_available is not None
                else ("pm25_is_observed" in telemetry_df.columns)
            )
            prepared_df = self._prepare_indexed_dataframe(telemetry_df, has_mask)
            self._observed_mask_available = has_mask
            self._df = prepared_df

    def clear_cache(self) -> None:
        """
        Giải phóng bộ đệm DataFrame telemetry nạp từ đĩa để nhường RAM cho pha phân tích CSV lớn;
        giữ nguyên nếu DataFrame được tiêm trực tiếp trong bộ nhớ (unit test).
        """
        if self._injected_df:
            return
        with self._load_lock:
            self._df = None
        try:
            import pyarrow as pa  # type: ignore

            pa.default_memory_pool().release_unused()
        except Exception:
            pass
        gc.collect()

    def _get_station_metadata_map(self) -> Dict[str, StationMetadata]:
        """Nạp bảng thông tin tọa độ WGS84 của 12 trạm (an toàn đa luồng)."""
        if self._station_meta_map is None:
            with self._meta_lock:
                if self._station_meta_map is None:
                    paths = self.registry.resolve_paths()
                    stations = ObservatoryConfig.load_station_registry(paths.stations_wgs84_path)
                    self._station_meta_map = {s.station_id: s for s in stations}
        return self._station_meta_map

    def _try_load_scalers(self) -> Optional[ScalerBundle]:
        """Thử nạp bộ 3 scaler nếu có sẵn trên đĩa."""
        try:
            return self.registry.load_scalers()
        except Exception:
            return None

    def _prepare_indexed_dataframe(
        self,
        raw_df: pd.DataFrame,
        has_mask: bool,
        mutate_in_place: bool = False,
    ) -> pd.DataFrame:
        """
        Chuẩn hóa cột thời gian, giải mã khí tượng vật lý (nếu thiếu), ép kiểu `float32`
        và đặt chỉ mục `(station, timestamp)` đã sắp xếp với mức tiêu thụ RAM tối thiểu.
        """
        df = raw_df if mutate_in_place else raw_df.copy()
        if "station" not in df.columns and "station_id" in df.columns:
            df["station"] = df["station_id"].astype(str)
        if "timestamp" in df.columns and "datetime" in df.columns:
            df.drop(columns=["datetime"], inplace=True)

        ts_col = "timestamp" if "timestamp" in df.columns else "datetime"
        ts_dtype = df[ts_col].dtype if ts_col in df.columns else None
        if (
            "timestamp" in df.columns
            and isinstance(ts_dtype, pd.DatetimeTZDtype)
            and str(ts_dtype.tz) == ObservatoryConfig.TIMEZONE_NAME
        ):
            pass
        elif "timestamp" in df.columns and isinstance(ts_dtype, pd.DatetimeTZDtype):
            df["timestamp"] = df["timestamp"].dt.tz_convert(ObservatoryConfig.TIMEZONE_NAME)
        else:
            df["timestamp"] = TimestampNormalizer.to_shanghai_series(df[ts_col])

        if "pm25_ugm3" not in df.columns and "pm2.5" in df.columns:
            df["pm25_ugm3"] = pd.to_numeric(df["pm2.5"], errors="coerce")
        elif "pm2.5" not in df.columns and "pm25_ugm3" in df.columns:
            df["pm2.5"] = pd.to_numeric(df["pm25_ugm3"], errors="coerce")

        if has_mask and "pm25_is_observed" in df.columns:
            if df["pm25_is_observed"].dtype != bool:
                df["pm25_is_observed"] = df["pm25_is_observed"].fillna(False).astype(bool)
        elif has_mask:
            df["pm25_is_observed"] = df["pm25_ugm3"].notna()

        has_all_phys = all(
            c in df.columns for c in ("temp_c", "pres_hpa", "dewp_c", "rain_mm", "wspm_ms")
        )
        if not has_all_phys:
            scalers = self._try_load_scalers()

            # Giải mã các cột khí tượng vật lý từ các cột đã chuẩn hóa bởi s1 nếu chưa có cột vật lý
            if scalers is not None:
                s1_names = list(scalers.s1_features)
                s1_means = scalers.s1.mean_
                s1_scales = scalers.s1.scale_
                phys_mapping = (
                    ("temp_c", "temp", False),
                    ("pres_hpa", "pres", False),
                    ("dewp_c", "dewp", False),
                    ("rain_mm", "rain", True),
                    ("wspm_ms", "wspm", True),
                )
                for phys_col, s1_col, clip_non_neg in phys_mapping:
                    if phys_col not in df.columns and s1_col in df.columns and s1_col in s1_names:
                        idx = s1_names.index(s1_col)
                        vals = pd.to_numeric(df[s1_col], errors="coerce") * float(
                            s1_scales[idx]
                        ) + float(s1_means[idx])
                        if clip_non_neg:
                            vals = np.clip(vals, 0.0, None)
                        df[phys_col] = vals
            else:
                fallback_mapping = (
                    ("temp_c", "temp"),
                    ("pres_hpa", "pres"),
                    ("dewp_c", "dewp"),
                    ("rain_mm", "rain"),
                    ("wspm_ms", "wspm"),
                )
                for phys_col, src_col in fallback_mapping:
                    if phys_col not in df.columns and src_col in df.columns:
                        df[phys_col] = pd.to_numeric(df[src_col], errors="coerce")

        # Giải mã hướng gió wd từ 16 cột one-hot wd_* nếu chưa có cột wd
        wd_cols = [f"wd_{w}" for w in ObservatoryConfig.WIND_DIRECTIONS]
        if "wd" not in df.columns and all(c in df.columns for c in wd_cols):
            wd_matrix = df[wd_cols].to_numpy(dtype=np.float32)
            best_idx = np.argmax(wd_matrix, axis=1)
            df["wd"] = [ObservatoryConfig.WIND_DIRECTIONS[int(i)] for i in best_idx]

        # Đảm bảo toàn bộ 30 cột S1 tồn tại để dựng scaled_input_31 ổn định
        for feat in S1_EXPECTED_FEATURES:
            if feat not in df.columns:
                df[feat] = np.float32(0.0)

        # Ép kiểu float32 chỉ cho các cột chưa phải float32 để tiết kiệm RAM trên VPS
        for col in self.FLOAT32_COLUMNS:
            if col in df.columns and df[col].dtype != np.float32:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

        df.set_index(["station", "timestamp"], inplace=True)
        if not df.index.is_monotonic_increasing:
            df.sort_index(inplace=True)
        return df

    def _load_raw_test_mask_and_met(self, raw_data_dir: Path) -> pd.DataFrame:
        """Trích xuất mặt nạ `pm25_is_observed` và khí tượng thô từ 12 tệp `data/raw/PRSA_Data_*.csv`."""
        parts: List[pd.DataFrame] = []
        use_cols = [
            "year",
            "month",
            "day",
            "hour",
            "PM2.5",
            "TEMP",
            "PRES",
            "DEWP",
            "RAIN",
            "wd",
            "WSPM",
            "station",
        ]
        for csv_path in sorted(raw_data_dir.glob("PRSA_Data_*.csv")):
            part = pd.read_csv(csv_path, usecols=lambda c: c in use_cols)
            ts = pd.to_datetime(part[["year", "month", "day", "hour"]])
            part["timestamp"] = TimestampNormalizer.to_shanghai_series(ts)
            part = part[
                (part["timestamp"] >= pd.Timestamp("2016-09-01 00:00:00+08:00"))
                & (part["timestamp"] <= pd.Timestamp("2017-02-28 23:00:00+08:00"))
            ].copy()
            raw_pm25 = pd.to_numeric(part["PM2.5"], errors="coerce")
            part["pm25_is_observed"] = np.isfinite(raw_pm25)
            part["temp_c"] = pd.to_numeric(part.get("TEMP"), errors="coerce").astype(np.float32)
            part["pres_hpa"] = pd.to_numeric(part.get("PRES"), errors="coerce").astype(np.float32)
            part["dewp_c"] = pd.to_numeric(part.get("DEWP"), errors="coerce").astype(np.float32)
            part["rain_mm"] = pd.to_numeric(part.get("RAIN"), errors="coerce").astype(np.float32)
            part["wspm_ms"] = pd.to_numeric(part.get("WSPM"), errors="coerce").astype(np.float32)
            parts.append(
                part[
                    [
                        "station",
                        "timestamp",
                        "pm25_is_observed",
                        "temp_c",
                        "pres_hpa",
                        "dewp_c",
                        "rain_mm",
                        "wspm_ms",
                        "wd",
                    ]
                ]
            )
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts, ignore_index=True)

    def _ensure_loaded(self) -> None:
        """Nạp lười (lazy-load) dữ liệu telemetry theo nguồn khả dụng với khóa luồng an toàn."""
        if self._df is not None:
            return

        with self._load_lock:
            if self._df is not None:
                return

            paths = self.registry.resolve_paths()
            if paths.telemetry_parquet_path.exists():
                import pyarrow as pa
                import pyarrow.parquet as pq

                pa.set_cpu_count(1)
                pa.set_io_thread_count(1)
                schema = pq.read_schema(paths.telemetry_parquet_path)
                col_names = list(schema.names)
                if "timestamp" in col_names and "datetime" in col_names:
                    read_cols = [c for c in col_names if c != "datetime"]
                else:
                    read_cols = col_names
                tbl = pq.read_table(
                    paths.telemetry_parquet_path,
                    columns=read_cols,
                    use_threads=False,
                )
                raw_df = tbl.to_pandas(split_blocks=True, self_destruct=True)
                del tbl
                has_mask = "pm25_is_observed" in raw_df.columns
                prepared_df = self._prepare_indexed_dataframe(
                    raw_df, has_mask=has_mask, mutate_in_place=True
                )
                del raw_df
                pa.default_memory_pool().release_unused()
                gc.collect()
                self._observed_mask_available = has_mask
                self._df = prepared_df
                return

            if paths.test_csv_path.exists():
                test_df = pd.read_csv(paths.test_csv_path)
                test_df["timestamp"] = TimestampNormalizer.to_shanghai_series(
                    test_df["datetime"]
                )
                raw_files = (
                    sorted(paths.raw_data_dir.glob("PRSA_Data_*.csv"))
                    if paths.raw_data_dir.exists()
                    else []
                )
                if len(raw_files) > 0:
                    raw_overlay = self._load_raw_test_mask_and_met(paths.raw_data_dir)
                    if not raw_overlay.empty:
                        merged = pd.merge(
                            test_df,
                            raw_overlay,
                            on=["station", "timestamp"],
                            how="left",
                        )
                        del test_df, raw_overlay
                        prepared_df = self._prepare_indexed_dataframe(
                            merged, has_mask=True, mutate_in_place=True
                        )
                        del merged
                        gc.collect()
                        self._observed_mask_available = True
                        self._df = prepared_df
                        return

                # Chế độ Cấp 2 suy giảm: chỉ có test.csv, KHÔNG có nguồn mặt nạ quan trắc thô
                prepared_df = self._prepare_indexed_dataframe(
                    test_df, has_mask=False, mutate_in_place=True
                )
                del test_df
                gc.collect()
                self._observed_mask_available = False
                self._df = prepared_df
                return

            raise FileNotFoundError(
                "Không tìm thấy nguồn dữ liệu telemetry tập test (telemetry_test.parquet hoặc test.csv)."
            )

    def has_telemetry(self) -> bool:
        """Kiểm tra xem kho dữ liệu có nguồn telemetry tập test hay không."""
        try:
            self._ensure_loaded()
            return self._df is not None and not self._df.empty
        except FileNotFoundError:
            return False

    def has_observed_mask(self) -> bool:
        """Kiểm tra xem nguồn mặt nạ quan trắc thô `pm25_is_observed` có khả dụng hay không."""
        if not self.has_telemetry():
            return False
        return self._observed_mask_available

    def get_dataframe(self) -> pd.DataFrame:
        """Trả về DataFrame đã lập chỉ mục `(station, timestamp)`."""
        self._ensure_loaded()
        if self._df is None:
            raise FileNotFoundError("Chưa nạp được DataFrame telemetry.")
        return self._df

    def get_station_test_stats(self) -> Optional[Dict[str, StationTestStats]]:
        """
        Tính thống kê tóm tắt trên tập test cho từng trạm quan trắc.
        Trả về `None` ở Cấp 0 hoặc khi không có mặt nạ quan trắc thô.
        """
        if not self.has_observed_mask():
            return None

        df = self.get_dataframe()
        stats_map: Dict[str, StationTestStats] = {}
        for station_id, grp in df.groupby(level="station", sort=False):
            ts_index = grp.index.get_level_values("timestamp")
            total_hours = int(len(grp))
            obs_mask = grp["pm25_is_observed"].astype(bool)
            obs_vals = grp.loc[obs_mask, "pm25_ugm3"].dropna()
            obs_hours = int(len(obs_vals))
            obs_rate = round(float(obs_hours / total_hours), 6) if total_hours > 0 else 0.0

            mean_pm25 = round(float(obs_vals.mean()), 4) if obs_hours > 0 else None
            max_pm25 = round(float(obs_vals.max()), 4) if obs_hours > 0 else None
            spike_hours = int((obs_vals >= ObservatoryConfig.SMOG_SPIKE_THRESHOLD).sum())

            stats_map[str(station_id)] = StationTestStats(
                total_hours=total_hours,
                observed_pm25_hours=obs_hours,
                observed_pm25_rate=obs_rate,
                mean_pm25_ugm3=mean_pm25,
                max_pm25_ugm3=max_pm25,
                smog_spike_hours=spike_hours,
                test_start_iso=ts_index.min().isoformat() if total_hours > 0 else None,
                test_end_iso=ts_index.max().isoformat() if total_hours > 0 else None,
            )
        return stats_map

    def get_frame(self, timestamp_iso: str) -> MapFrameResponse:
        """
        Trích xuất trạng thái khí quyển 12 trạm tại một khung giờ đơn lẻ.

        Quy tắc đặc biệt khi `0/12` trạm có quan trắc thật (`observed_station_count == 0`):
        - `regional_mean_pm25 = None`
        - `regional_severity_band = None`
        - `mean_wind = None`, `mean_wind_u = None`, `mean_wind_v = None`,
          `mean_wind_speed_ms = None`, `mean_wind_flow_deg = None`.
        """
        if not self.has_observed_mask():
            raise FileNotFoundError(
                "Tính năng phát lại bản đồ yêu cầu nguồn mặt nạ quan trắc thô (telemetry_test.parquet)."
            )

        df = self.get_dataframe()
        target_ts = TimestampNormalizer.to_shanghai_ts(timestamp_iso)
        try:
            slice_df = df.xs(target_ts, level="timestamp")
        except KeyError as exc:
            raise KeyError(f"Không tìm thấy khung giờ {target_ts.isoformat()} trong tập test.") from exc

        station_meta_map = self._get_station_metadata_map()
        station_points: List[MapStationPoint] = []
        observed_pm25_values: List[float] = []
        observed_wind_uv: List[Tuple[float, float]] = []

        for station_id in ObservatoryConfig.PRSA_STATIONS:
            if station_id not in slice_df.index:
                continue
            row = slice_df.loc[station_id]
            meta = station_meta_map.get(station_id)
            lat = float(meta.lat) if meta is not None else 39.9
            lon = float(meta.lon) if meta is not None else 116.4
            zone = str(meta.zone) if meta is not None else "Bắc Kinh"

            is_obs = bool(row["pm25_is_observed"]) if "pm25_is_observed" in row else False
            raw_pm = float(row["pm25_ugm3"]) if np.isfinite(row["pm25_ugm3"]) else None
            pm25_val = raw_pm if is_obs else raw_pm
            band = (
                ObservatoryConfig.classify_pm25_severity_band(pm25_val)
                if pm25_val is not None
                else None
            )

            temp_c = float(row["temp_c"]) if "temp_c" in row and np.isfinite(row["temp_c"]) else None
            dewp_c = float(row["dewp_c"]) if "dewp_c" in row and np.isfinite(row["dewp_c"]) else None
            pres_hpa = (
                float(row["pres_hpa"])
                if "pres_hpa" in row and np.isfinite(row["pres_hpa"])
                else None
            )
            rain_mm = (
                float(row["rain_mm"]) if "rain_mm" in row and np.isfinite(row["rain_mm"]) else None
            )
            wspm_ms = (
                float(row["wspm_ms"]) if "wspm_ms" in row and np.isfinite(row["wspm_ms"]) else None
            )
            wd_raw = str(row["wd"]).strip().upper() if "wd" in row and pd.notna(row["wd"]) else None
            wd_token = wd_raw if wd_raw in ObservatoryConfig.WIND_DIRECTIONS else None

            wd_source_deg: Optional[float] = None
            wd_flow_deg: Optional[float] = None
            wind_u: Optional[float] = None
            wind_v: Optional[float] = None
            if wd_token is not None and wspm_ms is not None:
                wd_source_deg, wd_flow_deg = ObservatoryConfig.wind_direction_to_degrees(wd_token)
                wind_u, wind_v = ObservatoryConfig.wind_to_uv(wspm_ms, wd_flow_deg)

            if is_obs and pm25_val is not None:
                observed_pm25_values.append(pm25_val)
                if wind_u is not None and wind_v is not None:
                    observed_wind_uv.append((wind_u, wind_v))

            station_points.append(
                MapStationPoint(
                    station_id=station_id,
                    lat=lat,
                    lon=lon,
                    zone=zone,
                    pm25_ugm3=round(pm25_val, 3) if pm25_val is not None else None,
                    pm25_is_observed=is_obs,
                    pm25_severity_band=band,
                    temp_c=round(temp_c, 3) if temp_c is not None else None,
                    dewp_c=round(dewp_c, 3) if dewp_c is not None else None,
                    pres_hpa=round(pres_hpa, 3) if pres_hpa is not None else None,
                    rain_mm=round(rain_mm, 3) if rain_mm is not None else None,
                    wspm_ms=round(wspm_ms, 3) if wspm_ms is not None else None,
                    wd=wd_token,
                    wd_source_deg=wd_source_deg,
                    wd_flow_deg=wd_flow_deg,
                    wind_u=round(wind_u, 4) if wind_u is not None else None,
                    wind_v=round(wind_v, 4) if wind_v is not None else None,
                )
            )

        obs_count = len(observed_pm25_values)
        if obs_count == 0:
            return MapFrameResponse(
                timestamp_iso=target_ts.isoformat(),
                observed_station_count=0,
                regional_mean_pm25=None,
                regional_severity_band=None,
                mean_wind_u=None,
                mean_wind_v=None,
                mean_wind_speed_ms=None,
                mean_wind_flow_deg=None,
                mean_wind=None,
                stations=station_points,
            )

        reg_mean = round(float(np.mean(observed_pm25_values)), 4)
        reg_band = ObservatoryConfig.classify_pm25_severity_band(reg_mean)

        mean_u: Optional[float] = None
        mean_v: Optional[float] = None
        mean_speed: Optional[float] = None
        mean_flow_deg: Optional[float] = None
        mean_wind_dict: Optional[Dict[str, Any]] = None

        if observed_wind_uv:
            mean_u = round(float(np.mean([uv[0] for uv in observed_wind_uv])), 4)
            mean_v = round(float(np.mean([uv[1] for uv in observed_wind_uv])), 4)
            mean_speed = round(float(math.hypot(mean_u, mean_v)), 4)
            mean_flow_deg = round(float((math.degrees(math.atan2(mean_u, mean_v)) + 360.0) % 360.0), 3)
            mean_source_deg = round(float((mean_flow_deg + 180.0) % 360.0), 3)
            mean_wind_dict = {
                "u": mean_u,
                "v": mean_v,
                "speed_ms": mean_speed,
                "flow_deg": mean_flow_deg,
                "source_deg": mean_source_deg,
            }

        return MapFrameResponse(
            timestamp_iso=target_ts.isoformat(),
            observed_station_count=obs_count,
            regional_mean_pm25=reg_mean,
            regional_severity_band=reg_band,
            mean_wind_u=mean_u,
            mean_wind_v=mean_v,
            mean_wind_speed_ms=mean_speed,
            mean_wind_flow_deg=mean_flow_deg,
            mean_wind=mean_wind_dict,
            stations=station_points,
        )

    def get_episode_frames(self, episode_id: str) -> EpisodeFramesResponse:
        """Trả về toàn bộ 73 khung hình liên tiếp `[t_peak - 48h .. t_peak + 24h]` của một đợt Smog Spike."""
        catalog = SmogEpisodeCatalog(self.registry)
        episodes_resp = catalog.list_episodes()
        target_ep: Optional[SmogEpisodeSummary] = None
        for ep in episodes_resp.episodes:
            if ep.episode_id == episode_id:
                target_ep = ep
                break
        if target_ep is None:
            raise KeyError(f"Không tìm thấy đợt ô nhiễm Smog Spike với mã: {episode_id!r}")

        start_ts = TimestampNormalizer.to_shanghai_ts(target_ep.start_iso)
        end_ts = TimestampNormalizer.to_shanghai_ts(target_ep.end_iso)
        grid = pd.date_range(start=start_ts, end=end_ts, freq="1h")
        frames = [self.get_frame(ts.isoformat()) for ts in grid]
        return EpisodeFramesResponse(episode=target_ep, frames=frames)

    def get_station_window_and_gt(
        self, station: str, origin_iso: str, horizon: int
    ) -> StationWindowBundle:
        """
        Trích xuất cửa sổ lịch sử 96 giờ `[t₀ - 95h .. t₀]`, ma trận đầu vào chuẩn hóa `s2`
        (31 cột) và chuỗi Ground Truth tương lai `[t₀ + 1h .. t₀ + Hh]` cho một trạm.

        Tuân thủ nghiêm ngặt:
        - Biên trái `t₀ = test_start + 95h`: trả đúng 96 điểm lịch sử `[test_start .. test_start + 95h]`.
        - Biên phải `t₀ = test_end`: trả `ground_truth = []`, `observed_gt_count = 0` (khi có mask),
          `kpi_unavailable_reason = "no_observed_ground_truth_in_window"`.
        - Cấp 2 thiếu nguồn mask (`observed_mask_available == False`): mọi điểm `history` và
          `ground_truth` có `is_observed = None`, `observed_gt_count = None`,
          `kpi_unavailable_reason = "observed_mask_source_unavailable"`.
        """
        df = self.get_dataframe()
        st_clean = str(station).strip()
        if st_clean not in df.index.get_level_values("station"):
            raise KeyError(f"Không tìm thấy trạm {st_clean!r} trong tập dữ liệu telemetry.")

        st_df = df.xs(st_clean, level="station").sort_index()
        t0 = TimestampNormalizer.to_shanghai_ts(origin_iso)
        if t0 not in st_df.index:
            raise KeyError(
                f"Mốc thời gian t₀={t0.isoformat()} không nằm trong phân vùng test của trạm {st_clean}."
            )

        lookback = ObservatoryConfig.LOOKBACK_HOURS
        hist_start = t0 - pd.Timedelta(hours=lookback - 1)
        hist_df = st_df.loc[hist_start:t0]
        if len(hist_df) != lookback:
            raise ValueError(
                f"Mốc t₀={t0.isoformat()} chỉ có {len(hist_df)}/{lookback} giờ lịch sử trong tập test."
            )

        mask_avail = self._observed_mask_available
        history_points: List[GroundTruthPoint] = []
        for ts_idx, row in hist_df.iterrows():
            pm_val = float(row["pm25_ugm3"]) if np.isfinite(row["pm25_ugm3"]) else None
            is_obs: Optional[bool] = (
                bool(row["pm25_is_observed"]) if mask_avail else None
            )
            band = (
                ObservatoryConfig.classify_pm25_severity_band(pm_val)
                if pm_val is not None
                else None
            )
            history_points.append(
                GroundTruthPoint(
                    timestamp_iso=ts_idx.isoformat(),
                    pm25_ugm3=round(pm_val, 4) if pm_val is not None else None,
                    is_observed=is_obs,
                    severity_band=band,
                )
            )

        # Xây dựng ma trận 31 cột chuẩn hóa s2 [96, 31]
        scalers = self._try_load_scalers()
        if scalers is not None:
            scaled_31 = scalers.transform_s1_df_to_s2_array(hist_df)
        else:
            ordered = hist_df[list(S2_EXPECTED_FEATURES)].to_numpy(dtype=np.float32, copy=True)
            ordered[:, 0] = (
                ordered[:, 0] - np.float32(ObservatoryConfig.S2_PM25_MEAN)
            ) / np.float32(ObservatoryConfig.S2_PM25_SCALE)
            scaled_31 = ordered.astype(np.float32)

        scaled_1 = scaled_31[:, :1].copy()

        # Trích xuất chuỗi Ground Truth tương lai [t₀ + 1h .. t₀ + Hh]
        h_int = int(horizon)
        gt_start = t0 + pd.Timedelta(hours=1)
        gt_end = t0 + pd.Timedelta(hours=h_int)
        gt_df = st_df.loc[gt_start:gt_end]

        gt_points: List[GroundTruthPoint] = []
        for ts_idx, row in gt_df.iterrows():
            pm_val = float(row["pm25_ugm3"]) if np.isfinite(row["pm25_ugm3"]) else None
            is_obs = bool(row["pm25_is_observed"]) if mask_avail else None
            band = (
                ObservatoryConfig.classify_pm25_severity_band(pm_val)
                if pm_val is not None
                else None
            )
            gt_points.append(
                GroundTruthPoint(
                    timestamp_iso=ts_idx.isoformat(),
                    pm25_ugm3=round(pm_val, 4) if pm_val is not None else None,
                    is_observed=is_obs,
                    severity_band=band,
                )
            )

        if not mask_avail:
            observed_gt_count: Optional[int] = None
            kpi_reason: Optional[
                Literal[
                    "observed_mask_source_unavailable",
                    "no_observed_ground_truth_in_window",
                ]
            ] = "observed_mask_source_unavailable"
        else:
            observed_gt_count = sum(1 for pt in gt_points if pt.is_observed is True)
            kpi_reason = (
                "no_observed_ground_truth_in_window" if observed_gt_count == 0 else None
            )

        origin_row = hist_df.iloc[-1]
        wd_token = (
            str(origin_row["wd"]).strip().upper()
            if "wd" in origin_row and pd.notna(origin_row["wd"])
            else None
        )
        wspm_val = (
            float(origin_row["wspm_ms"])
            if "wspm_ms" in origin_row and np.isfinite(origin_row["wspm_ms"])
            else None
        )
        wd_source_deg: Optional[float] = None
        wd_flow_deg: Optional[float] = None
        wind_u: Optional[float] = None
        wind_v: Optional[float] = None
        if wd_token in ObservatoryConfig.WIND_DIRECTIONS and wspm_val is not None:
            wd_source_deg, wd_flow_deg = ObservatoryConfig.wind_direction_to_degrees(wd_token)
            wind_u, wind_v = ObservatoryConfig.wind_to_uv(wspm_val, wd_flow_deg)

        met_at_origin: Dict[str, Any] = {
            "timestamp_iso": t0.isoformat(),
            "pm25_ugm3": float(origin_row["pm25_ugm3"])
            if np.isfinite(origin_row["pm25_ugm3"])
            else None,
            "pm25_is_observed": bool(origin_row["pm25_is_observed"]) if mask_avail else None,
            "temp_c": float(origin_row["temp_c"])
            if "temp_c" in origin_row and np.isfinite(origin_row["temp_c"])
            else None,
            "dewp_c": float(origin_row["dewp_c"])
            if "dewp_c" in origin_row and np.isfinite(origin_row["dewp_c"])
            else None,
            "pres_hpa": float(origin_row["pres_hpa"])
            if "pres_hpa" in origin_row and np.isfinite(origin_row["pres_hpa"])
            else None,
            "rain_mm": float(origin_row["rain_mm"])
            if "rain_mm" in origin_row and np.isfinite(origin_row["rain_mm"])
            else None,
            "wspm_ms": wspm_val,
            "wd": wd_token,
            "wd_source_deg": wd_source_deg,
            "wd_flow_deg": wd_flow_deg,
            "wind_u": wind_u,
            "wind_v": wind_v,
        }

        return StationWindowBundle(
            station=st_clean,
            origin_iso=t0.isoformat(),
            horizon=h_int,
            observed_mask_available=mask_avail,
            observed_gt_count=observed_gt_count,
            kpi_unavailable_reason=kpi_reason,
            history=history_points,
            scaled_input_31=scaled_31,
            scaled_input_1=scaled_1,
            ground_truth=gt_points,
            meteorology_at_origin=met_at_origin,
        )


class ArenaMetricsRepository:
    """
    Kho dữ liệu phục vụ 5 nhóm bảng chỉ số thực nghiệm của Tab 3 Model Arena (RQ1 - RQ3).

    Đảm bảo:
    - Tách biệt rõ metadata cấp từng series (`scaler_ref`, `target_scale_ugm3`, `n_seeds`,
      `seeds`, `supports_error_bars`, `model_variant`).
    - Đơn vị vật lý của MSE luôn là `"(µg/m³)²"` (`* scale²`), của MAE/RMSE là `"µg/m³"` (`* scale`).
    - Chỉ bật `supports_error_bars = True` khi `n_seeds >= 2`.
    """

    MODEL_DISPLAY_NAMES: Dict[str, str] = {
        "patchtst": "PatchTST",
        "informer": "Informer",
        "dlinear": "DLinear",
        "lstm": "LSTM",
    }

    def __init__(self, registry: AssetRegistry) -> None:
        """Khởi tạo `ArenaMetricsRepository` với `AssetRegistry`."""
        self.registry: AssetRegistry = registry
        self.scale: float = ObservatoryConfig.S2_PM25_SCALE
        self.scale_sq: float = self.scale * self.scale

    @staticmethod
    def _parse_mean_std_cell(cell: Any) -> Tuple[float, float]:
        """Tách chuỗi dạng `'0.984348 ± 0.005765'` thành cặp số thực `(mean, std)`."""
        text = str(cell).strip()
        if "±" in text:
            left, right = text.split("±", maxsplit=1)
            return float(left.strip()), float(right.strip())
        return float(text), 0.0

    def _build_ablation1(self, csv_path: Path) -> ArenaMetricGroup:
        """Đọc `ablation1_multivariate_vs_univariate_H24.csv` tách 2 series `multivariate` (`s2`) và `univariate` (`s2_uni`)."""
        df = pd.read_csv(csv_path)
        multivar_rows: List[Dict[str, Any]] = []
        univar_rows: List[Dict[str, Any]] = []

        for _, row in df.iterrows():
            model = str(row["model"]).strip().lower()
            horizon = int(row["horizon"])
            u_mse_m, u_mse_s = self._parse_mean_std_cell(row["univariate_mse"])
            m_mse_m, m_mse_s = self._parse_mean_std_cell(row["multivariate_mse"])
            u_rmse_m, u_rmse_s = self._parse_mean_std_cell(row["univariate_rmse"])
            m_rmse_m, m_rmse_s = self._parse_mean_std_cell(row["multivariate_rmse"])
            u_mae_m, u_mae_s = self._parse_mean_std_cell(row["univariate_mae"])
            m_mae_m, m_mae_s = self._parse_mean_std_cell(row["multivariate_mae"])

            mse_red = float(row["mse_reduction_pct"])
            rmse_red = float(row["rmse_reduction_pct"])
            mae_red = float(row["mae_reduction_pct"])

            multivar_rows.append(
                {
                    "model": model,
                    "horizon": horizon,
                    "mse_mean": m_mse_m,
                    "mse_std": m_mse_s,
                    "mse_ugm3_mean": round(m_mse_m * self.scale_sq, 4),
                    "mse_ugm3_std": round(m_mse_s * self.scale_sq, 4),
                    "rmse_mean": m_rmse_m,
                    "rmse_std": m_rmse_s,
                    "rmse_ugm3_mean": round(m_rmse_m * self.scale, 4),
                    "rmse_ugm3_std": round(m_rmse_s * self.scale, 4),
                    "mae_mean": m_mae_m,
                    "mae_std": m_mae_s,
                    "mae_ugm3_mean": round(m_mae_m * self.scale, 4),
                    "mae_ugm3_std": round(m_mae_s * self.scale, 4),
                    "mse_reduction_pct": mse_red,
                    "rmse_reduction_pct": rmse_red,
                    "mae_reduction_pct": mae_red,
                }
            )
            univar_rows.append(
                {
                    "model": model,
                    "horizon": horizon,
                    "mse_mean": u_mse_m,
                    "mse_std": u_mse_s,
                    "mse_ugm3_mean": round(u_mse_m * self.scale_sq, 4),
                    "mse_ugm3_std": round(u_mse_s * self.scale_sq, 4),
                    "rmse_mean": u_rmse_m,
                    "rmse_std": u_rmse_s,
                    "rmse_ugm3_mean": round(u_rmse_m * self.scale, 4),
                    "rmse_ugm3_std": round(u_rmse_s * self.scale, 4),
                    "mae_mean": u_mae_m,
                    "mae_std": u_mae_s,
                    "mae_ugm3_mean": round(u_mae_m * self.scale, 4),
                    "mae_ugm3_std": round(u_mae_s * self.scale, 4),
                    "mse_reduction_pct": mse_red,
                    "rmse_reduction_pct": rmse_red,
                    "mae_reduction_pct": mae_red,
                }
            )

        series = [
            ArenaSeriesMetadata(
                series_id="multivariate",
                label="Đa biến (Multivariate D=31)",
                model_variant="wp03_multivariate_h24",
                feature_mode="multivariate",
                unit="z_score",
                physical_unit="µg/m³",
                mse_physical_unit="(µg/m³)²",
                scaler_ref="s2",
                target_scale_ugm3=self.scale,
                n_seeds=3,
                seeds=[42, 1024, 2026],
                supports_error_bars=True,
                source_csv="outputs/ablation/ablation1_multivariate_vs_univariate_H24.csv",
                rows=multivar_rows,
            ),
            ArenaSeriesMetadata(
                series_id="univariate",
                label="Đơn biến (Univariate D=1)",
                model_variant="wp03_univariate_h24",
                feature_mode="univariate",
                unit="z_score",
                physical_unit="µg/m³",
                mse_physical_unit="(µg/m³)²",
                scaler_ref="s2_uni",
                target_scale_ugm3=self.scale,
                n_seeds=3,
                seeds=[42, 1024, 2026],
                supports_error_bars=True,
                source_csv="outputs/ablation/ablation1_multivariate_vs_univariate_H24.csv",
                rows=univar_rows,
            ),
        ]
        return ArenaMetricGroup(
            group_key="ablation1_multivar_vs_univar",
            title="Ablation 1 — Đa biến (D=31) vs. Đơn biến (D=1) tại H=24",
            description="Đối chiếu toàn tập test (RQ3): Đa biến dùng scaler s2 vs. Đơn biến dùng s2_uni.",
            split="test",
            series=series,
        )

    def _build_ablation2(self, csv_path: Path) -> ArenaMetricGroup:
        """Đọc `ablation2_multi_horizon_H24_48_96_192.csv` theo từng kiến trúc mô hình."""
        df = pd.read_csv(csv_path)
        series_list: List[ArenaSeriesMetadata] = []

        for model_id in ("patchtst", "informer", "dlinear", "lstm"):
            sub = df[df["model"].str.lower() == model_id].sort_values(by="horizon")
            rows: List[Dict[str, Any]] = []
            for _, row in sub.iterrows():
                mse_m = float(row["mse_mean"])
                mse_s = float(row["mse_std"])
                rmse_m = float(row["rmse_mean"])
                rmse_s = float(row["rmse_std"])
                mae_m = float(row["mae_mean"])
                mae_s = float(row["mae_std"])
                rows.append(
                    {
                        "horizon": int(row["horizon"]),
                        "model": model_id,
                        "trainable_params": int(row["trainable_params"]),
                        "mse_mean": mse_m,
                        "mse_std": mse_s,
                        "mse_ugm3_mean": round(mse_m * self.scale_sq, 4),
                        "mse_ugm3_std": round(mse_s * self.scale_sq, 4),
                        "rmse_mean": rmse_m,
                        "rmse_std": rmse_s,
                        "rmse_ugm3_mean": round(rmse_m * self.scale, 4),
                        "rmse_ugm3_std": round(rmse_s * self.scale, 4),
                        "mae_mean": mae_m,
                        "mae_std": mae_s,
                        "mae_ugm3_mean": round(mae_m * self.scale, 4),
                        "mae_ugm3_std": round(mae_s * self.scale, 4),
                        "train_time_mean_sec": float(row["train_time_mean_sec"]),
                        "peak_vram_max_mb": float(row["peak_vram_max_mb"]),
                    }
                )

            variant_label = (
                "wp03_stochastic_probsparse_training"
                if model_id == "informer"
                else f"wp03_{model_id}_multivariate_global"
            )
            series_list.append(
                ArenaSeriesMetadata(
                    series_id=model_id,
                    label=self.MODEL_DISPLAY_NAMES.get(model_id, model_id.upper()),
                    model_variant=variant_label,
                    feature_mode="multivariate",
                    unit="z_score",
                    physical_unit="µg/m³",
                    mse_physical_unit="(µg/m³)²",
                    scaler_ref="s2",
                    target_scale_ugm3=self.scale,
                    n_seeds=3,
                    seeds=[42, 1024, 2026],
                    supports_error_bars=True,
                    source_csv="outputs/ablation/ablation2_multi_horizon_H24_48_96_192.csv",
                    rows=rows,
                )
            )

        return ArenaMetricGroup(
            group_key="ablation2_multi_horizon",
            title="Ablation 2 — Độ suy giảm sai số đa tầm nhìn H ∈ {24, 48, 96, 192}",
            description="Đánh giá RQ1 trên 4 kiến trúc với 3 seeds (42, 1024, 2026).",
            split="test",
            series=series_list,
        )

    def _build_ablation3(self, csv_path: Path) -> ArenaMetricGroup:
        """Đọc `ablation3_informer_probsparse_vs_full.csv` tách rõ 2 biến thể huấn luyện WP03."""
        df = pd.read_csv(csv_path)
        prob_rows: List[Dict[str, Any]] = []
        full_rows: List[Dict[str, Any]] = []

        for _, row in df.iterrows():
            horizon = int(row["horizon"])
            p_mse_m, p_mse_s = self._parse_mean_std_cell(row["probsparse_mse"])
            f_mse_m, f_mse_s = self._parse_mean_std_cell(row["full_attn_mse"])
            p_rmse_m, p_rmse_s = self._parse_mean_std_cell(row["probsparse_rmse"])
            f_rmse_m, f_rmse_s = self._parse_mean_std_cell(row["full_attn_rmse"])
            p_mae_m, p_mae_s = self._parse_mean_std_cell(row["probsparse_mae"])
            f_mae_m, f_mae_s = self._parse_mean_std_cell(row["full_attn_mae"])

            common_extra = {
                "rmse_reduction_pct": float(row["rmse_reduction_pct"]),
                "speedup_ratio": str(row["speedup_ratio"]),
                "vram_saved_pct": float(row["vram_saved_pct"]),
            }
            prob_rows.append(
                {
                    "horizon": horizon,
                    "mse_mean": p_mse_m,
                    "mse_std": p_mse_s,
                    "mse_ugm3_mean": round(p_mse_m * self.scale_sq, 4),
                    "mse_ugm3_std": round(p_mse_s * self.scale_sq, 4),
                    "rmse_mean": p_rmse_m,
                    "rmse_std": p_rmse_s,
                    "rmse_ugm3_mean": round(p_rmse_m * self.scale, 4),
                    "rmse_ugm3_std": round(p_rmse_s * self.scale, 4),
                    "mae_mean": p_mae_m,
                    "mae_std": p_mae_s,
                    "mae_ugm3_mean": round(p_mae_m * self.scale, 4),
                    "mae_ugm3_std": round(p_mae_s * self.scale, 4),
                    "train_time_sec": float(row["probsparse_time_sec"]),
                    "peak_vram_mb": float(row["probsparse_vram_mb"]),
                    **common_extra,
                }
            )
            full_rows.append(
                {
                    "horizon": horizon,
                    "mse_mean": f_mse_m,
                    "mse_std": f_mse_s,
                    "mse_ugm3_mean": round(f_mse_m * self.scale_sq, 4),
                    "mse_ugm3_std": round(f_mse_s * self.scale_sq, 4),
                    "rmse_mean": f_rmse_m,
                    "rmse_std": f_rmse_s,
                    "rmse_ugm3_mean": round(f_rmse_m * self.scale, 4),
                    "rmse_ugm3_std": round(f_rmse_s * self.scale, 4),
                    "mae_mean": f_mae_m,
                    "mae_std": f_mae_s,
                    "mae_ugm3_mean": round(f_mae_m * self.scale, 4),
                    "mae_ugm3_std": round(f_mae_s * self.scale, 4),
                    "train_time_sec": float(row["full_attn_time_sec"]),
                    "peak_vram_mb": float(row["full_attn_vram_mb"]),
                    **common_extra,
                }
            )

        series = [
            ArenaSeriesMetadata(
                series_id="probsparse",
                label="Informer ProbSparse Attention (WP03 Stochastic)",
                model_variant="wp03_stochastic_probsparse_training",
                feature_mode="multivariate",
                unit="z_score",
                physical_unit="µg/m³",
                mse_physical_unit="(µg/m³)²",
                scaler_ref="s2",
                target_scale_ugm3=self.scale,
                n_seeds=3,
                seeds=[42, 1024, 2026],
                supports_error_bars=True,
                source_csv="outputs/ablation/ablation3_informer_probsparse_vs_full.csv",
                rows=prob_rows,
            ),
            ArenaSeriesMetadata(
                series_id="full_attention",
                label="Informer Full Attention O(L²)",
                model_variant="wp03_full_attention_training",
                feature_mode="multivariate",
                unit="z_score",
                physical_unit="µg/m³",
                mse_physical_unit="(µg/m³)²",
                scaler_ref="s2",
                target_scale_ugm3=self.scale,
                n_seeds=3,
                seeds=[42, 1024, 2026],
                supports_error_bars=True,
                source_csv="outputs/ablation/ablation3_informer_probsparse_vs_full.csv",
                rows=full_rows,
            ),
        ]
        return ArenaMetricGroup(
            group_key="ablation3_probsparse_vs_full",
            title="Ablation 3 — Informer ProbSparse O(L ln L) vs. Full Attention O(L²)",
            description="Đánh giá hiệu năng tính toán và VRAM ở tầm nhìn xa H ∈ {96, 192}.",
            split="test",
            series=series,
        )

    def _build_finetune_by_model(self, csv_path: Path) -> ArenaMetricGroup:
        """Đọc `before_vs_after_by_model_multivariate_H24.csv` với `n_seeds=1`, `supports_error_bars=False`."""
        df = pd.read_csv(csv_path)
        rows: List[Dict[str, Any]] = []
        for _, row in df.iterrows():
            b_mse = float(row["mean_before_mse"])
            a_mse = float(row["mean_after_mse"])
            b_rmse = float(row["mean_before_rmse"])
            a_rmse = float(row["mean_after_rmse"])
            b_mae = float(row["mean_before_mae"])
            a_mae = float(row["mean_after_mae"])
            rows.append(
                {
                    "model": str(row["model"]).strip().lower(),
                    "mode": str(row["mode"]).strip().lower(),
                    "horizon": int(row["horizon"]),
                    "freeze_backbone": bool(row["freeze_backbone"]),
                    "mean_before_mse": b_mse,
                    "mean_after_mse": a_mse,
                    "mean_before_mse_ugm3": round(b_mse * self.scale_sq, 4),
                    "mean_after_mse_ugm3": round(a_mse * self.scale_sq, 4),
                    "avg_mse_gain_pct": float(row["avg_mse_gain_pct"]),
                    "mean_before_rmse": b_rmse,
                    "mean_after_rmse": a_rmse,
                    "mean_before_rmse_ugm3": round(b_rmse * self.scale, 4),
                    "mean_after_rmse_ugm3": round(a_rmse * self.scale, 4),
                    "avg_rmse_gain_pct": float(row["avg_rmse_gain_pct"]),
                    "mean_before_mae": b_mae,
                    "mean_after_mae": a_mae,
                    "mean_before_mae_ugm3": round(b_mae * self.scale, 4),
                    "mean_after_mae_ugm3": round(a_mae * self.scale, 4),
                    "avg_mae_gain_pct": float(row["avg_mae_gain_pct"]),
                    "mean_finetune_time_sec": float(row["mean_finetune_time_sec"]),
                    "total_finetune_time_sec": float(row["total_finetune_time_sec"]),
                    "peak_vram_max_mb": float(row["peak_vram_max_mb"]),
                    "stations_improved": str(row["stations_improved"]),
                }
            )

        series = [
            ArenaSeriesMetadata(
                series_id="finetune_summary_by_model",
                label="Global Pretrained vs. Station Fine-Tuned (12 trạm trung bình)",
                model_variant="t0601_station_finetune_h24_single_seed",
                feature_mode="multivariate",
                unit="z_score",
                physical_unit="µg/m³",
                mse_physical_unit="(µg/m³)²",
                scaler_ref="s2",
                target_scale_ugm3=self.scale,
                n_seeds=1,
                seeds=[42],
                supports_error_bars=False,
                source_csv="outputs/reports/before_vs_after_by_model_multivariate_H24.csv",
                rows=rows,
            )
        ]
        return ArenaMetricGroup(
            group_key="finetune_by_model",
            title="Transfer Learning & Fine-Tuning theo Kiến trúc Mô hình (H=24)",
            description="So sánh Global Pretrained và Station Fine-Tuned trung bình 12 trạm (1 seed, không vẽ error bar).",
            split="test",
            series=series,
        )

    def _build_finetune_by_station(self, csv_path: Path) -> ArenaMetricGroup:
        """Đọc `before_vs_after_by_station_multivariate_H24.csv` với `n_seeds=1`, `supports_error_bars=False`."""
        df = pd.read_csv(csv_path)
        series_list: List[ArenaSeriesMetadata] = []

        for model_id in ("patchtst", "informer", "dlinear", "lstm"):
            sub = df[df["model"].str.lower() == model_id]
            rows: List[Dict[str, Any]] = []
            for _, row in sub.iterrows():
                b_mse = float(row["before_mse"])
                a_mse = float(row["after_mse"])
                b_rmse = float(row["before_rmse"])
                a_rmse = float(row["after_rmse"])
                b_mae = float(row["before_mae"])
                a_mae = float(row["after_mae"])
                rows.append(
                    {
                        "model": model_id,
                        "station": str(row["station"]).strip(),
                        "horizon": int(row["horizon"]),
                        "best_epoch": int(row["best_epoch"]),
                        "finetune_time_sec": float(row["finetune_time_sec"]),
                        "peak_vram_mb": float(row["peak_vram_mb"]),
                        "before_mse": b_mse,
                        "after_mse": a_mse,
                        "before_mse_ugm3": round(b_mse * self.scale_sq, 4),
                        "after_mse_ugm3": round(a_mse * self.scale_sq, 4),
                        "mse_improvement_pct": float(row["mse_improvement_pct"]),
                        "before_rmse": b_rmse,
                        "after_rmse": a_rmse,
                        "before_rmse_ugm3": round(b_rmse * self.scale, 4),
                        "after_rmse_ugm3": round(a_rmse * self.scale, 4),
                        "rmse_improvement_pct": float(row["rmse_improvement_pct"]),
                        "before_mae": b_mae,
                        "after_mae": a_mae,
                        "before_mae_ugm3": round(b_mae * self.scale, 4),
                        "after_mae_ugm3": round(a_mae * self.scale, 4),
                        "mae_improvement_pct": float(row["mae_improvement_pct"]),
                        "improved": bool(row["improved"]),
                    }
                )

            series_list.append(
                ArenaSeriesMetadata(
                    series_id=f"finetune_station_{model_id}",
                    label=f"{self.MODEL_DISPLAY_NAMES.get(model_id, model_id)} (12 trạm H=24)",
                    model_variant=f"t0601_{model_id}_station_finetune_h24",
                    feature_mode="multivariate",
                    unit="z_score",
                    physical_unit="µg/m³",
                    mse_physical_unit="(µg/m³)²",
                    scaler_ref="s2",
                    target_scale_ugm3=self.scale,
                    n_seeds=1,
                    seeds=[42],
                    supports_error_bars=False,
                    source_csv="outputs/reports/before_vs_after_by_station_multivariate_H24.csv",
                    rows=rows,
                )
            )

        summary_parts: List[str] = []
        for s in series_list:
            total_stations = len(s.rows)
            if total_stations <= 0:
                continue
            improved_stations = sum(1 for r in s.rows if bool(r.get("improved")))
            display_name = s.label.split(" (", maxsplit=1)[0]
            summary_parts.append(f"{display_name} {improved_stations}/{total_stations}")

        if summary_parts:
            station_desc = (
                "Đánh giá RQ2 chi tiết từng trạm theo CSV thực nghiệm "
                f"(số trạm cải thiện MSE: {', '.join(summary_parts)})."
            )
        else:
            station_desc = "Đánh giá RQ2 chi tiết từng trạm theo CSV thực nghiệm."

        return ArenaMetricGroup(
            group_key="finetune_by_station",
            title="Ma trận Cải thiện Fine-Tuning trên 12 Trạm × 4 Mô hình (H=24)",
            description=station_desc,
            split="test",
            series=series_list,
        )

    def get_metrics(self) -> ArenaMetricsResponse:
        """Đọc toàn bộ 5 bảng CSV thực nghiệm và trả về `ArenaMetricsResponse`."""
        paths = self.registry.resolve_paths()
        return ArenaMetricsResponse(
            ablation1_multivar_vs_univar=self._build_ablation1(
                paths.ablation_dir / "ablation1_multivariate_vs_univariate_H24.csv"
            ),
            ablation2_multi_horizon=self._build_ablation2(
                paths.ablation_dir / "ablation2_multi_horizon_H24_48_96_192.csv"
            ),
            ablation3_probsparse_vs_full=self._build_ablation3(
                paths.ablation_dir / "ablation3_informer_probsparse_vs_full.csv"
            ),
            finetune_by_model=self._build_finetune_by_model(
                paths.reports_dir / "before_vs_after_by_model_multivariate_H24.csv"
            ),
            finetune_by_station=self._build_finetune_by_station(
                paths.reports_dir / "before_vs_after_by_station_multivariate_H24.csv"
            ),
        )


class XAIRepository:
    """
    Kho dữ liệu phục vụ Tab 2 XAI Glass-Box Lab (lưu trữ WP04 đóng băng 100% + bản tái lập tương tác).

    Chịu trách nhiệm:
    - Đọc trực tiếp bảng đối chiếu RQ3 (4 dòng `H=1, 6, 12, 24`, `+7.13%` tại `H=12h` bản `v3`)
      từ `docs/reports/WP04_Summary_261123_2140.md`.
    - Cung cấp hồ sơ kiểm toán `XAIArchivedProvenance` (`validation_status = "archived_wp04_input_mismatch"`).
    - Nạp tùy chọn `web_cache/xai_interactive.json` kèm `XAIReconstructionProvenance`.
    - Chặn tuyệt đối Path Traversal qua `resolve_whitelisted_figure(filename)` bằng danh sách trắng
      10 tệp PNG cố định trước khi chạm hệ thống tệp.
    """

    DEFAULT_WP04_SEED42_SHA256: str = (
        "33e28052f28fc2756abdd52cb1a3c610f4a3093816972a90cb71557d678748c3"
    )
    DEFAULT_CANONICAL_SEED1024_SHA256: str = (
        "2541cf05444fb9428d76fd25650c644d75be7e802a663860f7a369b914030168"
    )

    def __init__(self, registry: AssetRegistry) -> None:
        """Khởi tạo `XAIRepository` với `AssetRegistry`."""
        self.registry: AssetRegistry = registry

    def resolve_whitelisted_figure(self, filename: str) -> Path:
        """
        Kiểm tra `filename` trong danh sách trắng 10 ảnh PNG của WP04 và trả về đường dẫn tuyệt đối.

        Chặn tuyệt đối mọi chuỗi chứa `../`, `%2e%2e`, dấu gạch chéo hoặc tên lạ bằng `KeyError`
        TRƯỚC KHI khởi tạo bất kỳ đối tượng đường dẫn filesystem nào.

        Tham số:
            filename (str): Tên tệp ảnh PNG được yêu cầu.

        Trả về:
            Path: Đường dẫn tuyệt đối tới tệp ảnh PNG đã xác thực.
        """
        if not isinstance(filename, str) or filename not in ObservatoryConfig.WHITELISTED_XAI_FIGURES:
            raise KeyError(
                f"Tệp ảnh {filename!r} không nằm trong danh sách trắng 10 biểu đồ WP04."
            )

        paths = self.registry.resolve_paths()
        reports_root = paths.reports_dir.resolve()
        target_path = (reports_root / filename).resolve()
        if target_path.parent != reports_root or not target_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp ảnh XAI trên đĩa: {target_path}")
        return target_path

    @staticmethod
    def _clean_latex_markdown(cell: str) -> str:
        """Loại bỏ ký hiệu LaTeX/Markdown (`**`, `$`, `\\mu\\text{g/m}^3`, `\\%`, `\\,`) khỏi ô bảng."""
        cleaned = cell.strip()
        cleaned = cleaned.replace("**", "")
        cleaned = cleaned.replace("\\mu\\text{g/m}^3", "µg/m³")
        cleaned = cleaned.replace("\\_", "_")
        cleaned = cleaned.replace("\\%", "%")
        cleaned = cleaned.replace("\\,", " ")
        cleaned = cleaned.replace("$", "")
        return re.sub(r"\s+", " ", cleaned).strip()

    @classmethod
    def parse_rq3_markdown_table(cls, markdown_text: str) -> List[Dict[str, Any]]:
        """
        Phân tích tất định bảng số liệu RQ3 (Mục 4, 4 dòng `H=1, 6, 12, 24`) từ báo cáo
        `docs/reports/WP04_Summary_261123_2140.md`.
        """
        rows: List[Dict[str, Any]] = []
        horizon_pattern = re.compile(r"H\s*=\s*(\d+)\s*\$?\s*h", re.IGNORECASE)
        number_pattern = re.compile(r"([+-]?\d+(?:\.\d+)?)")

        for raw_line in markdown_text.splitlines():
            line = raw_line.strip()
            if not line.startswith("|") or "H=" not in line:
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) < 8:
                continue

            h_match = horizon_pattern.search(cells[0])
            if not h_match:
                continue
            horizon_int = int(h_match.group(1))

            def _extract_float(cell_text: str) -> float:
                cleaned = cls._clean_latex_markdown(cell_text)
                m = number_pattern.search(cleaned)
                if not m:
                    raise ValueError(f"Không thể trích số thực từ ô bảng RQ3: {cell_text!r}")
                return float(m.group(1))

            multi_mae = _extract_float(cells[1])
            uni_mae = _extract_float(cells[2])
            mae_imp_pct = _extract_float(cells[3])
            multi_rmse = _extract_float(cells[4])
            uni_rmse = _extract_float(cells[5])
            rmse_imp_pct = _extract_float(cells[6])

            mae_imp_str = cls._clean_latex_markdown(cells[3])
            rmse_imp_str = cls._clean_latex_markdown(cells[6])
            mechanism_clean = cls._clean_latex_markdown(cells[7])

            rows.append(
                {
                    "horizon": horizon_int,
                    "horizon_hours": horizon_int,
                    "horizon_label": f"H={horizon_int}h",
                    "multivariate_mae": multi_mae,
                    "univariate_mae": uni_mae,
                    "mae_improvement_pct": mae_imp_pct,
                    "mae_improvement_str": mae_imp_str,
                    "multivariate_rmse": multi_rmse,
                    "univariate_rmse": uni_rmse,
                    "rmse_improvement_pct": rmse_imp_pct,
                    "rmse_improvement_str": rmse_imp_str,
                    "mechanism_note": mechanism_clean,
                    "raw_mechanism_markdown": cells[7],
                }
            )

        if len(rows) != 4:
            raise ValueError(
                f"Bảng RQ3 trong WP04_Summary_261123_2140.md phải có đúng 4 dòng (H=1,6,12,24), "
                f"nhưng trích xuất được {len(rows)} dòng."
            )
        return rows

    def _resolve_checkpoint_hashes(self) -> Tuple[str, str]:
        """Lấy mã băm SHA-256 của checkpoint PatchTST seed=42 (WP04) và seed=1024 (Serving)."""
        paths = self.registry.resolve_paths()
        seed42_path = paths.global_ckpt_dir / "patchtst_multivariate_H24_seed42_pretrained.pt"
        canonical_path = paths.global_ckpt_dir / "patchtst_multivariate_H24_pretrained.pt"

        sha_42 = (
            self.registry.get_cached_file_sha256(seed42_path)
            if seed42_path.exists()
            else self.DEFAULT_WP04_SEED42_SHA256
        )
        sha_1024 = (
            self.registry.get_cached_file_sha256(canonical_path)
            if canonical_path.exists()
            else self.DEFAULT_CANONICAL_SEED1024_SHA256
        )
        return sha_42, sha_1024

    def get_summary(self) -> XAISummaryResponse:
        """Tổng hợp toàn bộ dữ liệu XAI lưu trữ WP04, bảng RQ3 và ma trận tương tác tái lập (nếu có)."""
        paths = self.registry.resolve_paths()
        shap_path = paths.reports_dir / "shap_global_importance.json"
        ig_path = paths.reports_dir / "ig_smog_spikes_attribution.json"

        shap_global = json.loads(shap_path.read_text(encoding="utf-8"))
        ig_smog_spikes = json.loads(ig_path.read_text(encoding="utf-8"))
        md_text = paths.wp04_summary_md_path.read_text(encoding="utf-8")
        rq3_table = self.parse_rq3_markdown_table(md_text)

        sha_42, sha_1024 = self._resolve_checkpoint_hashes()
        conv_delta = float(
            ig_smog_spikes.get("mean_convergence_delta", 25.69814109802246)
        )

        archived_prov = XAIArchivedProvenance(
            validation_status="archived_wp04_input_mismatch",
            warning_banner=(
                "Cảnh báo Kiểm toán Khoa học (WP04 Archived Artifact): Bộ kết quả XAI lưu trữ WP04 "
                "được trích xuất trên checkpoint PatchTST H=24 (seed=42) với cột pm2.5 trong test.csv "
                "ở đơn vị vật lý µg/m³ chưa qua bước chuẩn hóa scaler s2. Tab 1 hiện phục vụ checkpoint "
                "canonical seed=1024 đã chuẩn hóa s2 đầy đủ; do đó chỉ sử dụng Tab 2 để tham khảo "
                "lưu trữ WP04, không dùng để giải thích trực tiếp đường dự báo tại Tab 1."
            ),
            wp04_checkpoint_path="outputs/checkpoints/global/patchtst_multivariate_H24_seed42_pretrained.pt",
            wp04_checkpoint_sha256=sha_42,
            wp04_seed=42,
            serving_canonical_patchtst_h24_seed=1024,
            serving_canonical_patchtst_h24_sha256=sha_1024,
            preprocessing_version="wp04_legacy_unscaled_pm25",
            target_horizon_idx=0,
            convergence_delta_raw=conv_delta,
            convergence_delta_note=(
                f"Sai số tích phân Riemann trung bình (mean_convergence_delta = {conv_delta:.4f}) "
                "phản ánh biên độ đầu vào pm2.5 chưa qua chuẩn hóa z-score của kịch bản WP04 gốc."
            ),
            ig_cohort_definition="y[:, 0] > 150 µg/m³ (30 Smog Spikes vs 30 Normal)",
            rq3_cohort_definition="any(y[0:24] > 150 µg/m³) (1,906 Smog Spike windows, v3)",
        )

        interactive_matrix: Optional[Dict[str, Any]] = None
        recon_prov: Optional[XAIReconstructionProvenance] = None

        if paths.xai_interactive_path.exists():
            raw_interactive = json.loads(
                paths.xai_interactive_path.read_text(encoding="utf-8")
            )
            if isinstance(raw_interactive, dict):
                interactive_matrix = raw_interactive.get(
                    "interactive_matrix", raw_interactive
                )
                prov_payload = raw_interactive.get("reconstruction_provenance")
                if isinstance(prov_payload, dict):
                    recon_prov = XAIReconstructionProvenance.model_validate(prov_payload)

        return XAISummaryResponse(
            archived_provenance=archived_prov,
            shap_global=shap_global,
            ig_smog_spikes=ig_smog_spikes,
            rq3_smog_spikes_table=rq3_table,
            whitelisted_figures=list(ObservatoryConfig.WHITELISTED_XAI_FIGURES),
            interactive_matrix=interactive_matrix,
            reconstruction_provenance=recon_prov,
        )

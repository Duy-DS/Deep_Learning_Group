"""
Mô-đun cổng kiểm tra điều kiện sẵn sàng suy luận nhân quả (`InferenceReadinessGate`)
và bộ tiền xử lý nhân quả chống rò rỉ tương lai (`CausalInferencePreprocessor` —
phiên bản `prep_v1_wp01_causal_upload`, cổng xác minh `V2`).

Đảm bảo tuân thủ tuyệt đối Mục 3.4 của đặc tả thiết kế v3.4:
1. Giữ nguyên 100% `src/app/csv_validator.py` và các kiểm thử cũ.
2. Cắt phạm vi nhân quả `timestamp <= t₀` (theo múi giờ `Asia/Shanghai`, `+08:00`)
   TRƯỚC MỌI KIỂM TRA READINESS để mọi thay đổi sau `t₀` tuyệt đối không làm đổi
   `InferenceReadinessReport` hay tensor đầu vào `[1, 96, 31]` / `[1, 96, 1]`.
3. Từ chối dứt khoát mốc lệch giờ (`:30`), trùng `(station, timestamp)`, tần suất dưới 1 giờ,
   token `wd` không thuộc 16 hướng gió chuẩn (`INVALID_WIND_TOKEN`, không âm thầm fallback
   sang Univariate) và giá trị `±Infinity` trong cửa sổ 96 giờ (`NON_FINITE_IN_WINDOW`).
4. Cách ly `±Infinity` trước biên (`< t₀ - 95h`) bằng cách loại khỏi ứng viên `ffill()`
   trước khi trích điểm mồi biên trái (`left_boundary_carryover_cols`).
5. Điền khuyết phần đầu chuỗi theo công thức WP01 (`station_medians[st].fillna(global_medians)`
   và `station_wd_mode.get(st, "NW")`), biến đổi qua `s1 -> s2` (Multivariate) hoặc `s2_uni`
   (Univariate) và kiểm tra tính hữu hạn bằng `PreprocessingContractError` (0 câu lệnh `assert`,
   0 `import torch`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.app.asset_registry import ScalerBundle
from src.app.config import ObservatoryConfig
from src.app.csv_validator import PRSAValidator
from src.app.schemas import GroundTruthPoint, InferenceReadinessReport

PREPROCESSING_VERSION: str = "prep_v1_wp01_causal_upload"


class PreprocessingContractError(ValueError):
    """
    Ngoại lệ có cấu trúc được ném ra khi dữ liệu hoặc tensor vi phạm hợp đồng tiền xử lý nhân quả.

    Thay thế hoàn toàn câu lệnh `assert` trong mã nguồn sản phẩm để đảm bảo chốt chặn
    luôn hoạt động ngay cả khi chạy Python với cờ tối ưu `-O`.
    """

    def __init__(
        self,
        message: str,
        error_code: str = "PREPROCESSING_CONTRACT_ERROR",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Khởi tạo ngoại lệ `PreprocessingContractError`.

        Tham số:
            message (str): Thông báo lỗi tiếng Việt mô tả rõ nguyên nhân.
            error_code (str): Mã lỗi chuẩn hóa phục vụ tầng REST API (HTTP 422).
            details (Optional[Dict[str, Any]]): Ngữ cảnh chi tiết phục vụ gỡ lỗi.
        """
        super().__init__(message)
        self.message: str = str(message)
        self.error_code: str = str(error_code)
        self.details: Dict[str, Any] = dict(details) if details is not None else {}


class PreparedInferenceWindow(BaseModel):
    """
    Kết quả đóng gói cửa sổ lịch sử 96 giờ sau tiền xử lý nhân quả `prep_v1_wp01_causal_upload`.

    Bao gồm tensor đầu vào `float32` (`[1, 96, 31]` cho Multivariate hoặc `[1, 96, 1]`
    cho Univariate fallback), danh sách mốc thời gian, chuỗi PM2.5 thô trước điền khuyết,
    chuỗi PM2.5 sau điền khuyết, thông số khí tượng tại `t₀` và metadata chế độ đặc trưng.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    station: str = Field(description="Tên trạm quan trắc.")
    origin_iso: str = Field(description="Mốc phát dự báo t₀ đã chuẩn hóa (+08:00).")
    tensor: np.ndarray = Field(
        description="Tensor float32 kích thước (1, 96, 31) hoặc (1, 96, 1) đã chuẩn hóa."
    )
    history_timestamps: List[str] = Field(
        default_factory=list,
        description="Danh sách 96 mốc thời gian ISO (+08:00) từ t₀ - 95h đến t₀.",
    )
    history_pm25_raw: List[Optional[float]] = Field(
        default_factory=list,
        description="Chuỗi 96 giá trị PM2.5 thô trên lưới 96h trước khi điền khuyết (None nếu thiếu).",
    )
    history_pm25_imputed: List[float] = Field(
        default_factory=list,
        description="Chuỗi 96 giá trị PM2.5 vật lý (µg/m³) sau điền khuyết nhân quả.",
    )
    history_pm25_is_observed: List[bool] = Field(
        default_factory=list,
        description="Cờ đánh dấu giờ có quan trắc PM2.5 thô thật trên lưới 96h.",
    )
    history: List[GroundTruthPoint] = Field(
        default_factory=list,
        description="Danh sách 96 điểm GroundTruthPoint phục vụ trực tiếp phản hồi API.",
    )
    meteorology_at_origin: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Thông số khí tượng vật lý tại đúng mốc t₀.",
    )
    feature_mode: Literal["multivariate", "univariate_fallback"] = Field(
        default="multivariate",
        description="Chế độ đặc trưng đã thực thi ('multivariate' hoặc 'univariate_fallback').",
    )
    effective_horizon: int = Field(
        default=24,
        description="Tầm dự báo thực tế (bằng 24 khi ở chế độ univariate_fallback).",
    )
    preprocessing_version: str = Field(
        default=PREPROCESSING_VERSION,
        description="Phiên bản quy trình tiền xử lý nhân quả.",
    )

    def __getitem__(self, key: str) -> Any:
        """Hỗ trợ truy cập thuộc tính theo cú pháp từ điển."""
        return getattr(self, key)


class InferenceReadinessGate:
    """
    Cổng kiểm định tính sẵn sàng suy luận nhân quả cho dữ liệu CSV tải lên (`V2`).

    Mọi phép kiểm tra (lệch giờ `:30`, trùng mốc giờ, tần suất dưới 1 giờ, token `wd` lạ,
    giá trị `±Infinity`, mật độ quan trắc 96 giờ và độ dài khoảng khuyết liên tiếp)
    đều chỉ thực hiện sau khi đã lọc nghiêm ngặt `timestamp <= t₀` theo múi giờ `Asia/Shanghai`.
    """

    CANONICAL_ALIASES: Dict[str, str] = {
        **PRSAValidator.CANONICAL_ALIASES,
        "timestamp": "timestamp",
        "station_id": "station",
        "_dt": "_dt",
        "_ts": "_ts",
    }

    def __init__(
        self,
        lookback_hours: int = ObservatoryConfig.LOOKBACK_HOURS,
        min_observed_hours: int = 72,
        max_consecutive_gap_hours: int = 12,
    ) -> None:
        """
        Khởi tạo `InferenceReadinessGate`.

        Tham số:
            lookback_hours (int): Độ dài cửa sổ lịch sử chuẩn (mặc định 96 giờ).
            min_observed_hours (int): Số giờ có quan trắc hữu hạn tối thiểu trong 96 giờ (mặc định 72).
            max_consecutive_gap_hours (int): Độ dài khoảng thiếu liên tiếp tối đa cho phép (mặc định 12).
        """
        if lookback_hours <= 0:
            raise ValueError("lookback_hours phải là số nguyên dương.")
        if min_observed_hours <= 0 or min_observed_hours > lookback_hours:
            raise ValueError("min_observed_hours phải nằm trong khoảng [1, lookback_hours].")
        if max_consecutive_gap_hours < 0:
            raise ValueError("max_consecutive_gap_hours không được âm.")

        self.lookback_hours: int = int(lookback_hours)
        self.min_observed_hours: int = int(min_observed_hours)
        self.max_consecutive_gap_hours: int = int(max_consecutive_gap_hours)

    @staticmethod
    def to_shanghai_ts(value: Any) -> pd.Timestamp:
        """Chuẩn hóa một mốc thời gian đơn lẻ về `pd.Timestamp` tại `Asia/Shanghai` (`+08:00`)."""
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            raise ValueError(f"Mốc thời gian không hợp lệ: {value!r}")
        if ts.tzinfo is None:
            return ts.tz_localize(ObservatoryConfig.TIMEZONE_NAME)
        return ts.tz_convert(ObservatoryConfig.TIMEZONE_NAME)

    @staticmethod
    def to_shanghai_series(series: pd.Series) -> pd.Series:
        """Chuẩn hóa một cột `pd.Series` kiểu datetime về múi giờ `Asia/Shanghai` (`+08:00`)."""
        dt = pd.to_datetime(series, errors="coerce")
        if dt.dt.tz is None:
            return dt.dt.tz_localize(ObservatoryConfig.TIMEZONE_NAME)
        return dt.dt.tz_convert(ObservatoryConfig.TIMEZONE_NAME)

    @staticmethod
    def compute_max_consecutive_gap(observed_mask: np.ndarray) -> int:
        """
        Tính số giờ thiếu (`False`) liên tiếp dài nhất trên mảng mặt nạ boolean.

        Tham số:
            observed_mask (np.ndarray): Mảng boolean 1 chiều (`True` = có quan trắc hữu hạn).

        Trả về:
            int: Độ dài khoảng thiếu liên tiếp lớn nhất.
        """
        max_gap = 0
        current_gap = 0
        for is_obs in observed_mask.tolist():
            if not bool(is_obs):
                current_gap += 1
                if current_gap > max_gap:
                    max_gap = current_gap
            else:
                current_gap = 0
        return int(max_gap)

    @classmethod
    def normalize_dataframe_columns(
        cls, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Chuẩn hóa tên cột của DataFrame: loại bỏ ký tự UTF-8 BOM (`\\ufeff`), cắt khoảng trắng,
        ánh xạ không phân biệt hoa/thường về tên cột nội bộ chuẩn và đồng nhất `cbwd -> wd`.

        Tham số:
            df (pd.DataFrame): DataFrame đầu vào.

        Trả về:
            Tuple[pd.DataFrame, List[str]]: Cặp `(work_df, duplicate_mapped_cols)`.
        """
        work = df.copy(deep=False)
        cleaned_raw_cols = [str(col).replace("\ufeff", "").strip() for col in work.columns]
        work.columns = cleaned_raw_cols

        col_mapping: Dict[str, str] = {}
        seen_canonical: Dict[str, str] = {}
        duplicate_mapped: List[str] = []

        # Kiểm tra xem đã có cột 'wd' tường minh hay chưa để quyết định gộp 'cbwd' -> 'wd'
        lower_set = {c.lower() for c in cleaned_raw_cols}
        alias_cbwd_to_wd = "wd" not in lower_set

        for orig in cleaned_raw_cols:
            low = orig.lower()
            canonical = cls.CANONICAL_ALIASES.get(low, low)
            if canonical == "cbwd" and alias_cbwd_to_wd:
                canonical = "wd"
            col_mapping[orig] = canonical
            if canonical in seen_canonical:
                duplicate_mapped.append(f"{orig} -> {canonical}")
            else:
                seen_canonical[canonical] = orig

        if not duplicate_mapped:
            work.columns = [col_mapping[orig] for orig in cleaned_raw_cols]
        return work, duplicate_mapped

    @classmethod
    def _extract_shanghai_timestamps(cls, work_df: pd.DataFrame) -> Optional[pd.Series]:
        """Trích xuất và phân tích cột thời gian của DataFrame sang múi giờ `Asia/Shanghai`."""
        if "_ts" in work_df.columns:
            parsed = pd.to_datetime(work_df["_ts"], errors="coerce")
        elif "timestamp" in work_df.columns:
            parsed = pd.to_datetime(work_df["timestamp"], errors="coerce")
        elif "datetime" in work_df.columns:
            parsed = pd.to_datetime(work_df["datetime"], errors="coerce")
        elif all(c in work_df.columns for c in ("year", "month", "day", "hour")):
            ymdh = work_df[["year", "month", "day", "hour"]].apply(
                pd.to_numeric, errors="coerce"
            )
            parsed = pd.to_datetime(ymdh, errors="coerce")
        elif "_dt" in work_df.columns:
            parsed = pd.to_datetime(work_df["_dt"], errors="coerce")
        else:
            return None

        if parsed.dt.tz is None:
            return parsed.dt.tz_localize(ObservatoryConfig.TIMEZONE_NAME)
        return parsed.dt.tz_convert(ObservatoryConfig.TIMEZONE_NAME)

    def _build_blocked_report(
        self,
        station: str,
        origin_iso: str,
        requested_horizon: int,
        error_code: str,
        error_message: str,
        observed_pm25_hours: int = 0,
        max_consecutive_pm25_gap_hours: int = 0,
        pm25_observed_at_origin: bool = False,
        pre_boundary_non_finite_excluded_count: int = 0,
        warnings: Optional[List[str]] = None,
    ) -> InferenceReadinessReport:
        """Tạo đối tượng `InferenceReadinessReport` ở trạng thái bị chặn (`inference_ready = False`)."""
        return InferenceReadinessReport(
            inference_ready=False,
            station=station,
            origin_iso=origin_iso,
            requested_horizon=requested_horizon,
            effective_horizon=requested_horizon,
            feature_mode="blocked",
            preprocessing_version=PREPROCESSING_VERSION,
            error_code=error_code,
            observed_pm25_hours=int(max(0, min(self.lookback_hours, observed_pm25_hours))),
            max_consecutive_pm25_gap_hours=int(max(0, max_consecutive_pm25_gap_hours)),
            pm25_observed_at_origin=bool(pm25_observed_at_origin),
            pre_boundary_non_finite_excluded_count=int(
                max(0, pre_boundary_non_finite_excluded_count)
            ),
            left_boundary_carryover_cols=[],
            missing_or_sparse_covariates=[],
            errors=[error_message],
            warnings=list(warnings) if warnings else [],
        )

    def evaluate(
        self,
        df: pd.DataFrame,
        station: str,
        origin_iso: str,
        requested_horizon: int = 24,
    ) -> Tuple[InferenceReadinessReport, pd.DataFrame]:
        """
        Đánh giá điều kiện sẵn sàng suy luận nhân quả của DataFrame tại trạm `station` và mốc `t₀`.

        Trình tự bắt buộc theo Mục 3.4 của đặc tả v3.4:
        1. Chuẩn hóa tên cột (hỗ trợ UTF-8 BOM `\\ufeff`, hoa/thường lẫn lộn) và phân tích
           cột thời gian sang `Asia/Shanghai` (`+08:00`).
        2. Lọc đúng trạm `station` và cắt nghiêm ngặt `timestamp <= t₀` TRƯỚC MỌI KIỂM TRA.
        3. Kiểm tra mốc lệch giờ (`:30`), trùng `(station, timestamp)` và bước thời gian trung vị `< 60 phút`
           trên phạm vi `<= t₀` (`INVALID_HOURLY_CADENCE`).
        4. Kiểm tra mọi token hướng gió `wd` khác rỗng trên phạm vi `<= t₀` phải thuộc đúng 16 hướng
           `ObservatoryConfig.WIND_DIRECTIONS` (`INVALID_WIND_TOKEN`, không fallback sang Univariate).
        5. Kiểm tra `±Infinity` trong cửa sổ `[t₀ - 95h, t₀]` (`NON_FINITE_IN_WINDOW`) và loại bỏ
           `±Infinity` trước biên (`< t₀ - 95h`) khỏi ứng viên `ffill()`.
        6. Kiểm tra độ phủ trên lưới 96 giờ thô `[t₀ - 95h, ..., t₀]`: `pm2.5` hữu hạn tại `t₀`,
           `observed_pm25_hours >= 72/96`, `max_consecutive_pm25_gap_hours <= 12`.
        7. Quyết định `multivariate` (`D=31`) hoặc `univariate_fallback` (`D=1, H=24`) và ghi nhận
           danh sách cột được mồi từ lịch sử `<= t₀ - 96h` (`left_boundary_carryover_cols`).

        Tham số:
            df (pd.DataFrame): DataFrame dữ liệu tải lên hoặc từ `PRSAValidator`.
            station (str): Tên trạm quan trắc mục tiêu.
            origin_iso (str): Mốc phát dự báo `t₀` (chuỗi ISO hoặc `YYYY-MM-DD HH:MM`).
            requested_horizon (int): Tầm dự báo H do người dùng yêu cầu (24, 48, 96, 192).

        Trả về:
            Tuple[InferenceReadinessReport, pd.DataFrame]: Cặp `(báo_cáo_sẵn_sàng, df_le_t0_đã_lọc)`.
        """
        station_clean = str(station).strip()
        req_h = int(requested_horizon)

        try:
            origin_ts = self.to_shanghai_ts(origin_iso)
        except Exception as exc:
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=str(origin_iso),
                    requested_horizon=req_h,
                    error_code="INVALID_ORIGIN_TIMESTAMP",
                    error_message=f"Mốc thời gian phát dự báo t₀ không hợp lệ: {origin_iso!r} ({exc}).",
                ),
                pd.DataFrame(),
            )

        origin_iso_norm = origin_ts.isoformat()

        if (
            origin_ts.minute != 0
            or origin_ts.second != 0
            or origin_ts.microsecond != 0
        ):
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="INVALID_HOURLY_CADENCE",
                    error_message=(
                        f"Mốc phát dự báo t₀ ({origin_iso_norm}) lệch lưới đầu giờ (:00). "
                        "Hệ thống không tự làm tròn mốc giờ."
                    ),
                ),
                pd.DataFrame(),
            )

        if df is None or df.empty:
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="INSUFFICIENT_PM25_COVERAGE",
                    error_message="Dữ liệu CSV rỗng, không có bản ghi nào để suy luận.",
                ),
                pd.DataFrame(),
            )

        if (
            len(df) > ObservatoryConfig.MAX_ROWS
            or len(df.columns) > ObservatoryConfig.MAX_COLS
        ):
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="CSV_DIMENSION_LIMIT_EXCEEDED",
                    error_message=(
                        f"Kích thước bảng ({len(df)} dòng x {len(df.columns)} cột) vượt ngưỡng an toàn "
                        f"({ObservatoryConfig.MAX_ROWS} dòng x {ObservatoryConfig.MAX_COLS} cột)."
                    ),
                ),
                pd.DataFrame(),
            )

        work_df, duplicate_mapped_cols = self.normalize_dataframe_columns(df)
        if duplicate_mapped_cols:
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="DUPLICATE_COLUMNS",
                    error_message=(
                        "Phát hiện các cột trùng tên sau chuẩn hóa: "
                        + ", ".join(duplicate_mapped_cols)
                    ),
                ),
                pd.DataFrame(),
            )

        if "pm2.5" not in work_df.columns:
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="MISSING_TARGET_COLUMN",
                    error_message="Thiếu cột mục tiêu 'PM2.5' (hoặc 'pm2.5') trong dữ liệu CSV.",
                ),
                pd.DataFrame(),
            )

        ts_series = self._extract_shanghai_timestamps(work_df)
        if ts_series is None:
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="MISSING_TIMESTAMP_COLUMN",
                    error_message=(
                        "Thiếu cột thời gian ('datetime', 'timestamp' hoặc bộ 4 cột 'year, month, day, hour')."
                    ),
                ),
                pd.DataFrame(),
            )

        keep_arr = (ts_series.notna() & (ts_series <= origin_ts)).to_numpy(dtype=bool)
        if "station" in work_df.columns:
            st_series = work_df["station"].fillna("").astype(str).str.strip().to_numpy()
            keep_arr = keep_arr & (st_series == station_clean)
            del st_series

        # BƯỚC 1 (Mục 3.4): Cắt nghiêm ngặt phạm vi nhân quả timestamp <= t₀ TRƯỚC MỌI KIỂM TRA!
        if not bool(keep_arr.any()):
            del work_df, ts_series, keep_arr
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="INSUFFICIENT_PM25_COVERAGE",
                    error_message=f"Không có dữ liệu lịch sử <= {origin_iso_norm} cho trạm '{station_clean}'.",
                ),
                pd.DataFrame(),
            )

        df_le_t0 = work_df.loc[keep_arr].copy()
        df_le_t0["_ts"] = ts_series.iloc[keep_arr].array
        df_le_t0["station"] = station_clean
        del work_df, ts_series, keep_arr

        # BƯỚC 2A: Kiểm tra mốc lệch giờ (:30), trùng (station, timestamp) và tần suất dưới 1 giờ trên <= t₀
        off_grid_mask = (
            (df_le_t0["_ts"].dt.minute != 0)
            | (df_le_t0["_ts"].dt.second != 0)
            | (df_le_t0["_ts"].dt.microsecond != 0)
        )
        if bool(off_grid_mask.any()):
            bad_ts = df_le_t0.loc[off_grid_mask, "_ts"].iloc[0].isoformat()
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="INVALID_HOURLY_CADENCE",
                    error_message=(
                        f"Phát hiện mốc thời gian lệch đầu giờ trong phạm vi <= t₀ ({bad_ts}). "
                        "Hệ thống từ chối resample hoặc làm tròn mốc giờ."
                    ),
                ),
                pd.DataFrame(),
            )

        if bool(df_le_t0["_ts"].duplicated().any()):
            dup_ts = df_le_t0.loc[df_le_t0["_ts"].duplicated(), "_ts"].iloc[0].isoformat()
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="INVALID_HOURLY_CADENCE",
                    error_message=(
                        f"Phát hiện bản ghi trùng mốc thời gian ({dup_ts}) tại trạm '{station_clean}' "
                        "trong phạm vi <= t₀."
                    ),
                ),
                pd.DataFrame(),
            )

        if not df_le_t0["_ts"].is_monotonic_increasing:
            df_le_t0.sort_values("_ts", inplace=True)
        df_le_t0.reset_index(drop=True, inplace=True)

        ts_diffs = df_le_t0["_ts"].diff().dropna()
        pos_diffs = ts_diffs[ts_diffs > pd.Timedelta(seconds=0)]
        if not pos_diffs.empty and pos_diffs.median() < pd.Timedelta(minutes=60):
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="INVALID_HOURLY_CADENCE",
                    error_message=(
                        "Tần suất lấy mẫu trung vị trong phạm vi <= t₀ nhỏ hơn 60 phút. "
                        "Chỉ chấp nhận chuỗi thời gian theo giờ chuẩn (1h)."
                    ),
                ),
                pd.DataFrame(),
            )

        # BƯỚC 2B: Kiểm tra token hướng gió wd lạ trên phạm vi <= t₀ (từ chối dứt khoát, KHÔNG fallback Univariate)
        if "wd" in df_le_t0.columns:
            cleaned_wd: List[Optional[str]] = []
            invalid_wd_tokens: List[str] = []
            for raw_val in df_le_t0["wd"].tolist():
                if pd.isna(raw_val):
                    cleaned_wd.append(None)
                    continue
                token = str(raw_val).strip().upper()
                if not token:
                    cleaned_wd.append(None)
                    continue
                if token not in ObservatoryConfig.WIND_DIRECTIONS:
                    invalid_wd_tokens.append(str(raw_val))
                else:
                    cleaned_wd.append(token)

            if invalid_wd_tokens:
                sample_bad = invalid_wd_tokens[0]
                return (
                    self._build_blocked_report(
                        station=station_clean,
                        origin_iso=origin_iso_norm,
                        requested_horizon=req_h,
                        error_code="INVALID_WIND_TOKEN",
                        error_message=(
                            f"Phát hiện mã hướng gió không hợp lệ ({sample_bad!r}) trong phạm vi <= t₀. "
                            f"Chỉ chấp nhận 16 hướng la bàn chuẩn {ObservatoryConfig.WIND_DIRECTIONS}."
                        ),
                    ),
                    pd.DataFrame(),
                )
            df_le_t0["wd"] = pd.Series(cleaned_wd, index=df_le_t0.index, dtype=object)

        # BƯỚC 2C: Chuyển đổi số thực và kiểm tra ±Infinity trong cửa sổ [t₀ - 95h, t₀] vs trước biên (< t₀ - 95h)
        present_continuous_cols = [
            col
            for col in ObservatoryConfig.CONTINUOUS_FEATURES
            if col in df_le_t0.columns
        ]
        for col in present_continuous_cols:
            df_le_t0[col] = pd.to_numeric(df_le_t0[col], errors="coerce").astype(np.float64)

        window_start_ts = origin_ts - pd.Timedelta(hours=self.lookback_hours - 1)
        in_window_mask = (df_le_t0["_ts"] >= window_start_ts) & (
            df_le_t0["_ts"] <= origin_ts
        )
        pre_boundary_mask = df_le_t0["_ts"] < window_start_ts

        for col in present_continuous_cols:
            in_win_vals = df_le_t0.loc[in_window_mask, col].to_numpy(dtype=np.float64)
            if bool(np.isinf(in_win_vals).any()):
                return (
                    self._build_blocked_report(
                        station=station_clean,
                        origin_iso=origin_iso_norm,
                        requested_horizon=req_h,
                        error_code="NON_FINITE_IN_WINDOW",
                        error_message=(
                            f"Phát hiện giá trị không hữu hạn (±Infinity) ở cột '{col}' "
                            f"bên trong cửa sổ 96 giờ [{window_start_ts.isoformat()} .. {origin_iso_norm}]."
                        ),
                    ),
                    pd.DataFrame(),
                )

        warnings: List[str] = []
        pre_boundary_non_finite_excluded_count = 0
        if bool(pre_boundary_mask.any()):
            for col in present_continuous_cols:
                pre_vals = df_le_t0.loc[pre_boundary_mask, col].to_numpy(dtype=np.float64)
                inf_count = int(np.isinf(pre_vals).sum())
                if inf_count > 0:
                    pre_boundary_non_finite_excluded_count += inf_count
                    bad_row_mask = pre_boundary_mask & np.isinf(df_le_t0[col])
                    df_le_t0.loc[bad_row_mask, col] = np.nan

        if pre_boundary_non_finite_excluded_count > 0:
            warnings.append(
                f"Đã cách ly và loại bỏ {pre_boundary_non_finite_excluded_count} giá trị ±Infinity "
                f"trước biên 96 giờ (< {window_start_ts.isoformat()}) khỏi tập ứng viên điền khuyết ffill."
            )

        # BƯỚC 2D: Kiểm tra ngưỡng quan trắc trên lưới 96 giờ CHƯA điền khuyết [t₀ - 95h, ..., t₀]
        window_grid = pd.date_range(start=window_start_ts, end=origin_ts, freq="1h")
        indexed_le_t0 = df_le_t0.set_index("_ts")
        raw_window_df = indexed_le_t0.reindex(window_grid)

        pm25_raw_arr = raw_window_df["pm2.5"].to_numpy(dtype=np.float64)
        pm25_obs_mask = np.isfinite(pm25_raw_arr)
        pm25_observed_at_origin = bool(pm25_obs_mask[-1])
        observed_pm25_hours = int(pm25_obs_mask.sum())
        max_consecutive_pm25_gap_hours = self.compute_max_consecutive_gap(pm25_obs_mask)

        if observed_pm25_hours < self.min_observed_hours:
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="INSUFFICIENT_PM25_COVERAGE",
                    error_message=(
                        f"Số giờ có quan trắc PM2.5 hữu hạn trong cửa sổ 96 giờ là "
                        f"{observed_pm25_hours}/96 (yêu cầu tối thiểu {self.min_observed_hours}/96 giờ)."
                    ),
                    observed_pm25_hours=observed_pm25_hours,
                    max_consecutive_pm25_gap_hours=max_consecutive_pm25_gap_hours,
                    pm25_observed_at_origin=pm25_observed_at_origin,
                    pre_boundary_non_finite_excluded_count=pre_boundary_non_finite_excluded_count,
                    warnings=warnings,
                ),
                pd.DataFrame(),
            )

        if not pm25_observed_at_origin:
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="PM25_MISSING_AT_ORIGIN",
                    error_message=(
                        f"Giá trị PM2.5 tại đúng mốc phát dự báo t₀ ({origin_iso_norm}) bị thiếu (NaN)."
                    ),
                    observed_pm25_hours=observed_pm25_hours,
                    max_consecutive_pm25_gap_hours=max_consecutive_pm25_gap_hours,
                    pm25_observed_at_origin=False,
                    pre_boundary_non_finite_excluded_count=pre_boundary_non_finite_excluded_count,
                    warnings=warnings,
                ),
                pd.DataFrame(),
            )

        if max_consecutive_pm25_gap_hours > self.max_consecutive_gap_hours:
            return (
                self._build_blocked_report(
                    station=station_clean,
                    origin_iso=origin_iso_norm,
                    requested_horizon=req_h,
                    error_code="EXCESSIVE_PM25_GAP",
                    error_message=(
                        f"Khoảng thiếu PM2.5 liên tiếp lớn nhất trong cửa sổ 96 giờ là "
                        f"{max_consecutive_pm25_gap_hours} giờ (vượt ngưỡng tối đa {self.max_consecutive_gap_hours} giờ)."
                    ),
                    observed_pm25_hours=observed_pm25_hours,
                    max_consecutive_pm25_gap_hours=max_consecutive_pm25_gap_hours,
                    pm25_observed_at_origin=pm25_observed_at_origin,
                    pre_boundary_non_finite_excluded_count=pre_boundary_non_finite_excluded_count,
                    warnings=warnings,
                ),
                pd.DataFrame(),
            )

        # Kiểm tra độ phủ 11 biến ngoại sinh để quyết định multivariate (D=31) hay univariate_fallback (D=1, H=24)
        missing_or_sparse_covariates: List[str] = []
        for exo_col in ObservatoryConfig.EXOGENOUS_CONTINUOUS_FEATURES:
            if exo_col not in raw_window_df.columns:
                missing_or_sparse_covariates.append(exo_col)
                continue
            exo_arr = raw_window_df[exo_col].to_numpy(dtype=np.float64)
            exo_obs_mask = np.isfinite(exo_arr)
            exo_obs_count = int(exo_obs_mask.sum())
            exo_max_gap = self.compute_max_consecutive_gap(exo_obs_mask)
            if (
                exo_obs_count < self.min_observed_hours
                or exo_max_gap > self.max_consecutive_gap_hours
            ):
                missing_or_sparse_covariates.append(exo_col)

        if "wd" not in raw_window_df.columns:
            missing_or_sparse_covariates.append("wd")

        feature_mode: Literal["multivariate", "univariate_fallback"]
        if len(missing_or_sparse_covariates) == 0:
            feature_mode = "multivariate"
            effective_horizon = req_h
        else:
            feature_mode = "univariate_fallback"
            effective_horizon = 24
            warnings.append(
                "Kích hoạt chế độ Univariate Fallback (D=1, H=24) do thiếu hoặc thưa biến ngoại sinh: "
                + ", ".join(missing_or_sparse_covariates)
                + "."
            )

        # Xác định các cột được mồi giá trị hữu hạn từ lịch sử <= t₀ - 96h sang điểm đầu cửa sổ t₀ - 95h
        pre_df = df_le_t0.loc[pre_boundary_mask]
        candidate_carry_cols: Tuple[str, ...] = (
            (*ObservatoryConfig.CONTINUOUS_FEATURES, "wd")
            if feature_mode == "multivariate"
            else ("pm2.5",)
        )
        left_boundary_carryover_cols: List[str] = []
        if not pre_df.empty:
            for col in candidate_carry_cols:
                if col not in raw_window_df.columns or col not in pre_df.columns:
                    continue
                first_win_val = raw_window_df[col].iloc[0]
                is_first_missing = (
                    pd.isna(first_win_val)
                    if col == "wd"
                    else not math.isfinite(float(first_win_val))
                    if pd.notna(first_win_val)
                    else True
                )
                if not is_first_missing:
                    continue
                if col == "wd":
                    valid_pre = pre_df[col].dropna()
                else:
                    pre_num = pd.to_numeric(pre_df[col], errors="coerce")
                    valid_pre = pre_num[np.isfinite(pre_num)]
                if not valid_pre.empty:
                    left_boundary_carryover_cols.append(col)

        report = InferenceReadinessReport(
            inference_ready=True,
            station=station_clean,
            origin_iso=origin_iso_norm,
            requested_horizon=req_h,
            effective_horizon=effective_horizon,
            feature_mode=feature_mode,
            preprocessing_version=PREPROCESSING_VERSION,
            error_code=None,
            observed_pm25_hours=observed_pm25_hours,
            max_consecutive_pm25_gap_hours=max_consecutive_pm25_gap_hours,
            pm25_observed_at_origin=pm25_observed_at_origin,
            pre_boundary_non_finite_excluded_count=pre_boundary_non_finite_excluded_count,
            left_boundary_carryover_cols=left_boundary_carryover_cols,
            missing_or_sparse_covariates=missing_or_sparse_covariates,
            errors=[],
            warnings=warnings,
        )
        del indexed_le_t0, raw_window_df, pre_df
        return report, df_le_t0


class CausalInferencePreprocessor:
    """
    Bộ tiền xử lý suy luận nhân quả (`prep_v1_wp01_causal_upload`) cho tệp CSV tải lên.

    Thực hiện chuỗi thao tác chống rò rỉ tương lai:
    1. Chỉ nhận dữ liệu `<= t₀` và cách ly mọi giá trị `±Infinity` trước biên `< t₀ - 95h`.
    2. Trích điểm mồi hữu hạn gần nhất từ lịch sử `<= t₀ - 96h` đặt vào biên trái `t₀ - 95h`
       nếu `t₀ - 95h` bị khuyết, sau đó `ffill()` nhân quả trên lưới 96 giờ `[t₀ - 95h .. t₀]`.
    3. Điền các ô `NaN` còn sót ở đầu chuỗi theo đúng công thức WP01 (`src/data_pipeline/preprocess.py:116-127`):
       `station_medians[st].fillna(global_medians)` (trạm lạ dùng `global_medians`) và
       `station_wd_mode.get(st, "NW")` (trạm lạ dùng đúng `"NW"`).
    4. Mã hóa 4 đặc trưng chu kỳ thời gian (`hour_sin`, `hour_cos`, `month_sin`, `month_cos`)
       và 16 cột hướng gió one-hot (`wd_*`).
    5. Biến đổi qua bộ đôi scaler `s1 -> s2` (Multivariate, `[1, 96, 31]`) hoặc `s2_uni`
       (Univariate fallback, `[1, 96, 1]`), kiểm tra hữu hạn tường minh bằng `PreprocessingContractError`.
    """

    DEFAULT_GLOBAL_MEDIANS: Dict[str, float] = {
        "pm2.5": 55.0,
        "pm10": 85.0,
        "so2": 10.0,
        "no2": 43.0,
        "co": 900.0,
        "o3": 50.0,
        "temp": 13.5,
        "pres": 1012.5,
        "dewp": 1.8,
        "rain": 0.0,
        "wspm": 1.7,
    }

    def __init__(
        self,
        scalers: ScalerBundle,
        imputation_stats: Optional[Dict[str, Any]] = None,
        lookback_hours: int = ObservatoryConfig.LOOKBACK_HOURS,
    ) -> None:
        """
        Khởi tạo `CausalInferencePreprocessor`.

        Tham số:
            scalers (ScalerBundle): Bộ 3 scaler (`s1`, `s2`, `s2_uni`) đã xác thực từ `AssetRegistry`.
            imputation_stats (Optional[Dict[str, Any]]): Từ điển chứa `station_medians`,
                `global_medians` và `station_wd_mode` trích từ tập train WP01.
            lookback_hours (int): Độ dài cửa sổ lịch sử (mặc định 96 giờ).
        """
        if scalers is None:
            raise PreprocessingContractError(
                "Bộ ScalerBundle không được phép là None.",
                error_code="SCALERS_MISSING",
            )
        if lookback_hours <= 0:
            raise ValueError("lookback_hours phải là số nguyên dương.")

        self.scalers: ScalerBundle = scalers
        self.imputation_stats: Dict[str, Any] = (
            dict(imputation_stats) if imputation_stats is not None else {}
        )
        self.lookback_hours: int = int(lookback_hours)

    def _resolve_continuous_fill_value(self, station: str, feature: str) -> float:
        """
        Lấy giá trị median tập train WP01 cho cặp `(station, feature)` theo công thức:
        `station_medians[station].fillna(global_medians)` (trạm lạ fallback về `global_medians`).
        """
        station_medians = self.imputation_stats.get("station_medians", {})
        global_medians = self.imputation_stats.get("global_medians", {})

        # 1. Thử tra trong station_medians[station][feature]
        st_entry: Any = None
        if isinstance(station_medians, pd.DataFrame):
            if station in station_medians.index and feature in station_medians.columns:
                st_entry = station_medians.loc[station, feature]
        elif isinstance(station_medians, dict):
            st_dict = station_medians.get(station)
            if isinstance(st_dict, dict):
                st_entry = st_dict.get(feature)

        if st_entry is not None and pd.notna(st_entry):
            try:
                st_val = float(st_entry)
                if math.isfinite(st_val):
                    return st_val
            except (TypeError, ValueError):
                pass

        # 2. Fallback sang global_medians[feature]
        gl_entry: Any = None
        if isinstance(global_medians, (pd.Series, dict)):
            gl_entry = global_medians.get(feature)

        if gl_entry is not None and pd.notna(gl_entry):
            try:
                gl_val = float(gl_entry)
                if math.isfinite(gl_val):
                    return gl_val
            except (TypeError, ValueError):
                pass

        # 3. Fallback an toàn cuối cùng nếu fixture test chỉ truyền một phần khóa
        if feature == "pm2.5":
            return float(self.scalers.pm25_mean)
        return float(self.DEFAULT_GLOBAL_MEDIANS.get(feature, 0.0))

    def _resolve_station_wd_mode(self, station: str) -> str:
        """
        Lấy hướng gió mode tập train WP01 của trạm `station`;
        trạm lạ hoặc giá trị thiếu fallback đúng về `'NW'` (khớp `preprocess.py:126`).
        """
        station_wd_mode = self.imputation_stats.get("station_wd_mode", {})
        if isinstance(station_wd_mode, dict):
            candidate = station_wd_mode.get(station, "NW")
            if candidate is not None and pd.notna(candidate):
                token = str(candidate).strip().upper()
                if token in ObservatoryConfig.WIND_DIRECTIONS:
                    return token
        return "NW"

    @staticmethod
    def _build_meteorology_at_origin(
        last_row: pd.Series,
        is_multivariate: bool,
    ) -> Dict[str, Any]:
        """Trích xuất từ điển thông số khí tượng vật lý tại đúng mốc `t₀`."""
        pm25_val = float(last_row["pm2.5"])
        if not is_multivariate:
            return {
                "pm25_ugm3": round(pm25_val, 3),
                "temp_c": None,
                "dewp_c": None,
                "pres_hpa": None,
                "rain_mm": None,
                "wspm_ms": None,
                "wd": None,
                "wd_source_deg": None,
                "wd_flow_deg": None,
                "wind_u": None,
                "wind_v": None,
            }

        temp_c = float(last_row["temp"])
        dewp_c = float(last_row["dewp"])
        pres_hpa = float(last_row["pres"])
        rain_mm = float(last_row["rain"])
        wspm_ms = float(last_row["wspm"])
        wd_token = str(last_row["wd"]).strip().upper()
        if wd_token not in ObservatoryConfig.WIND_DIRECTIONS:
            wd_token = "NW"

        wd_source_deg, wd_flow_deg = ObservatoryConfig.wind_direction_to_degrees(wd_token)
        wind_u, wind_v = ObservatoryConfig.wind_to_uv(wspm_ms, wd_flow_deg)
        return {
            "pm25_ugm3": round(pm25_val, 3),
            "temp_c": round(temp_c, 3),
            "dewp_c": round(dewp_c, 3),
            "pres_hpa": round(pres_hpa, 3),
            "rain_mm": round(rain_mm, 3),
            "wspm_ms": round(wspm_ms, 3),
            "wd": wd_token,
            "wd_source_deg": wd_source_deg,
            "wd_flow_deg": wd_flow_deg,
            "wind_u": round(wind_u, 4),
            "wind_v": round(wind_v, 4),
        }

    def build_inference_tensor(
        self,
        df_le_t0: pd.DataFrame,
        readiness: InferenceReadinessReport,
        station: str,
        origin_iso: str,
    ) -> PreparedInferenceWindow:
        """
        Xây dựng tensor suy luận `[1, 96, 31]` (Multivariate) hoặc `[1, 96, 1]` (Univariate fallback)
        từ dữ liệu lịch sử `<= t₀` đã qua kiểm định `InferenceReadinessGate`.

        Tham số:
            df_le_t0 (pd.DataFrame): DataFrame lịch sử `<= t₀` của trạm.
            readiness (InferenceReadinessReport): Báo cáo sẵn sàng suy luận từ `InferenceReadinessGate`.
            station (str): Tên trạm quan trắc.
            origin_iso (str): Mốc phát dự báo `t₀`.

        Trả về:
            PreparedInferenceWindow: Gói tensor `float32` hữu hạn kèm chuỗi lịch sử và khí tượng tại `t₀`.

        Ném ra:
            PreprocessingContractError: Nếu `readiness.inference_ready == False` hoặc phát hiện
                bất kỳ giá trị không hữu hạn (`NaN`/`Inf`) nào trong quá trình tạo tensor.
        """
        if not readiness.inference_ready or readiness.feature_mode == "blocked":
            raise PreprocessingContractError(
                message=(
                    "; ".join(readiness.errors)
                    if readiness.errors
                    else "Dữ liệu không đạt điều kiện sẵn sàng suy luận (inference_ready=False)."
                ),
                error_code=readiness.error_code or "NOT_INFERENCE_READY",
                details={
                    "station": station,
                    "origin_iso": origin_iso,
                    "feature_mode": readiness.feature_mode,
                },
            )

        if df_le_t0 is None or df_le_t0.empty:
            raise PreprocessingContractError(
                message="DataFrame df_le_t0 rỗng khi gọi build_inference_tensor.",
                error_code="EMPTY_HISTORY_DATAFRAME",
                details={"station": station, "origin_iso": origin_iso},
            )

        station_clean = str(station).strip()
        origin_ts = InferenceReadinessGate.to_shanghai_ts(origin_iso)
        origin_iso_norm = origin_ts.isoformat()
        window_start_ts = origin_ts - pd.Timedelta(hours=self.lookback_hours - 1)
        window_grid = pd.date_range(start=window_start_ts, end=origin_ts, freq="1h")

        work, dup_cols = InferenceReadinessGate.normalize_dataframe_columns(df_le_t0)
        if dup_cols:
            raise PreprocessingContractError(
                message="Phát hiện cột trùng tên trong build_inference_tensor: " + ", ".join(dup_cols),
                error_code="DUPLICATE_COLUMNS",
            )

        ts_series = InferenceReadinessGate._extract_shanghai_timestamps(work)
        if ts_series is None:
            raise PreprocessingContractError(
                message="Không tìm thấy cột thời gian hợp lệ trong df_le_t0.",
                error_code="MISSING_TIMESTAMP_COLUMN",
            )

        keep_arr = (ts_series.notna() & (ts_series <= origin_ts)).to_numpy(dtype=bool)
        if "station" in work.columns:
            st_vals = work["station"].fillna("").astype(str).str.strip().to_numpy()
            keep_arr = keep_arr & (st_vals == station_clean)
            del st_vals

        if not bool(keep_arr.any()):
            del work, ts_series, keep_arr
            raise PreprocessingContractError(
                message=f"Không có bản ghi nào <= {origin_iso_norm} cho trạm '{station_clean}'.",
                error_code="EMPTY_HISTORY_DATAFRAME",
            )

        # Bảo vệ nhân quả lớp 2: lọc một lượt _ts <= origin_ts và trạm mục tiêu để giảm cấp phát trung gian
        work = work.loc[keep_arr].copy()
        work["_ts"] = ts_series.iloc[keep_arr].array
        work["station"] = station_clean
        del ts_series, keep_arr

        if not work["_ts"].is_monotonic_increasing:
            work.sort_values("_ts", inplace=True)
        work.reset_index(drop=True, inplace=True)

        is_multivariate = readiness.feature_mode == "multivariate"
        active_continuous_cols: Tuple[str, ...] = (
            ObservatoryConfig.CONTINUOUS_FEATURES if is_multivariate else ("pm2.5",)
        )

        for col in active_continuous_cols:
            if col not in work.columns:
                raise PreprocessingContractError(
                    message=f"Thiếu cột bắt buộc '{col}' cho chế độ '{readiness.feature_mode}'.",
                    error_code="MISSING_REQUIRED_FEATURE",
                    details={"missing_column": col, "feature_mode": readiness.feature_mode},
                )
            work[col] = pd.to_numeric(work[col], errors="coerce").astype(np.float64)

        in_window_mask = (work["_ts"] >= window_start_ts) & (work["_ts"] <= origin_ts)
        pre_boundary_mask = work["_ts"] < window_start_ts

        # Chốt chặn không cho phép ±Infinity trong cửa sổ [t₀ - 95h .. t₀] và cách ly ±Infinity trước biên
        for col in active_continuous_cols:
            in_win_vals = work.loc[in_window_mask, col].to_numpy(dtype=np.float64)
            if bool(np.isinf(in_win_vals).any()):
                raise PreprocessingContractError(
                    message=f"Phát hiện ±Infinity trong cửa sổ 96 giờ ở cột '{col}'.",
                    error_code="NON_FINITE_IN_WINDOW",
                    details={"column": col},
                )
            if bool(pre_boundary_mask.any()):
                bad_pre = pre_boundary_mask & np.isinf(work[col])
                if bool(bad_pre.any()):
                    work.loc[bad_pre, col] = np.nan

        if is_multivariate:
            if "wd" not in work.columns:
                raise PreprocessingContractError(
                    message="Thiếu cột 'wd' cho chế độ multivariate.",
                    error_code="MISSING_REQUIRED_FEATURE",
                    details={"missing_column": "wd"},
                )
            cleaned_wd: List[Optional[str]] = []
            for raw_val in work["wd"].tolist():
                if pd.isna(raw_val):
                    cleaned_wd.append(None)
                    continue
                tok = str(raw_val).strip().upper()
                if not tok:
                    cleaned_wd.append(None)
                    continue
                if tok not in ObservatoryConfig.WIND_DIRECTIONS:
                    raise PreprocessingContractError(
                        message=f"Mã hướng gió không hợp lệ trong phạm vi <= t₀: {raw_val!r}",
                        error_code="INVALID_WIND_TOKEN",
                        details={"invalid_token": str(raw_val)},
                    )
                cleaned_wd.append(tok)
            work["wd"] = pd.Series(cleaned_wd, index=work.index, dtype=object)

        pre_df = work.loc[pre_boundary_mask]
        indexed_work = work.set_index("_ts")
        window_df = indexed_work.reindex(window_grid).copy()

        # Ghi nhận chuỗi PM2.5 thô trên lưới 96 giờ TRƯỚC khi điền khuyết
        raw_pm25_series = pd.to_numeric(window_df["pm2.5"], errors="coerce")
        history_pm25_raw: List[Optional[float]] = []
        history_pm25_is_observed: List[bool] = []
        for val in raw_pm25_series.tolist():
            if pd.notna(val) and math.isfinite(float(val)):
                history_pm25_raw.append(round(float(val), 4))
                history_pm25_is_observed.append(True)
            else:
                history_pm25_raw.append(None)
                history_pm25_is_observed.append(False)

        # BƯỚC 3A: Mồi biên trái (t₀ - 95h) từ giá trị hữu hạn gần nhất <= t₀ - 96h (pre-slice carry-over)
        if not pre_df.empty:
            for col in active_continuous_cols:
                first_val = window_df[col].iloc[0]
                if pd.isna(first_val) or not math.isfinite(float(first_val)):
                    pre_col = pd.to_numeric(pre_df[col], errors="coerce")
                    valid_pre = pre_col[np.isfinite(pre_col)]
                    if not valid_pre.empty:
                        window_df.iloc[0, window_df.columns.get_loc(col)] = float(
                            valid_pre.iloc[-1]
                        )

            if is_multivariate and pd.isna(window_df["wd"].iloc[0]):
                valid_pre_wd = pre_df["wd"].dropna()
                if not valid_pre_wd.empty:
                    window_df.iloc[0, window_df.columns.get_loc("wd")] = str(
                        valid_pre_wd.iloc[-1]
                    )

        # Giải phóng ngay toàn bộ bảng lịch sử dài sau khi đã trích đúng cửa sổ 96h và giá trị mồi biên
        del pre_df, indexed_work, work

        # BƯỚC 3B: Điền khuyết nhân quả ffill() và fallback về WP01 train median / mode cho các ô đầu chuỗi
        for col in active_continuous_cols:
            fill_val = self._resolve_continuous_fill_value(station_clean, col)
            window_df[col] = (
                pd.to_numeric(window_df[col], errors="coerce").ffill().fillna(fill_val)
            )

        if is_multivariate:
            wd_fill = self._resolve_station_wd_mode(station_clean)
            window_df["wd"] = (
                window_df["wd"]
                .ffill()
                .fillna(wd_fill)
                .astype(str)
                .str.strip()
                .str.upper()
            )

        # Chuẩn bị danh sách mốc thời gian và chuỗi PM2.5 sau điền khuyết
        history_timestamps = [ts.isoformat() for ts in window_grid]
        imputed_pm25_arr = window_df["pm2.5"].to_numpy(dtype=np.float64)
        if not bool(np.isfinite(imputed_pm25_arr).all()):
            raise PreprocessingContractError(
                message="Chuỗi PM2.5 sau khi điền khuyết vẫn chứa giá trị không hữu hạn (NaN/Inf).",
                error_code="NON_FINITE_IMPUTED_PM25",
            )

        history_pm25_imputed = [round(float(v), 4) for v in imputed_pm25_arr.tolist()]
        history_points: List[GroundTruthPoint] = []
        for idx, ts_iso in enumerate(history_timestamps):
            pm_val = history_pm25_imputed[idx]
            history_points.append(
                GroundTruthPoint(
                    timestamp_iso=ts_iso,
                    pm25_ugm3=pm_val,
                    is_observed=history_pm25_is_observed[idx],
                    severity_band=ObservatoryConfig.classify_pm25_severity_band(pm_val),
                )
            )

        meteorology_at_origin = self._build_meteorology_at_origin(
            last_row=window_df.iloc[-1],
            is_multivariate=is_multivariate,
        )

        # BƯỚC 3C: Mã hóa đặc trưng và biến đổi qua bộ đôi scaler s1 -> s2 (hoặc s2_uni)
        if is_multivariate:
            hours = window_df.index.hour.to_numpy(dtype=np.float64)
            months = window_df.index.month.to_numpy(dtype=np.float64)
            window_df["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
            window_df["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
            window_df["month_sin"] = np.sin(2.0 * np.pi * months / 12.0)
            window_df["month_cos"] = np.cos(2.0 * np.pi * months / 12.0)

            wd_series = window_df["wd"].astype(str).str.strip().str.upper()
            for direction in ObservatoryConfig.WIND_DIRECTIONS:
                window_df[f"wd_{direction}"] = (wd_series == direction).astype(np.float64)

            s1_cols = list(self.scalers.s1_features)
            s1_input_df = window_df[s1_cols].astype(np.float64)
            if not bool(np.isfinite(s1_input_df.to_numpy(dtype=np.float64)).all()):
                raise PreprocessingContractError(
                    message="Ma trận 30 đặc trưng ngoại sinh trước bước s1 chứa giá trị không hữu hạn.",
                    error_code="NON_FINITE_S1_INPUT",
                )

            s1_scaled_arr = self.scalers.s1.transform(s1_input_df)
            s1_df = pd.DataFrame(s1_scaled_arr, index=window_df.index, columns=s1_cols)
            s1_df["pm2.5"] = window_df["pm2.5"].astype(np.float64)

            s2_scaled_2d = self.scalers.transform_s1_df_to_s2_array(s1_df)
            tensor = np.asarray(s2_scaled_2d, dtype=np.float32).reshape(
                1, self.lookback_hours, len(self.scalers.s2_features)
            )
            effective_horizon = int(readiness.effective_horizon)
            final_mode: Literal["multivariate", "univariate_fallback"] = "multivariate"
        else:
            uni_cols = list(self.scalers.s2_uni_features)
            uni_input_df = pd.DataFrame(
                {"pm2.5": window_df["pm2.5"].astype(np.float64)},
                index=window_df.index,
            )[uni_cols]
            uni_scaled_2d = self.scalers.s2_uni.transform(uni_input_df)
            tensor = np.asarray(uni_scaled_2d, dtype=np.float32).reshape(
                1, self.lookback_hours, 1
            )
            effective_horizon = 24
            final_mode = "univariate_fallback"

        if not bool(np.isfinite(tensor).all()):
            raise PreprocessingContractError(
                message="Tensor đầu vào sau chuẩn hóa s2/s2_uni chứa giá trị không hữu hạn (NaN/Inf).",
                error_code="NON_FINITE_PREPROCESSED_TENSOR",
                details={
                    "shape": list(tensor.shape),
                    "feature_mode": final_mode,
                },
            )

        return PreparedInferenceWindow(
            station=station_clean,
            origin_iso=origin_iso_norm,
            tensor=tensor,
            history_timestamps=history_timestamps,
            history_pm25_raw=history_pm25_raw,
            history_pm25_imputed=history_pm25_imputed,
            history_pm25_is_observed=history_pm25_is_observed,
            history=history_points,
            meteorology_at_origin=meteorology_at_origin,
            feature_mode=final_mode,
            effective_horizon=effective_horizon,
            preprocessing_version=PREPROCESSING_VERSION,
        )

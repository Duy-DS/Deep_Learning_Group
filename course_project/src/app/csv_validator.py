"""
Mô-đun kiểm tra và xác thực tệp CSV chuỗi thời gian PM2.5 (Mode A — Khám phá dữ liệu).

Nguyên tắc an toàn và chống rò rỉ dữ liệu:
- Chỉ đọc và kiểm tra tính hợp lệ của CSV đầu vào; tuyệt đối không fit StandardScaler,
  không sửa đổi dữ liệu gốc trong data/raw/, không tự nội suy xuyên tương lai.
- Mọi cửa sổ lịch sử được cắt nghiêm ngặt tại mốc t₀ (chỉ lấy dữ liệu <= t₀).
- Ghi nhận rõ ánh xạ tên cột gốc (ví dụ PM2.5, PRES, DEWP, wd) và trạng thái múi giờ.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.app.config import AppConstants


class ValidationReport(BaseModel):
    """Hợp đồng kết quả xác thực tệp CSV đầu vào cho bảng điều khiển."""

    is_valid: bool = Field(description="Tệp CSV có đạt tối thiểu yêu cầu khám phá dữ liệu hay không.")
    source_name: str = Field(description="Tên tệp hoặc nguồn dữ liệu.")
    encoding_used: str = Field(default="", description="Bảng mã đã dùng để đọc CSV.")
    row_count: int = Field(default=0, ge=0, description="Tổng số dòng sau đọc.")
    stations: List[str] = Field(default_factory=list, description="Danh sách trạm phát hiện được.")
    start_time: Optional[str] = Field(default=None, description="Mốc thời gian sớm nhất.")
    end_time: Optional[str] = Field(default=None, description="Mốc thời gian muộn nhất.")
    duplicate_count: int = Field(default=0, ge=0, description="Số bản ghi trùng cặp (trạm, thời điểm).")
    invalid_timestamp_count: int = Field(default=0, ge=0, description="Số dòng có mốc thời gian không hợp lệ.")
    hourly_gap_count: int = Field(default=0, ge=0, description="Số khoảng hở lớn hơn 1 giờ giữa các bản ghi liên tiếp.")
    missing_rates: Dict[str, float] = Field(
        default_factory=dict,
        description="Tỷ lệ giá trị thiếu (0.0 - 1.0) theo từng cột gốc.",
    )
    column_mapping: Dict[str, str] = Field(
        default_factory=dict,
        description="Ánh xạ minh bạch từ tên cột gốc trong CSV sang tên chuẩn hóa nội bộ.",
    )
    timezone_note: str = Field(
        default="Múi giờ nguồn chưa xác nhận trong tệp CSV (giữ nguyên mốc giờ gốc).",
        description="Ghi chú múi giờ theo metadata.",
    )
    errors: List[str] = Field(default_factory=list, description="Danh sách lỗi chặn xử lý kèm hướng khắc phục.")
    warnings: List[str] = Field(default_factory=list, description="Cảnh báo chất lượng dữ liệu.")


class HistoryWindowSlice(BaseModel):
    """Cửa sổ lịch sử 96 giờ được cắt nghiêm ngặt tại <= t₀ để hiển thị Mode A."""

    station: str
    origin_iso: str
    timestamps: List[str]
    pm25_values: List[Optional[float]]
    quality_flags: List[str]
    observed_count: int
    missing_count: int
    last_observed_pm25: Optional[float]
    preview_rows: List[Dict[str, object]]


class PRSAValidator:
    """Bộ kiểm tra tính hợp lệ, chất lượng và cửa sổ lịch sử 96h cho dữ liệu PM2.5 PRSA."""

    # Ánh xạ bảo toàn tên cột thô phổ biến của UCI PRSA sang khóa nội bộ
    CANONICAL_ALIASES: Dict[str, str] = {
        "pm2.5": "pm2.5",
        "pm10": "pm10",
        "so2": "so2",
        "no2": "no2",
        "co": "co",
        "o3": "o3",
        "temp": "temp",
        "pres": "pres",
        "pre": "pres",
        "dewp": "dewp",
        "dew": "dewp",
        "rain": "rain",
        "wd": "wd",
        "cbwd": "cbwd",
        "wspm": "wspm",
        "cws": "wspm",
        "station": "station",
        "year": "year",
        "month": "month",
        "day": "day",
        "hour": "hour",
        "datetime": "datetime",
        "no": "no",
    }

    ENCODINGS: Tuple[str, ...] = ("utf-8-sig", "utf-8", "latin-1")

    def __init__(self, lookback: int = AppConstants.LOOKBACK_HOURS) -> None:
        """
        Khởi tạo bộ xác thực CSV với độ dài cửa sổ quá khứ quy định.

        Tham số:
            lookback (int): Số bước thời gian quá khứ tối thiểu (mặc định 96 giờ).
        """
        if lookback <= 0:
            raise ValueError("lookback phải là số nguyên dương.")
        self.lookback = lookback
        self._clean_df: Optional[pd.DataFrame] = None
        self._report: Optional[ValidationReport] = None

    @property
    def report(self) -> Optional[ValidationReport]:
        """Trả về báo cáo xác thực của lần đọc gần nhất."""
        return self._report

    @staticmethod
    def _decode_csv_bytes(raw_bytes: bytes) -> Tuple[Optional[pd.DataFrame], str, Optional[str]]:
        """Thử giải mã byte CSV qua các bảng mã phổ biến, trả về DataFrame hoặc thông báo lỗi."""
        if not raw_bytes:
            return None, "", "Tệp CSV rỗng (0 byte). Vui lòng chọn tệp dữ liệu PM2.5 hợp lệ."

        last_err = ""
        for enc in PRSAValidator.ENCODINGS:
            try:
                text_stream = io.StringIO(raw_bytes.decode(enc))
                df = pd.read_csv(text_stream)
                return df, enc, None
            except UnicodeDecodeError as exc:
                last_err = f"Lỗi bảng mã {enc}: {exc}"
            except pd.errors.EmptyDataError:
                return None, enc, "Tệp CSV không có dòng dữ liệu hoặc thiếu header."
            except pd.errors.ParserError as exc:
                return None, enc, f"Cấu trúc CSV không hợp lệ ({exc}). Kiểm tra dấu phân cách phẩy (',')."
        return None, "", f"Không đọc được bảng mã tệp CSV ({last_err}). Hãy lưu tệp ở định dạng UTF-8."

    def validate_path(self, csv_path: Path) -> ValidationReport:
        """
        Đọc và xác thực tệp CSV từ đường dẫn đĩa ở chế độ chỉ đọc.

        Tham số:
            csv_path (Path): Đường dẫn tới tệp CSV cần kiểm tra.

        Trả về:
            ValidationReport: Báo cáo đầy đủ trạng thái hợp lệ, lỗi và thống kê thiếu dữ liệu.
        """
        path = Path(csv_path)
        if not path.exists() or not path.is_file():
            report = ValidationReport(
                is_valid=False,
                source_name=path.name,
                errors=[f"Không tìm thấy tệp dữ liệu tại '{path}'."],
            )
            self._report = report
            self._clean_df = None
            return report

        return self.validate_bytes(path.read_bytes(), source_name=path.name)

    def validate_bytes(self, raw_bytes: bytes, source_name: str) -> ValidationReport:
        """
        Xác thực nội dung CSV từ luồng byte tải lên hoặc đọc từ tệp.

        Tham số:
            raw_bytes (bytes): Nội dung nhị phân của tệp CSV.
            source_name (str): Tên hiển thị của tệp nguồn.

        Trả về:
            ValidationReport: Kết quả kiểm tra schema, thời gian, trạm và missingness.
        """
        df_raw, enc, decode_err = self._decode_csv_bytes(raw_bytes)
        if decode_err is not None or df_raw is None:
            report = ValidationReport(
                is_valid=False,
                source_name=source_name,
                encoding_used=enc,
                errors=[decode_err or "Không thể đọc tệp CSV."],
            )
            self._report = report
            self._clean_df = None
            return report

        if df_raw.empty:
            report = ValidationReport(
                is_valid=False,
                source_name=source_name,
                encoding_used=enc,
                errors=["Tệp CSV chỉ có dòng tiêu đề, chưa có bản ghi dữ liệu nào."],
            )
            self._report = report
            self._clean_df = None
            return report

        # Ghi nhận ánh xạ cột gốc -> tên chuẩn hóa nội bộ mà không bỏ qua việc kiểm tra trùng tên
        raw_columns = [str(col).strip() for col in df_raw.columns]
        df_raw.columns = raw_columns
        column_mapping: Dict[str, str] = {}
        normalized_lookup: Dict[str, str] = {}
        duplicate_mapped_cols: List[str] = []

        for orig in raw_columns:
            low = orig.lower()
            canonical = self.CANONICAL_ALIASES.get(low, low)
            column_mapping[orig] = canonical
            if canonical in normalized_lookup:
                duplicate_mapped_cols.append(f"{orig} -> {canonical}")
            else:
                normalized_lookup[canonical] = orig

        errors: List[str] = []
        warnings: List[str] = []

        if duplicate_mapped_cols:
            errors.append(
                "Phát hiện các cột trùng tên sau chuẩn hóa: "
                + ", ".join(duplicate_mapped_cols)
                + ". Vui lòng xóa cột trùng lặp trước khi tải lên."
            )

        # Kiểm tra cột mục tiêu PM2.5
        if "pm2.5" not in normalized_lookup:
            errors.append(
                "Thiếu cột nồng độ mục tiêu 'PM2.5' (hoặc 'pm2.5'). "
                "Kiểm tra lại header tệp CSV theo chuẩn PRSA."
            )

        # Kiểm tra cột thời gian: ưu tiên 'datetime' hoặc bộ 4 cột 'year, month, day, hour'
        has_datetime = "datetime" in normalized_lookup
        has_ymdh = all(col in normalized_lookup for col in ("year", "month", "day", "hour"))
        if not has_datetime and not has_ymdh:
            errors.append(
                "Thiếu thông tin thời gian: cần có cột 'datetime' hoặc đủ 4 cột 'year', 'month', 'day', 'hour'."
            )

        if errors:
            report = ValidationReport(
                is_valid=False,
                source_name=source_name,
                encoding_used=enc,
                row_count=int(len(df_raw)),
                column_mapping=column_mapping,
                errors=errors,
            )
            self._report = report
            self._clean_df = None
            return report

        # Tạo bản sao làm việc chuẩn hóa cột nội bộ
        work_df = df_raw.rename(columns=column_mapping).copy()

        # Phân tích timestamp không làm sai lệch dữ liệu gốc
        if has_datetime:
            parsed_dt = pd.to_datetime(work_df["datetime"], errors="coerce")
        else:
            time_frame = work_df[["year", "month", "day", "hour"]].apply(
                pd.to_numeric, errors="coerce"
            )
            parsed_dt = pd.to_datetime(time_frame, errors="coerce")

        invalid_ts_count = int(parsed_dt.isna().sum())
        if invalid_ts_count == len(work_df):
            report = ValidationReport(
                is_valid=False,
                source_name=source_name,
                encoding_used=enc,
                row_count=int(len(work_df)),
                invalid_timestamp_count=invalid_ts_count,
                column_mapping=column_mapping,
                errors=["Toàn bộ giá trị thời gian không thể phân tích thành datetime hợp lệ."],
            )
            self._report = report
            self._clean_df = None
            return report

        if invalid_ts_count > 0:
            warnings.append(
                f"Có {invalid_ts_count} dòng bị lỗi định dạng timestamp đã bị loại khỏi chuỗi thời gian."
            )

        work_df["_dt"] = parsed_dt
        work_df = work_df.dropna(subset=["_dt"]).copy()

        # Xử lý cột trạm: nếu thiếu cột 'station', suy từ tên tệp (và cảnh báo rõ)
        if "station" not in work_df.columns:
            inferred_station = (
                Path(source_name).stem.replace("PRSA_Data_", "").split("_")[0]
                or "Trạm_chưa_đặt_tên"
            )
            work_df["station"] = inferred_station
            warnings.append(
                f"Tệp không có cột 'station'; tạm gán tên trạm từ tên tệp: '{inferred_station}'."
            )
        else:
            work_df["station"] = work_df["station"].fillna("Chưa_xác_định").astype(str).str.strip()

        # Chuyển đổi cột số liên tục mà không tự nội suy hoặc điền giá trị giả
        numeric_targets = [
            col for col in ("pm2.5", "pm10", "so2", "no2", "co", "o3", "temp", "pres", "dewp", "rain", "wspm")
            if col in work_df.columns
        ]
        for col in numeric_targets:
            work_df[col] = pd.to_numeric(work_df[col], errors="coerce")

        # Cảnh báo nếu phát hiện PM2.5 âm (bất thường vật lý)
        neg_pm25 = int((work_df["pm2.5"] < 0).sum())
        if neg_pm25 > 0:
            warnings.append(
                f"Phát hiện {neg_pm25} bản ghi có giá trị PM2.5 âm (< 0 µg/m³). Giá trị được giữ nguyên để kiểm tra."
            )

        # Kiểm tra trùng lặp (station, _dt) trước khi sắp xếp tăng dần
        dup_mask = work_df.duplicated(subset=["station", "_dt"], keep="first")
        duplicate_count = int(dup_mask.sum())
        if duplicate_count > 0:
            warnings.append(
                f"Phát hiện {duplicate_count} bản ghi trùng (trạm, mốc giờ); chỉ giữ bản ghi xuất hiện đầu tiên khi hiển thị."
            )
            work_df = work_df.loc[~dup_mask].copy()

        work_df = work_df.sort_values(["station", "_dt"]).reset_index(drop=True)

        # Kiểm tra trộn nhiều trạm trong một file và cảnh báo rõ
        stations = sorted(work_df["station"].unique().tolist())
        if len(stations) > 1:
            warnings.append(
                f"Tệp chứa {len(stations)} trạm ({', '.join(stations)}). "
                "Mỗi cửa sổ chỉ lấy dữ liệu của đúng một trạm được chọn."
            )

        # Kiểm tra chênh lệch cột hướng gió (wd vs cbwd) để minh bạch với WP01
        if "wd" in work_df.columns and "cbwd" not in work_df.columns:
            warnings.append(
                "Cột hướng gió trong tệp là 'wd' (16 hướng PRSA). Cần khớp mapping với WP01/WP03 trước khi chạy mô hình thật."
            )

        # Đếm số khoảng hở thời gian > 1 giờ trên từng trạm
        hourly_gap_count = 0
        for _, grp in work_df.groupby("station", sort=False):
            diffs = grp["_dt"].diff().dropna()
            hourly_gap_count += int((diffs > pd.Timedelta(hours=1)).sum())
        if hourly_gap_count > 0:
            warnings.append(
                f"Phát hiện {hourly_gap_count} khoảng hở > 1 giờ giữa các bản ghi liên tiếp; biểu đồ sẽ ngắt nét tại khoảng thiếu."
            )

        # Kiểm tra tối thiểu 96 điểm dữ liệu tại ít nhất một trạm
        station_counts = work_df.groupby("station").size()
        if int(station_counts.max()) < self.lookback:
            errors.append(
                f"Không có trạm nào đủ tối thiểu {self.lookback} bản ghi giờ để dựng cửa sổ quan sát (tối đa hiện có: {int(station_counts.max())})."
            )

        # Tính tỷ lệ missing theo tên cột gốc (dễ đối chiếu cho người dùng)
        missing_rates = {
            orig: round(float(df_raw[orig].isna().mean()), 4)
            for orig in raw_columns
        }

        is_valid = len(errors) == 0
        start_iso = work_df["_dt"].min().strftime("%Y-%m-%d %H:%M")
        end_iso = work_df["_dt"].max().strftime("%Y-%m-%d %H:%M")

        report = ValidationReport(
            is_valid=is_valid,
            source_name=source_name,
            encoding_used=enc,
            row_count=int(len(work_df)),
            stations=stations,
            start_time=start_iso,
            end_time=end_iso,
            duplicate_count=duplicate_count,
            invalid_timestamp_count=invalid_ts_count,
            hourly_gap_count=hourly_gap_count,
            missing_rates=missing_rates,
            column_mapping=column_mapping,
            errors=errors,
            warnings=warnings,
        )
        self._report = report
        self._clean_df = work_df if is_valid else None
        return report

    def get_valid_origins(
        self, station: str, max_items: int = 200
    ) -> List[str]:
        """
        Trả về danh sách các mốc t₀ hợp lệ (đủ ít nhất 96 giờ lịch sử trước đó và t₀ có giá trị PM2.5).

        Tham số:
            station (str): Tên trạm quan trắc cần lọc.
            max_items (int): Số mốc t₀ tối đa trả về cho dropdown (lấy mẫu đều nếu quá dài).

        Trả về:
            List[str]: Danh sách chuỗi thời gian chuẩn 'YYYY-MM-DD HH:MM'.
        """
        if self._clean_df is None:
            return []

        st_df = self._clean_df[self._clean_df["station"] == station].reset_index(drop=True)
        if len(st_df) < self.lookback:
            return []

        # Chỉ chọn các mốc t₀ bắt đầu từ vị trí (lookback - 1) trở đi và có giá trị PM2.5 tại t₀
        candidates = st_df.iloc[self.lookback - 1 :]
        candidates = candidates[candidates["pm2.5"].notna()]
        if candidates.empty:
            return []

        dt_strings = candidates["_dt"].dt.strftime("%Y-%m-%d %H:%M").tolist()
        if len(dt_strings) <= max_items:
            return dt_strings

        # Lấy mẫu đều từ chuỗi hợp lệ nhưng luôn bao gồm mốc sớm nhất hợp lệ và mốc cuối cùng
        indices = np.linspace(0, len(dt_strings) - 1, num=max_items, dtype=int)
        unique_indices = sorted(set(indices.tolist()))
        return [dt_strings[idx] for idx in unique_indices]

    def extract_history_window(
        self, station: str, origin_iso: str
    ) -> HistoryWindowSlice:
        """
        Cắt cửa sổ lịch sử 96 giờ (t₀ - 95h .. t₀) nghiêm ngặt tại <= t₀.

        Không bao giờ đọc các dòng có timestamp > t₀ và không tự nội suy giá trị thiếu.

        Tham số:
            station (str): Tên trạm quan trắc.
            origin_iso (str): Mốc t₀ dạng 'YYYY-MM-DD HH:MM'.

        Trả về:
            HistoryWindowSlice: Dữ liệu chuỗi thời gian 96 giờ kèm cờ chất lượng từng giờ.
        """
        if self._clean_df is None:
            raise RuntimeError("Chưa có dữ liệu CSV hợp lệ để trích xuất cửa sổ.")

        origin_ts = pd.Timestamp(origin_iso)
        st_df = self._clean_df[
            (self._clean_df["station"] == station)
            & (self._clean_df["_dt"] <= origin_ts)
        ].copy()

        if st_df.empty:
            raise ValueError(f"Không có dữ liệu <= {origin_iso} cho trạm '{station}'.")

        # Dựng lưới thời gian liên tục đúng 96 giờ: [t₀ - 95h .. t₀]
        expected_grid = pd.date_range(
            end=origin_ts, periods=self.lookback, freq="1h"
        )
        indexed = st_df.set_index("_dt")
        aligned = indexed.reindex(expected_grid)

        timestamps = [ts.strftime("%Y-%m-%d %H:%M") for ts in expected_grid]
        pm25_series = aligned["pm2.5"]
        pm25_values: List[Optional[float]] = [
            None if pd.isna(val) else round(float(val), 2)
            for val in pm25_series.tolist()
        ]
        quality_flags: List[str] = [
            "Thiếu dữ liệu" if val is None else "Quan trắc"
            for val in pm25_values
        ]

        observed_count = sum(1 for val in pm25_values if val is not None)
        missing_count = self.lookback - observed_count
        last_val = pm25_values[-1]

        # Chuẩn bị bảng preview tối đa 24 dòng cuối quanh t₀ cho Tab 04 (Dữ liệu)
        preview_cols = [
            col
            for col in ("pm2.5", "pm10", "temp", "pres", "dewp", "wspm", "wd")
            if col in aligned.columns
        ]
        preview_rows: List[Dict[str, object]] = []
        tail_idx = range(max(0, self.lookback - 24), self.lookback)
        for pos in tail_idx:
            row_dict: Dict[str, object] = {
                "Thời điểm": timestamps[pos],
                "Trạm": station,
                "Trạng thái": quality_flags[pos],
            }
            for col in preview_cols:
                raw_val = aligned.iloc[pos][col]
                if pd.isna(raw_val):
                    row_dict[col.upper() if col != "wd" else "wd"] = "Thiếu"
                elif isinstance(raw_val, (int, float, np.floating, np.integer)):
                    row_dict[col.upper()] = round(float(raw_val), 2)
                else:
                    row_dict[col] = str(raw_val)
            preview_rows.append(row_dict)

        return HistoryWindowSlice(
            station=station,
            origin_iso=origin_iso,
            timestamps=timestamps,
            pm25_values=pm25_values,
            quality_flags=quality_flags,
            observed_count=observed_count,
            missing_count=missing_count,
            last_observed_pm25=last_val,
            preview_rows=preview_rows,
        )

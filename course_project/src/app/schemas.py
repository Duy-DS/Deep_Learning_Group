"""
Hợp đồng dữ liệu Pydantic v2 cho REST API của hệ thống Beijing PM2.5 Atmospheric Observatory.

Mô-đun này định nghĩa 24 lớp schema cốt lõi đảm bảo tính trung thực khoa học:
- Phân tách rõ capabilities theo từng tài nguyên (Cấp 0 / Cấp 1 ONNX / Cấp 2 PyTorch).
- Thống nhất cờ `observed_mask_available` và nguyên nhân `kpi_unavailable_reason`.
- Tách biệt kiểm toán CSV (`audit_valid`) với cổng sẵn sàng suy luận (`inference_ready`).
- Ghi nhận đầy đủ provenance lưu trữ WP04 và provenance bản tái lập tương tác XAI.
- Ghi nhận metadata đơn vị và số lượng seed ở cấp từng series cho Model Arena.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CapabilitiesSchema(BaseModel):
    """Bảng 8 cờ năng lực hệ thống tại thời điểm khởi chạy dựa trên tài nguyên hiện có."""

    model_config = ConfigDict(extra="forbid")

    map_replay: bool = Field(
        description="Khả năng phát lại bản đồ khí quyển 12 trạm từ telemetry tập test."
    )
    live_inference: bool = Field(
        description="Khả năng suy luận thời gian thực bằng ONNX Runtime hoặc PyTorch."
    )
    observed_gt_kpi: bool = Field(
        description="Khả năng tính MAE/RMSE trên các giờ có mặt nạ quan trắc thật pm25_is_observed."
    )
    xai_archived_summary: bool = Field(
        description="Khả năng phục vụ báo cáo XAI lưu trữ WP04, bảng RQ3 và 10 hình PNG gốc."
    )
    xai_interactive_matrix: bool = Field(
        description="Khả năng phục vụ ma trận heatmap IG tương tác đã tái lập."
    )
    arena_metrics: bool = Field(
        description="Khả năng phục vụ 5 nhóm bảng chỉ số thực nghiệm Model Arena."
    )
    csv_audit: bool = Field(
        description="Khả năng kiểm toán cấu trúc và chất lượng tệp CSV tải lên."
    )
    csv_sample_available: bool = Field(
        description="Khả năng chạy thử với tệp CSV mẫu PRSA chỉ đọc có sẵn trên máy chủ."
    )


class HealthResponse(BaseModel):
    """Phản hồi kiểm tra sức khỏe và năng lực của dịch vụ tại GET /api/health."""

    status: str = Field(default="ok", description="Trạng thái hoạt động của tiến trình API.")
    engine: str = Field(
        default="none",
        description="Engine suy luận đang kích hoạt ('onnx', 'pytorch', hoặc 'none').",
    )
    tier: str = Field(
        default="tier_0_zero_mount",
        description="Cấp vận hành hiện tại của container hoặc máy chủ.",
    )
    manifest_verified: bool = Field(
        default=False,
        description="Cờ xác nhận manifest ONNX và mã băm SHA-256 hợp lệ.",
    )
    capabilities: CapabilitiesSchema = Field(
        description="Chi tiết 8 cờ năng lực theo tài nguyên thực tế."
    )
    missing_assets: List[str] = Field(
        default_factory=list,
        description="Danh sách các tài nguyên hoặc thư mục còn thiếu.",
    )
    servable_models_count: int = Field(
        default=0,
        ge=0,
        description="Tổng số khóa mô hình vượt qua cổng phát hành và được phép phục vụ.",
    )
    informer_release_blocked: Optional[bool] = Field(
        default=None,
        description="Cờ báo hiệu khối 17 mô hình Informer có bị chặn fail-closed hay không.",
    )
    selected_informer_adapter: Optional[str] = Field(
        default=None,
        description="Tên adapter tất định đã được chọn cho khối Informer (nếu không bị chặn).",
    )


class StationMetadata(BaseModel):
    """Thông tin định danh, tọa độ WGS84 và hồ sơ truy vết nguồn của một trạm PRSA."""

    station_id: str = Field(description="Mã tên trạm chuẩn theo configs/default.yaml.")
    lat: float = Field(description="Vĩ độ WGS84 (Bắc Kinh: 39.4°N - 41.1°N).")
    lon: float = Field(description="Kinh độ WGS84 (Bắc Kinh: 115.4°E - 117.5°E).")
    crs: Literal["EPSG:4326"] = Field(
        default="EPSG:4326",
        description="Hệ quy chiếu tọa độ địa lý chuẩn WGS84.",
    )
    zone: str = Field(description="Phân vùng địa lý / quận tại Bắc Kinh.")
    verification_status: Literal["verified", "unverified_approximate"] = Field(
        description="Trạng thái xác minh bản ghi tọa độ sơ cấp."
    )
    source_name: str = Field(description="Tên tài liệu hoặc nguồn dữ liệu tham chiếu tọa độ.")
    source_record_id: str = Field(description="Mã bản ghi định danh trạm trong nguồn tham chiếu.")
    verified_date: Optional[str] = Field(
        default=None,
        description="Ngày xác minh bản ghi sơ cấp (YYYY-MM-DD) hoặc null nếu chưa xác minh sơ cấp.",
    )

    @model_validator(mode="after")
    def _validate_beijing_bounds_and_provenance(self) -> "StationMetadata":
        """Kiểm tra chặt chẽ khung tọa độ Bắc Kinh và tính trung thực của trường truy vết."""
        if not self.station_id or not self.station_id.strip():
            raise ValueError("station_id không được để trống.")
        if not (39.4 <= self.lat <= 41.1):
            raise ValueError(f"Vĩ độ {self.lat} nằm ngoài khung Bắc Kinh [39.4, 41.1].")
        if not (115.4 <= self.lon <= 117.5):
            raise ValueError(f"Kinh độ {self.lon} nằm ngoài khung Bắc Kinh [115.4, 117.5].")
        if not self.zone or not self.zone.strip():
            raise ValueError("zone không được để trống.")
        if not self.source_name or not self.source_name.strip():
            raise ValueError("source_name không được để trống.")
        if not self.source_record_id or not self.source_record_id.strip():
            raise ValueError("source_record_id không được để trống.")
        if self.verification_status == "unverified_approximate" and self.verified_date is not None:
            raise ValueError(
                "Trạm ở trạng thái 'unverified_approximate' bắt buộc có verified_date = null."
            )
        if self.verification_status == "verified" and (
            self.verified_date is None or not self.verified_date.strip()
        ):
            raise ValueError("Trạm ở trạng thái 'verified' bắt buộc phải có verified_date hợp lệ.")
        return self


class StationTestStats(BaseModel):
    """Thống kê tóm tắt trên phân vùng tập test của một trạm quan trắc."""

    total_hours: int = Field(ge=0, description="Tổng số khung giờ trong phân vùng test của trạm.")
    observed_pm25_hours: int = Field(
        ge=0, description="Số giờ có quan trắc PM2.5 thô thực sự (không phải điền khuyết)."
    )
    observed_pm25_rate: float = Field(
        ge=0.0, le=1.0, description="Tỷ lệ giờ có quan trắc PM2.5 thực sự trên tập test."
    )
    mean_pm25_ugm3: Optional[float] = Field(
        default=None, description="Nồng độ PM2.5 trung bình (µg/m³) trên các giờ quan trắc thật."
    )
    max_pm25_ugm3: Optional[float] = Field(
        default=None, description="Đỉnh nồng độ PM2.5 cực đại (µg/m³) trên tập test."
    )
    smog_spike_hours: int = Field(
        default=0, ge=0, description="Số giờ có PM2.5 >= 150 µg/m³ trên tập test."
    )
    test_start_iso: Optional[str] = Field(
        default=None, description="Mốc thời gian bắt đầu tập test (Asia/Shanghai)."
    )
    test_end_iso: Optional[str] = Field(
        default=None, description="Mốc thời gian kết thúc tập test (Asia/Shanghai)."
    )


class StationInfoResponse(BaseModel):
    """Thông tin trả về cho từng trạm tại GET /api/stations (kèm test_stats nếu có)."""

    station_id: str
    lat: float
    lon: float
    crs: str = "EPSG:4326"
    zone: str
    verification_status: Literal["verified", "unverified_approximate"]
    source_name: str
    source_record_id: str
    verified_date: Optional[str] = None
    test_stats: Optional[StationTestStats] = Field(
        default=None,
        description="Thống kê tập test; bằng null khi chạy ở Cấp 0 không có telemetry_test.parquet.",
    )


class SmogEpisodeSummary(BaseModel):
    """Thông tin tóm tắt của một đợt ô nhiễm Smog Spike dùng cho thanh phát lại (Replay)."""

    episode_id: str = Field(description="Mã định danh đợt ô nhiễm (ví dụ: ep01).")
    title: str = Field(description="Tiêu đề hiển thị ngắn gọn của đợt ô nhiễm.")
    peak_iso: str = Field(description="Mốc thời gian đạt đỉnh t_peak (ISO +08:00).")
    start_iso: str = Field(description="Mốc bắt đầu replay t_peak - 48h (ISO +08:00).")
    end_iso: str = Field(description="Mốc kết thúc replay t_peak + 24h (ISO +08:00).")
    frame_count: int = Field(
        default=73,
        ge=1,
        description="Tổng số khung giờ liên tiếp trong cửa sổ replay (chuẩn 73 giờ).",
    )
    regional_mean_pm25: float = Field(
        description="Nồng độ PM2.5 trung bình toàn vùng (µg/m³) tại mốc đỉnh t_peak."
    )
    max_station_id: str = Field(description="Trạm có nồng độ PM2.5 cao nhất tại t_peak.")
    max_station_pm25: float = Field(description="Nồng độ PM2.5 cao nhất (µg/m³) tại t_peak.")
    observed_station_count_at_peak: int = Field(
        ge=0, le=12, description="Số trạm có quan trắc PM2.5 thật tại mốc đỉnh (>= 9/12)."
    )
    dominant_wind_direction: Optional[str] = Field(
        default=None, description="Hướng gió chủ đạo tại thời điểm đạt đỉnh."
    )


class MapStationPoint(BaseModel):
    """Trạng thái khí tượng và bụi mịn của một trạm tại một khung giờ trên bản đồ."""

    station_id: str
    lat: float
    lon: float
    zone: str
    pm25_ugm3: Optional[float] = Field(
        default=None, description="Nồng độ PM2.5 vật lý (µg/m³) tại khung giờ này."
    )
    pm25_is_observed: Optional[bool] = Field(
        default=None,
        description="True nếu PM2.5 là quan trắc thô thật, False nếu đã điền khuyết, null nếu không rõ.",
    )
    pm25_severity_band: Optional[str] = Field(
        default=None, description="Nhãn mức độ nghiêm trọng theo thang nửa mở."
    )
    temp_c: Optional[float] = Field(default=None, description="Nhiệt độ không khí (°C).")
    dewp_c: Optional[float] = Field(default=None, description="Điểm sương (°C).")
    pres_hpa: Optional[float] = Field(default=None, description="Áp suất khí quyển (hPa).")
    rain_mm: Optional[float] = Field(default=None, description="Lượng mưa (mm).")
    wspm_ms: Optional[float] = Field(default=None, description="Tốc độ gió (m/s).")
    wd: Optional[str] = Field(default=None, description="Mã hướng gió 16 hướng la bàn.")
    wd_source_deg: Optional[float] = Field(
        default=None, description="Góc hướng nguồn gió thổi tới (độ, Bắc = 0°)."
    )
    wd_flow_deg: Optional[float] = Field(
        default=None, description="Góc hướng dòng chảy hạt gió di chuyển (độ, Bắc = 0°)."
    )
    wind_u: Optional[float] = Field(
        default=None, description="Thành phần vận tốc gió phương Đông - Tây u (m/s, +Đông)."
    )
    wind_v: Optional[float] = Field(
        default=None, description="Thành phần vận tốc gió phương Bắc - Nam v (m/s, +Bắc)."
    )


class MapFrameResponse(BaseModel):
    """Dữ liệu toàn cảnh 12 trạm tại một khung giờ đơn lẻ phục vụ bản đồ và trường gió."""

    timestamp_iso: str = Field(description="Mốc thời gian của khung hình (ISO +08:00).")
    observed_station_count: int = Field(
        ge=0, le=12, description="Số trạm có quan trắc PM2.5 thật tại khung giờ này."
    )
    regional_mean_pm25: Optional[float] = Field(
        default=None,
        description="Trung bình PM2.5 vùng trên các trạm quan trắc thật; null nếu 0/12 trạm quan trắc.",
    )
    regional_severity_band: Optional[str] = Field(
        default=None,
        description="Phân mức PM2.5 trung bình vùng; null nếu 0/12 trạm quan trắc.",
    )
    mean_wind_u: Optional[float] = Field(
        default=None, description="Thành phần gió u trung bình vùng (m/s)."
    )
    mean_wind_v: Optional[float] = Field(
        default=None, description="Thành phần gió v trung bình vùng (m/s)."
    )
    mean_wind_speed_ms: Optional[float] = Field(
        default=None, description="Độ lớn vận tốc gió vector trung bình vùng (m/s)."
    )
    mean_wind_flow_deg: Optional[float] = Field(
        default=None, description="Góc dòng chảy gió trung bình vùng (độ, 0°..360°)."
    )
    mean_wind: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Đối tượng tóm tắt gió trung bình vùng; bằng null khi 0/12 trạm có quan trắc.",
    )
    stations: List[MapStationPoint] = Field(
        default_factory=list, description="Danh sách 12 điểm trạm tại khung giờ này."
    )


class EpisodeFramesResponse(BaseModel):
    """Phản hồi toàn bộ 73 khung hình của một đợt Smog Spike tại GET /api/map/episode/{id}."""

    episode: SmogEpisodeSummary = Field(description="Metadata tóm tắt của đợt Smog Spike.")
    frames: List[MapFrameResponse] = Field(
        default_factory=list, description="Danh sách tuần tự các khung giờ trong đợt replay."
    )


class ForecastPoint(BaseModel):
    """Một điểm dự báo nồng độ PM2.5 theo giờ ở đơn vị vật lý µg/m³."""

    step: int = Field(ge=1, description="Bước dự báo tương lai (+1h .. +Hh).")
    timestamp_iso: str = Field(description="Mốc thời gian dự báo (ISO +08:00).")
    pm25_ugm3: float = Field(description="Giá trị PM2.5 dự báo (µg/m³, đã cắt ngưỡng không âm).")
    severity_band: str = Field(description="Mức phân loại nồng độ PM2.5 tương ứng.")


class GroundTruthPoint(BaseModel):
    """Một điểm dữ liệu lịch sử hoặc Ground Truth thực tế kèm cờ mặt nạ quan trắc."""

    timestamp_iso: str = Field(description="Mốc thời gian (ISO +08:00).")
    pm25_ugm3: Optional[float] = Field(
        default=None, description="Nồng độ PM2.5 vật lý (µg/m³)."
    )
    is_observed: Optional[bool] = Field(
        default=None,
        description="True nếu quan trắc thô thật, False nếu điền khuyết, null nếu thiếu nguồn mask.",
    )
    severity_band: Optional[str] = Field(
        default=None, description="Mức phân loại nồng độ PM2.5 tương ứng."
    )


class ModelForecastSeries(BaseModel):
    """Chuỗi kết quả dự báo của một kiến trúc mô hình kèm độ trễ và sai số đối chiếu."""

    model: str = Field(description="Tên kiến trúc mô hình ('patchtst', 'informer', 'dlinear', 'lstm').")
    model_key: str = Field(description="Khóa định danh canonical của checkpoint đã nạp.")
    serving_variant: str = Field(
        description="Nhãn biến thể phục vụ (ví dụ: Informer_DeterministicServing)."
    )
    latency_ms: float = Field(ge=0.0, description="Thời gian suy luận của riêng mô hình (ms).")
    points: List[ForecastPoint] = Field(
        default_factory=list, description="Danh sách H điểm dự báo tương lai."
    )
    mae: Optional[float] = Field(
        default=None,
        description="MAE (µg/m³) tính riêng trên các giờ có is_observed == True; null nếu không khả dụng.",
    )
    rmse: Optional[float] = Field(
        default=None,
        description="RMSE (µg/m³) tính riêng trên các giờ có is_observed == True; null nếu không khả dụng.",
    )
    peak_pm25_ugm3: Optional[float] = Field(
        default=None, description="Giá trị PM2.5 dự báo cao nhất trong cửa sổ H giờ."
    )
    peak_timestamp_iso: Optional[str] = Field(
        default=None, description="Thời điểm xuất hiện đỉnh dự báo trong cửa sổ H giờ."
    )
    smog_spike_hours: int = Field(
        default=0, ge=0, description="Số giờ dự báo có PM2.5 >= 150 µg/m³."
    )


class StationForecastRequest(BaseModel):
    """Yêu cầu dự báo đa mô hình trên dữ liệu trạm tại POST /api/forecast/station."""

    station: str = Field(description="Tên trạm quan trắc PRSA.")
    origin_iso: str = Field(description="Mốc phát dự báo t₀ (ISO +08:00 hoặc YYYY-MM-DD HH:MM).")
    horizon: Literal[24, 48, 96, 192] = Field(
        default=24, description="Tầm dự báo H ∈ {24, 48, 96, 192}."
    )
    models: List[str] = Field(
        default_factory=lambda: ["patchtst"],
        min_length=1,
        max_length=4,
        description="Danh sách 1..4 mô hình yêu cầu suy luận tuần tự.",
    )
    variant: Literal["pretrained", "finetuned"] = Field(
        default="pretrained",
        description="Chế độ trọng số: 'pretrained' (Global) hoặc 'finetuned' (Station, chỉ hỗ trợ H=24).",
    )
    feature_mode: Literal["multivariate", "univariate"] = Field(
        default="multivariate",
        description="Chế độ đặc trưng đầu vào ('multivariate' D=31 hoặc 'univariate' D=1).",
    )


class StationForecastResponse(BaseModel):
    """Phản hồi dự báo đa mô hình tại POST /api/forecast/station tuân thủ hợp đồng mask v3.4."""

    station: str
    origin_iso: str
    horizon: int
    variant: str
    feature_mode: str = "multivariate"
    engine: str = Field(default="onnx", description="Engine đã thực thi suy luận ('onnx' | 'pytorch').")
    history: List[GroundTruthPoint] = Field(
        default_factory=list, description="Chuỗi 96 giờ lịch sử [t₀ - 95h .. t₀]."
    )
    forecasts: List[ModelForecastSeries] = Field(
        default_factory=list, description="Kết quả dự báo của từng mô hình đã chọn."
    )
    ground_truth: List[GroundTruthPoint] = Field(
        default_factory=list, description="Chuỗi Ground Truth tương lai [t₀ + 1h .. t₀ + Hh] nếu có."
    )
    observed_mask_available: bool = Field(
        default=True,
        description="Cờ duy nhất xác nhận có nguồn mặt nạ quan trắc thô pm25_is_observed hay không.",
    )
    observed_gt_count: Optional[int] = Field(
        default=None,
        description="Số giờ Ground Truth quan trắc thật trong cửa sổ tương lai; null khi thiếu nguồn mask.",
    )
    mae: Optional[float] = Field(
        default=None,
        description="MAE (µg/m³) của mô hình đầu tiên/chính trên các giờ quan trắc thật; null khi không có.",
    )
    rmse: Optional[float] = Field(
        default=None,
        description="RMSE (µg/m³) của mô hình đầu tiên/chính trên các giờ quan trắc thật; null khi không có.",
    )
    kpi_unavailable_reason: Optional[
        Literal["observed_mask_source_unavailable", "no_observed_ground_truth_in_window"]
    ] = Field(
        default=None,
        description="Nguyên nhân tường minh khi không thể tính KPI MAE/RMSE.",
    )
    meteorology_at_origin: Optional[Dict[str, Any]] = Field(
        default=None, description="Thông số khí tượng tại đúng mốc t₀."
    )


class InferenceReadinessReport(BaseModel):
    """Báo cáo kiểm tra điều kiện sẵn sàng suy luận nhân quả (chỉ xét dữ liệu <= t₀)."""

    inference_ready: bool = Field(
        description="True nếu cửa sổ lịch sử <= t₀ đạt đầy đủ tiêu chuẩn chạy mô hình."
    )
    station: str = Field(description="Tên trạm được kiểm tra.")
    origin_iso: str = Field(description="Mốc phát dự báo t₀ đã chuẩn hóa (+08:00).")
    requested_horizon: int = Field(default=24, description="Tầm dự báo H do người dùng yêu cầu.")
    effective_horizon: int = Field(
        default=24,
        description="Tầm dự báo thực tế (bằng 24 khi kích hoạt univariate_fallback).",
    )
    feature_mode: Literal["multivariate", "univariate_fallback", "blocked"] = Field(
        default="multivariate",
        description="Chế độ đặc trưng được quyết định sau khi kiểm tra độ phủ biến ngoại sinh.",
    )
    preprocessing_version: str = Field(
        default="prep_v1_wp01_causal_upload",
        description="Phiên bản quy trình tiền xử lý nhân quả cho tệp CSV tải lên.",
    )
    error_code: Optional[str] = Field(
        default=None,
        description="Mã lỗi chuẩn hóa khi inference_ready == False (ví dụ: INVALID_HOURLY_CADENCE).",
    )
    observed_pm25_hours: int = Field(
        default=0, ge=0, le=96, description="Số giờ có PM2.5 hữu hạn trong lưới 96 giờ [t₀-95h..t₀]."
    )
    max_consecutive_pm25_gap_hours: int = Field(
        default=0, ge=0, description="Độ dài khoảng thiếu PM2.5 liên tiếp lớn nhất trong lưới 96 giờ."
    )
    pm25_observed_at_origin: bool = Field(
        default=False, description="True nếu PM2.5 tại đúng mốc t₀ là giá trị quan trắc hữu hạn."
    )
    pre_boundary_non_finite_excluded_count: int = Field(
        default=0,
        ge=0,
        description="Số giá trị ±Infinity trước biên 96h đã bị loại bỏ khỏi ứng viên ffill.",
    )
    left_boundary_carryover_cols: List[str] = Field(
        default_factory=list,
        description="Danh sách các cột được mồi giá trị hữu hạn từ lịch sử <= t₀ - 96h.",
    )
    missing_or_sparse_covariates: List[str] = Field(
        default_factory=list,
        description="Danh sách các biến ngoại sinh bị thiếu hoặc không đủ mật độ dẫn tới Univariate fallback.",
    )
    errors: List[str] = Field(default_factory=list, description="Danh sách thông báo lỗi chặn suy luận.")
    warnings: List[str] = Field(default_factory=list, description="Danh sách cảnh báo tiền xử lý.")


class CsvAuditResponse(BaseModel):
    """Phản hồi kiểm toán tệp CSV tải lên tại POST /api/csv/audit (luôn mở ở mọi cấp Docker)."""

    audit_valid: bool = Field(description="Kết quả kiểm tra khám phá dữ liệu từ PRSAValidator.")
    audit_report: Dict[str, Any] = Field(
        description="Báo cáo chi tiết ValidationReport của PRSAValidator."
    )
    data_readiness: InferenceReadinessReport = Field(
        description="Đánh giá tính sẵn sàng suy luận của dữ liệu tại mốc t₀."
    )
    runtime_inference_available: bool = Field(
        description="Cờ cho biết máy chủ hiện có đủ model/scaler để thực thi suy luận hay không."
    )
    valid_origins: List[str] = Field(
        default_factory=list, description="Danh sách các mốc t₀ hợp lệ gợi ý cho người dùng."
    )
    stations: List[str] = Field(
        default_factory=list, description="Danh sách các trạm phát hiện trong tệp CSV."
    )


class CsvForecastResponse(BaseModel):
    """Phản hồi suy luận thực tế trên tệp CSV tải lên tại POST /api/forecast/csv."""

    source_name: str
    station: str
    origin_iso: str
    requested_horizon: int
    effective_horizon: int
    feature_mode: str
    preprocessing_version: str = "prep_v1_wp01_causal_upload"
    engine: str = "onnx"
    audit_report: Dict[str, Any]
    data_readiness: InferenceReadinessReport
    history: List[GroundTruthPoint] = Field(default_factory=list)
    forecasts: List[ModelForecastSeries] = Field(default_factory=list)
    meteorology_at_origin: Optional[Dict[str, Any]] = None
    warnings: List[str] = Field(default_factory=list)


class XAIArchivedProvenance(BaseModel):
    """Metadata kiểm toán trung thực cho các kết quả XAI lưu trữ từ gói công việc WP04."""

    validation_status: str = Field(
        default="archived_wp04_input_mismatch",
        description="Trạng thái kiểm toán: phát hiện WP04 đọc test.csv chưa qua bước scaler s2.",
    )
    warning_banner: str = Field(
        description="Nội dung biểu ngữ cảnh báo hiển thị nổi bật trên Tab 2 XAI Lab."
    )
    wp04_checkpoint_path: str = Field(
        description="Đường dẫn checkpoint PatchTST seed=42 đã dùng trong WP04."
    )
    wp04_checkpoint_sha256: str = Field(
        description="Mã băm SHA-256 của checkpoint PatchTST seed=42."
    )
    wp04_seed: int = Field(default=42, description="Hạt giống ngẫu nhiên của checkpoint XAI WP04.")
    serving_canonical_patchtst_h24_seed: int = Field(
        default=1024, description="Hạt giống ngẫu nhiên của checkpoint PatchTST H24 phục vụ ở Tab 1."
    )
    serving_canonical_patchtst_h24_sha256: str = Field(
        description="Mã băm SHA-256 của checkpoint PatchTST H24 canonical seed=1024."
    )
    preprocessing_version: str = Field(
        default="wp04_legacy_unscaled_pm25",
        description="Phiên bản tiền xử lý thực tế đã chạy trong kịch bản WP04 lưu trữ.",
    )
    target_horizon_idx: int = Field(
        default=0, description="Chỉ số bước dự báo mục tiêu được giải thích (0 = t₀ + 1h)."
    )
    convergence_delta_raw: float = Field(
        default=25.69814109802246,
        description="Giá trị mean_convergence_delta thô lưu trong ig_smog_spikes_attribution.json.",
    )
    convergence_delta_note: str = Field(
        description="Ghi chú giải thích giới hạn diễn giải của convergence_delta_raw."
    )
    ig_cohort_definition: str = Field(
        default="y[:, 0] > 150 µg/m³ (30 Smog Spikes vs 30 Normal)",
        description="Định nghĩa tập mẫu Cohort A dùng trong phân tích Integrated Gradients.",
    )
    rq3_cohort_definition: str = Field(
        default="any(y[0:24] > 150 µg/m³) (1,906 Smog Spike windows, v3)",
        description="Định nghĩa tập mẫu Cohort B dùng trong bảng đối chiếu RQ3.",
    )


class XAIReconstructionProvenance(BaseModel):
    """Metadata truy vết cho ma trận heatmap IG tương tác tái lập từ run_t0402_pipeline."""

    is_reconstructed: bool = Field(
        default=True,
        description="Luôn bằng True để khẳng định đây là bản tái lập tương tác, không phải ma trận gốc lưu sẵn.",
    )
    reconstruction_label: str = Field(
        default=(
            "Bản tái lập tương tác từ run_t0402_pipeline "
            "(WP04 không lưu ma trận nguồn cho PNG; đối chiếu ảnh gốc tại Lightbox)"
        ),
        description="Nhãn minh bạch hiển thị trực tiếp trên biểu đồ heatmap tương tác.",
    )
    input_test_csv_sha256: str = Field(description="Mã băm SHA-256 của tệp data/preprocess/test.csv.")
    checkpoint_sha256: str = Field(description="Mã băm SHA-256 của checkpoint đã dùng tái lập.")
    python_version: str = Field(description="Phiên bản Python thực thi tái lập.")
    torch_version: str = Field(description="Phiên bản PyTorch thực thi tái lập.")
    captum_version: str = Field(description="Phiên bản Captum thực thi tái lập.")
    device: str = Field(default="cpu", description="Thiết bị tính toán ('cpu' | 'cuda').")
    seed: int = Field(default=42, description="Seed cố định khi lấy mẫu cửa sổ tái lập.")
    stride: int = Field(default=12, description="Bước trượt cửa sổ khi trích mẫu IG.")
    num_samples: int = Field(default=30, description="Số lượng mẫu Smog Spike tổng hợp.")
    n_steps: int = Field(default=30, description="Số bước tích phân Riemann trong Integrated Gradients.")
    sample_idx: int = Field(default=0, description="Chỉ số mẫu được trích xuất ma trận [15, 96].")
    sample_station: str = Field(description="Tên trạm của mẫu sample_idx=0.")
    window_start_iso: str = Field(description="Mốc bắt đầu cửa sổ 96h của mẫu sample_idx=0.")
    window_end_iso: str = Field(description="Mốc kết thúc cửa sổ 96h (t₀) của mẫu sample_idx=0.")
    target_first_hour_iso: str = Field(
        description="Mốc giờ dự báo đầu tiên (t₀ + 1h) được giải thích."
    )
    time_origin_definition: str = Field(
        default="t=0 là giờ dự báo đầu tiên (t₀+1h); trục X t-96h..t-1h",
        description="Quy ước trục thời gian quá khứ trên heatmap.",
    )
    aggregation: str = Field(
        default="single_sample_signed",
        description="Phương thức tổng hợp ma trận (giữ nguyên dấu trên 1 mẫu sample_idx=0).",
    )
    feature_names_top15: List[str] = Field(
        default_factory=list, description="Danh sách 15 đặc trưng hàng đầu theo thứ tự hàng của ma trận."
    )
    vmax_p98: float = Field(
        default=0.0, description="Ngưỡng phân vị 98% biên độ tuyệt đối dùng chuẩn hóa thang màu RdBu_r."
    )
    input_scaled: bool = Field(
        default=False,
        description="True nếu tensor đầu vào tái lập IG đã qua chuẩn hóa StandardScaler (v3/v2).",
    )
    serialization_self_check_max_diff: float = Field(
        default=0.0,
        description="Sai khác cực đại khi kiểm tra tuần tự hóa JSON của chính lượt tái lập (== 0.0).",
    )
    aggregate_30_vs_archived_json_max_abs_diff: float = Field(
        default=0.0,
        description="Sai khác tuyệt đối cực đại mức tổng hợp 30 mẫu so với JSON lưu trữ WP04 (< 1e-3).",
    )
    parity_passed: bool = Field(
        default=True,
        description="True nếu sai khác tổng hợp 30 mẫu IG so với JSON lưu trữ đạt ngưỡng < 1e-3.",
    )
    provenance_mismatch_reason: Optional[str] = Field(
        default=None,
        description="Nguyên nhân sai khác provenance khi parity_passed == False (ví dụ JSON v2 vs checkpoint v3).",
    )


class XAISummaryResponse(BaseModel):
    """Phản hồi tổng hợp cho Tab 2 XAI Glass-Box Lab tại GET /api/xai/summary."""

    archived_provenance: XAIArchivedProvenance = Field(
        description="Hồ sơ kiểm toán và cảnh báo sai khác chuẩn hóa của artifact WP04."
    )
    shap_global: Dict[str, Any] = Field(
        default_factory=dict,
        description="Nội dung gốc từ outputs/reports/shap_global_importance.json.",
    )
    ig_smog_spikes: Dict[str, Any] = Field(
        default_factory=dict,
        description="Nội dung gốc từ outputs/reports/ig_smog_spikes_attribution.json.",
    )
    rq3_smog_spikes_table: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Bảng đối chiếu RQ3 (1,906 Smog Spikes, v3) trích từ WP04_Summary_261123_2140.md.",
    )
    whitelisted_figures: List[str] = Field(
        default_factory=list,
        description="Danh sách 10 tệp ảnh PNG gốc được phép truy cập qua Lightbox.",
    )
    interactive_matrix: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Dữ liệu ma trận heatmap [15, 96] tái lập; bằng null ở Cấp 0 khi chưa mount web_cache.",
    )
    reconstruction_provenance: Optional[XAIReconstructionProvenance] = Field(
        default=None,
        description="Metadata truy vết của bản tái lập tương tác; bằng null khi interactive_matrix là null.",
    )


class ArenaSeriesMetadata(BaseModel):
    """Metadata định lượng ở cấp từng series cho các bảng thực nghiệm trong Model Arena."""

    series_id: str = Field(description="Mã định danh series trong nhóm thực nghiệm.")
    label: str = Field(description="Nhãn hiển thị của series trên biểu đồ.")
    model_variant: str = Field(
        description="Biến thể mô hình (ví dụ: wp03_stochastic_probsparse_training)."
    )
    feature_mode: str = Field(
        default="multivariate", description="Chế độ đặc trưng ('multivariate' | 'univariate')."
    )
    unit: str = Field(default="z_score", description="Đơn vị gốc trong tệp CSV ('z_score').")
    physical_unit: str = Field(
        default="µg/m³", description="Đơn vị vật lý sau quy đổi của MAE/RMSE ('µg/m³')."
    )
    mse_physical_unit: str = Field(
        default="(µg/m³)²", description="Đơn vị vật lý sau quy đổi của MSE ('(µg/m³)²')."
    )
    scaler_ref: str = Field(
        default="s2", description="Mã scaler tham chiếu ('s2' hoặc 's2_uni')."
    )
    target_scale_ugm3: float = Field(
        default=80.6958469228471,
        description="Hệ số scale nồng độ PM2.5 (µg/m³) dùng quy đổi từ z-score sang vật lý.",
    )
    n_seeds: int = Field(ge=1, description="Số lượng hạt giống ngẫu nhiên (seeds) của thực nghiệm.")
    seeds: List[int] = Field(
        default_factory=list, description="Danh sách các seed cụ thể đã chạy."
    )
    supports_error_bars: bool = Field(
        description="Chỉ bằng True khi n_seeds >= 2 và có độ lệch chuẩn thực nghiệm."
    )
    source_csv: str = Field(default="", description="Đường dẫn tương đối của tệp CSV nguồn.")
    rows: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Danh sách các bản ghi chỉ số kèm cả giá trị z-score và giá trị vật lý.",
    )

    @model_validator(mode="after")
    def _enforce_error_bar_rule(self) -> "ArenaSeriesMetadata":
        """Đảm bảo không bao giờ bật supports_error_bars khi n_seeds < 2."""
        if self.n_seeds < 2 and self.supports_error_bars:
            raise ValueError("Không được bật supports_error_bars=True khi n_seeds < 2.")
        return self


class ArenaMetricGroup(BaseModel):
    """Một nhóm kết quả thực nghiệm (Ablation hoặc Fine-tuning) trong Tab 3 Model Arena."""

    group_key: str = Field(description="Khóa định danh nhóm thực nghiệm.")
    title: str = Field(description="Tiêu đề nhóm thực nghiệm.")
    description: str = Field(default="", description="Mô tả câu hỏi nghiên cứu (RQ1 - RQ3).")
    split: str = Field(default="test", description="Phân vùng đánh giá ('test').")
    series: List[ArenaSeriesMetadata] = Field(
        default_factory=list, description="Danh sách các series dữ liệu kèm metadata riêng."
    )


class ArenaMetricsResponse(BaseModel):
    """Phản hồi 5 khóa REST cố định tại GET /api/arena/metrics."""

    ablation1_multivar_vs_univar: ArenaMetricGroup
    ablation2_multi_horizon: ArenaMetricGroup
    ablation3_probsparse_vs_full: ArenaMetricGroup
    finetune_by_model: ArenaMetricGroup
    finetune_by_station: ArenaMetricGroup


class ApiErrorDetail(BaseModel):
    """Cấu trúc phản hồi lỗi chuẩn hóa cho toàn bộ các mã HTTP 408/413/422/429/500/503/504."""

    error_code: str = Field(description="Mã lỗi máy đọc được (ví dụ: MODEL_NOT_SERVABLE).")
    message: str = Field(description="Thông báo lỗi tiếng Việt rõ ràng kèm hướng khắc phục.")
    details: Dict[str, Any] = Field(
        default_factory=dict, description="Thông tin ngữ cảnh bổ sung cho lỗi."
    )
    blocked_models: List[str] = Field(
        default_factory=list,
        description="Danh sách các mô hình không được phép phục vụ (khi MODEL_NOT_SERVABLE).",
    )
    missing_assets: List[str] = Field(
        default_factory=list,
        description="Danh sách các tài nguyên bị thiếu (khi INFERENCE_ASSETS_MISSING).",
    )

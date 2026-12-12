"""
Mô-đun cấu hình trung tâm, hằng số vận hành, vật lý gió và phân mức nồng độ PM2.5
cho hệ thống Beijing PM2.5 Atmospheric Observatory (WP05 & WP06).

Đảm bảo:
- 100% lập trình hướng đối tượng (OOP) kèm hàm tiện ích cấp mô-đun và docstring tiếng Việt.
- Tương thích ngược hoàn toàn với `AppConstants` và `TOKENS` mà `src/app/csv_validator.py`
  cùng bộ kiểm thử `tests/test_app_csv_validator.py` đang sử dụng.
- Tuyệt đối không sử dụng câu lệnh `assert` trong mã nguồn sản phẩm.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.app.schemas import StationMetadata


@dataclass(frozen=True)
class DesignTokens:
    """Tập hợp các token màu sắc và phông chữ của hệ thống (giữ tương thích ngược)."""

    canvas: str = "#F5F3EE"
    surface: str = "#FFFFFF"
    surface_sidebar: str = "#F9F8F4"
    ink: str = "#172C36"
    primary: str = "#006D77"
    alert: str = "#B84A16"
    muted: str = "#53656D"
    teal_soft: str = "#E9F3F1"
    future_bg: str = "#EDF5F1"
    rust_soft: str = "#FFF1E8"
    demo_note_bg: str = "#FCF0E5"
    demo_note_ink: str = "#7F3514"
    border_subtle: str = "#D9DED9"
    border_control: str = "#6E8188"
    grid_line: str = "#E5EAE5"
    origin_line: str = "#637B7B"
    font_sans: str = '"Be Vietnam Pro", "Segoe UI", system-ui, -apple-system, sans-serif'
    font_mono: str = '"IBM Plex Mono", Consolas, "Courier New", monospace'


@dataclass(frozen=True)
class ModelRegistryEntry:
    """Mô tả thông tin hiển thị và trạng thái của từng kiến trúc mô hình."""

    model_id: str
    display_name: str
    family: str
    is_ready: bool
    status_label: str
    reason: str


class ObservatoryConfig:
    """
    Cấu hình trung tâm cho hệ thống Beijing PM2.5 Atmospheric Observatory.

    Quản lý toàn bộ đường dẫn tài nguyên, giới hạn bộ nhớ/upload cho VPS 837 MiB RAM,
    quy ước khóa mô hình canonical, thang phân mức nồng độ PM2.5 nửa mở và vật lý gió (u, v).
    """

    PROJECT_CODE: str = "DL-PM25-BJ"
    APP_TITLE: str = "Beijing PM2.5 Atmospheric Observatory"
    TIMEZONE_NAME: str = "Asia/Shanghai"
    TIMEZONE_OFFSET: str = "+08:00"

    # Hằng số cửa sổ thời gian và ngưỡng nghiên cứu
    LOOKBACK_HOURS: int = 96
    HORIZONS: Tuple[int, ...] = (24, 48, 96, 192)
    SMOG_SPIKE_THRESHOLD: float = 150.0

    # Hằng số giới hạn tài nguyên & chống tràn RAM (V6)
    MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024
    MAX_ROWS: int = 50_000
    MAX_COLS: int = 40
    MAX_CELL_CHARS: int = 64
    MAX_ACTIVE_COMPUTE: int = 1
    MAX_WAITING_QUEUE: int = 4
    QUEUE_WAIT_TIMEOUT_SEC: float = 15.0
    BODY_READ_TIMEOUT_SEC: float = 10.0
    COMPUTE_TIMEOUT_SEC: float = 30.0
    STREAM_CHUNK_BYTES: int = 64 * 1024

    # Thông số chuẩn hóa mục tiêu PM2.5 của scaler s2 và s2_uni đã xác minh bit-exact
    S2_PM25_MEAN: float = 82.1941994449807
    S2_PM25_SCALE: float = 80.6958469228471

    # Danh sách 12 trạm quan trắc PRSA chuẩn theo configs/default.yaml
    PRSA_STATIONS: Tuple[str, ...] = (
        "Aotizhongxin",
        "Changping",
        "Dingling",
        "Dongsi",
        "Guanyuan",
        "Gucheng",
        "Huairou",
        "Nongzhanguan",
        "Shunyi",
        "Tiantan",
        "Wanliu",
        "Wanshouxigong",
    )

    FIXTURE_STATIONS: Tuple[str, ...] = ("Aotizhongxin", "Changping", "Dongsi")

    # Danh sách kiến trúc mô hình hỗ trợ
    SUPPORTED_MODELS: Tuple[str, ...] = ("patchtst", "informer", "dlinear", "lstm")
    NON_INFORMER_MODELS: Tuple[str, ...] = ("patchtst", "dlinear", "lstm")

    # 16 hướng gió la bàn theo chiều kim đồng hồ bắt đầu từ Bắc (0.0°) với bước 22.5°
    WIND_DIRECTIONS: Tuple[str, ...] = (
        "N",
        "NNE",
        "NE",
        "ENE",
        "E",
        "ESE",
        "SE",
        "SSE",
        "S",
        "SSW",
        "SW",
        "WSW",
        "W",
        "WNW",
        "NW",
        "NNW",
    )

    # 16 hướng gió xếp theo bảng chữ cái đúng thứ tự cột wd_* trong scaler s2
    WIND_DIRECTIONS_ALPHABETICAL: Tuple[str, ...] = tuple(sorted(WIND_DIRECTIONS))

    # 11 biến liên tục cơ sở (cột 0 là pm2.5, 10 cột tiếp theo là biến ngoại sinh vật lý)
    CONTINUOUS_FEATURES: Tuple[str, ...] = (
        "pm2.5",
        "pm10",
        "so2",
        "no2",
        "co",
        "o3",
        "temp",
        "pres",
        "dewp",
        "rain",
        "wspm",
    )
    EXOGENOUS_CONTINUOUS_FEATURES: Tuple[str, ...] = CONTINUOUS_FEATURES[1:]
    CYCLIC_TIME_FEATURES: Tuple[str, ...] = (
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
    )

    # Danh sách trắng 10 ảnh PNG gốc của WP04 phục vụ Lightbox (chống Path Traversal)
    WHITELISTED_XAI_FIGURES: Tuple[str, ...] = (
        "ig_smog_spike_heatmap.png",
        "ig_spike_vs_normal_comparison.png",
        "ig_temporal_attribution_curve.png",
        "ig_wind_directions_breakdown.png",
        "rq3_error_vs_meteorology.png",
        "rq3_multivariate_vs_univariate_mae.png",
        "shap_beeswarm_summary.png",
        "shap_domain_groups.png",
        "shap_global_importance.png",
        "shap_temporal_profile.png",
    )

    # Đường dẫn thư mục mặc định trong kho mã nguồn course_project/
    APP_DIR: Path = Path(__file__).resolve().parent
    COURSE_PROJECT_DIR: Path = APP_DIR.parent.parent
    CONFIGS_DIR: Path = COURSE_PROJECT_DIR / "configs"
    DEFAULT_YAML_PATH: Path = CONFIGS_DIR / "default.yaml"
    STATIONS_WGS84_PATH: Path = CONFIGS_DIR / "stations_wgs84.json"
    DATA_DIR: Path = COURSE_PROJECT_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PREPROCESS_DATA_DIR: Path = DATA_DIR / "preprocess"
    OUTPUTS_DIR: Path = COURSE_PROJECT_DIR / "outputs"
    CHECKPOINTS_DIR: Path = OUTPUTS_DIR / "checkpoints"
    GLOBAL_CKPT_DIR: Path = CHECKPOINTS_DIR / "global"
    STATION_CKPT_DIR: Path = CHECKPOINTS_DIR / "stations"
    REPORTS_DIR: Path = OUTPUTS_DIR / "reports"
    ABLATION_DIR: Path = OUTPUTS_DIR / "ablation"
    ONNX_DIR: Path = OUTPUTS_DIR / "onnx"
    ONNX_MANIFEST_PATH: Path = ONNX_DIR / "onnx_manifest.json"
    WEB_CACHE_DIR: Path = OUTPUTS_DIR / "web_cache"
    TELEMETRY_PARQUET_PATH: Path = WEB_CACHE_DIR / "telemetry_test.parquet"
    SMOG_EPISODES_PATH: Path = WEB_CACHE_DIR / "smog_episodes.json"
    IMPUTATION_STATS_PATH: Path = WEB_CACHE_DIR / "imputation_stats_wp01.json"
    XAI_INTERACTIVE_PATH: Path = WEB_CACHE_DIR / "xai_interactive.json"
    WP04_SUMMARY_MD_PATH: Path = (
        COURSE_PROJECT_DIR / "docs" / "reports" / "WP04_Summary_261123_2140.md"
    )
    FONT_ASSETS_DIR: Path = (
        COURSE_PROJECT_DIR / "docs" / "reports" / "forecast-lab-assets"
    )
    WEB_DIST_DIR: Path = COURSE_PROJECT_DIR / "web" / "dist"

    MODEL_CATALOG: Tuple[ModelRegistryEntry, ...] = (
        ModelRegistryEntry(
            model_id="PatchTST",
            display_name="PatchTST",
            family="SOTA Transformer",
            is_ready=True,
            status_label="Sẵn sàng suy luận",
            reason="Mô hình chủ lực Patch-based Time Series Transformer.",
        ),
        ModelRegistryEntry(
            model_id="Informer",
            display_name="Informer",
            family="SOTA Transformer",
            is_ready=True,
            status_label="Phục vụ tất định (qua cổng Drift V1)",
            reason="Biến thể Informer_DeterministicServing kiểm soát bởi onnx_manifest.json.",
        ),
        ModelRegistryEntry(
            model_id="DLinear",
            display_name="DLinear",
            family="Baseline Tuyến tính",
            is_ready=True,
            status_label="Sẵn sàng suy luận",
            reason="Mô hình phân rã xu hướng - mùa vụ tuyến tính gọn nhẹ.",
        ),
        ModelRegistryEntry(
            model_id="LSTM",
            display_name="LSTM",
            family="Baseline Hồi quy",
            is_ready=True,
            status_label="Sẵn sàng suy luận",
            reason="Mạng hồi quy bộ nhớ dài-ngắn hạn kết hợp RevIN.",
        ),
    )

    def __init__(
        self,
        course_project_dir: Optional[Path] = None,
        assets_dir: Optional[Path] = None,
        engine_mode: Optional[str] = None,
        max_cached_sessions: Optional[int] = None,
    ) -> None:
        """
        Khởi tạo đối tượng cấu hình có thể tùy biến đường dẫn cho môi trường VPS, Docker hoặc Unit Test.

        Tham số:
            course_project_dir (Optional[Path]): Thư mục gốc của course_project (mặc định tự phát hiện).
            assets_dir (Optional[Path]): Thư mục chứa tài nguyên rời trên VPS (OBSERVATORY_ASSETS_DIR).
            engine_mode (Optional[str]): Chế độ engine ('onnx', 'pytorch', 'auto').
            max_cached_sessions (Optional[int]): Số lượng session ONNX tối đa giữ trong bộ nhớ LRU.
        """
        base_dir = Path(course_project_dir).resolve() if course_project_dir else self.COURSE_PROJECT_DIR
        self.course_project_dir: Path = base_dir
        self.configs_dir: Path = base_dir / "configs"
        self.default_yaml_path: Path = self.configs_dir / "default.yaml"
        self.stations_wgs84_path: Path = self.configs_dir / "stations_wgs84.json"
        self.data_dir: Path = base_dir / "data"
        self.raw_data_dir: Path = self.data_dir / "raw"
        self.preprocess_data_dir: Path = self.data_dir / "preprocess"
        self.outputs_dir: Path = base_dir / "outputs"
        self.checkpoints_dir: Path = self.outputs_dir / "checkpoints"
        self.global_ckpt_dir: Path = self.checkpoints_dir / "global"
        self.station_ckpt_dir: Path = self.checkpoints_dir / "stations"
        self.reports_dir: Path = self.outputs_dir / "reports"
        self.ablation_dir: Path = self.outputs_dir / "ablation"
        self.onnx_dir: Path = self.outputs_dir / "onnx"
        self.onnx_manifest_path: Path = self.onnx_dir / "onnx_manifest.json"
        self.web_cache_dir: Path = self.outputs_dir / "web_cache"
        self.telemetry_parquet_path: Path = self.web_cache_dir / "telemetry_test.parquet"
        self.smog_episodes_path: Path = self.web_cache_dir / "smog_episodes.json"
        self.imputation_stats_path: Path = self.web_cache_dir / "imputation_stats_wp01.json"
        self.xai_interactive_path: Path = self.web_cache_dir / "xai_interactive.json"
        self.wp04_summary_md_path: Path = (
            base_dir / "docs" / "reports" / "WP04_Summary_261123_2140.md"
        )
        self.web_dist_dir: Path = base_dir / "web" / "dist"

        env_assets = os.getenv("OBSERVATORY_ASSETS_DIR", "").strip()
        if assets_dir is not None:
            self.assets_dir: Optional[Path] = Path(assets_dir).resolve()
        elif env_assets:
            self.assets_dir = Path(env_assets).resolve()
        else:
            self.assets_dir = None

        env_engine = os.getenv("OBSERVATORY_ENGINE", "auto").strip().lower()
        self.engine_mode: str = (engine_mode or env_engine or "auto").lower()

        env_max_sess = os.getenv("OBSERVATORY_MAX_CACHED_SESSIONS", "2").strip()
        try:
            parsed_sess = int(env_max_sess)
        except ValueError:
            parsed_sess = 2
        self.max_cached_sessions: int = max(
            1, int(max_cached_sessions if max_cached_sessions is not None else parsed_sess)
        )

    @staticmethod
    def make_model_key(
        model: str,
        mode: str,
        horizon: int,
        variant: str,
        station: Optional[str] = None,
    ) -> str:
        """
        Tạo khóa định danh canonical duy nhất cho checkpoint mô hình toàn cục hoặc tinh chỉnh theo trạm.

        Tham số:
            model (str): Tên kiến trúc ('patchtst', 'informer', 'dlinear', 'lstm').
            mode (str): Chế độ đặc trưng ('multivariate' hoặc 'univariate').
            horizon (int): Tầm dự báo H ∈ {24, 48, 96, 192}.
            variant (str): Biến thể ('pretrained' hoặc 'finetuned').
            station (Optional[str]): Tên trạm quan trắc (chỉ truyền khi variant == 'finetuned').

        Trả về:
            str: Khóa mô hình chuẩn hóa (ví dụ: 'patchtst_multivariate_H24_pretrained'
                 hoặc 'informer_multivariate_H24_finetuned_Dongsi').
        """
        m_clean = str(model).strip().lower()
        mode_clean = str(mode).strip().lower()
        var_clean = str(variant).strip().lower()
        h_int = int(horizon)
        base_key = f"{m_clean}_{mode_clean}_H{h_int}_{var_clean}"
        if station is not None and str(station).strip():
            return f"{base_key}_{str(station).strip()}"
        return base_key

    @staticmethod
    def classify_pm25_severity_band(value: float) -> str:
        """
        Phân mức nồng độ PM2.5 theo giờ (µg/m³) bằng các khoảng nửa mở [a, b).

        Thang phân mức:
        - [0, 35)    -> 'good'
        - [35, 75)   -> 'moderate'
        - [75, 115)  -> 'elevated'
        - [115, 150) -> 'high'
        - [150, 250) -> 'smog_spike'
        - [250, +∞)  -> 'severe_spike'

        Tham số:
            value (float): Nồng độ PM2.5 theo giờ (µg/m³).

        Trả về:
            str: Mã phân mức nồng độ PM2.5.
        """
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"Nồng độ PM2.5 phải là số hữu hạn, nhận được: {value!r}")
        if val < 35.0:
            return "good"
        if val < 75.0:
            return "moderate"
        if val < 115.0:
            return "elevated"
        if val < 150.0:
            return "high"
        if val < 250.0:
            return "smog_spike"
        return "severe_spike"

    @classmethod
    def wind_direction_to_degrees(cls, wd: str) -> Tuple[float, float]:
        """
        Chuyển mã hướng gió 16 hướng la bàn sang cặp góc (wd_source_deg, wd_flow_deg).

        - `wd_source_deg`: Hướng nguồn nơi gió thổi tới (quy ước khí tượng, Bắc = 0°, Tây Bắc NW = 315°).
        - `wd_flow_deg`: Hướng dòng chảy nơi hạt khí quyển bay tới (`(wd_source_deg + 180) % 360`,
          ví dụ gió Tây Bắc NW thổi về hướng Đông Nam SE = 135°).

        Tham số:
            wd (str): Mã hướng gió la bàn (ví dụ: 'NW', 'SE', 'NNE').

        Trả về:
            Tuple[float, float]: Cặp `(wd_source_deg, wd_flow_deg)` tính theo độ `[0.0, 360.0)`.
        """
        token = str(wd).strip().upper()
        if token not in cls.WIND_DIRECTIONS:
            raise ValueError(
                f"Mã hướng gió không hợp lệ: {wd!r}. Chỉ chấp nhận 16 hướng {cls.WIND_DIRECTIONS}."
            )
        idx = cls.WIND_DIRECTIONS.index(token)
        wd_source_deg = float(idx * 22.5)
        wd_flow_deg = float((wd_source_deg + 180.0) % 360.0)
        return wd_source_deg, wd_flow_deg

    @staticmethod
    def wind_to_uv(wspm: float, wd_flow_deg: float) -> Tuple[float, float]:
        """
        Chiếu tốc độ gió (m/s) và góc dòng chảy `wd_flow_deg` (độ, Bắc = 0°, Đông = 90°)
        sang hệ tọa độ Descartes (u, v) để nội suy trường gió không bị lỗi qua mốc 0°/360°.

        Quy ước trục:
        - `u = wspm * sin(radians(wd_flow_deg))` (+u hướng sang phía Đông / phải bản đồ).
        - `v = wspm * cos(radians(wd_flow_deg))` (+v hướng lên phía Bắc / đỉnh bản đồ).
        - Với `wspm = 2.0, wd_flow_deg = 135.0` (dòng chảy hướng Đông Nam):
          `u = +sqrt(2) > 0`, `v = -sqrt(2) < 0`.

        Tham số:
            wspm (float): Tốc độ gió (m/s).
            wd_flow_deg (float): Góc dòng chảy hạt gió (độ, Bắc = 0°, chiều kim đồng hồ).

        Trả về:
            Tuple[float, float]: Cặp thành phần vận tốc `(u, v)` tính theo m/s.
        """
        speed = float(wspm)
        flow_deg = float(wd_flow_deg)
        if not (math.isfinite(speed) and math.isfinite(flow_deg)):
            raise ValueError("Tốc độ gió wspm và góc wd_flow_deg phải là số hữu hạn.")
        rad = math.radians(flow_deg)
        u = float(speed * math.sin(rad))
        v = float(speed * math.cos(rad))
        return u, v

    @classmethod
    def load_station_registry(cls, path: Optional[Path] = None) -> List[StationMetadata]:
        """
        Đọc và xác thực danh mục tọa độ WGS84 của 12 trạm quan trắc Bắc Kinh từ tệp JSON.

        Tham số:
            path (Optional[Path]): Đường dẫn tới tệp `stations_wgs84.json`
                                   (mặc định dùng `cls.STATIONS_WGS84_PATH`).

        Trả về:
            List[StationMetadata]: Danh sách 12 đối tượng `StationMetadata` đã xác thực schema và khung tọa độ.
        """
        target_path = Path(path) if path is not None else cls.STATIONS_WGS84_PATH
        if not target_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp danh mục tọa độ trạm tại: {target_path}")

        raw_data = json.loads(target_path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, list):
            raise ValueError("Nội dung stations_wgs84.json phải là một mảng JSON.")

        stations = [StationMetadata.model_validate(item) for item in raw_data]
        station_ids = tuple(s.station_id for s in stations)
        if len(stations) != len(cls.PRSA_STATIONS) or set(station_ids) != set(cls.PRSA_STATIONS):
            raise ValueError(
                f"Danh sách trạm trong {target_path.name} không khớp với 12 trạm PRSA chuẩn."
            )
        return stations

    @classmethod
    def get_model_map(cls) -> Dict[str, ModelRegistryEntry]:
        """Trả về từ điển ánh xạ mã mô hình sang thông tin trạng thái."""
        return {entry.model_id: entry for entry in cls.MODEL_CATALOG}

    @classmethod
    def list_raw_csv_files(cls) -> List[Path]:
        """Liệt kê các tệp CSV PRSA có sẵn ở chế độ chỉ đọc trong data/raw/."""
        if not cls.RAW_DATA_DIR.exists():
            return []
        return sorted(cls.RAW_DATA_DIR.glob("*.csv"))


# Bí danh tương thích ngược để giữ nguyên 100% src/app/csv_validator.py và tests/test_app_csv_validator.py
AppConstants = ObservatoryConfig
TOKENS = DesignTokens()


def classify_pm25_severity_band(value: float) -> str:
    """Hàm tiện ích cấp mô-đun phân mức nồng độ PM2.5 theo khoảng nửa mở."""
    return ObservatoryConfig.classify_pm25_severity_band(value)


def wind_direction_to_degrees(wd: str) -> Tuple[float, float]:
    """Hàm tiện ích cấp mô-đun chuyển mã hướng gió 16 hướng sang (wd_source_deg, wd_flow_deg)."""
    return ObservatoryConfig.wind_direction_to_degrees(wd)


def wind_to_uv(wspm: float, wd_flow_deg: float) -> Tuple[float, float]:
    """Hàm tiện ích cấp mô-đun chiếu tốc độ và góc dòng chảy gió sang vector (u, v)."""
    return ObservatoryConfig.wind_to_uv(wspm, wd_flow_deg)


def load_station_registry(path: Optional[Path] = None) -> List[StationMetadata]:
    """Hàm tiện ích cấp mô-đun đọc danh mục 12 trạm WGS84 từ configs/stations_wgs84.json."""
    return ObservatoryConfig.load_station_registry(path)

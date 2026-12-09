"""
Mô-đun quản lý danh mục tài nguyên, xác thực manifest ONNX SHA-256, kiểm định bộ 3 scaler
(`s1`, `s2`, `s2_uni`) và suy diễn 8 cờ năng lực hệ thống (`CapabilitiesSchema`) cho
Beijing PM2.5 Atmospheric Observatory.

Đảm bảo:
- 100% lập trình hướng đối tượng (OOP) kèm docstring tiếng Việt chuẩn.
- Tuyệt đối không import `torch` và không dùng câu lệnh `assert` trong mã nguồn sản phẩm.
- Ưu tiên phân giải đường dẫn từ `OBSERVATORY_ASSETS_DIR` sang cấu trúc kho mã nguồn (`/app/outputs`, `/app/data`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import joblib.numpy_pickle as npk
import numpy as np
import pandas as pd

from src.app.config import ObservatoryConfig
from src.app.schemas import CapabilitiesSchema


# Thứ tự 30 cột chuẩn của scaler s1 (standard_scaler.pkl): 10 biến vật lý + 4 chu kỳ + 16 hướng gió la bàn
S1_EXPECTED_FEATURES: Tuple[str, ...] = (
    *ObservatoryConfig.EXOGENOUS_CONTINUOUS_FEATURES,
    *ObservatoryConfig.CYCLIC_TIME_FEATURES,
    *tuple(f"wd_{w}" for w in ObservatoryConfig.WIND_DIRECTIONS),
)

# Thứ tự 31 cột chuẩn của scaler s2 (scaler_12stations_multivariate.joblib): pm2.5 + 14 cơ sở + 16 hướng gió chữ cái
S2_EXPECTED_FEATURES: Tuple[str, ...] = (
    "pm2.5",
    *ObservatoryConfig.EXOGENOUS_CONTINUOUS_FEATURES,
    *ObservatoryConfig.CYCLIC_TIME_FEATURES,
    *tuple(f"wd_{w}" for w in ObservatoryConfig.WIND_DIRECTIONS_ALPHABETICAL),
)

# Thứ tự 1 cột chuẩn của scaler s2_uni (scaler_12stations_univariate.joblib)
S2_UNI_EXPECTED_FEATURES: Tuple[str, ...] = ("pm2.5",)


@dataclass(frozen=True)
class ResolvedAssetPaths:
    """Tập hợp toàn bộ đường dẫn tài nguyên đã được phân giải theo thứ tự ưu tiên."""

    onnx_dir: Path
    onnx_manifest_path: Path
    web_cache_dir: Path
    telemetry_parquet_path: Path
    smog_episodes_path: Path
    imputation_stats_path: Path
    xai_interactive_path: Path
    s1_scaler_path: Path
    s2_scaler_path: Path
    s2_uni_scaler_path: Path
    sample_csv_path: Optional[Path]
    test_csv_path: Path
    raw_data_dir: Path
    checkpoints_dir: Path
    global_ckpt_dir: Path
    station_ckpt_dir: Path
    stations_wgs84_path: Path
    reports_dir: Path
    ablation_dir: Path
    wp04_summary_md_path: Path
    web_dist_dir: Path

    def __getitem__(self, key: str) -> Any:
        """Hỗ trợ truy cập thuộc tính theo cú pháp từ điển để tương thích linh hoạt."""
        return getattr(self, key)


@dataclass
class ScalerBundle:
    """Bộ 3 scaler (`s1`, `s2`, `s2_uni`) đã được kiểm định thứ tự đặc trưng và hệ số chuẩn hóa."""

    s1: Any
    s2: Any
    s2_uni: Any
    s1_features: Tuple[str, ...] = S1_EXPECTED_FEATURES
    s2_features: Tuple[str, ...] = S2_EXPECTED_FEATURES
    s2_uni_features: Tuple[str, ...] = S2_UNI_EXPECTED_FEATURES
    pm25_mean: float = ObservatoryConfig.S2_PM25_MEAN
    pm25_scale: float = ObservatoryConfig.S2_PM25_SCALE

    def transform_s1_df_to_s2_array(self, df_window: pd.DataFrame) -> np.ndarray:
        """
        Chuyển đổi cửa sổ dữ liệu đã qua bước `s1` (có `pm2.5` vật lý + 30 cột `s1`)
        sang ma trận 31 cột chuẩn hóa bởi `s2` theo đúng thứ tự `S2_EXPECTED_FEATURES`.

        Tham số:
            df_window (pd.DataFrame): DataFrame chứa đủ 31 cột đặc trưng.

        Trả về:
            np.ndarray: Mảng `float32` kích thước `(N, 31)` đã qua `s2.transform`.
        """
        ordered_df = df_window[list(self.s2_features)].astype(np.float64)
        scaled = self.s2.transform(ordered_df)
        return np.asarray(scaled, dtype=np.float32)

    def inverse_transform_pm25(self, z_values: np.ndarray) -> np.ndarray:
        """Quy đổi dự báo PM2.5 từ không gian z-score về nồng độ vật lý µg/m³ (cắt ngưỡng >= 0)."""
        arr = np.asarray(z_values, dtype=np.float64)
        phys = arr * self.pm25_scale + self.pm25_mean
        return np.clip(phys, 0.0, None)


@dataclass
class ManifestStatus:
    """Kết quả kiểm định tính toàn vẹn của `onnx_manifest.json` và mã băm SHA-256."""

    exists: bool = False
    verified: bool = False
    errors: List[str] = field(default_factory=list)
    servable_keys: Tuple[str, ...] = ()
    servable_models_count: int = 0
    informer_release_blocked: Optional[bool] = None
    selected_informer_adapter: Optional[str] = None
    release_gate_passed: bool = False
    models: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    raw_manifest: Dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        """Hỗ trợ truy cập thuộc tính theo khóa từ điển."""
        return getattr(self, key)


class LightweightStandardScaler:
    """
    Bộ chuẩn hóa z-score thuần NumPy tương thích `sklearn.preprocessing.StandardScaler`.

    Cho phép nạp 3 tệp scaler (`s1`, `s2`, `s2_uni`) mà không kéo `sklearn` hay `scipy`
    vào tiến trình phục vụ runtime trên VPS giới hạn RAM.
    """

    def __init__(self) -> None:
        """Khởi tạo các thuộc tính chuẩn hóa mặc định khớp cấu trúc pickle scikit-learn."""
        self.with_mean: bool = True
        self.with_std: bool = True
        self.copy: bool = True
        self.feature_names_in_: Optional[np.ndarray] = None
        self.n_features_in_: int = 0
        self.n_samples_seen_: Any = 0
        self.mean_: Optional[np.ndarray] = None
        self.var_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Khôi phục trạng thái tuần tự hóa của `StandardScaler` vào đối tượng thuần NumPy."""
        clean_state = dict(state)
        clean_state.pop("_sklearn_version", None)
        self.__dict__.update(clean_state)

    def transform(self, x_values: Any) -> np.ndarray:
        """Thực hiện chuẩn hóa z-score `(X - mean_) / scale_` trên mảng hoặc DataFrame 2 chiều."""
        if hasattr(x_values, "columns") and self.feature_names_in_ is not None:
            expected_cols = tuple(str(col) for col in self.feature_names_in_)
            actual_cols = tuple(str(col) for col in x_values.columns)
            if actual_cols != expected_cols:
                raise ValueError(
                    f"Thứ tự cột đầu vào không khớp feature_names_in_: "
                    f"{actual_cols} != {expected_cols}"
                )

        arr = np.asarray(x_values, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"Kỳ vọng đầu vào 2 chiều (N, D), nhận được {arr.ndim} chiều."
            )

        expected_dim = (
            int(self.n_features_in_)
            if self.n_features_in_ > 0
            else (
                len(self.mean_)
                if self.mean_ is not None
                else (len(self.scale_) if self.scale_ is not None else arr.shape[1])
            )
        )
        if arr.shape[1] != expected_dim:
            raise ValueError(
                f"Số đặc trưng đầu vào ({arr.shape[1]}) không khớp bộ scaler ({expected_dim})."
            )

        out = np.array(arr, dtype=np.float64, copy=True)
        if self.with_mean and self.mean_ is not None:
            out -= np.asarray(self.mean_, dtype=np.float64)
        if self.with_std and self.scale_ is not None:
            out /= np.asarray(self.scale_, dtype=np.float64)
        return out


class _ScalerShimNumpyUnpickler(npk.NumpyUnpickler):
    """Unpickler thay thế `StandardScaler` của scikit-learn bằng `LightweightStandardScaler`."""

    def find_class(self, module: str, name: str) -> Any:
        """Ánh xạ `sklearn.*.StandardScaler` sang lớp thuần NumPy; giữ nguyên các kiểu cơ sở khác."""
        if module.startswith("sklearn.") and name == "StandardScaler":
            return LightweightStandardScaler
        return super().find_class(module, name)


class AssetRegistry:
    """
    Bộ đăng ký và xác thực tài nguyên trung tâm cho hệ thống Observatory.

    Chịu trách nhiệm:
    - Phân giải đường dẫn giữa `OBSERVATORY_ASSETS_DIR` (VPS) và cấu trúc repo (Local/Docker).
    - Xác thực `onnx_manifest.json`, kiểm tra mã băm SHA-256 của từng tệp mô hình `servable: true`.
    - Kiểm tra allowlist phục vụ cho cả ONNX (Cấp 1) và PyTorch (Cấp 2).
    - Nạp và kiểm định nghiêm ngặt thứ tự cột của bộ 3 scaler `s1`, `s2`, `s2_uni`.
    - Tính toán 8 cờ `CapabilitiesSchema` kèm danh sách tài nguyên còn thiếu.
    """

    ARENA_REQUIRED_FILES: Tuple[Tuple[str, str], ...] = (
        ("ablation", "ablation1_multivariate_vs_univariate_H24.csv"),
        ("ablation", "ablation2_multi_horizon_H24_48_96_192.csv"),
        ("ablation", "ablation3_informer_probsparse_vs_full.csv"),
        ("reports", "before_vs_after_by_model_multivariate_H24.csv"),
        ("reports", "before_vs_after_by_station_multivariate_H24.csv"),
    )

    def __init__(self, config: Optional[ObservatoryConfig] = None) -> None:
        """
        Khởi tạo `AssetRegistry` với đối tượng `ObservatoryConfig`.

        Tham số:
            config (Optional[ObservatoryConfig]): Cấu hình trung tâm (tự khởi tạo mặc định nếu None).
        """
        self.config: ObservatoryConfig = config if config is not None else ObservatoryConfig()
        self._cached_scalers: Optional[ScalerBundle] = None
        self._scalers_lock: threading.Lock = threading.Lock()
        self._sha256_lock: threading.Lock = threading.Lock()
        self._sha256_cache: Dict[str, Tuple[int, int, str]] = {}

    @staticmethod
    def _pick_first_existing(candidates: List[Path], default_idx: int = 0) -> Path:
        """Chọn đường dẫn đầu tiên tồn tại trên đĩa; nếu không có, trả về ứng viên mặc định."""
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[default_idx]

    @staticmethod
    def _compute_file_sha256(path: Path) -> str:
        """Tính mã băm SHA-256 (hex viết thường) của tệp trên đĩa theo từng khối 64 KiB."""
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(65536)
                if not chunk:
                    break
                hasher.update(chunk)
        return hasher.hexdigest().lower()

    def invalidate_sha256_cache(self, path: Optional[Path] = None) -> None:
        """Xóa bộ nhớ đệm mã băm SHA-256 cho một tệp cụ thể hoặc toàn bộ kho đệm."""
        with self._sha256_lock:
            if path is None:
                self._sha256_cache.clear()
            else:
                self._sha256_cache.pop(str(path.resolve()), None)

    def get_cached_file_sha256(self, path: Path) -> str:
        """
        Trả về mã băm SHA-256 từ bộ nhớ đệm (khóa theo đường dẫn thực + `(st_size, st_mtime_ns)`),
        tự động tính lại an toàn đa luồng nếu tệp thay đổi trên đĩa.
        """
        resolved = path.resolve()
        st = resolved.stat()
        st_size = int(st.st_size)
        st_mtime_ns = int(st.st_mtime_ns)
        cache_key = str(resolved)

        with self._sha256_lock:
            cached = self._sha256_cache.get(cache_key)
            if cached is not None and cached[0] == st_size and cached[1] == st_mtime_ns:
                return cached[2]
            digest = self._compute_file_sha256(resolved)
            self._sha256_cache[cache_key] = (st_size, st_mtime_ns, digest)
            return digest

    def resolve_paths(self) -> ResolvedAssetPaths:
        """
        Phân giải toàn bộ đường dẫn tài nguyên với thứ tự ưu tiên:
        1. `OBSERVATORY_ASSETS_DIR` (`self.config.assets_dir`) cho các tài nguyên rời trên VPS.
        2. Thư mục `self.config.course_project_dir` (hoặc `/app/outputs`, `/app/data` trong Docker).
        3. Đối với tài nguyên tĩnh đóng sẵn trong image/git (`configs/stations_wgs84.json`,
           `outputs/reports/`, `outputs/ablation/`, `docs/reports/WP04_Summary_261123_2140.md`),
           nếu không có trong `course_project_dir` tùy biến (như `tmp_path` ở kiểm thử Cấp 0)
           sẽ fallback về kho mã nguồn gốc `ObservatoryConfig.COURSE_PROJECT_DIR`.

        Trả về:
            ResolvedAssetPaths: Đối tượng chứa các đường dẫn đã phân giải.
        """
        assets_dir = self.config.assets_dir

        # 1. Nhóm ONNX & Manifest
        onnx_candidates: List[Path] = []
        if assets_dir is not None:
            onnx_candidates.append(assets_dir / "onnx")
        onnx_candidates.append(self.config.onnx_dir)
        onnx_dir = self._pick_first_existing(onnx_candidates)

        manifest_candidates: List[Path] = []
        if assets_dir is not None:
            manifest_candidates.append(assets_dir / "onnx" / "onnx_manifest.json")
            manifest_candidates.append(assets_dir / "onnx_manifest.json")
        manifest_candidates.append(self.config.onnx_manifest_path)
        onnx_manifest_path = self._pick_first_existing(manifest_candidates)

        # 2. Nhóm Web Cache
        web_cache_candidates: List[Path] = []
        if assets_dir is not None:
            web_cache_candidates.append(assets_dir / "web_cache")
        web_cache_candidates.append(self.config.web_cache_dir)
        web_cache_dir = self._pick_first_existing(web_cache_candidates)

        telemetry_parquet_path = self._pick_first_existing(
            [web_cache_dir / "telemetry_test.parquet", self.config.telemetry_parquet_path]
        )
        smog_episodes_path = self._pick_first_existing(
            [web_cache_dir / "smog_episodes.json", self.config.smog_episodes_path]
        )
        imputation_stats_path = self._pick_first_existing(
            [web_cache_dir / "imputation_stats_wp01.json", self.config.imputation_stats_path]
        )
        xai_interactive_path = self._pick_first_existing(
            [web_cache_dir / "xai_interactive.json", self.config.xai_interactive_path]
        )

        # 3. Nhóm 3 Scaler (s1, s2, s2_uni)
        s1_candidates: List[Path] = []
        s2_candidates: List[Path] = []
        s2_uni_candidates: List[Path] = []
        if assets_dir is not None:
            s1_candidates.append(assets_dir / "scalers" / "standard_scaler.pkl")
            s2_candidates.append(assets_dir / "scalers" / "scaler_12stations_multivariate.joblib")
            s2_uni_candidates.append(assets_dir / "scalers" / "scaler_12stations_univariate.joblib")
        s1_candidates.append(self.config.preprocess_data_dir / "standard_scaler.pkl")
        s2_candidates.append(self.config.global_ckpt_dir / "scaler_12stations_multivariate.joblib")
        s2_uni_candidates.append(
            self.config.global_ckpt_dir / "scaler_12stations_univariate.joblib"
        )

        s1_scaler_path = self._pick_first_existing(s1_candidates)
        s2_scaler_path = self._pick_first_existing(s2_candidates)
        s2_uni_scaler_path = self._pick_first_existing(s2_uni_candidates)

        # 4. Nhóm dữ liệu test.csv, raw_data_dir, checkpoints & sample CSV
        test_csv_candidates: List[Path] = []
        if assets_dir is not None:
            test_csv_candidates.append(assets_dir / "preprocess" / "test.csv")
        test_csv_candidates.append(self.config.preprocess_data_dir / "test.csv")
        test_csv_path = self._pick_first_existing(test_csv_candidates)

        raw_dir_candidates: List[Path] = []
        if assets_dir is not None:
            raw_dir_candidates.append(assets_dir / "raw")
        raw_dir_candidates.append(self.config.raw_data_dir)
        raw_data_dir = self._pick_first_existing(raw_dir_candidates)

        ckpt_dir_candidates: List[Path] = []
        if assets_dir is not None:
            ckpt_dir_candidates.append(assets_dir / "checkpoints")
        ckpt_dir_candidates.append(self.config.checkpoints_dir)
        checkpoints_dir = self._pick_first_existing(ckpt_dir_candidates)
        global_ckpt_dir = checkpoints_dir / "global"
        station_ckpt_dir = checkpoints_dir / "stations"

        sample_csv_path: Optional[Path] = None
        sample_candidates: List[Path] = []
        if assets_dir is not None:
            sample_candidates.append(assets_dir / "samples" / "PRSA_Data_Dongsi_sample.csv")
            sample_candidates.append(
                assets_dir / "samples" / "PRSA_Data_Dongsi_20130301-20170228.csv"
            )
            samples_subdir = assets_dir / "samples"
            if samples_subdir.exists():
                sample_candidates.extend(sorted(samples_subdir.glob("*.csv")))
        sample_candidates.append(raw_data_dir / "PRSA_Data_Dongsi_20130301-20170228.csv")
        if raw_data_dir.exists():
            sample_candidates.extend(sorted(raw_data_dir.glob("PRSA_Data_*.csv")))
        for cand in sample_candidates:
            if cand.exists() and cand.is_file():
                sample_csv_path = cand
                break

        # 5. Nhóm tài nguyên tĩnh đóng sẵn trong image / git-tracked
        stations_wgs84_path = self._pick_first_existing(
            [self.config.stations_wgs84_path, ObservatoryConfig.STATIONS_WGS84_PATH]
        )
        reports_dir = self._pick_first_existing(
            [self.config.reports_dir, ObservatoryConfig.REPORTS_DIR]
        )
        ablation_dir = self._pick_first_existing(
            [self.config.ablation_dir, ObservatoryConfig.ABLATION_DIR]
        )
        wp04_summary_md_path = self._pick_first_existing(
            [self.config.wp04_summary_md_path, ObservatoryConfig.WP04_SUMMARY_MD_PATH]
        )
        web_dist_dir = self._pick_first_existing(
            [self.config.web_dist_dir, ObservatoryConfig.WEB_DIST_DIR]
        )

        return ResolvedAssetPaths(
            onnx_dir=onnx_dir,
            onnx_manifest_path=onnx_manifest_path,
            web_cache_dir=web_cache_dir,
            telemetry_parquet_path=telemetry_parquet_path,
            smog_episodes_path=smog_episodes_path,
            imputation_stats_path=imputation_stats_path,
            xai_interactive_path=xai_interactive_path,
            s1_scaler_path=s1_scaler_path,
            s2_scaler_path=s2_scaler_path,
            s2_uni_scaler_path=s2_uni_scaler_path,
            sample_csv_path=sample_csv_path,
            test_csv_path=test_csv_path,
            raw_data_dir=raw_data_dir,
            checkpoints_dir=checkpoints_dir,
            global_ckpt_dir=global_ckpt_dir,
            station_ckpt_dir=station_ckpt_dir,
            stations_wgs84_path=stations_wgs84_path,
            reports_dir=reports_dir,
            ablation_dir=ablation_dir,
            wp04_summary_md_path=wp04_summary_md_path,
            web_dist_dir=web_dist_dir,
        )

    @staticmethod
    def _normalize_manifest_models(raw_manifest: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Chuẩn hóa khối `models` / `checkpoints` trong manifest về từ điển ánh xạ `model_key -> entry`."""
        raw_models = (
            raw_manifest.get("models")
            or raw_manifest.get("checkpoints")
            or raw_manifest.get("records")
            or {}
        )
        normalized: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw_models, dict):
            for key, entry in raw_models.items():
                if isinstance(entry, dict):
                    entry_copy = dict(entry)
                    entry_copy.setdefault("model_key", str(key))
                    normalized[str(key)] = entry_copy
        elif isinstance(raw_models, list):
            for entry in raw_models:
                if isinstance(entry, dict):
                    key = str(entry.get("model_key") or entry.get("key") or "").strip()
                    if key:
                        entry_copy = dict(entry)
                        entry_copy["model_key"] = key
                        normalized[key] = entry_copy
        return normalized

    def _locate_onnx_file(
        self, paths: ResolvedAssetPaths, model_key: str, entry: Dict[str, Any]
    ) -> Optional[Path]:
        """Tìm tệp `.onnx` trên đĩa ứng với mục cấu hình trong `onnx_manifest.json`."""
        rel_ref = (
            entry.get("onnx_path")
            or entry.get("onnx_file")
            or entry.get("filename")
            or entry.get("path")
        )
        candidates: List[Path] = []
        if rel_ref:
            rel_path = Path(str(rel_ref))
            if rel_path.is_absolute():
                candidates.append(rel_path)
            else:
                candidates.append(paths.onnx_dir / rel_path.name)
                candidates.append(paths.onnx_dir / rel_path)
                candidates.append(self.config.course_project_dir / rel_path)
        candidates.append(paths.onnx_dir / f"{model_key}.onnx")
        for cand in candidates:
            if cand.exists() and cand.is_file():
                return cand
        return None

    def _locate_pt_file(
        self, paths: ResolvedAssetPaths, model_key: str, entry: Dict[str, Any]
    ) -> Optional[Path]:
        """Tìm tệp checkpoint `.pt` trên đĩa phục vụ chế độ fallback Cấp 2 (`ENGINE=pytorch`)."""
        pt_ref = entry.get("pt_path") or entry.get("checkpoint_path")
        candidates: List[Path] = []
        if pt_ref:
            pt_path = Path(str(pt_ref))
            if pt_path.is_absolute():
                candidates.append(pt_path)
            else:
                candidates.append(self.config.course_project_dir / pt_path)
                candidates.append(paths.checkpoints_dir / pt_path.name)

        model = str(entry.get("model", "")).strip().lower()
        mode = str(entry.get("mode", "multivariate")).strip().lower()
        horizon = entry.get("horizon", 24)
        variant = str(entry.get("variant", "pretrained")).strip().lower()
        station = entry.get("station")
        seed = entry.get("seed")
        seed_val = int(seed) if seed is not None else 42

        if model:
            if variant == "finetuned" and station:
                station_dir = paths.station_ckpt_dir / str(station)
                candidates.append(
                    station_dir / f"{model}_wp03_{mode}_H{horizon}_seed{seed_val}_finetuned.pt"
                )
                if seed_val != 42:
                    candidates.append(
                        station_dir / f"{model}_wp03_{mode}_H{horizon}_seed42_finetuned.pt"
                    )
                candidates.append(
                    station_dir / f"{model}_wp03_{mode}_H{horizon}_finetuned.pt"
                )
                candidates.append(
                    station_dir / f"{model}_{mode}_H{horizon}_finetuned.pt"
                )
            else:
                candidates.append(
                    paths.global_ckpt_dir / f"{model}_{mode}_H{horizon}_pretrained.pt"
                )
                candidates.append(
                    paths.global_ckpt_dir
                    / f"{model}_{mode}_H{horizon}_seed{seed_val}_pretrained.pt"
                )

        for cand in candidates:
            if cand.exists() and cand.is_file():
                return cand
        return None

    def _read_manifest_bundle(
        self, paths: ResolvedAssetPaths
    ) -> Tuple[bool, Optional[str], Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """
        Đọc và phân tích cấu trúc JSON của `onnx_manifest.json` mà KHÔNG băm lại toàn bộ
        tệp `.onnx` / `.pt` trên đĩa.
        """
        manifest_path = paths.onnx_manifest_path
        if not manifest_path.exists() or not manifest_path.is_file():
            return (
                False,
                f"Không tìm thấy onnx_manifest.json tại: {manifest_path}",
                {},
                {},
            )

        try:
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return (
                True,
                f"Lỗi đọc JSON trong onnx_manifest.json: {exc}",
                {},
                {},
            )

        if not isinstance(raw_manifest, dict):
            return (
                True,
                "Nội dung onnx_manifest.json phải là một đối tượng JSON.",
                {},
                {},
            )

        models_map = self._normalize_manifest_models(raw_manifest)
        if not models_map:
            return (
                True,
                "onnx_manifest.json không chứa bất kỳ mục mô hình nào.",
                raw_manifest,
                {},
            )
        return True, None, raw_manifest, models_map

    def _verify_single_model_entry(
        self,
        paths: ResolvedAssetPaths,
        model_key: str,
        entry: Dict[str, Any],
    ) -> Tuple[bool, Optional[str]]:
        """
        Xác thực sự tồn tại và mã băm SHA-256 trên đĩa cho duy nhất một `model_key`
        (`servable == True`), sử dụng bộ đệm SHA-256 theo `(st_size, st_mtime_ns)`.
        """
        expected_onnx_sha = str(
            entry.get("onnx_sha256") or entry.get("sha256") or ""
        ).strip().lower()
        expected_pt_sha = str(
            entry.get("pt_sha256") or entry.get("checkpoint_sha256") or ""
        ).strip().lower()

        onnx_file = self._locate_onnx_file(paths, model_key, entry)
        pt_file = self._locate_pt_file(paths, model_key, entry)

        if onnx_file is not None:
            if not expected_onnx_sha:
                return False, f"Thiếu mã băm SHA-256 trong manifest cho {model_key}."
            actual_sha = self.get_cached_file_sha256(onnx_file)
            if actual_sha != expected_onnx_sha:
                return False, (
                    f"Sai khớp mã băm SHA-256 cho {model_key} ({onnx_file.name}): "
                    f"kỳ vọng {expected_onnx_sha}, thực tế {actual_sha}."
                )
            return True, None
        if self.config.engine_mode == "pytorch" and pt_file is not None:
            if expected_pt_sha:
                actual_pt_sha = self.get_cached_file_sha256(pt_file)
                if actual_pt_sha != expected_pt_sha:
                    return False, (
                        f"Sai khớp mã băm SHA-256 checkpoint PyTorch cho {model_key}: "
                        f"kỳ vọng {expected_pt_sha}, thực tế {actual_pt_sha}."
                    )
            return True, None
        return False, f"Không tìm thấy tệp mô hình phục vụ trên đĩa cho khóa {model_key}."

    def verify_manifest(self) -> ManifestStatus:
        """
        Đọc và xác thực `onnx_manifest.json` cùng mã băm SHA-256 của toàn bộ mô hình `servable: true`.

        Quy tắc xác thực:
        - Tệp `onnx_manifest.json` phải tồn tại và là JSON hợp lệ.
        - Với mỗi mục có `servable == True`:
          - Nếu có tệp `.onnx` trên đĩa (hoặc `engine_mode != 'pytorch'`): bắt buộc tệp `.onnx`
            tồn tại và khớp mã băm SHA-256 (`onnx_sha256` hoặc `sha256`).
          - Nếu chạy ở chế độ `engine_mode == 'pytorch'` và không mount tệp `.onnx`, cho phép
            xác thực qua tệp `.pt` (và kiểm tra `pt_sha256` / `checkpoint_sha256` nếu được khai báo).

        Trả về:
            ManifestStatus: Kết quả kiểm định manifest và danh sách khóa mô hình phục vụ được.
        """
        paths = self.resolve_paths()
        exists, parse_err, raw_manifest, models_map = self._read_manifest_bundle(paths)
        if not exists:
            return ManifestStatus(
                exists=False,
                verified=False,
                errors=[str(parse_err or "Không tìm thấy onnx_manifest.json.")],
            )
        if parse_err is not None:
            return ManifestStatus(
                exists=True,
                verified=False,
                errors=[parse_err],
                raw_manifest=raw_manifest,
            )

        errors: List[str] = []
        verified_servable_keys: List[str] = []

        for model_key, entry in models_map.items():
            if not bool(entry.get("servable", False)):
                continue
            ok, entry_err = self._verify_single_model_entry(paths, model_key, entry)
            if ok:
                verified_servable_keys.append(model_key)
            elif entry_err:
                errors.append(entry_err)

        gate_summary = raw_manifest.get("release_gate_summary")
        if isinstance(gate_summary, dict):
            expected_keys = set(gate_summary.get("expected_keys", []))
            passed_keys = set(gate_summary.get("passed_keys", []))
            failed_keys = list(gate_summary.get("failed_keys", []))
            missing_keys = list(gate_summary.get("missing_keys", []))
            skipped_keys = list(gate_summary.get("skipped_keys", []))
            release_gate_passed = (
                bool(expected_keys)
                and passed_keys == expected_keys
                and len(failed_keys) == 0
                and len(missing_keys) == 0
                and len(skipped_keys) == 0
            )
        else:
            release_gate_passed = len(errors) == 0 and len(verified_servable_keys) > 0

        is_verified = len(errors) == 0 and len(verified_servable_keys) > 0
        informer_blocked = raw_manifest.get("informer_release_blocked")
        selected_adapter = raw_manifest.get("selected_informer_adapter")

        return ManifestStatus(
            exists=True,
            verified=is_verified,
            errors=errors,
            servable_keys=tuple(verified_servable_keys),
            servable_models_count=len(verified_servable_keys),
            informer_release_blocked=bool(informer_blocked)
            if informer_blocked is not None
            else None,
            selected_informer_adapter=str(selected_adapter) if selected_adapter else None,
            release_gate_passed=release_gate_passed,
            models=models_map,
            raw_manifest=raw_manifest,
        )

    @staticmethod
    def _evaluate_manifest_entry_allowlist(
        model: str,
        entry: Optional[Dict[str, Any]],
        informer_release_blocked: Optional[bool],
    ) -> Tuple[bool, Optional[str]]:
        """Kiểm tra chính sách allowlist (`servable`, `blocked_no_common_adapter`) cho một mục manifest."""
        if entry is None:
            if (
                str(model).strip().lower() == "informer"
                and informer_release_blocked is True
            ):
                return False, "blocked_no_common_adapter"
            return False, "model_key_not_in_manifest"

        if not bool(entry.get("servable", False)):
            reason = (
                entry.get("release_status")
                or entry.get("reason")
                or entry.get("drift_status")
                or entry.get("parity_status")
            )
            if (
                str(model).strip().lower() == "informer"
                and informer_release_blocked is True
                and (not reason or str(reason) in {"failed", "failed_no_common_adapter", "blocked"})
            ):
                reason = "blocked_no_common_adapter"
            return False, str(reason or "model_not_servable")

        return True, None

    def check_model_servable_in_status(
        self,
        status: ManifestStatus,
        model: str,
        mode: str,
        horizon: int,
        variant: str,
        station: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Kiểm tra allowlist và tính toàn vẹn trực tiếp trên `ManifestStatus` đã xác thực sẵn."""
        station_arg = station if str(variant).strip().lower() == "finetuned" else None
        model_key = ObservatoryConfig.make_model_key(
            model=model,
            mode=mode,
            horizon=horizon,
            variant=variant,
            station=station_arg,
        )
        if not status.exists:
            return False, "manifest_missing"
        if not status.models:
            return False, "manifest_invalid"

        entry = status.models.get(model_key)
        allowed, reason = self._evaluate_manifest_entry_allowlist(
            model=model,
            entry=entry,
            informer_release_blocked=status.informer_release_blocked,
        )
        if not allowed:
            return False, reason
        if model_key not in status.servable_keys:
            return False, "artifact_integrity_failed"
        return True, None

    def check_model_servable_and_get_entry(
        self,
        model: str,
        mode: str,
        horizon: int,
        variant: str,
        station: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], Optional[Dict[str, Any]]]:
        """
        Kiểm tra allowlist + toàn vẹn SHA-256 cho đúng một cấu hình mô hình và trả về kèm `entry`
        mà không băm lại toàn bộ các mô hình khác trong manifest.
        """
        station_arg = station if str(variant).strip().lower() == "finetuned" else None
        model_key = ObservatoryConfig.make_model_key(
            model=model,
            mode=mode,
            horizon=horizon,
            variant=variant,
            station=station_arg,
        )
        paths = self.resolve_paths()
        exists, parse_err, raw_manifest, models_map = self._read_manifest_bundle(paths)
        if not exists:
            return False, "manifest_missing", None
        if parse_err is not None or not models_map:
            return False, "manifest_invalid", None

        informer_blocked = raw_manifest.get("informer_release_blocked")
        informer_blocked_opt = (
            bool(informer_blocked) if informer_blocked is not None else None
        )
        entry = models_map.get(model_key)
        allowed, reason = self._evaluate_manifest_entry_allowlist(
            model=model,
            entry=entry,
            informer_release_blocked=informer_blocked_opt,
        )
        if not allowed:
            return False, reason, entry

        integrity_ok, _ = self._verify_single_model_entry(paths, model_key, entry or {})
        if not integrity_ok:
            return False, "artifact_integrity_failed", entry
        return True, None, entry

    def is_model_servable(
        self,
        model: str,
        mode: str,
        horizon: int,
        variant: str,
        station: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        """
        Kiểm tra một cấu hình mô hình có nằm trong allowlist `servable == True` và toàn vẹn SHA-256 hay không.

        Tham số:
            model (str): Kiến trúc mô hình ('patchtst', 'informer', 'dlinear', 'lstm').
            mode (str): Chế độ đặc trưng ('multivariate' hoặc 'univariate').
            horizon (int): Tầm dự báo H ∈ {24, 48, 96, 192}.
            variant (str): Biến thể ('pretrained' hoặc 'finetuned').
            station (Optional[str]): Tên trạm quan trắc (khi `variant == 'finetuned'`).

        Trả về:
            Tuple[bool, Optional[str]]: `(True, None)` nếu được phép phục vụ;
                                        `(False, reason_code)` nếu bị chặn hoặc thiếu tài nguyên.
        """
        servable, reason, _ = self.check_model_servable_and_get_entry(
            model=model,
            mode=mode,
            horizon=horizon,
            variant=variant,
            station=station,
        )
        return servable, reason

    def get_model_manifest_entry(
        self,
        model: str,
        mode: str,
        horizon: int,
        variant: str,
        station: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Lấy bản ghi chi tiết của một mô hình từ `onnx_manifest.json` mà không quét lại toàn bộ tệp."""
        station_arg = station if str(variant).strip().lower() == "finetuned" else None
        model_key = ObservatoryConfig.make_model_key(
            model=model,
            mode=mode,
            horizon=horizon,
            variant=variant,
            station=station_arg,
        )
        paths = self.resolve_paths()
        exists, parse_err, _, models_map = self._read_manifest_bundle(paths)
        if not exists or parse_err is not None:
            return None
        return models_map.get(model_key)

    def get_manifest_metadata(self) -> Tuple[Optional[bool], Optional[str]]:
        """Đọc nhanh cờ `informer_release_blocked` và `selected_informer_adapter` từ manifest."""
        paths = self.resolve_paths()
        exists, parse_err, raw_manifest, _ = self._read_manifest_bundle(paths)
        if not exists or parse_err is not None:
            return None, None
        informer_blocked = raw_manifest.get("informer_release_blocked")
        selected_adapter = raw_manifest.get("selected_informer_adapter")
        return (
            bool(informer_blocked) if informer_blocked is not None else None,
            str(selected_adapter) if selected_adapter else None,
        )

    def resolve_onnx_model_path(
        self,
        model_key: str,
        entry: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Trả về đường dẫn tệp `.onnx` cho `model_key` mà không băm lại toàn bộ manifest."""
        paths = self.resolve_paths()
        if entry is None:
            exists, parse_err, _, models_map = self._read_manifest_bundle(paths)
            resolved_entry = models_map.get(model_key, {}) if exists and parse_err is None else {}
        else:
            resolved_entry = entry
        onnx_file = self._locate_onnx_file(paths, model_key, resolved_entry)
        if onnx_file is None:
            raise FileNotFoundError(f"Không tìm thấy tệp ONNX cho khóa mô hình: {model_key}")
        return onnx_file

    def resolve_pytorch_checkpoint_path(
        self,
        model: str,
        mode: str,
        horizon: int,
        variant: str,
        station: Optional[str] = None,
        seed: int = 42,
    ) -> Path:
        """
        Trả về đường dẫn tệp `.pt` cho chế độ fallback PyTorch (Cấp 2).

        Với checkpoint fine-tune theo trạm, ưu tiên định dạng v3 có hậu tố
        `_seed<seed>_finetuned.pt` (mặc định `seed=42`) trước khi fallback sang
        `_wp03_<mode>_H<H>_finetuned.pt` và `_<mode>_H<H>_finetuned.pt`.
        """
        station_arg = station if str(variant).strip().lower() == "finetuned" else None
        model_key = ObservatoryConfig.make_model_key(
            model=model,
            mode=mode,
            horizon=horizon,
            variant=variant,
            station=station_arg,
        )
        paths = self.resolve_paths()
        exists, parse_err, _, models_map = self._read_manifest_bundle(paths)
        default_entry: Dict[str, Any] = {
            "model": model,
            "mode": mode,
            "horizon": horizon,
            "variant": variant,
            "station": station_arg,
            "seed": seed,
        }
        manifest_entry = (
            models_map.get(model_key) if exists and parse_err is None else None
        )
        entry: Dict[str, Any] = (
            {**default_entry, **manifest_entry}
            if isinstance(manifest_entry, dict)
            else default_entry
        )
        if seed != 42 or "seed" not in entry:
            entry["seed"] = seed
        pt_file = self._locate_pt_file(paths, model_key, entry)
        if pt_file is None:
            raise FileNotFoundError(f"Không tìm thấy checkpoint PyTorch cho khóa: {model_key}")
        return pt_file

    @staticmethod
    def _load_scaler_file(scaler_path: Path) -> Any:
        """
        Nạp tệp scaler `.pkl`/`.joblib` qua `_ScalerShimNumpyUnpickler` để tránh import `sklearn`/`scipy`;
        tự động fallback sang `joblib.load()` nếu gặp định dạng tương thích cũ.
        """
        try:
            with open(scaler_path, "rb") as handle:
                with npk._validate_fileobject_and_memmap(
                    handle, os.fspath(scaler_path), None
                ) as (fobj, validated_mmap_mode):
                    if isinstance(fobj, str):
                        return joblib.load(scaler_path)
                    unpickler = _ScalerShimNumpyUnpickler(
                        os.fspath(scaler_path),
                        fobj,
                        ensure_native_byte_order=True,
                        mmap_mode=validated_mmap_mode,
                    )
                    return unpickler.load()
        except Exception:
            return joblib.load(scaler_path)

    def load_scalers(self, force_reload: bool = False) -> ScalerBundle:
        """
        Nạp và kiểm định nghiêm ngặt bộ 3 scaler (`s1`, `s2`, `s2_uni`).

        Kiểm định bắt buộc:
        - `s1` (`standard_scaler.pkl`): đúng 30 cột theo thứ tự la bàn `wd_N..wd_NNW`.
        - `s2` (`scaler_12stations_multivariate.joblib`): đúng 31 cột theo thứ tự chữ cái `wd_E..wd_WSW`,
          cột 0 là `pm2.5` với `mean = 82.1941994449807`, `scale = 80.6958469228471`.
        - `s2_uni` (`scaler_12stations_univariate.joblib`): đúng 1 cột `['pm2.5']`, khớp bit-exact
          `mean` và `scale` với cột 0 của `s2`.

        Trả về:
            ScalerBundle: Gói 3 scaler đã kiểm định.
        """
        if self._cached_scalers is not None and not force_reload:
            return self._cached_scalers

        with self._scalers_lock:
            if self._cached_scalers is not None and not force_reload:
                return self._cached_scalers

            paths = self.resolve_paths()
            for label, scaler_path in (
                ("s1 (standard_scaler.pkl)", paths.s1_scaler_path),
                ("s2 (scaler_12stations_multivariate.joblib)", paths.s2_scaler_path),
                ("s2_uni (scaler_12stations_univariate.joblib)", paths.s2_uni_scaler_path),
            ):
                if not scaler_path.exists() or not scaler_path.is_file():
                    raise FileNotFoundError(
                        f"Không tìm thấy tệp scaler {label} tại: {scaler_path}"
                    )

            s1 = self._load_scaler_file(paths.s1_scaler_path)
            s2 = self._load_scaler_file(paths.s2_scaler_path)
            s2_uni = self._load_scaler_file(paths.s2_uni_scaler_path)

            s1_cols = tuple(str(c) for c in getattr(s1, "feature_names_in_", ()))
            s2_cols = tuple(str(c) for c in getattr(s2, "feature_names_in_", ()))
            s2_uni_cols = tuple(str(c) for c in getattr(s2_uni, "feature_names_in_", ()))

            if s1_cols != S1_EXPECTED_FEATURES:
                raise ValueError(
                    f"Danh sách 30 cột của scaler s1 không khớp chuẩn la bàn: {s1_cols}"
                )
            if s2_cols != S2_EXPECTED_FEATURES:
                raise ValueError(
                    f"Danh sách 31 cột của scaler s2 không khớp chuẩn chữ cái: {s2_cols}"
                )
            if s2_uni_cols != S2_UNI_EXPECTED_FEATURES:
                raise ValueError(
                    f"Danh sách cột của scaler s2_uni phải là ('pm2.5',), nhận được: {s2_uni_cols}"
                )

            s2_mean0 = float(s2.mean_[0])
            s2_scale0 = float(s2.scale_[0])
            s2_uni_mean0 = float(s2_uni.mean_[0])
            s2_uni_scale0 = float(s2_uni.scale_[0])

            if not (
                math.isclose(s2_mean0, ObservatoryConfig.S2_PM25_MEAN, rel_tol=1e-9)
                and math.isclose(s2_scale0, ObservatoryConfig.S2_PM25_SCALE, rel_tol=1e-9)
            ):
                raise ValueError(
                    f"Thông số mean/scale của s2 ({s2_mean0}, {s2_scale0}) không khớp chuẩn "
                    f"({ObservatoryConfig.S2_PM25_MEAN}, {ObservatoryConfig.S2_PM25_SCALE})."
                )

            if not (
                math.isclose(s2_mean0, s2_uni_mean0, rel_tol=1e-12)
                and math.isclose(s2_scale0, s2_uni_scale0, rel_tol=1e-12)
            ):
                raise ValueError("Thông số mean/scale giữa s2 và s2_uni không khớp nhau.")

            bundle = ScalerBundle(
                s1=s1,
                s2=s2,
                s2_uni=s2_uni,
                s1_features=s1_cols,
                s2_features=s2_cols,
                s2_uni_features=s2_uni_cols,
                pm25_mean=s2_mean0,
                pm25_scale=s2_scale0,
            )
            self._cached_scalers = bundle
            return bundle

    def load_imputation_stats(self) -> Dict[str, Any]:
        """Đọc tệp thống kê điền khuyết `imputation_stats_wp01.json` nếu có."""
        paths = self.resolve_paths()
        if not paths.imputation_stats_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy imputation_stats_wp01.json tại: {paths.imputation_stats_path}"
            )
        return json.loads(paths.imputation_stats_path.read_text(encoding="utf-8"))

    def compute_capabilities_with_manifest(
        self,
    ) -> Tuple[CapabilitiesSchema, List[str], ManifestStatus]:
        """
        Kiểm tra sự hiện diện và tính hợp lệ của toàn bộ tài nguyên để suy diễn 8 cờ `CapabilitiesSchema`,
        đồng thời trả về `ManifestStatus` để tái sử dụng trong cùng request mà không băm lại đĩa.

        Trả về:
            Tuple[CapabilitiesSchema, List[str], ManifestStatus]: Bộ `(capabilities, missing_assets, manifest_status)`.
        """
        paths = self.resolve_paths()
        missing: List[str] = []

        # 1. csv_audit luôn sẵn sàng ở mọi cấp
        csv_audit = True

        # 2. arena_metrics: kiểm tra 5 tệp CSV thực nghiệm trong outputs/ablation và outputs/reports
        arena_ok = True
        for folder_kind, filename in self.ARENA_REQUIRED_FILES:
            base = paths.ablation_dir if folder_kind == "ablation" else paths.reports_dir
            if not (base / filename).exists():
                arena_ok = False
                missing.append(f"{folder_kind}/{filename}")

        # 3. xai_archived_summary: 2 tệp JSON, 10 ảnh PNG và báo cáo WP04_Summary_261123_2140.md
        xai_archived_ok = True
        for json_name in ("shap_global_importance.json", "ig_smog_spikes_attribution.json"):
            if not (paths.reports_dir / json_name).exists():
                xai_archived_ok = False
                missing.append(f"reports/{json_name}")
        for fig_name in ObservatoryConfig.WHITELISTED_XAI_FIGURES:
            if not (paths.reports_dir / fig_name).exists():
                xai_archived_ok = False
                missing.append(f"reports/{fig_name}")
        if not paths.wp04_summary_md_path.exists():
            xai_archived_ok = False
            missing.append("docs/reports/WP04_Summary_261123_2140.md")

        # 4. xai_interactive_matrix: cần web_cache/xai_interactive.json
        xai_interactive_ok = paths.xai_interactive_path.exists()
        if not xai_interactive_ok:
            missing.append("web_cache/xai_interactive.json")

        # 5. Nguồn mặt nạ quan trắc thô cho map_replay & observed_gt_kpi
        has_parquet = paths.telemetry_parquet_path.exists()
        has_test_csv = paths.test_csv_path.exists()
        raw_csv_count = (
            len(list(paths.raw_data_dir.glob("PRSA_Data_*.csv")))
            if paths.raw_data_dir.exists()
            else 0
        )
        has_raw_dir = raw_csv_count >= len(ObservatoryConfig.PRSA_STATIONS)
        has_s1 = paths.s1_scaler_path.exists()

        if not has_parquet:
            missing.append("web_cache/telemetry_test.parquet")
        if not paths.smog_episodes_path.exists():
            missing.append("web_cache/smog_episodes.json")

        observed_gt_kpi = has_parquet or (has_test_csv and has_raw_dir)
        if not observed_gt_kpi and not has_raw_dir:
            missing.append("data/raw")

        map_replay = has_parquet or (has_test_csv and has_raw_dir and has_s1)

        # 6. Scalers & Manifest cho live_inference
        scalers_ok = True
        try:
            self.load_scalers()
        except Exception:
            scalers_ok = False
            missing.append("scalers")

        manifest_status = self.verify_manifest()
        if not manifest_status.verified:
            missing.append("onnx/onnx_manifest.json")

        if not paths.imputation_stats_path.exists():
            missing.append("web_cache/imputation_stats_wp01.json")

        has_station_history_source = has_parquet or has_test_csv
        if not has_station_history_source:
            missing.append("data/preprocess/test.csv")

        live_inference = (
            manifest_status.verified
            and manifest_status.servable_models_count > 0
            and scalers_ok
            and has_station_history_source
        )

        # 7. csv_sample_available
        csv_sample_available = (
            paths.sample_csv_path is not None and paths.sample_csv_path.exists()
        )
        if not csv_sample_available:
            missing.append("samples/PRSA_Data_sample.csv")

        capabilities = CapabilitiesSchema(
            map_replay=map_replay,
            live_inference=live_inference,
            observed_gt_kpi=observed_gt_kpi,
            xai_archived_summary=xai_archived_ok,
            xai_interactive_matrix=xai_interactive_ok,
            arena_metrics=arena_ok,
            csv_audit=csv_audit,
            csv_sample_available=csv_sample_available,
        )
        return capabilities, missing, manifest_status

    def compute_capabilities(self) -> Tuple[CapabilitiesSchema, List[str]]:
        """
        Kiểm tra sự hiện diện và tính hợp lệ của toàn bộ tài nguyên để suy diễn 8 cờ `CapabilitiesSchema`.

        Trả về:
            Tuple[CapabilitiesSchema, List[str]]: Cặp `(capabilities, missing_assets)`.
        """
        capabilities, missing, _ = self.compute_capabilities_with_manifest()
        return capabilities, missing

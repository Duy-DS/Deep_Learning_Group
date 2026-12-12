"""
Kịch bản chuẩn bị toàn bộ tài nguyên ngoại tuyến (Offline Asset Preparation),
đánh giá cổng Drift 17/17 Informer trên `dev.csv`, kiểm định cổng phát hành `V1`
(chống lỗ hổng mẫu số rỗng), xuất mô hình ONNX `opset=17` và tái lập ma trận XAI `V3`
cho hệ thống Beijing PM2.5 Atmospheric Observatory (Task 5 — BPM25_T0502).

Đảm bảo:
- 100% lập trình hướng đối tượng (OOP) kèm docstring tiếng Việt chuẩn.
- Tuyệt đối không chỉnh sửa mã nguồn hay ghi đè báo cáo thuộc quyền sở hữu WP01–WP04.
- Đánh giá đủ 17/17 checkpoint `Informer` cho cả 2 ứng viên adapter tất định
  (`FixedIndexProbSparse` và `FullKeyEq4ProbSparse`) chỉ trên `data/preprocess/dev.csv`.
- Khóa tập `expected_release_keys` TRƯỚC khi chạy export/parity và tính `servable` SAU
  khi ghi nhận `drift_status` và `parity_status`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import sys
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import captum
import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from torch.onnx._internal.torchscript_exporter import symbolic_helper, symbolic_opset9

COURSE_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(COURSE_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(COURSE_PROJECT_DIR))


def _configure_pytorch_onnx_opset17_environment() -> None:
    """
    Cấu hình môi trường xuất ONNX `opset=17` cho PyTorch 2.x (không chỉnh sửa mã nguồn WP01–WP04):
    1. Tắt fused fast-path `aten::_native_multi_head_attention` của `nn.MultiheadAttention`
       trong Decoder của `InformerModel` bằng `torch.backends.mha.set_fastpath_enabled(False)`.
    2. Chuẩn hóa chỉ số chiều âm (`dimension < 0`) trong `aten::unfold` của `PatchTSTModel`
       để tránh lỗi `Unsqueeze`/`Concat` sai trục trong TorchScript ONNX symbolic.
    """
    if hasattr(torch.backends, "mha") and hasattr(
        torch.backends.mha, "set_fastpath_enabled"
    ):
        torch.backends.mha.set_fastpath_enabled(False)

    orig_unfold_fn = getattr(
        symbolic_opset9.unfold, "__wrapped__", symbolic_opset9.unfold
    )

    @symbolic_helper.parse_args("v", "i", "i", "i")
    def _normalized_onnx_unfold(
        g: Any, input_val: Any, dimension: int, size: int, step: int
    ) -> Any:
        sizes = symbolic_helper._get_tensor_sizes(input_val)
        if sizes is not None and dimension < 0:
            dimension = dimension + len(sizes)
        return orig_unfold_fn(g, input_val, dimension, size, step)

    for opset_ver in range(9, 19):
        torch.onnx.register_custom_op_symbolic(
            "aten::unfold", _normalized_onnx_unfold, opset_ver
        )


_configure_pytorch_onnx_opset17_environment()

from src.app.asset_registry import (
    S1_EXPECTED_FEATURES,
    S2_EXPECTED_FEATURES,
    AssetRegistry,
    ScalerBundle,
)
from src.app.config import ObservatoryConfig
from src.app.data_repository import SmogEpisodeCatalog, TimestampNormalizer
from src.app.onnx_engine import OnnxForecastEngine
from src.app.pytorch_engine import (
    InformerDeterministicPatcher,
    load_serving_pytorch_model,
)
from src.app.schemas import XAIReconstructionProvenance
from src.data_pipeline.dataset import make_sliding_windows
from src.data_pipeline.preprocess import (
    CONTINUOUS_COLS,
    TARGET_COL,
    split_chronological_per_station,
)
from src.xai.ig_explainer import (
    IGExplainer,
    extract_spikes_and_normal_windows,
    load_model_and_checkpoint,
)


@dataclass
class AdapterSelectionDecision:
    """
    Quyết định lựa chọn adapter tất định chung cho toàn khối 17 checkpoint Informer.

    Thuộc tính:
        eligible_a (bool): True nếu ứng viên A (`FixedIndexProbSparse`) đạt `drift_pct <= +2.0%` trên cả 17/17 checkpoint.
        eligible_b (bool): True nếu ứng viên B (`FullKeyEq4ProbSparse`) đạt `drift_pct <= +2.0%` trên cả 17/17 checkpoint.
        max_drift_pct_a (float): Độ trôi MSE cực đại (%) của ứng viên A qua 17 checkpoint.
        max_drift_pct_b (float): Độ trôi MSE cực đại (%) của ứng viên B qua 17 checkpoint.
        mean_abs_drift_pct_a (float): Trung bình độ lớn `|drift_pct|` (%) của ứng viên A qua 17 checkpoint.
        mean_abs_drift_pct_b (float): Trung bình độ lớn `|drift_pct|` (%) của ứng viên B qua 17 checkpoint.
        informer_release_blocked (bool): True nếu không có ứng viên nào đạt đồng thời 17/17 checkpoint (chặn Fail-Closed).
        selected_informer_adapter (Optional[str]): Tên adapter được chọn hoặc `None` nếu bị chặn.
        reason (str): Mã giải thích quyết định lựa chọn hoặc nguyên nhân chặn.
    """

    eligible_a: bool
    eligible_b: bool
    max_drift_pct_a: float
    max_drift_pct_b: float
    mean_abs_drift_pct_a: float
    mean_abs_drift_pct_b: float
    informer_release_blocked: bool
    selected_informer_adapter: Optional[str]
    reason: str

    def __getitem__(self, key: str) -> Any:
        """Hỗ trợ truy cập thuộc tính theo cú pháp từ điển."""
        return getattr(self, key)

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi quyết định sang từ điển JSON-compatible."""
        return asdict(self)


@dataclass
class InformerDriftGateResult:
    """
    Kết quả đánh giá cổng Drift trên `dev.csv` cho toàn bộ 17/17 checkpoint Informer.

    Thuộc tính:
        decision (AdapterSelectionDecision): Quyết định lựa chọn adapter chung hoặc chặn Fail-Closed.
        per_checkpoint (Dict[str, Dict[str, Any]]): Bảng số đo chi tiết của từng checkpoint trong 17 Informer.
        orig_seeds (List[int]): Danh sách 10 seed đối chứng ngẫu nhiên gốc `[101..110]`.
        sampling_seed (int): Hạt giống lấy mẫu cửa sổ đánh giá (`42`).
        max_allowed_drift_pct (float): Ngưỡng độ trôi MSE tối đa cho phép (`+2.0%`).
    """

    decision: AdapterSelectionDecision
    per_checkpoint: Dict[str, Dict[str, Any]]
    orig_seeds: List[int] = field(
        default_factory=lambda: [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    )
    sampling_seed: int = 42
    max_allowed_drift_pct: float = 2.0

    def __getitem__(self, key: str) -> Any:
        """Hỗ trợ truy cập thuộc tính theo cú pháp từ điển."""
        return getattr(self, key)

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi kết quả cổng drift sang từ điển JSON-compatible."""
        return {
            "decision": self.decision.to_dict(),
            "orig_seeds": list(self.orig_seeds),
            "sampling_seed": int(self.sampling_seed),
            "max_allowed_drift_pct": float(self.max_allowed_drift_pct),
            "per_checkpoint": dict(self.per_checkpoint),
        }


@dataclass
class CheckpointManifestEntry:
    """
    Bản ghi manifest chi tiết cho một khóa mô hình trong `onnx_manifest.json`.

    Tách biệt rõ 3 trường trạng thái theo Mục 3.2.4 của đặc tả v3.4:
    - `drift_status`: `'passed' | 'failed' | 'failed_no_common_adapter' | 'not_applicable'`
    - `parity_status`: `'passed' | 'failed' | 'skipped'`
    - `servable`: chỉ bằng `True` khi thuộc `expected_release_keys`, vượt qua cổng drift và đạt parity.
    """

    model_key: str
    model: str
    mode: str
    horizon: int
    variant: str
    station: Optional[str]
    drift_status: str
    parity_status: str
    release_status: str
    servable: bool
    onnx_path: Optional[str] = None
    onnx_sha256: Optional[str] = None
    pt_path: Optional[str] = None
    pt_sha256: Optional[str] = None
    serving_variant: str = ""
    selected_informer_adapter: Optional[str] = None
    max_abs_z_diff: Optional[float] = None
    max_abs_ugm3_diff: Optional[float] = None
    profile_max_z_diffs: Dict[str, float] = field(default_factory=dict)
    pt_repeat_max_diff: Optional[float] = None
    onnx_repeat_max_diff: Optional[float] = None
    drift_passed_a: Optional[bool] = None
    drift_passed_b: Optional[bool] = None
    dev_mse_drift_pct_a: Optional[float] = None
    dev_mse_drift_pct_b: Optional[float] = None
    E_mse_orig: Optional[float] = None
    mse_of_mean_orig: Optional[float] = None
    mean_abs_diff_ugm3: Optional[float] = None
    max_abs_diff_ugm3: Optional[float] = None
    mean_abs_diff_ugm3_a: Optional[float] = None
    max_abs_diff_ugm3_a: Optional[float] = None
    mean_abs_diff_ugm3_b: Optional[float] = None
    max_abs_diff_ugm3_b: Optional[float] = None
    dev_window_indices_sha256: Optional[str] = None

    def __getitem__(self, key: str) -> Any:
        """Hỗ trợ truy cập thuộc tính theo cú pháp từ điển."""
        return getattr(self, key)

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi bản ghi sang từ điển JSON-compatible."""
        return asdict(self)


@dataclass
class ReleaseGateSummary:
    """
    Tổng hợp kết quả kiểm định cổng phát hành `V1` trên tập bắt buộc `expected_release_keys`.

    `V1` chỉ đạt (`passed = True`) khi và chỉ khi:
    `set(passed_keys) == set(expected_keys)` VÀ `failed_keys == missing_keys == skipped_keys == []`.
    """

    expected_keys: List[str]
    attempted_keys: List[str]
    passed_keys: List[str]
    failed_keys: List[str]
    missing_keys: List[str]
    skipped_keys: List[str]
    passed: bool

    def __getitem__(self, key: str) -> Any:
        """Hỗ trợ truy cập thuộc tính theo cú pháp từ điển."""
        return getattr(self, key)

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi tóm tắt cổng phát hành sang từ điển JSON-compatible."""
        return asdict(self)


@dataclass(frozen=True)
class CanonicalCheckpointSpec:
    """Đặc tả định danh và đường dẫn của một checkpoint trong danh mục 68 mô hình phục vụ."""

    model_key: str
    model: str
    mode: str
    horizon: int
    variant: str
    station: Optional[str]
    pt_path: Path


class ObservatoryAssetBuilder:
    """
    Bộ xây dựng tài nguyên ngoại tuyến và kiểm định cổng phát hành (`V1`, `V3`) cho
    hệ thống Beijing PM2.5 Atmospheric Observatory.

    Bao gồm các chức năng chính:
    1. `evaluate_informer_drift_gate()`: Đo độ trôi MSE trên `dev.csv` cho đủ 17/17 checkpoint
       `Informer` với cả 2 ứng viên adapter (`FixedIndexProbSparse`, `FullKeyEq4ProbSparse`)
       đối chiếu kỳ vọng `E_mse_orig` (`K=10`, `orig_seeds=101..110`).
    2. `select_informer_adapter()`: Hàm thuần túy quyết định chọn 1 adapter chung hoặc kích hoạt
       chặn Fail-Closed toàn khối 17 Informer khi trượt chéo.
    3. `evaluate_release_gate()`: Hàm thuần túy kiểm tra cổng phát hành `V1` trực tiếp trên
       `expected_release_keys` (không lọc theo `servable`).
    4. `export_and_verify_onnx()`: Xuất ONNX `opset=17`, kiểm tra tương đương số học `< 1e-4`
       z-score (`< 0.00807 µg/m³`) trên 3 profile dữ liệu, kiểm tra tách riêng Encoder/Decoder
       của Informer và ghi `outputs/onnx/onnx_manifest.json`.
    5. `build_imputation_stats_wp01()`: Trích xuất thống kê điền khuyết tập train WP01
       (`station_medians`, `global_medians`, `station_wd_mode`) ra `imputation_stats_wp01.json`.
    6. `build_telemetry_and_episodes()`: Tạo `telemetry_test.parquet` kèm mặt nạ quan trắc thô
       `pm25_is_observed` và danh mục 6 đợt ô nhiễm `smog_episodes.json`.
    7. `build_reconstructed_xai_json()`: Tái lập ma trận tương tác Integrated Gradients `[15, 96]`
       từ `run_t0402_pipeline` kèm kiểm định `V3` ra `xai_interactive.json`.
    """

    ORIG_SEEDS: Tuple[int, ...] = (101, 102, 103, 104, 105, 106, 107, 108, 109, 110)
    SAMPLING_SEED: int = 42
    GLOBAL_N_EVAL: int = 256
    STATION_N_EVAL: int = 128
    MAX_ALLOWED_DRIFT_PCT: float = 2.0
    PARITY_Z_TOLERANCE: float = 1e-4

    def __init__(self, config: Optional[ObservatoryConfig] = None) -> None:
        """
        Khởi tạo `ObservatoryAssetBuilder`.

        Tham số:
            config (Optional[ObservatoryConfig]): Cấu hình đường dẫn hệ thống.
        """
        self.config: ObservatoryConfig = config if config is not None else ObservatoryConfig()
        self.registry: AssetRegistry = AssetRegistry(self.config)
        self._scalers: Optional[ScalerBundle] = None
        self._scaled_dev_multivar: Optional[pd.DataFrame] = None
        self._scaled_dev_univar: Optional[pd.DataFrame] = None

    @staticmethod
    def _compute_file_sha256(path: Path) -> str:
        """Tính mã băm SHA-256 (hex viết thường) của tệp trên đĩa."""
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(65536)
                if not chunk:
                    break
                hasher.update(chunk)
        return hasher.hexdigest().lower()

    def _get_scalers(self) -> ScalerBundle:
        """Nạp và lưu đệm bộ 3 scaler (`s1`, `s2`, `s2_uni`)."""
        if self._scalers is None:
            self._scalers = self.registry.load_scalers()
        return self._scalers

    def _resolve_station_checkpoint_path(
        self,
        station: str,
        model: str,
        mode: str = "multivariate",
        horizon: int = 24,
        seed: int = 42,
    ) -> Path:
        """
        Phân giải đường dẫn checkpoint fine-tune theo trạm:
        ưu tiên `<model>_wp03_<mode>_H<H>_seed<seed>_finetuned.pt` (v3) nếu tồn tại trên đĩa,
        ngược lại fallback về `<model>_wp03_<mode>_H<H>_finetuned.pt` (legacy).
        """
        st_dir = self.config.station_ckpt_dir / station
        seeded_path = st_dir / f"{model}_wp03_{mode}_H{horizon}_seed{seed}_finetuned.pt"
        legacy_path = st_dir / f"{model}_wp03_{mode}_H{horizon}_finetuned.pt"
        return seeded_path if seeded_path.exists() else legacy_path

    def list_canonical_checkpoint_specs(self) -> List[CanonicalCheckpointSpec]:
        """
        Liệt kê danh mục chuẩn gồm đúng 68 checkpoint phục vụ:
        - 16 Global Multivariate (`H ∈ {24, 48, 96, 192}`, 4 kiến trúc)
        - 4 Global Univariate (`H = 24`, 4 kiến trúc)
        - 48 Station Fine-Tuned (`H = 24`, Multivariate, 12 trạm × 4 kiến trúc)
        """
        specs: List[CanonicalCheckpointSpec] = []
        global_dir = self.config.global_ckpt_dir

        for model in ObservatoryConfig.SUPPORTED_MODELS:
            for horizon in ObservatoryConfig.HORIZONS:
                key = ObservatoryConfig.make_model_key(
                    model=model,
                    mode="multivariate",
                    horizon=horizon,
                    variant="pretrained",
                )
                pt_path = global_dir / f"{model}_multivariate_H{horizon}_pretrained.pt"
                specs.append(
                    CanonicalCheckpointSpec(
                        model_key=key,
                        model=model,
                        mode="multivariate",
                        horizon=horizon,
                        variant="pretrained",
                        station=None,
                        pt_path=pt_path,
                    )
                )

        for model in ObservatoryConfig.SUPPORTED_MODELS:
            key = ObservatoryConfig.make_model_key(
                model=model,
                mode="univariate",
                horizon=24,
                variant="pretrained",
            )
            pt_path = global_dir / f"{model}_univariate_H24_pretrained.pt"
            specs.append(
                CanonicalCheckpointSpec(
                    model_key=key,
                    model=model,
                    mode="univariate",
                    horizon=24,
                    variant="pretrained",
                    station=None,
                    pt_path=pt_path,
                )
            )

        for station in ObservatoryConfig.PRSA_STATIONS:
            for model in ObservatoryConfig.SUPPORTED_MODELS:
                key = ObservatoryConfig.make_model_key(
                    model=model,
                    mode="multivariate",
                    horizon=24,
                    variant="finetuned",
                    station=station,
                )
                pt_path = self._resolve_station_checkpoint_path(
                    station=station,
                    model=model,
                    mode="multivariate",
                    horizon=24,
                    seed=42,
                )
                specs.append(
                    CanonicalCheckpointSpec(
                        model_key=key,
                        model=model,
                        mode="multivariate",
                        horizon=24,
                        variant="finetuned",
                        station=station,
                        pt_path=pt_path,
                    )
                )

        return specs

    def _get_scaled_dev_dataframe(self, mode: str) -> pd.DataFrame:
        """
        Nạp `data/preprocess/dev.csv` và chuẩn hóa bằng `s2` (multivariate, 31 cột)
        hoặc `s2_uni` (univariate, 1 cột `pm2.5`).
        """
        mode_clean = str(mode).strip().lower()
        scalers = self._get_scalers()
        dev_csv_path = self.config.preprocess_data_dir / "dev.csv"
        if not dev_csv_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp dev.csv tại: {dev_csv_path}")

        if mode_clean == "multivariate":
            if self._scaled_dev_multivar is None:
                raw_dev = pd.read_csv(dev_csv_path)
                s2_cols = list(S2_EXPECTED_FEATURES)
                scaled_vals = scalers.s2.transform(raw_dev[s2_cols].astype(np.float64))
                df_sc = pd.DataFrame(
                    np.asarray(scaled_vals, dtype=np.float32),
                    columns=s2_cols,
                )
                df_sc.insert(0, "datetime", raw_dev["datetime"].values)
                df_sc.insert(0, "station", raw_dev["station"].values)
                self._scaled_dev_multivar = df_sc
            return self._scaled_dev_multivar

        if self._scaled_dev_univar is None:
            raw_dev = pd.read_csv(dev_csv_path)
            uni_cols = ["pm2.5"]
            scaled_vals = scalers.s2_uni.transform(raw_dev[uni_cols].astype(np.float64))
            df_sc = pd.DataFrame(
                np.asarray(scaled_vals, dtype=np.float32),
                columns=uni_cols,
            )
            df_sc.insert(0, "datetime", raw_dev["datetime"].values)
            df_sc.insert(0, "station", raw_dev["station"].values)
            self._scaled_dev_univar = df_sc
        return self._scaled_dev_univar

    def _sample_dev_windows_for_spec(
        self, spec: CanonicalCheckpointSpec
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Trích xuất tập cửa sổ đánh giá tất định trên `dev.csv` cho một checkpoint Informer:
        - Global (`variant == 'pretrained'`): `N_eval = 256` phân tầng đều qua 12 trạm (`seed = 42`).
        - Station (`variant == 'finetuned'`): `N_eval = 128` bước đều trên đúng trạm đó (`seed = 42`).

        Trả về:
            Tuple[np.ndarray, np.ndarray, str]: `(X_eval [N, 96, D], y_true [N, H], dev_window_indices_sha256)`.
        """
        df_dev = self._get_scaled_dev_dataframe(spec.mode)
        feature_cols = (
            ["pm2.5"] if spec.mode == "univariate" else list(S2_EXPECTED_FEATURES)
        )
        lookback = ObservatoryConfig.LOOKBACK_HOURS
        horizon = int(spec.horizon)

        if spec.variant == "finetuned" and spec.station is not None:
            st_df = (
                df_dev[df_dev["station"] == spec.station]
                .sort_values("datetime")
                .reset_index(drop=True)
            )
            x_st, y_st = make_sliding_windows(
                st_df,
                feature_cols=feature_cols,
                target_col=TARGET_COL,
                lookback=lookback,
                horizon=horizon,
                stride=1,
            )
            n_avail = len(x_st)
            n_pick = min(self.STATION_N_EVAL, n_avail)
            picked_idx = np.linspace(0, n_avail - 1, num=n_pick, dtype=int).tolist()
            x_eval = x_st[picked_idx]
            y_eval = y_st[picked_idx]
            index_Descriptor = {
                "scope": "station",
                "station": spec.station,
                "mode": spec.mode,
                "horizon": horizon,
                "sampling_seed": self.SAMPLING_SEED,
                "n_eval": len(picked_idx),
                "indices": picked_idx,
            }
            sha = hashlib.sha256(
                json.dumps(index_Descriptor, sort_keys=True).encode("utf-8")
            ).hexdigest().lower()
            return x_eval, y_eval, sha

        # Global checkpoint: phân tầng đều N_eval = 256 qua 12 trạm
        stations = list(ObservatoryConfig.PRSA_STATIONS)
        n_stations = len(stations)
        base_quota = self.GLOBAL_N_EVAL // n_stations
        remainder = self.GLOBAL_N_EVAL % n_stations

        x_parts: List[np.ndarray] = []
        y_parts: List[np.ndarray] = []
        per_station_indices: Dict[str, List[int]] = {}

        for st_idx, st_name in enumerate(stations):
            quota = base_quota + (1 if st_idx < remainder else 0)
            st_df = (
                df_dev[df_dev["station"] == st_name]
                .sort_values("datetime")
                .reset_index(drop=True)
            )
            x_st, y_st = make_sliding_windows(
                st_df,
                feature_cols=feature_cols,
                target_col=TARGET_COL,
                lookback=lookback,
                horizon=horizon,
                stride=1,
            )
            n_avail = len(x_st)
            n_pick = min(quota, n_avail)
            picked_idx = np.linspace(0, n_avail - 1, num=n_pick, dtype=int).tolist()
            x_parts.append(x_st[picked_idx])
            y_parts.append(y_st[picked_idx])
            per_station_indices[st_name] = picked_idx

        x_eval = np.concatenate(x_parts, axis=0)
        y_eval = np.concatenate(y_parts, axis=0)
        index_descriptor = {
            "scope": "global_stratified_12stations",
            "mode": spec.mode,
            "horizon": horizon,
            "sampling_seed": self.SAMPLING_SEED,
            "n_eval": int(len(x_eval)),
            "per_station_indices": per_station_indices,
        }
        sha = hashlib.sha256(
            json.dumps(index_descriptor, sort_keys=True).encode("utf-8")
        ).hexdigest().lower()
        return x_eval, y_eval, sha

    @classmethod
    def select_informer_adapter(
        cls, per_ckpt_results: Dict[str, Dict[str, Any]]
    ) -> AdapterSelectionDecision:
        """
        Quyết định chọn 1 adapter tất định chung cho toàn bộ 17 checkpoint Informer
        hoặc kích hoạt nhánh Fail-Closed toàn khối khi trượt chéo (Spec §3.2.3).

        Quy tắc:
        - `eligible_a = all(drift_pct_a <= +2.0% for c in 1..17)`
        - `eligible_b = all(drift_pct_b <= +2.0% for c in 1..17)`
        - Nếu cả hai đều đạt: chọn ứng viên có `mean(|drift_pct|)` nhỏ hơn;
          nếu đồng hạng (`|diff| <= 1e-9`) chọn `'FixedIndexProbSparse'`.
        - Nếu chỉ một ứng viên đạt đủ 17/17: chọn ứng viên đó.
        - Nếu không ứng viên nào đạt đủ 17/17 (kể cả trượt chéo):
          `informer_release_blocked = True`, `selected_informer_adapter = None`,
          `reason = 'blocked_no_common_adapter'`.

        Tham số:
            per_ckpt_results (Dict[str, Dict[str, Any]]): Từ điển kết quả drift của 17 checkpoint.

        Trả về:
            AdapterSelectionDecision: Quyết định lựa chọn adapter tất định.
        """
        if not per_ckpt_results:
            return AdapterSelectionDecision(
                eligible_a=False,
                eligible_b=False,
                max_drift_pct_a=float("inf"),
                max_drift_pct_b=float("inf"),
                mean_abs_drift_pct_a=float("inf"),
                mean_abs_drift_pct_b=float("inf"),
                informer_release_blocked=True,
                selected_informer_adapter=None,
                reason="blocked_no_common_adapter",
            )

        drifts_a = [
            float(entry["dev_mse_drift_pct_a"]) for entry in per_ckpt_results.values()
        ]
        drifts_b = [
            float(entry["dev_mse_drift_pct_b"]) for entry in per_ckpt_results.values()
        ]

        max_a = float(max(drifts_a))
        max_b = float(max(drifts_b))
        mean_abs_a = float(np.mean([abs(val) for val in drifts_a]))
        mean_abs_b = float(np.mean([abs(val) for val in drifts_b]))

        eligible_a = all(val <= cls.MAX_ALLOWED_DRIFT_PCT for val in drifts_a)
        eligible_b = all(val <= cls.MAX_ALLOWED_DRIFT_PCT for val in drifts_b)

        if eligible_a and eligible_b:
            if abs(mean_abs_a - mean_abs_b) <= 1e-9:
                selected = "FixedIndexProbSparse"
                reason = "both_eligible_tie_break_fixed_index"
            elif mean_abs_a < mean_abs_b:
                selected = "FixedIndexProbSparse"
                reason = "both_eligible_lower_mean_abs_drift_a"
            else:
                selected = "FullKeyEq4ProbSparse"
                reason = "both_eligible_lower_mean_abs_drift_b"
            return AdapterSelectionDecision(
                eligible_a=True,
                eligible_b=True,
                max_drift_pct_a=round(max_a, 6),
                max_drift_pct_b=round(max_b, 6),
                mean_abs_drift_pct_a=round(mean_abs_a, 6),
                mean_abs_drift_pct_b=round(mean_abs_b, 6),
                informer_release_blocked=False,
                selected_informer_adapter=selected,
                reason=reason,
            )

        if eligible_a:
            return AdapterSelectionDecision(
                eligible_a=True,
                eligible_b=False,
                max_drift_pct_a=round(max_a, 6),
                max_drift_pct_b=round(max_b, 6),
                mean_abs_drift_pct_a=round(mean_abs_a, 6),
                mean_abs_drift_pct_b=round(mean_abs_b, 6),
                informer_release_blocked=False,
                selected_informer_adapter="FixedIndexProbSparse",
                reason="only_candidate_a_eligible",
            )

        if eligible_b:
            return AdapterSelectionDecision(
                eligible_a=False,
                eligible_b=True,
                max_drift_pct_a=round(max_a, 6),
                max_drift_pct_b=round(max_b, 6),
                mean_abs_drift_pct_a=round(mean_abs_a, 6),
                mean_abs_drift_pct_b=round(mean_abs_b, 6),
                informer_release_blocked=False,
                selected_informer_adapter="FullKeyEq4ProbSparse",
                reason="only_candidate_b_eligible",
            )

        return AdapterSelectionDecision(
            eligible_a=False,
            eligible_b=False,
            max_drift_pct_a=round(max_a, 6),
            max_drift_pct_b=round(max_b, 6),
            mean_abs_drift_pct_a=round(mean_abs_a, 6),
            mean_abs_drift_pct_b=round(mean_abs_b, 6),
            informer_release_blocked=True,
            selected_informer_adapter=None,
            reason="blocked_no_common_adapter",
        )

    @classmethod
    def build_blocked_informer_manifest_entries(
        cls,
        per_ckpt_results: Dict[str, Dict[str, Any]],
        decision: AdapterSelectionDecision,
    ) -> Dict[str, CheckpointManifestEntry]:
        """
        Tạo bộ 17 bản ghi `CheckpointManifestEntry` ở trạng thái bị chặn Fail-Closed
        khi `decision.informer_release_blocked == True`.
        """
        entries: Dict[str, CheckpointManifestEntry] = {}
        for key, rec in per_ckpt_results.items():
            d_a = float(rec.get("dev_mse_drift_pct_a", 0.0))
            d_b = float(rec.get("dev_mse_drift_pct_b", 0.0))
            mode = "univariate" if "_univariate_" in key else "multivariate"
            variant = "finetuned" if "_finetuned_" in key else "pretrained"
            station: Optional[str] = None
            if variant == "finetuned":
                station = key.split("_finetuned_", maxsplit=1)[1]
            horizon = 24
            for h_cand in ObservatoryConfig.HORIZONS:
                if f"_H{h_cand}_" in key:
                    horizon = h_cand
                    break

            entries[key] = CheckpointManifestEntry(
                model_key=key,
                model="informer",
                mode=mode,
                horizon=horizon,
                variant=variant,
                station=station,
                drift_status="failed_no_common_adapter",
                parity_status="skipped",
                release_status="blocked_no_common_adapter",
                servable=False,
                onnx_path=None,
                onnx_sha256=None,
                serving_variant="Informer_DeterministicServing",
                selected_informer_adapter=decision.selected_informer_adapter,
                drift_passed_a=bool(d_a <= cls.MAX_ALLOWED_DRIFT_PCT),
                drift_passed_b=bool(d_b <= cls.MAX_ALLOWED_DRIFT_PCT),
                dev_mse_drift_pct_a=d_a,
                dev_mse_drift_pct_b=d_b,
                E_mse_orig=rec.get("E_mse_orig"),
                mse_of_mean_orig=rec.get("mse_of_mean_orig"),
                mean_abs_diff_ugm3=rec.get("mean_abs_diff_ugm3_a"),
                max_abs_diff_ugm3=rec.get("max_abs_diff_ugm3_a"),
                mean_abs_diff_ugm3_a=rec.get("mean_abs_diff_ugm3_a"),
                max_abs_diff_ugm3_a=rec.get("max_abs_diff_ugm3_a"),
                mean_abs_diff_ugm3_b=rec.get("mean_abs_diff_ugm3_b"),
                max_abs_diff_ugm3_b=rec.get("max_abs_diff_ugm3_b"),
                dev_window_indices_sha256=rec.get("dev_window_indices_sha256"),
            )
        return entries

    @staticmethod
    def evaluate_release_gate(
        expected_keys: Sequence[str],
        records: Dict[str, Union[CheckpointManifestEntry, Dict[str, Any]]],
    ) -> ReleaseGateSummary:
        """
        Đánh giá cổng phát hành `V1` trực tiếp trên tập `expected_keys` đã khóa trước
        (TUYỆT ĐỐI KHÔNG lọc mẫu số theo `servable == True`!).

        Quy tắc `V1` (Spec §3.2.4):
        - `key` không có trong `records` hoặc thiếu `onnx_path` / `onnx_sha256` (khi không phải `skipped`)
          -> đưa vào `missing_keys`.
        - `parity_status == 'skipped'` -> đưa vào `skipped_keys`.
        - `parity_status == 'passed'` và `drift_status in {'passed', 'not_applicable'}`
          -> đưa vào `passed_keys`.
        - Ngược lại -> đưa vào `failed_keys`.
        - `passed = (bool(expected_keys) and set(passed_keys) == set(expected_keys)
          and failed_keys == [] and missing_keys == [] and skipped_keys == [])`.
        """
        expected_list = [str(k) for k in expected_keys]
        attempted_keys: List[str] = []
        passed_keys: List[str] = []
        failed_keys: List[str] = []
        missing_keys: List[str] = []
        skipped_keys: List[str] = []

        for key in expected_list:
            if key not in records or records[key] is None:
                missing_keys.append(key)
                continue

            rec = records[key]
            rec_dict = rec.to_dict() if isinstance(rec, CheckpointManifestEntry) else dict(rec)
            parity_status = str(rec_dict.get("parity_status") or "").strip().lower()
            drift_status = str(rec_dict.get("drift_status") or "not_applicable").strip().lower()
            onnx_path = rec_dict.get("onnx_path")
            onnx_sha256 = rec_dict.get("onnx_sha256")

            if parity_status == "skipped":
                skipped_keys.append(key)
                continue

            if not onnx_path or not onnx_sha256:
                missing_keys.append(key)
                continue

            attempted_keys.append(key)
            if parity_status == "passed" and drift_status in {"passed", "not_applicable"}:
                passed_keys.append(key)
            else:
                failed_keys.append(key)

        gate_passed = (
            len(expected_list) > 0
            and set(passed_keys) == set(expected_list)
            and len(failed_keys) == 0
            and len(missing_keys) == 0
            and len(skipped_keys) == 0
        )
        return ReleaseGateSummary(
            expected_keys=expected_list,
            attempted_keys=attempted_keys,
            passed_keys=passed_keys,
            failed_keys=failed_keys,
            missing_keys=missing_keys,
            skipped_keys=skipped_keys,
            passed=gate_passed,
        )

    def evaluate_informer_drift_gate(self) -> InformerDriftGateResult:
        """
        Đánh giá cổng Drift trên `data/preprocess/dev.csv` cho toàn bộ 17/17 checkpoint `Informer`:
        - 4 Global Multivariate (`H ∈ {24, 48, 96, 192}`, `N_eval = 256` phân tầng 12 trạm).
        - 1 Global Univariate (`H = 24`, `N_eval = 256` phân tầng 12 trạm).
        - 12 Station Fine-Tuned (`H = 24`, `N_eval = 128` mỗi trạm).
        - Đối chứng ngẫu nhiên gốc `K = 10` lượt với `orig_seeds = [101..110]` để tính `E_mse_orig`.
        - So sánh cả Ứng viên A (`FixedIndexProbSparse`) và Ứng viên B (`FullKeyEq4ProbSparse`).
        """
        all_specs = self.list_canonical_checkpoint_specs()
        informer_specs = [s for s in all_specs if s.model == "informer"]
        if len(informer_specs) != 17:
            raise RuntimeError(
                f"Danh mục Informer phải có đúng 17 checkpoint, tìm thấy {len(informer_specs)}."
            )

        scale_ugm3 = float(ObservatoryConfig.S2_PM25_SCALE)
        per_ckpt: Dict[str, Dict[str, Any]] = {}

        for spec in informer_specs:
            x_eval, y_true, indices_sha = self._sample_dev_windows_for_spec(spec)
            x_tensor = torch.from_numpy(x_eval)

            # 1. Chạy K=10 lượt InformerModel.eval() gốc với orig_seeds = 101..110
            orig_model, _ = load_serving_pytorch_model(spec.pt_path, informer_adapter=None)
            orig_preds_list: List[np.ndarray] = []
            orig_mses: List[float] = []

            for seed_val in self.ORIG_SEEDS:
                torch.manual_seed(int(seed_val))
                with torch.no_grad():
                    y_pred_k = (
                        orig_model(x_tensor).detach().cpu().numpy().reshape(y_true.shape)
                    )
                mse_k = float(np.mean((y_pred_k - y_true) ** 2))
                orig_mses.append(mse_k)
                orig_preds_list.append(y_pred_k)

            del orig_model
            e_mse_orig = float(np.mean(orig_mses))
            y_mc_mean = np.mean(np.stack(orig_preds_list, axis=0), axis=0)
            mse_of_mean_orig = float(np.mean((y_mc_mean - y_true) ** 2))

            # 2. Đánh giá Ứng viên A: FixedIndexProbSparse
            model_a, _ = load_serving_pytorch_model(
                spec.pt_path, informer_adapter="FixedIndexProbSparse"
            )
            with torch.no_grad():
                y_a = model_a(x_tensor).detach().cpu().numpy().reshape(y_true.shape)
            del model_a

            mse_a = float(np.mean((y_a - y_true) ** 2))
            drift_pct_a = float(((mse_a - e_mse_orig) / e_mse_orig) * 100.0)
            abs_diff_z_a = np.abs(y_a - y_mc_mean)
            mean_abs_diff_z_a = float(np.mean(abs_diff_z_a))
            max_abs_diff_z_a = float(np.max(abs_diff_z_a))
            mean_abs_diff_ugm3_a = float(mean_abs_diff_z_a * scale_ugm3)
            max_abs_diff_ugm3_a = float(max_abs_diff_z_a * scale_ugm3)
            passed_a = bool(drift_pct_a <= self.MAX_ALLOWED_DRIFT_PCT)

            # 3. Đánh giá Ứng viên B: FullKeyEq4ProbSparse
            model_b, _ = load_serving_pytorch_model(
                spec.pt_path, informer_adapter="FullKeyEq4ProbSparse"
            )
            with torch.no_grad():
                y_b = model_b(x_tensor).detach().cpu().numpy().reshape(y_true.shape)
            del model_b

            mse_b = float(np.mean((y_b - y_true) ** 2))
            drift_pct_b = float(((mse_b - e_mse_orig) / e_mse_orig) * 100.0)
            abs_diff_z_b = np.abs(y_b - y_mc_mean)
            mean_abs_diff_z_b = float(np.mean(abs_diff_z_b))
            max_abs_diff_z_b = float(np.max(abs_diff_z_b))
            mean_abs_diff_ugm3_b = float(mean_abs_diff_z_b * scale_ugm3)
            max_abs_diff_ugm3_b = float(max_abs_diff_z_b * scale_ugm3)
            passed_b = bool(drift_pct_b <= self.MAX_ALLOWED_DRIFT_PCT)

            per_ckpt[spec.model_key] = {
                "model_key": spec.model_key,
                "mode": spec.mode,
                "horizon": spec.horizon,
                "variant": spec.variant,
                "station": spec.station,
                "n_eval": int(len(x_eval)),
                "dev_window_indices_sha256": indices_sha,
                "E_mse_orig": round(e_mse_orig, 8),
                "mse_of_mean_orig": round(mse_of_mean_orig, 8),
                "mse_adapter_a": round(mse_a, 8),
                "mse_adapter_b": round(mse_b, 8),
                "dev_mse_drift_pct_a": round(drift_pct_a, 6),
                "dev_mse_drift_pct_b": round(drift_pct_b, 6),
                "drift_passed_a": passed_a,
                "drift_passed_b": passed_b,
                "mean_abs_diff_z_a": round(mean_abs_diff_z_a, 8),
                "max_abs_diff_z_a": round(max_abs_diff_z_a, 8),
                "mean_abs_diff_ugm3_a": round(mean_abs_diff_ugm3_a, 6),
                "max_abs_diff_ugm3_a": round(max_abs_diff_ugm3_a, 6),
                "mean_abs_diff_z_b": round(mean_abs_diff_z_b, 8),
                "max_abs_diff_z_b": round(max_abs_diff_z_b, 8),
                "mean_abs_diff_ugm3_b": round(mean_abs_diff_ugm3_b, 6),
                "max_abs_diff_ugm3_b": round(max_abs_diff_ugm3_b, 6),
            }
            gc.collect()

        decision = self.select_informer_adapter(per_ckpt)
        chosen = decision.selected_informer_adapter
        for rec in per_ckpt.values():
            if chosen == "FullKeyEq4ProbSparse":
                rec["mean_abs_diff_ugm3"] = rec["mean_abs_diff_ugm3_b"]
                rec["max_abs_diff_ugm3"] = rec["max_abs_diff_ugm3_b"]
            else:
                rec["mean_abs_diff_ugm3"] = rec["mean_abs_diff_ugm3_a"]
                rec["max_abs_diff_ugm3"] = rec["max_abs_diff_ugm3_a"]

        return InformerDriftGateResult(
            decision=decision,
            per_checkpoint=per_ckpt,
            orig_seeds=list(self.ORIG_SEEDS),
            sampling_seed=self.SAMPLING_SEED,
            max_allowed_drift_pct=self.MAX_ALLOWED_DRIFT_PCT,
        )

    def build_three_parity_profiles(
        self,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        Tạo 3 bộ mẫu kiểm thử parity thực tế từ dữ liệu `dev.csv` và `data/raw/` (Spec §3.2.6):
        1. `dev_normal`: Cửa sổ 96 giờ chuẩn đầu tiên của trạm `Aotizhongxin` trên `dev.csv`.
        2. `imputed_missing`: Cửa sổ 96 giờ trên `dev.csv` tại trạm `Dongsi` có chứa đoạn khuyết
           `PM2.5` thô trong `data/raw/PRSA_Data_Dongsi_*.csv` đã được điền khuyết nhân quả.
        3. `extreme_spike_gt300`: Cửa sổ 96 giờ trên `dev.csv` có đỉnh nồng độ vật lý `pm2.5 > 300 µg/m³`.

        Trả về:
            Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
                Cặp `(profiles_31, profiles_1)` với kích thước `(1, 96, 31)` và `(1, 96, 1)` (`float32`).
        """
        scalers = self._get_scalers()
        dev_csv_path = self.config.preprocess_data_dir / "dev.csv"
        raw_dev = pd.read_csv(dev_csv_path)
        s2_cols = list(S2_EXPECTED_FEATURES)
        lookback = ObservatoryConfig.LOOKBACK_HOURS

        # 1. Profile dev_normal: 96 giờ đầu tiên của Aotizhongxin trong dev.csv
        aot_df = (
            raw_dev[raw_dev["station"] == "Aotizhongxin"]
            .sort_values("datetime")
            .reset_index(drop=True)
        )
        win_normal_df = aot_df.iloc[:lookback]

        # 2. Profile imputed_missing: tìm cửa sổ 96 giờ trong dev.csv của Dongsi có NaN thô trong data/raw
        dongsi_dev = (
            raw_dev[raw_dev["station"] == "Dongsi"]
            .sort_values("datetime")
            .reset_index(drop=True)
        )
        dongsi_raw_path = (
            self.config.raw_data_dir / "PRSA_Data_Dongsi_20130301-20170228.csv"
        )
        imputed_start_idx = 24
        if dongsi_raw_path.exists():
            raw_dongsi = pd.read_csv(dongsi_raw_path)
            raw_dongsi["datetime"] = pd.to_datetime(
                raw_dongsi[["year", "month", "day", "hour"]]
            ).dt.strftime("%Y-%m-%d %H:%M:%S")
            missing_dts = set(
                raw_dongsi.loc[raw_dongsi["PM2.5"].isna(), "datetime"].tolist()
            )
            has_na_mask = dongsi_dev["datetime"].isin(missing_dts).to_numpy()
            na_positions = np.where(has_na_mask)[0]
            for pos in na_positions:
                cand_start = max(0, int(pos) - 24)
                if cand_start + lookback <= len(dongsi_dev):
                    imputed_start_idx = cand_start
                    break
        win_imputed_df = dongsi_dev.iloc[
            imputed_start_idx : imputed_start_idx + lookback
        ]

        # 3. Profile extreme_spike_gt300: tìm cửa sổ 96 giờ trong dev.csv có pm2.5 vật lý > 300 µg/m³
        win_extreme_df = aot_df.iloc[:lookback]
        for st_name in ObservatoryConfig.PRSA_STATIONS:
            st_part = (
                raw_dev[raw_dev["station"] == st_name]
                .sort_values("datetime")
                .reset_index(drop=True)
            )
            high_pos = np.where(st_part["pm2.5"].to_numpy(dtype=np.float64) > 300.0)[0]
            if len(high_pos) > 0:
                pos = int(high_pos[0])
                cand_start = max(0, min(pos - 48, len(st_part) - lookback))
                win_extreme_df = st_part.iloc[cand_start : cand_start + lookback]
                break

        profiles_31: Dict[str, np.ndarray] = {}
        profiles_1: Dict[str, np.ndarray] = {}

        for name, win_df in (
            ("dev_normal", win_normal_df),
            ("imputed_missing", win_imputed_df),
            ("extreme_spike_gt300", win_extreme_df),
        ):
            arr_31 = scalers.s2.transform(win_df[s2_cols].astype(np.float64))
            arr_1 = scalers.s2_uni.transform(win_df[["pm2.5"]].astype(np.float64))
            profiles_31[name] = np.ascontiguousarray(
                arr_31.reshape(1, lookback, 31), dtype=np.float32
            )
            profiles_1[name] = np.ascontiguousarray(
                arr_1.reshape(1, lookback, 1), dtype=np.float32
            )

        return profiles_31, profiles_1

    def verify_informer_encoder_decoder_separate_parity(
        self, adapter_name: str
    ) -> Dict[str, Dict[str, float]]:
        """
        Kiểm định xuất ONNX `opset=17` tách riêng khối Encoder (đã vá adapter tất định)
        và khối Decoder của `InformerModel` trên cả 4 tầm dự báo `H ∈ {24, 48, 96, 192}`.
        """
        profiles_31, _ = self.build_three_parity_profiles()
        x_np = profiles_31["dev_normal"]
        x_t = torch.from_numpy(x_np)

        class _EncoderWrapper(nn.Module):
            """Vỏ bọc khối Encoder Informer tương thích cả kiến trúc v1, v2 (`conv_layers`) và v3 (`encoder_norm`)."""

            def __init__(self, inf_core: nn.Module) -> None:
                super().__init__()
                self.enc_embedding = inf_core.enc_embedding
                self.encoder_layers = inf_core.encoder_layers
                self.conv_layers = getattr(inf_core, "conv_layers", None)
                self.encoder_norm = getattr(inf_core, "encoder_norm", None)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = self.enc_embedding(x)
                if self.conv_layers is not None and len(self.conv_layers) > 0:
                    for idx, layer in enumerate(self.encoder_layers):
                        out = layer(out)
                        if idx < len(self.conv_layers):
                            out = self.conv_layers[idx](out)
                else:
                    for layer in self.encoder_layers:
                        out = layer(out)
                if self.encoder_norm is not None:
                    out = self.encoder_norm(out)
                return out

        class _DecoderWrapper(nn.Module):
            """Vỏ bọc khối Decoder Informer tương thích cả kiến trúc v1, v2 và v3 (`horizon_queries`, `dec_causal_mask`, `decoder_norm`)."""

            def __init__(self, inf_core: nn.Module) -> None:
                super().__init__()
                self.label_len = int(inf_core.label_len)
                self.horizon = int(inf_core.horizon)
                self.dec_embedding = inf_core.dec_embedding
                self.decoder_layers = inf_core.decoder_layers
                self.decoder_norm = getattr(inf_core, "decoder_norm", None)
                self.horizon_queries = getattr(inf_core, "horizon_queries", None)
                dec_causal_mask = getattr(inf_core, "dec_causal_mask", None)
                if dec_causal_mask is not None:
                    self.register_buffer(
                        "dec_causal_mask", dec_causal_mask, persistent=False
                    )
                else:
                    self.dec_causal_mask = None
                self.projection = inf_core.projection

            def forward(self, x: torch.Tensor, enc_out: torch.Tensor) -> torch.Tensor:
                bsz, _, d_feat = x.shape
                dec_token = x[:, -self.label_len :, :]
                dec_zeros = torch.zeros(
                    bsz, self.horizon, d_feat, device=x.device, dtype=x.dtype
                )
                dec_inp = torch.cat([dec_token, dec_zeros], dim=1)
                dec_out = self.dec_embedding(dec_inp)
                if self.horizon_queries is not None:
                    dec_out = torch.cat(
                        [
                            dec_out[:, : self.label_len, :],
                            dec_out[:, self.label_len :, :] + self.horizon_queries,
                        ],
                        dim=1,
                    )
                tgt_mask = (
                    self.dec_causal_mask.to(dtype=dec_out.dtype, device=dec_out.device)
                    if self.dec_causal_mask is not None
                    else None
                )
                for layer in self.decoder_layers:
                    if tgt_mask is not None:
                        dec_out = layer(dec_out, enc_out, tgt_mask=tgt_mask)
                    else:
                        dec_out = layer(dec_out, enc_out)
                if self.decoder_norm is not None:
                    dec_out = self.decoder_norm(dec_out)
                preds = self.projection(dec_out[:, -self.horizon :, :])
                return preds.squeeze(-1)

        results: Dict[str, Dict[str, float]] = {}
        sess_opts = OnnxForecastEngine._build_session_options()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            for h in ObservatoryConfig.HORIZONS:
                ckpt_path = (
                    self.config.global_ckpt_dir
                    / f"informer_multivariate_H{h}_pretrained.pt"
                )
                full_model, _ = load_serving_pytorch_model(
                    ckpt_path, informer_adapter=adapter_name
                )
                inf_core: nn.Module = full_model
                while True:
                    next_core = getattr(inf_core, "model", None)
                    if next_core is None:
                        next_core = getattr(inf_core, "backbone", None)
                    if not isinstance(next_core, nn.Module):
                        break
                    inf_core = next_core
                InformerDeterministicPatcher.patch(inf_core, adapter_name=adapter_name)

                enc_mod = _EncoderWrapper(inf_core).eval()
                dec_mod = _DecoderWrapper(inf_core).eval()

                with torch.no_grad():
                    enc_pt = enc_mod(x_t)
                    dec_pt = dec_mod(x_t, enc_pt)

                enc_path = tmp_root / f"informer_enc_H{h}.onnx"
                dec_path = tmp_root / f"informer_dec_H{h}.onnx"

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    torch.onnx.export(
                        enc_mod,
                        (x_t,),
                        str(enc_path),
                        opset_version=17,
                        input_names=["x"],
                        output_names=["enc_out"],
                        dynamo=False,
                    )
                    torch.onnx.export(
                        dec_mod,
                        (x_t, enc_pt),
                        str(dec_path),
                        opset_version=17,
                        input_names=["x", "enc_out"],
                        output_names=["preds"],
                        dynamo=False,
                    )

                enc_sess = ort.InferenceSession(
                    str(enc_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                dec_sess = ort.InferenceSession(
                    str(dec_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )

                enc_ort_1 = enc_sess.run(None, {"x": x_np})[0]
                enc_ort_2 = enc_sess.run(None, {"x": x_np})[0]
                dec_ort_1 = dec_sess.run(None, {"x": x_np, "enc_out": enc_ort_1})[0]
                dec_ort_2 = dec_sess.run(None, {"x": x_np, "enc_out": enc_ort_1})[0]

                enc_max_diff = float(np.max(np.abs(enc_pt.numpy() - enc_ort_1)))
                dec_max_diff = float(np.max(np.abs(dec_pt.numpy() - dec_ort_1)))
                enc_rep_diff = float(np.max(np.abs(enc_ort_1 - enc_ort_2)))
                dec_rep_diff = float(np.max(np.abs(dec_ort_1 - dec_ort_2)))

                if (
                    enc_max_diff >= self.PARITY_Z_TOLERANCE
                    or dec_max_diff >= self.PARITY_Z_TOLERANCE
                    or enc_rep_diff != 0.0
                    or dec_rep_diff != 0.0
                ):
                    raise RuntimeError(
                        f"Kiểm định tách riêng Encoder/Decoder Informer H={h} thất bại: "
                        f"enc_diff={enc_max_diff}, dec_diff={dec_max_diff}"
                    )

                results[f"H{h}"] = {
                    "encoder_max_abs_z_diff": enc_max_diff,
                    "decoder_max_abs_z_diff": dec_max_diff,
                    "encoder_repeat_diff": enc_rep_diff,
                    "decoder_repeat_diff": dec_rep_diff,
                }
                del enc_sess, dec_sess, full_model
                gc.collect()

        return results

    def export_and_verify_onnx(
        self,
        drift_result: Optional[InformerDriftGateResult] = None,
    ) -> Dict[str, Any]:
        """
        Thực thi quy trình cổng phát hành `V1`:
        1. Chạy (hoặc nhận) kết quả cổng Drift 17/17 Informer trên `dev.csv`.
        2. Khóa tập `expected_release_keys` TRƯỚC khi chạy export và parity.
        3. Xuất tệp `.onnx` (`opset=17`) cho mọi khóa trong `expected_release_keys`,
           kiểm tra parity `< 1e-4` z-score qua 3 profile dữ liệu và tính SHA-256.
        4. Tính `servable` SAU khi ghi nhận `drift_status` và `parity_status`.
        5. Đánh giá `ReleaseGateSummary` trực tiếp trên `expected_release_keys` và
           lưu `outputs/onnx/onnx_manifest.json`.
        """
        if drift_result is None:
            drift_result = self.evaluate_informer_drift_gate()

        decision = drift_result.decision
        informer_blocked = decision.informer_release_blocked
        selected_adapter = decision.selected_informer_adapter

        all_specs = self.list_canonical_checkpoint_specs()

        # BƯỚC KHÓA TẬP BẮT BUỘC expected_release_keys TRƯỚC KHI EXPORT/PARITY (Spec §3.2.4)
        expected_release_keys: List[str] = [
            spec.model_key
            for spec in all_specs
            if spec.model != "informer" or not informer_blocked
        ]
        expected_set = set(expected_release_keys)

        onnx_dir = self.config.onnx_dir
        onnx_dir.mkdir(parents=True, exist_ok=True)

        profiles_31, profiles_1 = self.build_three_parity_profiles()
        scale_ugm3 = float(ObservatoryConfig.S2_PM25_SCALE)
        sess_opts = OnnxForecastEngine._build_session_options()

        records: Dict[str, CheckpointManifestEntry] = {}

        for spec in all_specs:
            key = spec.model_key
            is_informer = spec.model == "informer"
            pt_sha = (
                self._compute_file_sha256(spec.pt_path)
                if spec.pt_path.exists()
                else None
            )
            rel_pt_path = (
                str(spec.pt_path.relative_to(self.config.course_project_dir)).replace(
                    "\\", "/"
                )
                if spec.pt_path.exists()
                else None
            )
            serving_variant = (
                "Informer_DeterministicServing"
                if is_informer
                else f"{spec.model.upper()}_Standard"
            )

            drift_rec = drift_result.per_checkpoint.get(key, {})

            # Nếu khối Informer bị chặn Fail-Closed: không xuất .onnx, gán servable=False
            if is_informer and informer_blocked:
                onnx_candidate = onnx_dir / f"{key}.onnx"
                if onnx_candidate.exists():
                    onnx_candidate.unlink()
                records[key] = CheckpointManifestEntry(
                    model_key=key,
                    model=spec.model,
                    mode=spec.mode,
                    horizon=spec.horizon,
                    variant=spec.variant,
                    station=spec.station,
                    drift_status="failed_no_common_adapter",
                    parity_status="skipped",
                    release_status="blocked_no_common_adapter",
                    servable=False,
                    onnx_path=None,
                    onnx_sha256=None,
                    pt_path=rel_pt_path,
                    pt_sha256=pt_sha,
                    serving_variant=serving_variant,
                    selected_informer_adapter=None,
                    drift_passed_a=drift_rec.get("drift_passed_a"),
                    drift_passed_b=drift_rec.get("drift_passed_b"),
                    dev_mse_drift_pct_a=drift_rec.get("dev_mse_drift_pct_a"),
                    dev_mse_drift_pct_b=drift_rec.get("dev_mse_drift_pct_b"),
                    E_mse_orig=drift_rec.get("E_mse_orig"),
                    mse_of_mean_orig=drift_rec.get("mse_of_mean_orig"),
                    mean_abs_diff_ugm3=drift_rec.get("mean_abs_diff_ugm3"),
                    max_abs_diff_ugm3=drift_rec.get("max_abs_diff_ugm3"),
                    mean_abs_diff_ugm3_a=drift_rec.get("mean_abs_diff_ugm3_a"),
                    max_abs_diff_ugm3_a=drift_rec.get("max_abs_diff_ugm3_a"),
                    mean_abs_diff_ugm3_b=drift_rec.get("mean_abs_diff_ugm3_b"),
                    max_abs_diff_ugm3_b=drift_rec.get("max_abs_diff_ugm3_b"),
                    dev_window_indices_sha256=drift_rec.get("dev_window_indices_sha256"),
                )
                continue

            # Xác định drift_status trước khi chạy parity
            if is_informer:
                chosen_passed = (
                    bool(drift_rec.get("drift_passed_a"))
                    if selected_adapter == "FixedIndexProbSparse"
                    else bool(drift_rec.get("drift_passed_b"))
                )
                drift_status = "passed" if chosen_passed else "failed"
            else:
                drift_status = "not_applicable"

            onnx_file = onnx_dir / f"{key}.onnx"
            adapter_arg = selected_adapter if is_informer else None
            pt_model, _ = load_serving_pytorch_model(
                spec.pt_path, informer_adapter=adapter_arg
            )

            profile_map = profiles_1 if spec.mode == "univariate" else profiles_31
            dummy_np = profile_map["dev_normal"]
            dummy_tensor = torch.from_numpy(dummy_np)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                torch.onnx.export(
                    pt_model,
                    (dummy_tensor,),
                    str(onnx_file),
                    opset_version=17,
                    input_names=["input"],
                    output_names=["output"],
                    do_constant_folding=True,
                    dynamo=False,
                )

            onnx_model_proto = onnx.load(str(onnx_file))
            onnx.checker.check_model(onnx_model_proto)
            del onnx_model_proto

            ort_sess = ort.InferenceSession(
                str(onnx_file),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            input_name = ort_sess.get_inputs()[0].name

            profile_max_z_diffs: Dict[str, float] = {}
            max_pt_repeat_diff = 0.0
            max_onnx_repeat_diff = 0.0

            for prof_name, x_np in profile_map.items():
                x_t = torch.from_numpy(x_np)
                with torch.no_grad():
                    y_pt_1 = pt_model(x_t).detach().cpu().numpy().reshape(-1)
                    y_pt_2 = pt_model(x_t).detach().cpu().numpy().reshape(-1)

                y_ort_1 = ort_sess.run(None, {input_name: x_np})[0].reshape(-1)
                y_ort_2 = ort_sess.run(None, {input_name: x_np})[0].reshape(-1)

                pt_rep = float(np.max(np.abs(y_pt_1 - y_pt_2)))
                ort_rep = float(np.max(np.abs(y_ort_1 - y_ort_2)))
                max_pt_repeat_diff = max(max_pt_repeat_diff, pt_rep)
                max_onnx_repeat_diff = max(max_onnx_repeat_diff, ort_rep)

                z_diff = float(np.max(np.abs(y_pt_1 - y_ort_1)))
                profile_max_z_diffs[prof_name] = z_diff

            del ort_sess, pt_model
            gc.collect()

            overall_max_z_diff = float(max(profile_max_z_diffs.values()))
            overall_max_ugm3_diff = float(overall_max_z_diff * scale_ugm3)

            parity_ok = (
                math.isfinite(overall_max_z_diff)
                and overall_max_z_diff < self.PARITY_Z_TOLERANCE
                and max_pt_repeat_diff == 0.0
                and max_onnx_repeat_diff == 0.0
            )
            parity_status = "passed" if parity_ok else "failed"
            onnx_sha = self._compute_file_sha256(onnx_file)

            # TÍNH servable SAU KHI ĐÃ CÓ drift_status VÀ parity_status (Spec §3.2.4)
            is_servable = (
                key in expected_set
                and drift_status in {"passed", "not_applicable"}
                and parity_status == "passed"
            )
            release_status = "passed" if is_servable else f"failed_{parity_status}"

            records[key] = CheckpointManifestEntry(
                model_key=key,
                model=spec.model,
                mode=spec.mode,
                horizon=spec.horizon,
                variant=spec.variant,
                station=spec.station,
                drift_status=drift_status,
                parity_status=parity_status,
                release_status=release_status,
                servable=is_servable,
                onnx_path=onnx_file.name,
                onnx_sha256=onnx_sha,
                pt_path=rel_pt_path,
                pt_sha256=pt_sha,
                serving_variant=serving_variant,
                selected_informer_adapter=selected_adapter if is_informer else None,
                max_abs_z_diff=overall_max_z_diff,
                max_abs_ugm3_diff=overall_max_ugm3_diff,
                profile_max_z_diffs=profile_max_z_diffs,
                pt_repeat_max_diff=max_pt_repeat_diff,
                onnx_repeat_max_diff=max_onnx_repeat_diff,
                drift_passed_a=drift_rec.get("drift_passed_a") if is_informer else None,
                drift_passed_b=drift_rec.get("drift_passed_b") if is_informer else None,
                dev_mse_drift_pct_a=drift_rec.get("dev_mse_drift_pct_a")
                if is_informer
                else None,
                dev_mse_drift_pct_b=drift_rec.get("dev_mse_drift_pct_b")
                if is_informer
                else None,
                E_mse_orig=drift_rec.get("E_mse_orig") if is_informer else None,
                mse_of_mean_orig=drift_rec.get("mse_of_mean_orig")
                if is_informer
                else None,
                mean_abs_diff_ugm3=drift_rec.get("mean_abs_diff_ugm3")
                if is_informer
                else None,
                max_abs_diff_ugm3=drift_rec.get("max_abs_diff_ugm3")
                if is_informer
                else None,
                mean_abs_diff_ugm3_a=drift_rec.get("mean_abs_diff_ugm3_a")
                if is_informer
                else None,
                max_abs_diff_ugm3_a=drift_rec.get("max_abs_diff_ugm3_a")
                if is_informer
                else None,
                mean_abs_diff_ugm3_b=drift_rec.get("mean_abs_diff_ugm3_b")
                if is_informer
                else None,
                max_abs_diff_ugm3_b=drift_rec.get("max_abs_diff_ugm3_b")
                if is_informer
                else None,
                dev_window_indices_sha256=drift_rec.get("dev_window_indices_sha256")
                if is_informer
                else None,
            )

        # Kiểm định tách riêng Encoder và Decoder của Informer trên cả 4 tầm H ∈ {24, 48, 96, 192}
        enc_dec_check = self.verify_informer_encoder_decoder_separate_parity(
            adapter_name=selected_adapter or "FixedIndexProbSparse"
        )

        gate_summary = self.evaluate_release_gate(
            expected_keys=expected_release_keys,
            records=records,
        )

        manifest_payload: Dict[str, Any] = {
            "schema_version": "1.0",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "opset_version": 17,
            "parity_z_tolerance": self.PARITY_Z_TOLERANCE,
            "parity_ugm3_tolerance": round(self.PARITY_Z_TOLERANCE * scale_ugm3, 6),
            "informer_release_blocked": informer_blocked,
            "selected_informer_adapter": selected_adapter,
            "release_gate_summary": gate_summary.to_dict(),
            "informer_drift_gate": drift_result.to_dict(),
            "informer_encoder_decoder_separate_parity": enc_dec_check,
            "models": {k: v.to_dict() for k, v in records.items()},
        }

        manifest_path = self.config.onnx_manifest_path
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return manifest_payload

    def build_imputation_stats_wp01(self) -> Dict[str, Any]:
        """
        Trích xuất thống kê điền khuyết từ phân vùng tập `train` (`<= 2015-12-31 23:00:00`)
        trên 12 tệp `data/raw/PRSA_Data_*.csv` theo đúng công thức WP01
        (`src/data_pipeline/preprocess.py:99-108`) và lưu `outputs/web_cache/imputation_stats_wp01.json`.
        """
        raw_dir = self.config.raw_data_dir
        csv_files = sorted(raw_dir.glob("PRSA_Data_*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu thô PRSA_Data_*.csv tại: {raw_dir}"
            )

        raw_df = pd.concat([pd.read_csv(p) for p in csv_files], ignore_index=True)
        rename_map = {
            col: col.strip().lower()
            for col in raw_df.columns
            if col.strip().lower() in set(CONTINUOUS_COLS) | {"wd", "cbwd", "station", "year", "month", "day", "hour"}
        }
        raw_df = raw_df.rename(columns=rename_map)
        for col in CONTINUOUS_COLS:
            raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

        splits = split_chronological_per_station(raw_df)
        train_df = splits["train"]

        station_medians_df = train_df.groupby("station")[CONTINUOUS_COLS].median()
        global_medians_series = train_df[CONTINUOUS_COLS].median()

        global_medians: Dict[str, float] = {
            col: round(float(global_medians_series[col]), 6)
            for col in CONTINUOUS_COLS
        }

        station_medians: Dict[str, Dict[str, float]] = {}
        for st in ObservatoryConfig.PRSA_STATIONS:
            if st in station_medians_df.index:
                filled_row = station_medians_df.loc[st].fillna(global_medians_series)
                station_medians[st] = {
                    col: round(float(filled_row[col]), 6) for col in CONTINUOUS_COLS
                }
            else:
                station_medians[st] = dict(global_medians)

        wd_col = "wd" if "wd" in train_df.columns else "cbwd"
        station_wd_mode: Dict[str, str] = {}
        for st, grp in train_df.groupby("station"):
            clean_wds = [
                str(v).strip().upper()
                for v in grp[wd_col].dropna().tolist()
                if str(v).strip().upper() in ObservatoryConfig.WIND_DIRECTIONS
            ]
            if clean_wds:
                mode_val = str(pd.Series(clean_wds).mode().iloc[0])
            else:
                mode_val = "NW"
            station_wd_mode[str(st)] = mode_val

        for st in ObservatoryConfig.PRSA_STATIONS:
            station_wd_mode.setdefault(st, "NW")

        payload: Dict[str, Any] = {
            "preprocessing_version": "prep_v1_wp01_causal_upload",
            "train_split_end": "2015-12-31 23:00:00",
            "default_unknown_station_wd_mode": "NW",
            "continuous_features": list(CONTINUOUS_COLS),
            "global_medians": global_medians,
            "station_medians": station_medians,
            "station_wd_mode": station_wd_mode,
        }

        out_path = self.config.imputation_stats_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return payload

    def build_telemetry_and_episodes(self) -> Tuple[Path, Dict[str, Any]]:
        """
        Tạo tệp `outputs/web_cache/telemetry_test.parquet` (gồm 52.128 dòng tập test,
        mặt nạ quan trắc thô `pm25_is_observed` ghép từ `data/raw/PRSA_Data_*.csv`,
        khí tượng vật lý và 30 đặc trưng `s1` ở định dạng `float32`) và tệp
        `outputs/web_cache/smog_episodes.json` (6 đợt Smog Spike chọn tất định).
        """
        test_csv_path = self.config.preprocess_data_dir / "test.csv"
        if not test_csv_path.exists():
            raise FileNotFoundError(f"Không tìm thấy test.csv tại: {test_csv_path}")

        test_df = pd.read_csv(test_csv_path)
        test_df["timestamp"] = TimestampNormalizer.to_shanghai_series(
            test_df["datetime"]
        )

        # Trích xuất mặt nạ pm25_is_observed thô từ 12 tệp data/raw/PRSA_Data_*.csv
        raw_parts: List[pd.DataFrame] = []
        use_cols = {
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
        }
        for csv_path in sorted(self.config.raw_data_dir.glob("PRSA_Data_*.csv")):
            part = pd.read_csv(csv_path, usecols=lambda c: c in use_cols)
            ts = pd.to_datetime(part[["year", "month", "day", "hour"]])
            part["timestamp"] = TimestampNormalizer.to_shanghai_series(ts)
            part = part[
                (part["timestamp"] >= pd.Timestamp("2016-09-01 00:00:00+08:00"))
                & (part["timestamp"] <= pd.Timestamp("2017-02-28 23:00:00+08:00"))
            ].copy()
            raw_pm25 = pd.to_numeric(part["PM2.5"], errors="coerce")
            part["pm25_is_observed"] = np.isfinite(raw_pm25)
            part["raw_temp_c"] = pd.to_numeric(part["TEMP"], errors="coerce")
            part["raw_pres_hpa"] = pd.to_numeric(part["PRES"], errors="coerce")
            part["raw_dewp_c"] = pd.to_numeric(part["DEWP"], errors="coerce")
            part["raw_rain_mm"] = pd.to_numeric(part["RAIN"], errors="coerce")
            part["raw_wspm_ms"] = pd.to_numeric(part["WSPM"], errors="coerce")
            part["raw_wd"] = part["wd"]
            raw_parts.append(
                part[
                    [
                        "station",
                        "timestamp",
                        "pm25_is_observed",
                        "raw_temp_c",
                        "raw_pres_hpa",
                        "raw_dewp_c",
                        "raw_rain_mm",
                        "raw_wspm_ms",
                        "raw_wd",
                    ]
                ]
            )

        raw_overlay = pd.concat(raw_parts, ignore_index=True)
        merged = pd.merge(
            test_df,
            raw_overlay,
            on=["station", "timestamp"],
            how="left",
        )
        merged["pm25_is_observed"] = merged["pm25_is_observed"].fillna(False).astype(bool)
        merged["pm2.5"] = pd.to_numeric(merged["pm2.5"], errors="coerce").astype(np.float32)
        merged["pm25_ugm3"] = merged["pm2.5"].astype(np.float32)

        # Khôi phục khí tượng vật lý từ s1 cho các ô đã điền khuyết để thông số hiển thị liền mạch
        scalers = self._get_scalers()
        s1_names = list(scalers.s1_features)
        s1_means = scalers.s1.mean_
        s1_scales = scalers.s1.scale_
        phys_specs = (
            ("temp_c", "raw_temp_c", "temp", False),
            ("pres_hpa", "raw_pres_hpa", "pres", False),
            ("dewp_c", "raw_dewp_c", "dewp", False),
            ("rain_mm", "raw_rain_mm", "rain", True),
            ("wspm_ms", "raw_wspm_ms", "wspm", True),
        )
        for target_col, raw_col, s1_col, clip_non_neg in phys_specs:
            idx = s1_names.index(s1_col)
            s1_unscaled = (
                pd.to_numeric(merged[s1_col], errors="coerce") * float(s1_scales[idx])
                + float(s1_means[idx])
            )
            if clip_non_neg:
                s1_unscaled = np.clip(s1_unscaled, 0.0, None)
            combined = merged[raw_col].where(merged[raw_col].notna(), s1_unscaled)
            merged[target_col] = pd.to_numeric(combined, errors="coerce").astype(np.float32)

        wd_cols = [f"wd_{w}" for w in ObservatoryConfig.WIND_DIRECTIONS]
        wd_matrix = merged[wd_cols].to_numpy(dtype=np.float32)
        best_wd_idx = np.argmax(wd_matrix, axis=1)
        decoded_wd = [
            ObservatoryConfig.WIND_DIRECTIONS[int(i)] for i in best_wd_idx
        ]
        cleaned_wd: List[str] = []
        for raw_w, fallback_w in zip(merged["raw_wd"].tolist(), decoded_wd):
            if pd.notna(raw_w) and str(raw_w).strip().upper() in ObservatoryConfig.WIND_DIRECTIONS:
                cleaned_wd.append(str(raw_w).strip().upper())
            else:
                cleaned_wd.append(fallback_w)
        merged["wd"] = cleaned_wd

        drop_temp_cols = [
            "raw_temp_c",
            "raw_pres_hpa",
            "raw_dewp_c",
            "raw_rain_mm",
            "raw_wspm_ms",
            "raw_wd",
        ]
        merged = merged.drop(columns=drop_temp_cols)

        float32_cols = (
            "pm2.5",
            "pm25_ugm3",
            "temp_c",
            "dewp_c",
            "pres_hpa",
            "rain_mm",
            "wspm_ms",
            *S1_EXPECTED_FEATURES,
        )
        for col in float32_cols:
            if col in merged.columns:
                merged[col] = pd.to_numeric(merged[col], errors="coerce").astype(np.float32)

        merged = merged.sort_values(["station", "timestamp"]).reset_index(drop=True)

        parquet_path = self.config.telemetry_parquet_path
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(parquet_path, index=False)

        episodes_payload = dict(
            SmogEpisodeCatalog.select_episodes_from_df(merged, target_count=6)
        )
        episodes_path = self.config.smog_episodes_path
        episodes_path.write_text(
            json.dumps(episodes_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return parquet_path, episodes_payload

    @staticmethod
    def _locate_spike_sample_metadata(
        test_csv_path: Path,
        feature_cols: List[str],
        spike_threshold: float = 150.0,
        lookback: int = 96,
        horizon: int = 24,
        stride: int = 12,
        num_samples: int = 30,
        seed: int = 42,
        sample_idx: int = 0,
    ) -> Dict[str, str]:
        """
        Truy vết chính xác trạm và khung thời gian `[window_start_iso, window_end_iso]`
        cùng `target_first_hour_iso` của mẫu `sample_idx` được trích bởi
        `extract_spikes_and_normal_windows` (`src/xai/ig_explainer.py:433-474`).
        """
        df = pd.read_csv(test_csv_path)
        window_metas: List[Dict[str, str]] = []
        first_target_vals: List[float] = []

        for station_name, group in df.groupby("station", sort=False):
            if "datetime" in group.columns:
                group = group.sort_values("datetime").reset_index(drop=True)
            data_y = group[TARGET_COL].to_numpy(dtype=np.float32)
            dt_col = group["datetime"].tolist()
            last_start = len(group) - lookback - horizon

            for start in range(0, last_start + 1, stride):
                x_end = start + lookback
                first_target_vals.append(float(data_y[x_end]))
                win_start_iso = TimestampNormalizer.to_shanghai_ts(
                    dt_col[start]
                ).isoformat()
                win_end_iso = TimestampNormalizer.to_shanghai_ts(
                    dt_col[x_end - 1]
                ).isoformat()
                target_first_iso = TimestampNormalizer.to_shanghai_ts(
                    dt_col[x_end]
                ).isoformat()
                window_metas.append(
                    {
                        "sample_station": str(station_name),
                        "window_start_iso": win_start_iso,
                        "window_end_iso": win_end_iso,
                        "target_first_hour_iso": target_first_iso,
                    }
                )

        y_first = np.asarray(first_target_vals, dtype=np.float32)
        spike_indices = np.where(y_first > spike_threshold)[0]
        rng = np.random.default_rng(seed)
        if len(spike_indices) > num_samples:
            chosen = rng.choice(len(spike_indices), size=num_samples, replace=False)
            spike_indices = spike_indices[chosen]

        target_global_idx = int(spike_indices[sample_idx])
        return window_metas[target_global_idx]

    @staticmethod
    def _is_physical_unscaled_csv(test_csv_path: Path) -> bool:
        """
        Phát hiện tệp `test.csv` ở thang đo vật lý chưa chuẩn hóa (chuẩn v3) so với bản
        legacy đã z-score 30 cột ngoại sinh bằng cách kiểm tra giá trị trung bình cột `pres`.
        """
        header_cols = pd.read_csv(test_csv_path, nrows=0).columns.tolist()
        if "pres" not in header_cols:
            return False
        pres_series = pd.to_numeric(
            pd.read_csv(test_csv_path, usecols=["pres"], nrows=5000)["pres"],
            errors="coerce",
        ).dropna()
        if pres_series.empty:
            return False
        pres_mean = float(pres_series.mean())
        return bool(math.isfinite(pres_mean) and abs(pres_mean) > 500.0)

    @staticmethod
    def _resolve_xai_n_steps(
        archived_ig: Dict[str, Any],
        override_n_steps: Optional[int] = None,
    ) -> int:
        """
        Xác định số bước tích phân Riemann `n_steps` cho Integrated Gradients theo thứ tự ưu tiên:
        1. Tham số truyền tường minh `override_n_steps` (`int >= 1`).
        2. Trường `archived_ig.get("n_steps")` nếu tồn tại và hợp lệ (`int >= 1`).
        3. Mặc định `30` (khớp `dvc.yaml` lệnh `--num-samples 30 --n-steps 30`).
        """
        if override_n_steps is not None:
            if isinstance(override_n_steps, bool) or not isinstance(override_n_steps, int) or override_n_steps < 1:
                raise ValueError(
                    f"xai_n_steps phải là số nguyên dương (>= 1), nhận được: {override_n_steps!r}"
                )
            return int(override_n_steps)
        archived_steps = archived_ig.get("n_steps")
        if (
            isinstance(archived_steps, int)
            and not isinstance(archived_steps, bool)
            and archived_steps >= 1
        ):
            return int(archived_steps)
        return 30

    def _load_xai_model_and_metadata(
        self,
        ckpt_path: Path,
        device_str: str = "cpu",
    ) -> Tuple[nn.Module, List[str], Dict[str, Any]]:
        """
        Nạp mô hình XAI, danh sách đặc trưng và `StandardScaler` đồng hành cho checkpoint.

        Ưu tiên gọi `load_model_and_checkpoint()` của WP04; nếu môi trường cục bộ không cài
        `mlflow`/`dvc` thì fallback an toàn sang `load_serving_pytorch_model()` và tự nạp
        `scaler_12stations_{mode}.joblib` khi `ckpt` chưa chứa khóa `"scaler"`.
        """
        try:
            model, feature_cols, ckpt = load_model_and_checkpoint(
                str(ckpt_path), device=device_str
            )
            ckpt = dict(ckpt)
        except ModuleNotFoundError as exc:
            if exc.name not in {"mlflow", "dvc"} and not str(exc).startswith(
                ("No module named 'mlflow", "No module named 'dvc")
            ):
                raise
            model, ckpt = load_serving_pytorch_model(
                ckpt_path, informer_adapter=None
            )
            ckpt = dict(ckpt)
            feature_cols = list(ckpt.get("feature_cols") or [])

        mode = str(ckpt.get("mode", "multivariate")).strip().lower()
        if not feature_cols:
            feature_cols = (
                ["pm2.5"] if mode == "univariate" else list(S2_EXPECTED_FEATURES)
            )

        if ckpt.get("scaler") is None:
            scaler_filename = f"scaler_12stations_{mode}.joblib"
            scaler_candidates = (
                ckpt_path.parent / scaler_filename,
                self.config.global_ckpt_dir / scaler_filename,
            )
            scaler_path = next((p for p in scaler_candidates if p.exists()), None)
            if scaler_path is not None:
                loaded_scaler = joblib.load(scaler_path)
                n_in = getattr(loaded_scaler, "n_features_in_", None)
                if n_in is not None and int(n_in) != len(feature_cols):
                    raise ValueError(
                        f"Số đặc trưng của scaler ({n_in}) tại '{scaler_path}' không khớp "
                        f"với checkpoint XAI ({len(feature_cols)})."
                    )
                ckpt["scaler"] = loaded_scaler
                ckpt["scaler_path"] = str(scaler_path)

        return model, feature_cols, ckpt

    def build_reconstructed_xai_json(
        self,
        xai_n_steps: Optional[int] = None,
        strict_xai_parity: bool = False,
    ) -> Dict[str, Any]:
        """
        Tái lập ma trận tương tác Integrated Gradients `[15, 96]` từ cấu hình chuẩn
        `run_t0402_pipeline` (`seed=42`, `stride=12`, `num_samples=30`, `sample_idx=0`,
        `top_k=15`, `n_steps` lấy từ tham số / `archived_ig.get("n_steps")` / mặc định `30`)
        trên `data/preprocess/test.csv` và checkpoint
        `outputs/checkpoints/global/patchtst_multivariate_H24_seed42_pretrained.pt`.

        Tự động phát hiện `test.csv` thang vật lý v3 (`abs(pres_mean) > 500`) hoặc
        `archived_ig.get("input_scaled") is True` để truyền `scaler` khớp `ig_explainer.py`,
        đồng thời bảo toàn hành vi legacy khi `test.csv` đã chuẩn hóa sẵn.

        Tuyệt đối KHÔNG ghi đè bất kỳ tệp nào trong `outputs/reports/`.
        Thực hiện đủ 2 phép kiểm định `V3` trung thực:
        1. `serialization_self_check_max_diff == 0.0` trên ma trận `[15, 96]` giữ dấu.
        2. Đối chiếu `aggregate_30_vs_archived_json_max_abs_diff < 1e-3` so với
           `outputs/reports/ig_smog_spikes_attribution.json`: ghi rõ `parity_passed` &
           `provenance_mismatch_reason` (cảnh báo không làm sập pipeline ở chế độ mặc định
           `strict_xai_parity=False`, hoặc ném `RuntimeError` khi `strict_xai_parity=True`).
        """
        ckpt_path = (
            self.config.global_ckpt_dir
            / "patchtst_multivariate_H24_seed42_pretrained.pt"
        )
        test_csv_path = self.config.preprocess_data_dir / "test.csv"
        archived_ig_path = (
            self.config.reports_dir / "ig_smog_spikes_attribution.json"
        )

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint XAI WP04 tại: {ckpt_path}")
        if not test_csv_path.exists():
            raise FileNotFoundError(f"Không tìm thấy test.csv tại: {test_csv_path}")
        if not archived_ig_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy ig_smog_spikes_attribution.json tại: {archived_ig_path}"
            )

        archived_ig = json.loads(archived_ig_path.read_text(encoding="utf-8"))

        device_str = "cpu"
        model, feature_cols, ckpt = self._load_xai_model_and_metadata(
            ckpt_path=ckpt_path, device_str=device_str
        )
        lookback = int(ckpt.get("lookback", 96))
        horizon = int(ckpt.get("horizon", 24))
        num_samples = 30
        stride = 12
        seed = 42
        n_steps = self._resolve_xai_n_steps(archived_ig, override_n_steps=xai_n_steps)
        sample_idx = 0
        top_k = 15

        is_physical_csv = self._is_physical_unscaled_csv(test_csv_path)
        should_apply_scaler = bool(
            is_physical_csv or archived_ig.get("input_scaled") is True
        )
        scaler_to_use = ckpt.get("scaler") if should_apply_scaler else None
        if should_apply_scaler and scaler_to_use is None:
            warnings.warn(
                "Phát hiện test.csv ở thang vật lý (hoặc archived JSON bật input_scaled=True) "
                "nhưng không tìm thấy StandardScaler đi kèm; dữ liệu IG sẽ giữ nguyên thang gốc.",
                UserWarning,
                stacklevel=2,
            )

        spikes_tensor, _ = extract_spikes_and_normal_windows(
            str(test_csv_path),
            feature_cols=feature_cols,
            lookback=lookback,
            horizon=horizon,
            num_samples=num_samples,
            stride=stride,
            seed=seed,
            scaler=scaler_to_use,
        )

        sample_meta = self._locate_spike_sample_metadata(
            test_csv_path=test_csv_path,
            feature_cols=feature_cols,
            lookback=lookback,
            horizon=horizon,
            stride=stride,
            num_samples=num_samples,
            seed=seed,
            sample_idx=sample_idx,
        )

        explainer = IGExplainer(model, feature_cols, device=device_str)
        spike_attrs, spike_deltas = explainer.attribute(
            spikes_tensor, n_steps=n_steps
        )

        # Trích xuất ma trận [15, 96] giữ nguyên dấu cho sample_idx=0 khớp plot_spike_heatmap
        sample_attr = np.asarray(spike_attrs[sample_idx], dtype=np.float64)  # [96, 31]
        feat_importance = np.mean(np.abs(sample_attr), axis=0)
        top_indices = np.argsort(-feat_importance)[:top_k]

        selected_attr = sample_attr[:, top_indices].T  # [15, 96]
        selected_names = [str(feature_cols[int(i)]) for i in top_indices]
        vmax_p98 = float(np.percentile(np.abs(selected_attr), 98))
        lookback_hours_offset = list(range(-lookback, 0))
        lookback_lags = [f"t{h}h" for h in lookback_hours_offset]

        values_signed_list: List[List[float]] = [
            [float(val) for val in row] for row in selected_attr.tolist()
        ]

        # Kiểm định V3 (a): toàn vẹn tuần tự hóa JSON của chính lượt tái lập (max_diff == 0.0)
        serialized_matrix_json = json.dumps(values_signed_list)
        deserialized_arr = np.asarray(
            json.loads(serialized_matrix_json), dtype=np.float64
        )
        serialization_self_check_max_diff = float(
            np.max(np.abs(selected_attr - deserialized_arr))
        )
        if serialization_self_check_max_diff != 0.0:
            raise RuntimeError(
                f"Lỗi tuần tự hóa ma trận XAI V3: max_diff={serialization_self_check_max_diff} != 0.0"
            )

        # Kiểm định V3 (b): đối chiếu tổng hợp 30 mẫu với JSON lưu trữ WP04 (< 1e-3)
        reconstructed_summary = explainer.export_for_dashboard(
            spike_attrs, spike_deltas, top_k=top_k
        )
        archived_all = archived_ig.get("all_attributions", {})
        recon_all = reconstructed_summary.get("all_attributions", {})

        abs_diffs = [
            abs(float(recon_all.get(feat, 0.0)) - float(archived_all[feat]))
            for feat in archived_all.keys()
        ]
        aggregate_max_abs_diff = float(max(abs_diffs)) if abs_diffs else 0.0
        parity_passed = bool(aggregate_max_abs_diff < 1e-3)
        provenance_mismatch_reason: Optional[str] = None
        if not parity_passed:
            provenance_mismatch_reason = (
                f"Sai khác tổng hợp 30 mẫu IG ({aggregate_max_abs_diff:.6f} >= 1e-3) giữa "
                f"lượt tái lập hiện tại (input_scaled={scaler_to_use is not None}, n_steps={n_steps}) "
                f"và JSON lưu trữ (input_scaled={archived_ig.get('input_scaled')}, "
                f"checkpoint_path={archived_ig.get('checkpoint_path')}); khả năng do lệch phiên bản "
                f"checkpoint/test.csv (ví dụ JSON v2 tạm thời đối chiếu trọng số v3)."
            )
            if strict_xai_parity:
                raise RuntimeError(
                    f"Sai khác tổng hợp 30 mẫu IG so với JSON WP04 vượt ngưỡng 1e-3: "
                    f"{aggregate_max_abs_diff} ({provenance_mismatch_reason})"
                )
            warnings.warn(provenance_mismatch_reason, UserWarning, stacklevel=2)
            print(f"[WARN] XAI provenance mismatch (strict_xai_parity=False): {provenance_mismatch_reason}")

        input_test_sha = self._compute_file_sha256(test_csv_path)
        ckpt_sha = self._compute_file_sha256(ckpt_path)

        prov_obj = XAIReconstructionProvenance(
            is_reconstructed=True,
            input_test_csv_sha256=input_test_sha,
            checkpoint_sha256=ckpt_sha,
            python_version=platform.python_version(),
            torch_version=str(torch.__version__),
            captum_version=str(getattr(captum, "__version__", "unknown")),
            device=device_str,
            seed=seed,
            stride=stride,
            num_samples=num_samples,
            n_steps=n_steps,
            sample_idx=sample_idx,
            sample_station=sample_meta["sample_station"],
            window_start_iso=sample_meta["window_start_iso"],
            window_end_iso=sample_meta["window_end_iso"],
            target_first_hour_iso=sample_meta["target_first_hour_iso"],
            time_origin_definition="t=0 là giờ dự báo đầu tiên (t₀+1h); trục X t-96h..t-1h",
            aggregation="single_sample_signed",
            feature_names_top15=selected_names,
            vmax_p98=vmax_p98,
            input_scaled=scaler_to_use is not None,
            serialization_self_check_max_diff=serialization_self_check_max_diff,
            aggregate_30_vs_archived_json_max_abs_diff=aggregate_max_abs_diff,
            parity_passed=parity_passed,
            provenance_mismatch_reason=provenance_mismatch_reason,
        )

        heatmap_sample_0: Dict[str, Any] = {
            "sample_idx": sample_idx,
            "top_k": top_k,
            "shape": [top_k, lookback],
            "feature_names_top15": selected_names,
            "lookback_lags": lookback_lags,
            "lookback_hours_offset": lookback_hours_offset,
            "values_signed": values_signed_list,
            "vmax_p98": vmax_p98,
            "vmin_p98": -vmax_p98,
            "sample_station": sample_meta["sample_station"],
            "window_start_iso": sample_meta["window_start_iso"],
            "window_end_iso": sample_meta["window_end_iso"],
            "target_first_hour_iso": sample_meta["target_first_hour_iso"],
            "time_origin_definition": prov_obj.time_origin_definition,
            "aggregation": prov_obj.aggregation,
        }

        payload: Dict[str, Any] = {
            "interactive_matrix": {
                "heatmap_sample_0": heatmap_sample_0,
                **heatmap_sample_0,
                "reconstructed_aggregate_30": reconstructed_summary,
            },
            "reconstruction_provenance": prov_obj.model_dump(),
        }

        out_path = self.config.xai_interactive_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return payload

    def build_all(
        self,
        xai_n_steps: Optional[int] = None,
        strict_xai_parity: bool = False,
    ) -> Dict[str, Any]:
        """
        Thực thi tuần tự toàn bộ quy trình chuẩn bị tài nguyên ngoại tuyến cho Observatory:
        1. `build_imputation_stats_wp01()` -> `outputs/web_cache/imputation_stats_wp01.json`
        2. `build_telemetry_and_episodes()` -> `outputs/web_cache/telemetry_test.parquet` & `smog_episodes.json`
        3. `evaluate_informer_drift_gate()` & `export_and_verify_onnx()` -> `outputs/onnx/*.onnx` & `onnx_manifest.json`
        4. `build_reconstructed_xai_json()` -> `outputs/web_cache/xai_interactive.json`
        """
        print("[1/4] Đang trích xuất thống kê điền khuyết WP01 (imputation_stats_wp01.json)...")
        imp_stats = self.build_imputation_stats_wp01()

        print("[2/4] Đang đóng gói telemetry_test.parquet và danh mục smog_episodes.json...")
        parquet_path, episodes_payload = self.build_telemetry_and_episodes()

        print("[3/4] Đang đánh giá cổng Drift 17/17 Informer trên dev.csv và xuất ONNX opset=17 (V1)...")
        drift_result = self.evaluate_informer_drift_gate()
        manifest_payload = self.export_and_verify_onnx(drift_result=drift_result)

        print("[4/4] Đang tái lập ma trận tương tác Integrated Gradients [15, 96] (xai_interactive.json, V3)...")
        xai_payload = self.build_reconstructed_xai_json(
            xai_n_steps=xai_n_steps,
            strict_xai_parity=strict_xai_parity,
        )

        return {
            "imputation_stats": imp_stats,
            "telemetry_parquet_path": str(parquet_path),
            "episodes": episodes_payload,
            "manifest": manifest_payload,
            "xai_interactive": xai_payload,
        }


def main() -> None:
    """Điểm vào dòng lệnh (CLI) để chuẩn bị toàn bộ tài nguyên ngoại tuyến cho Observatory."""
    parser = argparse.ArgumentParser(
        description="Chuẩn bị tài nguyên ONNX, cổng Drift 17 Informer, Parity V1 và Web Cache V3."
    )
    parser.add_argument(
        "--course-project-dir",
        type=Path,
        default=None,
        help="Thư mục gốc course_project (mặc định tự phát hiện).",
    )
    parser.add_argument(
        "--xai-n-steps",
        type=int,
        default=None,
        help="Ghi đè số bước tích phân Riemann cho Integrated Gradients (mặc định đọc từ archived JSON hoặc 30).",
    )
    parser.add_argument(
        "--strict-xai-parity",
        action="store_true",
        help="Bật kiểm định nghiêm ngặt: ném RuntimeError nếu sai khác tổng hợp 30 mẫu IG >= 1e-3 so với JSON lưu trữ.",
    )
    args = parser.parse_args()

    cfg = ObservatoryConfig(course_project_dir=args.course_project_dir)
    builder = ObservatoryAssetBuilder(config=cfg)
    summary = builder.build_all(
        xai_n_steps=args.xai_n_steps,
        strict_xai_parity=args.strict_xai_parity,
    )

    manifest = summary["manifest"]
    gate = manifest["release_gate_summary"]
    prov = summary["xai_interactive"]["reconstruction_provenance"]
    print(
        f"[DONE] informer_release_blocked={manifest['informer_release_blocked']} | "
        f"selected_adapter={manifest['selected_informer_adapter']} | "
        f"V1_passed={gate['passed']} ({len(gate['passed_keys'])}/{len(gate['expected_keys'])}) | "
        f"V3_agg_diff={prov['aggregate_30_vs_archived_json_max_abs_diff']:.6e} | "
        f"V3_parity_passed={prov['parity_passed']}"
    )


if __name__ == "__main__":
    main()

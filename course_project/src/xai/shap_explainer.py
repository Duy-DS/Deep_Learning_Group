"""
T0401 — Tích hợp thư viện SHAP để giải thích Feature Importance cho dự báo PM2.5.

Đáp ứng tiêu chí hoàn thành (DoD):
- Tích hợp thư viện `shap` (`GradientExplainer` & `KernelExplainer`) tương thích với
  toàn bộ kiến trúc PyTorch Time-Series WP02 (`LSTM`, `DLinear`) và WP03 (`Informer`,
  `Informer_Full`, `PatchTST`).
- Định lượng mức độ đóng góp toàn cục (Global Importance: Mean |SHAP|, tỷ trọng %,
  chiều tác động có dấu và tương quan giá trị biến - SHAP) của `TEMP`, `DEWP`, `wd`...
- Xuất đầy đủ dữ liệu giải thích dự báo cao / thấp và hàm suy luận đơn cửa sổ phục vụ
  tích hợp trực tiếp lên Dashboard Streamlit ở T0504 (`src/app/main.py`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from src.data_pipeline.dataset import make_sliding_windows
from src.data_pipeline.preprocess import TARGET_COL
from training_loop import (
    ALL_SUPPORTED_MODELS,
    apply_yaml_config,
    build_model,
    load_and_prepare_wp01_splits,
    load_model_configs,
    set_seed,
)
import sys

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

SHAPMethod = Literal["gradient", "kernel"]
TargetReduceMode = Literal["mean", "peak", "step"]


def map_column_to_logical_variable(col_name: str) -> str:
    """
    Gom các cột mã hóa mở rộng (One-Hot hướng gió `wd_*` / `cbwd_*`, chu kỳ sin/cos)
    về tên biến khí tượng gốc để tính SHAP cộng tính chính xác.
    """
    lower = col_name.strip().lower()
    if lower.startswith(("wd_", "cbwd_")):
        return "wd"
    if lower in {"hour_sin", "hour_cos"}:
        return "hour_cycle"
    if lower in {"month_sin", "month_cos"}:
        return "month_cycle"
    return lower


@contextlib.contextmanager
def _cudnn_eval_grad_guard():
    """
    Tạm tắt cuDNN trong khối tính đạo hàm ở chế độ `.eval()` để tránh lỗi
    `RuntimeError: cudnn RNN backward can only be called in training mode` đối với LSTM.
    """
    prev_cudnn = torch.backends.cudnn.enabled
    try:
        torch.backends.cudnn.enabled = False
        yield
    finally:
        torch.backends.cudnn.enabled = prev_cudnn


class _SHAPTargetWrapper(nn.Module):
    """
    Lớp bọc chuyển đổi đầu ra dự báo đa bước `[B, H, 1]` của mô hình chuỗi thời gian
    về đầu ra vô hướng `[B, 1]` theo mục tiêu phân tích (`mean`, `peak`, hoặc `step`)
    để tương thích chuẩn với `shap.GradientExplainer`.
    """

    def __init__(
        self,
        model: nn.Module,
        target_mode: TargetReduceMode = "mean",
        target_step: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.target_mode = str(target_mode).strip().lower()
        self.target_step = target_step

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        preds_2d = out.squeeze(-1) if out.dim() == 3 else out  # [B, H]
        if self.target_mode == "mean":
            return preds_2d.mean(dim=-1, keepdim=True)
        if self.target_mode == "peak":
            return preds_2d.max(dim=-1, keepdim=True)[0]
        if self.target_mode == "step":
            if self.target_step is None or not (
                0 <= self.target_step < preds_2d.size(-1)
            ):
                raise ValueError(
                    f"target_step={self.target_step} nằm ngoài phạm vi [0, {preds_2d.size(-1) - 1}]."
                )
            return preds_2d[:, self.target_step : self.target_step + 1]
        raise ValueError(f"target_mode không hợp lệ: {self.target_mode}")


def _normalize_shap_values_3d(
    raw_shap: Any, expected_shape: Tuple[int, int, int]
) -> np.ndarray:
    """Chuẩn hóa đầu ra của `shap.GradientExplainer.shap_values` về mảng `[N, L, D]`."""
    arr = raw_shap[0] if isinstance(raw_shap, list) else raw_shap
    arr_np = np.asarray(arr, dtype=np.float64)
    if arr_np.ndim == 4 and arr_np.shape[-1] == 1:
        arr_np = arr_np.squeeze(-1)
    if arr_np.shape != expected_shape:
        raise ValueError(
            f"Kích thước SHAP trả về {arr_np.shape} không khớp kỳ vọng {expected_shape}."
        )
    return arr_np


@dataclass
class SHAPExplanationResult:
    """Cấu trúc đóng gói toàn bộ kết quả giải thích SHAP của T0401."""

    model_name: str
    station: str
    mode: str
    method: str
    lookback: int
    horizon: int
    target_mode: str
    target_step: Optional[int]
    feature_cols: List[str]
    n_samples: int
    n_background: int
    base_value_z: float
    base_value_ugm3: float
    shap_values_3d: Optional[np.ndarray]  # [N, L, D] (với method='gradient')
    feature_shap_matrix: np.ndarray  # [N, D] tổng hợp theo đặc trưng trên mỗi cửa sổ
    feature_values_matrix: (
        np.ndarray
    )  # [N, D] giá trị trung bình cửa sổ của từng đặc trưng
    predictions_z: np.ndarray  # [N, H]
    predictions_ugm3: np.ndarray  # [N, H]
    targets_ugm3: Optional[np.ndarray]  # [N, H]
    feature_importance_df: pd.DataFrame
    logical_variable_df: pd.DataFrame
    temporal_lag_df: Optional[pd.DataFrame]
    local_cases: Dict[str, Any] = field(default_factory=dict)
    audit_metrics: Dict[str, Any] = field(default_factory=dict)


class SHAPExplainer:
    """
    Bộ giải thích SHAP cho các mô hình dự báo nồng độ PM2.5 đa bước thời gian.
    Hỗ trợ giải thích toàn cục (Global Importance) và giải thích cục bộ từng cửa sổ
    (Local Explanation cho ca dự báo cao/thấp trên Streamlit T0504).
    """

    def __init__(
        self,
        model: nn.Module,
        feature_cols: Sequence[str],
        model_name: str = "patchtst",
        lookback: int = 96,
        horizon: int = 24,
        device: Optional[torch.device] = None,
        target_mean: Optional[float] = None,
        target_scale: Optional[float] = None,
    ) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.model.eval()
        self.feature_cols = list(feature_cols)
        self.model_name = str(model_name).strip().lower()
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.target_mean = float(target_mean) if target_mean is not None else None
        self.target_scale = float(target_scale) if target_scale is not None else None

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        model_name: str,
        feature_cols: Sequence[str],
        lookback: int = 96,
        horizon: int = 24,
        model_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        target_mean: Optional[float] = None,
        target_scale: Optional[float] = None,
        device: Optional[torch.device] = None,
    ) -> "SHAPExplainer":
        """Nạp trực tiếp checkpoint WP02 / WP03 (`strict=True`) vào `SHAPExplainer`."""
        resolved_device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        ckpt_file = Path(ckpt_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint tại: {ckpt_file}")

        raw_obj = torch.load(ckpt_file, map_location=resolved_device, weights_only=True)
        if isinstance(raw_obj, dict) and "model_state_dict" in raw_obj:
            meta: Dict[str, Any] = {
                k: v for k, v in raw_obj.items() if k != "model_state_dict"
            }
            state_dict: Dict[str, torch.Tensor] = raw_obj["model_state_dict"]
            use_wrappers = bool(meta.get("use_wrappers", True))
            use_residual_anchor = bool(
                meta.get(
                    "use_residual_anchor",
                    any(k in {"res_scale", "station_bias"} for k in state_dict.keys()),
                )
            )
        else:
            meta = {}
            state_dict = raw_obj
            use_wrappers = any(
                k.startswith(("model.", "backbone.", "res_scale", "station_bias"))
                for k in state_dict.keys()
            )
            use_residual_anchor = any(
                k in {"res_scale", "station_bias"} for k in state_dict.keys()
            )

        feat_list = list(feature_cols)
        if "feature_cols" in meta and list(meta["feature_cols"]) != feat_list:
            raise ValueError(
                f"Lệch danh sách đặc trưng giữa dữ liệu hiện tại và checkpoint {ckpt_file.name}."
            )

        in_features = len(feat_list)
        ckpt_in_features = int(meta.get("in_features", in_features))
        if ckpt_in_features != in_features:
            raise ValueError(
                f"Lệch số đặc trưng đầu vào: dữ liệu có D={in_features}, checkpoint có D={ckpt_in_features}."
            )

        ckpt_dropout = float(meta.get("dropout", 0.20))
        ckpt_kwargs = (
            dict(meta["model_kwargs"])
            if isinstance(meta.get("model_kwargs"), dict)
            else (
                dict(model_configs.get(model_name.strip().lower(), {}))
                if model_configs
                else {}
            )
        )
        has_revin_wrapper = any(
            k.startswith(("backbone.", "model.backbone.")) for k in state_dict.keys()
        )
        if "use_revin_wrapper" in meta:
            ckpt_kwargs["use_revin_wrapper"] = bool(meta["use_revin_wrapper"])
        elif has_revin_wrapper:
            ckpt_kwargs["use_revin_wrapper"] = True
        else:
            ckpt_kwargs.setdefault("use_revin_wrapper", False)

        if model_name.strip().lower() == "patchtst":
            has_internal_revin = any(
                k.startswith(("revin.", "model.revin.")) for k in state_dict.keys()
            )
            ckpt_kwargs["use_revin"] = has_internal_revin

        model = build_model(
            model_name=model_name,
            lookback=int(meta.get("lookback", lookback)),
            horizon=int(meta.get("horizon", horizon)),
            in_features=in_features,
            device=resolved_device,
            dropout=ckpt_dropout,
            use_wrappers=use_wrappers,
            use_residual_anchor=use_residual_anchor,
            use_revin_wrapper=bool(ckpt_kwargs["use_revin_wrapper"]),
            model_kwargs=ckpt_kwargs,
        )
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        return cls(
            model=model,
            feature_cols=feat_list,
            model_name=model_name,
            lookback=int(meta.get("lookback", lookback)),
            horizon=int(meta.get("horizon", horizon)),
            device=resolved_device,
            target_mean=target_mean,
            target_scale=target_scale,
        )

    def _to_ugm3(self, z_values: np.ndarray) -> np.ndarray:
        """Quy đổi từ z-score chuẩn hóa về nồng độ thực µg/m³."""
        if self.target_mean is not None and self.target_scale is not None:
            return z_values * self.target_scale + self.target_mean
        return z_values

    def _delta_z_to_ugm3(self, delta_z: np.ndarray | float) -> np.ndarray | float:
        """Quy đổi chênh lệch SHAP từ z-score sang µg/m³."""
        if self.target_scale is not None:
            return delta_z * self.target_scale
        return delta_z

    @staticmethod
    def _stratified_subsample(
        X: np.ndarray,
        y: Optional[np.ndarray],
        max_samples: int,
        seed: int,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Lấy mẫu phân tầng theo mức độ ô nhiễm PM2.5 để bao quát cả ngày sạch và đợt smog."""
        total_n = len(X)
        if max_samples <= 0 or total_n <= max_samples:
            return X, y

        rng = np.random.default_rng(seed)
        if y is not None:
            peak_scores = y.max(axis=1)
            q_edges = np.quantile(peak_scores, [0.25, 0.50, 0.75, 0.90])
            strata = np.digitize(peak_scores, q_edges)
            chosen_parts: List[np.ndarray] = []
            per_stratum = max(1, max_samples // 5)
            for s_id in range(5):
                cand = np.where(strata == s_id)[0]
                if len(cand) > 0:
                    chosen_parts.append(
                        rng.choice(
                            cand, size=min(len(cand), per_stratum), replace=False
                        )
                    )
            chosen = np.concatenate(chosen_parts, axis=0)
            if len(chosen) < max_samples:
                rem = np.setdiff1d(np.arange(total_n), chosen)
                extra = rng.choice(
                    rem, size=min(len(rem), max_samples - len(chosen)), replace=False
                )
                chosen = np.concatenate([chosen, extra], axis=0)
            chosen = np.sort(chosen[:max_samples])
        else:
            chosen = np.sort(rng.choice(total_n, size=max_samples, replace=False))

        return X[chosen], (y[chosen] if y is not None else None)

    def _compute_gradient_shap(
        self,
        X_explain: np.ndarray,
        X_background: np.ndarray,
        target_mode: TargetReduceMode = "mean",
        target_step: Optional[int] = None,
        batch_size: int = 32,
        nsamples: int = 64,
        seed: int = 42,
    ) -> Tuple[np.ndarray, float]:
        """
        Tính SHAP bằng `shap.GradientExplainer` trên dữ liệu chuỗi thời gian 3D `[N, L, D]`.
        Trả về `(shap_values_3d [N, L, D], base_value_z)`.
        """
        wrapped = _SHAPTargetWrapper(
            self.model, target_mode=target_mode, target_step=target_step
        ).to(self.device)
        wrapped.eval()

        bg_tensor = torch.from_numpy(X_background).float().to(self.device)
        with torch.no_grad():
            base_value_z = float(wrapped(bg_tensor).mean().item())

        explainer = shap.GradientExplainer(wrapped, bg_tensor)
        n_total, seq_len, feat_dim = X_explain.shape
        shap_chunks: List[np.ndarray] = []

        with _cudnn_eval_grad_guard():
            for start in range(0, n_total, batch_size):
                batch_np = X_explain[start : start + batch_size]
                batch_tensor = torch.from_numpy(batch_np).float().to(self.device)
                raw_sv = explainer.shap_values(
                    batch_tensor, nsamples=nsamples, rseed=seed + start
                )
                sv_3d = _normalize_shap_values_3d(
                    raw_sv, expected_shape=(len(batch_np), seq_len, feat_dim)
                )
                shap_chunks.append(sv_3d)

        return np.concatenate(shap_chunks, axis=0), base_value_z

    def _compute_kernel_shap(
        self,
        X_explain: np.ndarray,
        X_background: np.ndarray,
        target_mode: TargetReduceMode = "mean",
        target_step: Optional[int] = None,
        nsamples: int = 200,
    ) -> Tuple[np.ndarray, float]:
        """
        Tính SHAP mức đặc trưng `[N, D]` bằng `shap.KernelExplainer` (perturbation theo đặc trưng
        trên toàn bộ cửa sổ L giờ — bất biến kiến trúc mô hình).
        """
        wrapped = _SHAPTargetWrapper(
            self.model, target_mode=target_mode, target_step=target_step
        ).to(self.device)
        wrapped.eval()

        bg_profile = X_background.mean(axis=0)  # [L, D]
        with torch.no_grad():
            bg_tensor = torch.from_numpy(X_background).float().to(self.device)
            base_value_z = float(wrapped(bg_tensor).mean().item())

        feat_dim = len(self.feature_cols)
        feat_shap_rows: List[np.ndarray] = []

        for idx in range(len(X_explain)):
            sample_window = X_explain[idx]  # [L, D]

            def _predict_coalitions(mask_matrix: np.ndarray) -> np.ndarray:
                # mask_matrix: [M, D] nhị phân (1 = giữ nguyên biến của mẫu, 0 = thay bằng nền)
                m_cnt = mask_matrix.shape[0]
                masked_windows = np.broadcast_to(
                    bg_profile[None, :, :], (m_cnt, self.lookback, feat_dim)
                ).copy()
                for m_i in range(m_cnt):
                    active_cols = mask_matrix[m_i] > 0.5
                    if np.any(active_cols):
                        masked_windows[m_i, :, active_cols] = sample_window[
                            :, active_cols
                        ]
                with torch.no_grad():
                    xt = torch.from_numpy(masked_windows).float().to(self.device)
                    preds = wrapped(xt).squeeze(-1).cpu().numpy()
                return preds

            k_exp = shap.KernelExplainer(
                _predict_coalitions, np.zeros((1, feat_dim), dtype=np.float32)
            )
            sv_1d = k_exp.shap_values(
                np.ones((1, feat_dim), dtype=np.float32),
                nsamples=nsamples,
                silent=True,
            )
            sv_vec = np.asarray(
                sv_1d[0] if isinstance(sv_1d, list) else sv_1d, dtype=np.float64
            ).reshape(-1)
            feat_shap_rows.append(sv_vec)

        return np.vstack(feat_shap_rows), base_value_z

    def _build_local_case_payload(
        self,
        sample_idx: int,
        case_name: str,
        feat_shap_ugm3: np.ndarray,
        feat_vals: np.ndarray,
        base_value_ugm3: float,
        pred_series_ugm3: np.ndarray,
        target_series_ugm3: Optional[np.ndarray],
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """Tạo dữ liệu giải thích cục bộ cho một mẫu cụ thể (phục vụ Waterfall trên Streamlit T0504)."""
        sv = feat_shap_ugm3[sample_idx]
        fv = feat_vals[sample_idx]
        order = np.argsort(np.abs(sv))[::-1][:top_k]

        contributors = []
        for d_i in order:
            contributors.append(
                {
                    "feature": self.feature_cols[int(d_i)],
                    "logical_variable": map_column_to_logical_variable(
                        self.feature_cols[int(d_i)]
                    ),
                    "mean_window_zscore": round(float(fv[d_i]), 4),
                    "shap_ugm3": round(float(sv[d_i]), 3),
                    "direction": "Tăng PM2.5 (+)" if sv[d_i] >= 0 else "Giảm PM2.5 (-)",
                }
            )

        return {
            "case_name": case_name,
            "sample_index": int(sample_idx),
            "base_value_ugm3": round(float(base_value_ugm3), 2),
            "predicted_mean_ugm3": round(float(pred_series_ugm3[sample_idx].mean()), 2),
            "predicted_peak_ugm3": round(float(pred_series_ugm3[sample_idx].max()), 2),
            "actual_peak_ugm3": (
                round(float(target_series_ugm3[sample_idx].max()), 2)
                if target_series_ugm3 is not None
                else None
            ),
            "top_contributors": contributors,
        }

    def explain_single_window(
        self,
        window_x: np.ndarray | torch.Tensor,
        background_x: np.ndarray | torch.Tensor,
        target_mode: TargetReduceMode = "mean",
        target_step: Optional[int] = None,
        nsamples: int = 64,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        API gọn nhẹ dành riêng cho Streamlit Web Demo (T0504): giải thích nguyên nhân
        dự báo cao/thấp cho một cửa sổ lịch sử đơn lẻ `[L, D]` hoặc `[1, L, D]`.
        """
        x_np = (
            window_x.detach().cpu().numpy()
            if isinstance(window_x, torch.Tensor)
            else np.asarray(window_x, dtype=np.float32)
        )
        if x_np.ndim == 2:
            x_np = x_np[None, :, :]
        bg_np = (
            background_x.detach().cpu().numpy()
            if isinstance(background_x, torch.Tensor)
            else np.asarray(background_x, dtype=np.float32)
        )

        sv_3d, base_z = self._compute_gradient_shap(
            X_explain=x_np,
            X_background=bg_np,
            target_mode=target_mode,
            target_step=target_step,
            batch_size=1,
            nsamples=nsamples,
            seed=seed,
        )
        with torch.no_grad():
            pred_raw = self.model(torch.from_numpy(x_np).float().to(self.device))
            pred_z = (
                (pred_raw.squeeze(-1) if pred_raw.dim() == 3 else pred_raw)
                .cpu()
                .numpy()
            )

        feat_shap_z = sv_3d.sum(axis=1)  # [1, D]
        feat_shap_ugm3 = np.asarray(self._delta_z_to_ugm3(feat_shap_z))
        feat_vals = x_np.mean(axis=1)
        pred_ugm3 = self._to_ugm3(pred_z)
        base_ugm3 = float(self._to_ugm3(np.array([base_z]))[0])

        return self._build_local_case_payload(
            sample_idx=0,
            case_name="single_window_inference",
            feat_shap_ugm3=feat_shap_ugm3,
            feat_vals=feat_vals,
            base_value_ugm3=base_ugm3,
            pred_series_ugm3=pred_ugm3,
            target_series_ugm3=None,
            top_k=min(12, len(self.feature_cols)),
        )

    def explain_dataset(
        self,
        X: np.ndarray | torch.Tensor,
        y: Optional[np.ndarray | torch.Tensor] = None,
        X_background: Optional[np.ndarray | torch.Tensor] = None,
        station: str = "ALL_12_STATIONS",
        mode: str = "multivariate",
        method: SHAPMethod = "gradient",
        max_samples: int = 200,
        background_samples: int = 64,
        batch_size: int = 32,
        nsamples: int = 64,
        target_mode: TargetReduceMode = "mean",
        target_step: Optional[int] = None,
        seed: int = 42,
    ) -> SHAPExplanationResult:
        """
        Chạy phân tích SHAP toàn cục và cục bộ trên tập dữ liệu cửa sổ `(X, y)`.
        """
        x_arr = (
            X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
        )
        y_arr = (
            (y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y))
            if y is not None
            else None
        )
        if len(x_arr) == 0:
            raise ValueError("Mảng đầu vào X rỗng, không thể tính giá trị SHAP.")

        x_sub, y_sub = self._stratified_subsample(
            x_arr, y_arr, max_samples=max_samples, seed=seed
        )

        if X_background is not None:
            bg_raw = (
                X_background.detach().cpu().numpy()
                if isinstance(X_background, torch.Tensor)
                else np.asarray(X_background)
            )
            bg_sub, _ = self._stratified_subsample(
                bg_raw, None, max_samples=background_samples, seed=seed + 101
            )
        else:
            bg_sub, _ = self._stratified_subsample(
                x_arr, y_arr, max_samples=background_samples, seed=seed + 101
            )

        with torch.no_grad():
            pred_chunks = []
            for s in range(0, len(x_sub), batch_size):
                bx = torch.from_numpy(x_sub[s : s + batch_size]).float().to(self.device)
                po = self.model(bx)
                po = po.squeeze(-1) if po.dim() == 3 else po
                pred_chunks.append(po.cpu().numpy())
            preds_z = np.concatenate(pred_chunks, axis=0)

        preds_ugm3 = self._to_ugm3(preds_z)
        targets_ugm3 = self._to_ugm3(y_sub) if y_sub is not None else None

        if method == "gradient":
            sv_3d, base_z = self._compute_gradient_shap(
                X_explain=x_sub,
                X_background=bg_sub,
                target_mode=target_mode,
                target_step=target_step,
                batch_size=batch_size,
                nsamples=nsamples,
                seed=seed,
            )
            feat_shap_z = sv_3d.sum(axis=1)  # [N, D]
        elif method == "kernel":
            sv_3d = None
            feat_shap_z, base_z = self._compute_kernel_shap(
                X_explain=x_sub,
                X_background=bg_sub,
                target_mode=target_mode,
                target_step=target_step,
                nsamples=max(nsamples, 128),
            )
        else:
            raise ValueError(f"Phương pháp SHAP không hợp lệ: {method}")

        base_ugm3 = float(self._to_ugm3(np.array([base_z]))[0])
        feat_shap_ugm3 = np.asarray(
            self._delta_z_to_ugm3(feat_shap_z), dtype=np.float64
        )
        feat_vals = x_sub.mean(axis=1)  # [N, D]

        # 1. Bảng Global Feature Importance cho toàn bộ D cột
        mean_abs_z = np.abs(feat_shap_z).mean(axis=0)
        std_abs_z = np.abs(feat_shap_z).std(axis=0)
        mean_signed_z = feat_shap_z.mean(axis=0)
        mean_abs_ugm3 = np.abs(feat_shap_ugm3).mean(axis=0)
        mean_signed_ugm3 = feat_shap_ugm3.mean(axis=0)

        tot_abs = float(np.sum(mean_abs_z))
        share_pct = (
            (mean_abs_z / tot_abs) * 100.0
            if tot_abs > 1e-12
            else np.zeros_like(mean_abs_z)
        )

        feat_rows = []
        for d_i, col in enumerate(self.feature_cols):
            if np.std(feat_vals[:, d_i]) > 1e-9 and np.std(feat_shap_z[:, d_i]) > 1e-9:
                rho, _ = spearmanr(feat_vals[:, d_i], feat_shap_z[:, d_i])
                rho_val = float(rho) if not np.isnan(rho) else 0.0
            else:
                rho_val = 0.0

            feat_rows.append(
                {
                    "feature": col,
                    "logical_variable": map_column_to_logical_variable(col),
                    "mean_abs_shap_ugm3": round(float(mean_abs_ugm3[d_i]), 4),
                    "mean_signed_shap_ugm3": round(float(mean_signed_ugm3[d_i]), 4),
                    "mean_abs_shap_z": round(float(mean_abs_z[d_i]), 6),
                    "std_abs_shap_z": round(float(std_abs_z[d_i]), 6),
                    "mean_signed_shap_z": round(float(mean_signed_z[d_i]), 6),
                    "importance_share_pct": round(float(share_pct[d_i]), 4),
                    "value_shap_spearman_r": round(rho_val, 4),
                }
            )
        feat_df = (
            pd.DataFrame(feat_rows)
            .sort_values("mean_abs_shap_z", ascending=False)
            .reset_index(drop=True)
        )
        feat_df.insert(0, "rank", np.arange(1, len(feat_df) + 1))

        # 2. Bảng tổng hợp mức biến khí tượng hợp nhất (gom One-Hot `wd_*` thành `wd`)
        logical_names = [map_column_to_logical_variable(c) for c in self.feature_cols]
        unique_vars = list(dict.fromkeys(logical_names))
        var_rows = []
        for v_name in unique_vars:
            col_indices = [i for i, lv in enumerate(logical_names) if lv == v_name]
            # Cộng tính SHAP trên các cột thuộc cùng biến logic trước khi lấy trị tuyệt đối
            summed_sv_z = feat_shap_z[:, col_indices].sum(axis=1)
            summed_sv_ugm3 = feat_shap_ugm3[:, col_indices].sum(axis=1)
            var_rows.append(
                {
                    "variable": v_name,
                    "num_encoded_dims": len(col_indices),
                    "mean_abs_shap_ugm3": round(
                        float(np.abs(summed_sv_ugm3).mean()), 4
                    ),
                    "mean_signed_shap_ugm3": round(float(summed_sv_ugm3.mean()), 4),
                    "mean_abs_shap_z": round(float(np.abs(summed_sv_z).mean()), 6),
                    "mean_signed_shap_z": round(float(summed_sv_z.mean()), 6),
                }
            )
        var_df = (
            pd.DataFrame(var_rows)
            .sort_values("mean_abs_shap_z", ascending=False)
            .reset_index(drop=True)
        )
        tot_var_abs = float(var_df["mean_abs_shap_z"].sum())
        var_df["importance_share_pct"] = np.round(
            (var_df["mean_abs_shap_z"] / max(tot_var_abs, 1e-12)) * 100.0, 4
        )
        var_df.insert(0, "rank", np.arange(1, len(var_df) + 1))

        # 3. Hồ sơ SHAP theo độ trễ thời gian (khi có tensor 3D [N, L, D])
        lag_df: Optional[pd.DataFrame] = None
        if sv_3d is not None:
            lag_abs = np.abs(sv_3d).sum(axis=2).mean(axis=0)  # [L]
            lag_signed = sv_3d.sum(axis=2).mean(axis=0)  # [L]
            tot_lag = float(np.sum(lag_abs))
            lag_rows = []
            for t_i in range(self.lookback):
                lag_h = self.lookback - t_i
                lag_rows.append(
                    {
                        "time_step_idx": t_i,
                        "lag_hours": lag_h,
                        "mean_abs_shap_z": round(float(lag_abs[t_i]), 6),
                        "mean_signed_shap_z": round(float(lag_signed[t_i]), 6),
                        "lag_share_pct": round(
                            (float(lag_abs[t_i]) / max(tot_lag, 1e-12)) * 100.0, 4
                        ),
                    }
                )
            lag_df = (
                pd.DataFrame(lag_rows).sort_values("lag_hours").reset_index(drop=True)
            )

        # 4. Trích xuất ca dự báo cao nhất & thấp nhất phục vụ Dashboard Streamlit (T0504)
        mean_preds_ugm3 = preds_ugm3.mean(axis=1)
        high_idx = int(np.argmax(mean_preds_ugm3))
        low_idx = int(np.argmin(mean_preds_ugm3))
        med_idx = int(np.argsort(mean_preds_ugm3)[len(mean_preds_ugm3) // 2])

        local_cases = {
            "high_pollution_case": self._build_local_case_payload(
                high_idx,
                "high_pollution_forecast",
                feat_shap_ugm3,
                feat_vals,
                base_ugm3,
                preds_ugm3,
                targets_ugm3,
            ),
            "low_pollution_case": self._build_local_case_payload(
                low_idx,
                "low_pollution_forecast",
                feat_shap_ugm3,
                feat_vals,
                base_ugm3,
                preds_ugm3,
                targets_ugm3,
            ),
            "median_case": self._build_local_case_payload(
                med_idx,
                "median_forecast",
                feat_shap_ugm3,
                feat_vals,
                base_ugm3,
                preds_ugm3,
                targets_ugm3,
            ),
        }

        # Kiểm toán cộng tính SHAP: base_value + sum(SHAP) vs model(x)
        if target_mode == "mean":
            scalar_pred_z = preds_z.mean(axis=1)
        elif target_mode == "peak":
            scalar_pred_z = preds_z.max(axis=1)
        else:
            scalar_pred_z = preds_z[:, int(target_step or 0)]
        reconstructed_z = base_z + feat_shap_z.sum(axis=1)
        additivity_mae_z = float(np.mean(np.abs(reconstructed_z - scalar_pred_z)))

        audit_metrics = {
            "model_name": self.model_name,
            "station": station,
            "mode": mode,
            "method": method,
            "lookback": self.lookback,
            "horizon": self.horizon,
            "target_mode": target_mode,
            "n_samples": len(x_sub),
            "n_background": len(bg_sub),
            "base_value_z": round(base_z, 6),
            "base_value_ugm3": round(base_ugm3, 2),
            "additivity_mae_z": round(additivity_mae_z, 6),
        }

        return SHAPExplanationResult(
            model_name=self.model_name,
            station=station,
            mode=mode,
            method=method,
            lookback=self.lookback,
            horizon=self.horizon,
            target_mode=target_mode,
            target_step=target_step,
            feature_cols=list(self.feature_cols),
            n_samples=len(x_sub),
            n_background=len(bg_sub),
            base_value_z=base_z,
            base_value_ugm3=base_ugm3,
            shap_values_3d=sv_3d,
            feature_shap_matrix=feat_shap_ugm3,
            feature_values_matrix=feat_vals,
            predictions_z=preds_z,
            predictions_ugm3=preds_ugm3,
            targets_ugm3=targets_ugm3,
            feature_importance_df=feat_df,
            logical_variable_df=var_df,
            temporal_lag_df=lag_df,
            local_cases=local_cases,
            audit_metrics=audit_metrics,
        )

    @staticmethod
    def save_artifacts(
        result: SHAPExplanationResult,
        output_dir: str | Path = "outputs/xai/shap",
        top_k_plot: int = 15,
    ) -> Dict[str, Path]:
        """
        Lưu toàn bộ bảng định lượng CSV, JSON (cho T0504 Streamlit), ma trận NPZ và biểu đồ SHAP.
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{result.model_name}_{result.station}_{result.mode}_H{result.horizon}_{result.target_mode}"

        feat_csv = out_dir / f"shap_feature_importance_{tag}.csv"
        var_csv = out_dir / f"shap_variable_importance_{tag}.csv"
        lag_csv = out_dir / f"shap_temporal_lag_{tag}.csv"
        cases_json = out_dir / f"shap_local_cases_{tag}.json"
        summary_json = out_dir / f"shap_summary_{tag}.json"
        values_npz = out_dir / f"shap_values_{tag}.npz"
        summary_png = out_dir / f"shap_summary_{tag}.png"
        beeswarm_png = out_dir / f"shap_beeswarm_{tag}.png"
        high_low_png = out_dir / f"shap_high_vs_low_{tag}.png"

        result.feature_importance_df.to_csv(feat_csv, index=False, encoding="utf-8-sig")
        result.logical_variable_df.to_csv(var_csv, index=False, encoding="utf-8-sig")
        if result.temporal_lag_df is not None:
            result.temporal_lag_df.to_csv(lag_csv, index=False, encoding="utf-8-sig")

        cases_json.write_text(
            json.dumps(result.local_cases, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary_json.write_text(
            json.dumps(
                {
                    "audit": result.audit_metrics,
                    "top_logical_variables": result.logical_variable_df.head(
                        10
                    ).to_dict(orient="records"),
                    "top_encoded_features": result.feature_importance_df.head(
                        10
                    ).to_dict(orient="records"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        npz_payload: Dict[str, Any] = {
            "feature_shap_ugm3": result.feature_shap_matrix.astype(np.float32),
            "feature_values_z": result.feature_values_matrix.astype(np.float32),
            "feature_cols": np.array(result.feature_cols, dtype=object),
            "base_value_ugm3": np.array([result.base_value_ugm3], dtype=np.float32),
        }
        if result.shap_values_3d is not None:
            npz_payload["mean_abs_shap_3d"] = (
                np.abs(result.shap_values_3d).mean(axis=0).astype(np.float32)
            )
        np.savez_compressed(values_npz, **npz_payload)

        # 1. Biểu đồ SHAP Beeswarm gốc từ thư viện `shap`
        plt.figure(figsize=(10.5, 6.2), dpi=300)
        shap.summary_plot(
            result.feature_shap_matrix,
            features=result.feature_values_matrix,
            feature_names=result.feature_cols,
            max_display=min(top_k_plot, len(result.feature_cols)),
            show=False,
        )
        plt.title(
            f"SHAP Summary Beeswarm — {result.model_name.upper()} | {result.station} | H={result.horizon}h",
            fontsize=11,
            fontweight="bold",
        )
        plt.tight_layout()
        plt.savefig(beeswarm_png, bbox_inches="tight")
        plt.close()

        # 2. Biểu đồ Global Importance (Biến khí tượng hợp nhất + Cột đặc trưng chi tiết)
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), dpi=300)

        top_vars = result.logical_variable_df.head(
            min(12, len(result.logical_variable_df))
        ).iloc[::-1]
        v_colors = [
            "#d95f02" if s >= 0 else "#1b9e77"
            for s in top_vars["mean_signed_shap_ugm3"]
        ]
        axes[0].barh(
            top_vars["variable"], top_vars["mean_abs_shap_ugm3"], color=v_colors
        )
        axes[0].set_title(
            "Global SHAP theo Biến Khí tượng Hợp nhất (µg/m³)\n(Gom One-Hot wd_* thành wd)",
            fontsize=10,
            fontweight="bold",
        )
        axes[0].set_xlabel("Mean |SHAP| (µg/m³)")
        axes[0].grid(axis="x", linestyle="--", alpha=0.4)

        top_feats = result.feature_importance_df.head(
            min(top_k_plot, len(result.feature_importance_df))
        ).iloc[::-1]
        f_colors = [
            "#d95f02" if s >= 0 else "#1b9e77"
            for s in top_feats["mean_signed_shap_ugm3"]
        ]
        axes[1].barh(
            top_feats["feature"], top_feats["importance_share_pct"], color=f_colors
        )
        axes[1].set_title(
            f"Top-{len(top_feats)} Cột Đặc trưng Chi tiết (%)\n(Cam: Trung bình đẩy tăng | Xanh: Giảm PM2.5)",
            fontsize=10,
            fontweight="bold",
        )
        axes[1].set_xlabel("Tỷ trọng đóng góp Global SHAP (%)")
        axes[1].grid(axis="x", linestyle="--", alpha=0.4)

        fig.suptitle(
            f"SHAP Global Feature Importance (T0401) — {result.model_name.upper()} | "
            f"Trạm: {result.station} | H={result.horizon}h | Base={result.base_value_ugm3:.1f} µg/m³",
            fontsize=11.5,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        plt.savefig(summary_png, bbox_inches="tight")
        plt.close(fig)

        # 3. Biểu đồ giải thích Cục bộ: Dự báo Cao vs. Dự báo Thấp (dùng cho T0504 Streamlit)
        fig_hl, axes_hl = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=300)
        for ax_i, (case_key, title_prefix) in enumerate(
            [
                ("high_pollution_case", "Ca Dự báo Ô nhiễm CAO"),
                ("low_pollution_case", "Ca Dự báo Ô nhiễm THẤP"),
            ]
        ):
            c_data = result.local_cases[case_key]
            contribs = pd.DataFrame(c_data["top_contributors"]).iloc[::-1]
            c_cols = ["#d95f02" if v >= 0 else "#1b9e77" for v in contribs["shap_ugm3"]]
            axes_hl[ax_i].barh(contribs["feature"], contribs["shap_ugm3"], color=c_cols)
            axes_hl[ax_i].axvline(0.0, color="#333333", linewidth=1.0)
            axes_hl[ax_i].set_title(
                f"{title_prefix}\nDự báo TB: {c_data['predicted_mean_ugm3']} µg/m³ "
                f"(Base: {c_data['base_value_ugm3']} µg/m³)",
                fontsize=10,
                fontweight="bold",
            )
            axes_hl[ax_i].set_xlabel("Đóng góp SHAP (µg/m³)")
            axes_hl[ax_i].grid(axis="x", linestyle="--", alpha=0.4)

        plt.tight_layout()
        plt.savefig(high_low_png, bbox_inches="tight")
        plt.close(fig_hl)

        saved_paths = {
            "feature_csv": feat_csv,
            "variable_csv": var_csv,
            "cases_json": cases_json,
            "summary_json": summary_json,
            "values_npz": values_npz,
            "summary_png": summary_png,
            "beeswarm_png": beeswarm_png,
            "high_low_png": high_low_png,
        }
        if result.temporal_lag_df is not None:
            saved_paths["lag_csv"] = lag_csv
        return saved_paths


def load_shap_artifacts(
    output_dir: str | Path,
    model_name: str,
    station: str = "ALL_12_STATIONS",
    mode: str = "multivariate",
    horizon: int = 24,
    target_mode: str = "mean",
) -> Dict[str, Any]:
    """
    Hàm tiện ích nạp nhanh toàn bộ bảng SHAP và ca dự báo cao/thấp cho Streamlit (T0504).
    """
    base_dir = Path(output_dir) / "xai" / "shap"
    tag = f"{model_name.lower()}_{station}_{mode}_H{horizon}_{target_mode}"
    return {
        "feature_importance": pd.read_csv(
            base_dir / f"shap_feature_importance_{tag}.csv"
        ),
        "variable_importance": pd.read_csv(
            base_dir / f"shap_variable_importance_{tag}.csv"
        ),
        "local_cases": json.loads(
            (base_dir / f"shap_local_cases_{tag}.json").read_text(encoding="utf-8")
        ),
        "summary": json.loads(
            (base_dir / f"shap_summary_{tag}.json").read_text(encoding="utf-8")
        ),
        "summary_png": base_dir / f"shap_summary_{tag}.png",
        "beeswarm_png": base_dir / f"shap_beeswarm_{tag}.png",
        "high_low_png": base_dir / f"shap_high_vs_low_{tag}.png",
    }


def _resolve_default_checkpoint(
    model_name: str,
    mode: str,
    horizon: int,
    station: Optional[str],
    output_dir: Path,
    seed: int = 42,
) -> Path:
    """Tự động tìm checkpoint tốt nhất (Station Fine-tuned -> Global Pre-trained -> WP02)."""
    if station is not None and station != "ALL_12_STATIONS":
        for src_tag in ("wp03", "wp02"):
            st_ckpt = (
                output_dir
                / "checkpoints"
                / "stations"
                / station
                / f"{model_name}_{src_tag}_{mode}_H{horizon}_finetuned.pt"
            )
            if st_ckpt.exists():
                return st_ckpt

    global_ckpt = (
        output_dir
        / "checkpoints"
        / "global"
        / f"{model_name}_{mode}_H{horizon}_pretrained.pt"
    )
    if global_ckpt.exists():
        return global_ckpt

    wp02_ckpt = (
        output_dir
        / "checkpoints"
        / "wp02_baseline"
        / f"{model_name.lower()}_h{horizon}_seed{seed}_best.pth"
    )
    if wp02_ckpt.exists():
        return wp02_ckpt

    return global_ckpt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="T0401: Giải thích Global & Local Feature Importance bằng SHAP."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/preprocess"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--model",
        type=str,
        default="patchtst",
        choices=ALL_SUPPORTED_MODELS,
    )
    parser.add_argument("--ckpt-path", type=Path, default=None)
    parser.add_argument("--station", type=str, default=None)
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "train_dev", "dev", "test"],
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="multivariate",
        choices=["multivariate", "univariate"],
    )
    parser.add_argument(
        "--method",
        type=str,
        default="gradient",
        choices=["gradient", "kernel"],
        help="Phương pháp SHAP: 'gradient' (GradientExplainer) hoặc 'kernel' (KernelExplainer).",
    )
    parser.add_argument("--lookback", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=24, choices=[24, 48, 96, 192])
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--background-samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--nsamples", type=int, default=64)
    parser.add_argument(
        "--target-mode",
        type=str,
        default="mean",
        choices=["mean", "peak", "step"],
    )
    parser.add_argument("--target-step", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    apply_yaml_config(parser, ["paths", "data", "xai"])
    args = parser.parse_args()
    args.data_dir = Path(args.data_dir)
    args.output_dir = Path(args.output_dir)
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    model_configs = load_model_configs(args.config)

    scaler_path = (
        args.output_dir
        / "checkpoints"
        / "global"
        / f"scaler_12stations_{args.mode}.joblib"
    )
    scaled_splits, scaler, feature_cols = load_and_prepare_wp01_splits(
        data_dir=args.data_dir,
        mode=args.mode,
        scaler_save_path=scaler_path,
    )
    target_mean = (
        float(scaler.mean_[0])
        if hasattr(scaler, "mean_") and len(scaler.mean_) > 0
        else None
    )
    target_scale = (
        float(scaler.scale_[0])
        if hasattr(scaler, "scale_") and len(scaler.scale_) > 0
        else None
    )

    def _collect_windows(split_name: str, stride: int) -> Tuple[np.ndarray, np.ndarray]:
        df_sp = scaled_splits[split_name]
        if args.station:
            st_df = df_sp[df_sp["station"] == args.station].reset_index(drop=True)
            if st_df.empty:
                raise ValueError(
                    f"Không tìm thấy trạm '{args.station}' trong tập '{split_name}'."
                )
            return make_sliding_windows(
                st_df,
                feature_cols=feature_cols,
                target_col=TARGET_COL,
                lookback=args.lookback,
                horizon=args.horizon,
                stride=stride,
            )
        x_list, y_list = [], []
        for _, st_df in df_sp.groupby("station", sort=True):
            xs, ys = make_sliding_windows(
                st_df.reset_index(drop=True),
                feature_cols=feature_cols,
                target_col=TARGET_COL,
                lookback=args.lookback,
                horizon=args.horizon,
                stride=max(stride, 2),
            )
            if len(xs) > 0:
                x_list.append(xs)
                y_list.append(ys)
        return np.concatenate(x_list, axis=0), np.concatenate(y_list, axis=0)

    X_eval, y_eval = _collect_windows(args.split, stride=1)
    X_bg, _ = _collect_windows("train", stride=4)

    station_label = args.station if args.station else "ALL_12_STATIONS"
    ckpt_path = args.ckpt_path or _resolve_default_checkpoint(
        model_name=args.model,
        mode=args.mode,
        horizon=args.horizon,
        station=args.station,
        output_dir=args.output_dir,
        seed=args.seed,
    )

    print("=" * 84)
    print(
        f"[T0401 SHAP EXPLAINER] Model={args.model.upper()} | Method={args.method} | "
        f"Station={station_label} | Split={args.split} | H={args.horizon}"
    )
    print(f"Checkpoint: {ckpt_path}")
    print("=" * 84)

    explainer = SHAPExplainer.from_checkpoint(
        ckpt_path=ckpt_path,
        model_name=args.model,
        feature_cols=feature_cols,
        lookback=args.lookback,
        horizon=args.horizon,
        model_configs=model_configs,
        target_mean=target_mean,
        target_scale=target_scale,
    )

    result = explainer.explain_dataset(
        X=X_eval,
        y=y_eval,
        X_background=X_bg,
        station=station_label,
        mode=args.mode,
        method=args.method,  # type: ignore[arg-type]
        max_samples=args.max_samples,
        background_samples=args.background_samples,
        batch_size=args.batch_size,
        nsamples=args.nsamples,
        target_mode=args.target_mode,  # type: ignore[arg-type]
        target_step=args.target_step,
        seed=args.seed,
    )

    saved = SHAPExplainer.save_artifacts(
        result=result, output_dir=args.output_dir / "xai" / "shap"
    )

    print("\n[GLOBAL IMPORTANCE THEO BIẾN KHÍ TƯỢNG HỢP NHẤT (TEMP, DEWP, wd...)]")
    print(result.logical_variable_df.to_string(index=False))

    print("\n[TOP-12 CỘT ĐẶC TRƯNG CHI TIẾT]")
    print(result.feature_importance_df.head(12).to_string(index=False))

    print("\n[ĐÃ LƯU KẾT QUẢ T0401]")
    for k, p in saved.items():
        print(f"  - {k}: {p}")


if __name__ == "__main__":
    main()

"""
T0402 — Triển khai Integrated Gradients cho PyTorch Time-Series (dự báo PM2.5 Bắc Kinh).

Đáp ứng đầy đủ 3 tiêu chí hoàn thành (DoD) của T0402:
1. Định lượng Global Importance của TEMP, DEWP, wd, wspm, PM10, NO2, CO... vào dự báo
   (cả đơn vị z-score và nồng độ thực µg/m³), kèm kiểm toán Tiên đề Bảo toàn (Completeness Axiom).
2. Phân tích đóng góp cục bộ tại các đỉnh thời gian ô nhiễm (Pollution Peaks: `target_mode="peak"`
   và các ca sương mù nặng PM2.5 >= 150 µg/m³).
3. Chỉ ra nguyên nhân và xuất biểu đồ trực quan chuyên biệt lúc dự báo lệch xa so với thực tế
   khi ô nhiễm cao (đối chiếu nhóm High-Pollution Large-Error vs. High-Pollution Accurate).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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


BaselineMode = Literal["zero", "mean", "last_step"]
TargetReduceMode = Literal["mean", "peak", "step"]

DOMAIN_FEATURE_GROUPS: Dict[str, Tuple[str, ...]] = {
    "Autoregressive_PM25": ("pm2.5",),
    "CoPollutants_Precursors": ("pm10", "so2", "no2", "co", "o3"),
    "Thermodynamic_Moisture": ("temp", "dewp", "pres"),
    "Wind_Dispersion": ("wspm", "wd_", "cbwd_"),
    "Precipitation_Washout": ("rain",),
    "Diurnal_Seasonal_Cycle": ("hour_sin", "hour_cos", "month_sin", "month_cos"),
}


def map_column_to_logical_variable(col_name: str) -> str:
    """
    Gom các cột mã hóa One-Hot hướng gió (`wd_*` / `cbwd_*`) và chu kỳ (`hour_*`, `month_*`)
    về tên biến khí tượng gốc (`wd`, `hour_cycle`, `month_cycle`) để đảm bảo tính cộng tính IG.
    """
    lower = col_name.strip().lower()
    if lower.startswith(("wd_", "cbwd_")):
        return "wd"
    if lower in {"hour_sin", "hour_cos"}:
        return "hour_cycle"
    if lower in {"month_sin", "month_cos"}:
        return "month_cycle"
    return lower


def map_feature_to_domain_group(feature_name: str) -> str:
    """Ánh xạ tên đặc trưng sang 1 trong 6 nhóm yếu tố vật lý / khí tượng."""
    lower = feature_name.strip().lower()
    if lower == "pm2.5":
        return "Autoregressive_PM25"
    if lower in {"pm10", "so2", "no2", "co", "o3"}:
        return "CoPollutants_Precursors"
    if lower in {"temp", "dewp", "pres"}:
        return "Thermodynamic_Moisture"
    if lower == "wspm" or lower.startswith(("wd_", "cbwd_")):
        return "Wind_Dispersion"
    if lower == "rain":
        return "Precipitation_Washout"
    if lower in {"hour_sin", "hour_cos", "month_sin", "month_cos"}:
        return "Diurnal_Seasonal_Cycle"
    return "Other_Exogenous"


@contextlib.contextmanager
def _cudnn_eval_grad_guard():
    """
    Tạm tắt cuDNN trong khối `autograd.grad` ở chế độ `.eval()` để tránh lỗi
    `RuntimeError: cudnn RNN backward can only be called in training mode` trên LSTM
    mà vẫn giữ nguyên trạng thái tất định của Dropout/LayerNorm.
    """
    prev_cudnn = torch.backends.cudnn.enabled
    try:
        torch.backends.cudnn.enabled = False
        yield
    finally:
        torch.backends.cudnn.enabled = prev_cudnn


@dataclass
class IGExplanationResult:
    """Cấu trúc đóng gói toàn bộ kết quả phân tích Integrated Gradients của T0402."""

    model_name: str
    station: str
    mode: str
    horizon: int
    lookback: int
    feature_cols: List[str]
    n_samples: int
    n_steps: int
    baseline_mode: str
    target_mode: str
    target_step: Optional[int]
    attributions_z: np.ndarray  # [N, L, D]
    attributions_ugm3: np.ndarray  # [N, L, D]
    inputs: np.ndarray  # [N, L, D]
    predictions_z: np.ndarray  # [N, H]
    predictions_ugm3: np.ndarray  # [N, H]
    targets_ugm3: Optional[np.ndarray] = None  # [N, H]
    completeness_metrics: Dict[str, Any] = field(default_factory=dict)
    feature_importance_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    logical_variable_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    group_importance_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    temporal_lag_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    regime_comparison_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    local_peak_cases: List[Dict[str, Any]] = field(default_factory=list)
    high_pollution_error_analysis: Dict[str, Any] = field(default_factory=dict)
    error_cause_comparison_df: pd.DataFrame = field(default_factory=pd.DataFrame)


class IntegratedGradientsExplainer:
    """
    Bộ giải thích Integrated Gradients (Sundararajan et al., 2017) cho các mô hình
    PyTorch Time-Series dự báo nồng độ PM2.5 `[B, L, D] -> [B, H, 1]`.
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
    ) -> "IntegratedGradientsExplainer":
        """Nạp trực tiếp checkpoint WP02 / WP03 (`strict=True`) vào `IntegratedGradientsExplainer`."""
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
                f"Lệch số đặc trưng đầu vào: dữ liệu D={in_features}, checkpoint D={ckpt_in_features}."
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
        """Quy đổi nồng độ PM2.5 từ z-score chuẩn hóa sang µg/m³."""
        if self.target_mean is not None and self.target_scale is not None:
            return z_values * self.target_scale + self.target_mean
        return z_values

    def _delta_z_to_ugm3(self, delta_z: np.ndarray) -> np.ndarray:
        """Quy đổi độ lệch phân bổ IG từ z-score sang µg/m³."""
        if self.target_scale is not None:
            return delta_z * self.target_scale
        return delta_z

    def _build_baseline(
        self,
        inputs: torch.Tensor,
        baseline_mode: BaselineMode = "zero",
        custom_baseline: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Tạo tensor điểm tham chiếu `x'` cùng kích thước `[B, L, D]`."""
        if custom_baseline is not None:
            base = custom_baseline.to(device=inputs.device, dtype=inputs.dtype)
            if base.dim() == 2:
                base = base.unsqueeze(0).expand_as(inputs)
            return base

        mode = str(baseline_mode).strip().lower()
        if mode == "zero":
            return torch.zeros_like(inputs)
        if mode == "mean":
            return inputs.mean(dim=0, keepdim=True).expand_as(inputs).clone()
        if mode == "last_step":
            return inputs[:, -1:, :].expand_as(inputs).clone()
        raise ValueError(f"baseline_mode không được hỗ trợ: {baseline_mode}")

    def _reduce_horizon_output(
        self,
        preds_2d: torch.Tensor,
        target_mode: TargetReduceMode = "mean",
        target_step: Optional[int] = None,
        peak_step_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Quy đầu ra dự báo đa bước `[N, H]` về giá trị vô hướng `[N]` để lấy đạo hàm."""
        mode = str(target_mode).strip().lower()
        if mode == "mean":
            return preds_2d.mean(dim=-1)
        if mode == "step":
            if target_step is None or not (0 <= target_step < preds_2d.size(-1)):
                raise ValueError(
                    f"target_step={target_step} nằm ngoài phạm vi [0, {preds_2d.size(-1) - 1}]."
                )
            return preds_2d[:, target_step]
        if mode == "peak":
            if peak_step_indices is not None:
                return preds_2d.gather(
                    dim=-1, index=peak_step_indices.unsqueeze(-1)
                ).squeeze(-1)
            return preds_2d.max(dim=-1)[0]
        raise ValueError(f"target_mode không được hỗ trợ: {target_mode}")

    def attribute_batch(
        self,
        inputs: torch.Tensor,
        n_steps: int = 50,
        baseline_mode: BaselineMode = "zero",
        custom_baseline: Optional[torch.Tensor] = None,
        target_mode: TargetReduceMode = "mean",
        target_step: Optional[int] = None,
        internal_batch_size: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Tính Integrated Gradients cho batch `[B, L, D]` theo quy tắc điểm giữa (Midpoint).
        Trả về `(attributions_z [B, L, D], preds_z [B, H], completeness_dict)`.
        """
        self.model.eval()
        x = inputs.to(device=self.device, dtype=torch.float32)
        bsz, seq_len, feat_dim = x.shape
        baselines = self._build_baseline(
            x, baseline_mode=baseline_mode, custom_baseline=custom_baseline
        )
        diff = x - baselines

        with torch.no_grad():
            raw_pred_x = self.model(x)
            preds_x = raw_pred_x.squeeze(-1) if raw_pred_x.dim() == 3 else raw_pred_x
            raw_pred_base = self.model(baselines)
            preds_base = (
                raw_pred_base.squeeze(-1) if raw_pred_base.dim() == 3 else raw_pred_base
            )
            peak_indices = (
                torch.argmax(preds_x, dim=-1) if target_mode == "peak" else None
            )
            scalar_x = self._reduce_horizon_output(
                preds_x,
                target_mode=target_mode,
                target_step=target_step,
                peak_step_indices=peak_indices,
            )
            scalar_base = self._reduce_horizon_output(
                preds_base,
                target_mode=target_mode,
                target_step=target_step,
                peak_step_indices=peak_indices,
            )

        alphas = (
            torch.arange(1, n_steps + 1, device=self.device, dtype=torch.float32) - 0.5
        ) / float(n_steps)
        total_grads = torch.zeros_like(x)
        step_chunk = max(1, int(internal_batch_size))

        with _cudnn_eval_grad_guard():
            for start in range(0, n_steps, step_chunk):
                alpha_sub = alphas[start : start + step_chunk]
                cur_s = alpha_sub.size(0)

                interp = baselines.unsqueeze(1) + alpha_sub.view(
                    1, cur_s, 1, 1
                ) * diff.unsqueeze(1)
                flat_interp = (
                    interp.reshape(bsz * cur_s, seq_len, feat_dim)
                    .detach()
                    .requires_grad_(True)
                )

                raw_out = self.model(flat_interp)
                preds_sub = raw_out.squeeze(-1) if raw_out.dim() == 3 else raw_out
                expanded_peaks = (
                    peak_indices.unsqueeze(1).expand(bsz, cur_s).reshape(bsz * cur_s)
                    if peak_indices is not None
                    else None
                )
                scalar_sub = self._reduce_horizon_output(
                    preds_sub,
                    target_mode=target_mode,
                    target_step=target_step,
                    peak_step_indices=expanded_peaks,
                )

                grads = torch.autograd.grad(
                    outputs=scalar_sub.sum(),
                    inputs=flat_interp,
                    retain_graph=False,
                    create_graph=False,
                )[0]
                total_grads += grads.reshape(bsz, cur_s, seq_len, feat_dim).sum(dim=1)

        avg_grads = total_grads / float(n_steps)
        attributions = diff * avg_grads

        attr_sum = attributions.sum(dim=(1, 2))
        delta_pred = scalar_x - scalar_base
        abs_err = torch.abs(attr_sum - delta_pred)
        rel_err = abs_err / torch.clamp(torch.abs(delta_pred), min=1e-6)

        completeness = {
            "delta_pred": delta_pred.detach().cpu(),
            "attr_sum": attr_sum.detach().cpu(),
            "abs_error": abs_err.detach().cpu(),
            "rel_error": rel_err.detach().cpu(),
        }
        return attributions.detach().cpu(), preds_x.detach().cpu(), completeness

    def _aggregate_logical_variables(
        self, win_attr_z: np.ndarray, win_attr_ugm3: np.ndarray
    ) -> pd.DataFrame:
        """
        Gom các cột One-Hot (`wd_*` -> `wd`, `hour_*` -> `hour_cycle`, `month_*` -> `month_cycle`)
        bằng phép cộng đại số trước khi lấy trị tuyệt đối để tuân thủ tính cộng tính của IG.
        """
        logical_names = [map_column_to_logical_variable(c) for c in self.feature_cols]
        unique_vars = list(dict.fromkeys(logical_names))
        rows = []
        for var_name in unique_vars:
            idxs = [i for i, lv in enumerate(logical_names) if lv == var_name]
            sum_z = win_attr_z[:, idxs].sum(axis=1)
            sum_ug = win_attr_ugm3[:, idxs].sum(axis=1)
            rows.append(
                {
                    "variable": var_name,
                    "num_encoded_dims": len(idxs),
                    "mean_abs_ig_ugm3": round(float(np.abs(sum_ug).mean()), 4),
                    "mean_signed_ig_ugm3": round(float(sum_ug.mean()), 4),
                    "mean_abs_ig_z": round(float(np.abs(sum_z).mean()), 6),
                    "mean_signed_ig_z": round(float(sum_z.mean()), 6),
                }
            )
        df = (
            pd.DataFrame(rows)
            .sort_values("mean_abs_ig_z", ascending=False)
            .reset_index(drop=True)
        )
        tot = float(df["mean_abs_ig_z"].sum())
        df["importance_share_pct"] = np.round(
            (df["mean_abs_ig_z"] / max(tot, 1e-12)) * 100.0, 4
        )
        df.insert(0, "rank", np.arange(1, len(df) + 1))
        return df

    def _extract_local_peak_cases(
        self,
        inputs_np: np.ndarray,
        preds_ugm3: np.ndarray,
        targets_ugm3: Optional[np.ndarray],
        n_steps: int,
        baseline_mode: BaselineMode,
        internal_batch_size: int,
        top_n_cases: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        DoD #2: Phân tích đóng góp cục bộ bằng IG chuyên biệt cho bước giờ đạt đỉnh ô nhiễm
        (`target_mode="peak"`) trên các sự kiện PM2.5 cao nhất trong tập đánh giá.
        """
        ref_series = targets_ugm3 if targets_ugm3 is not None else preds_ugm3
        peak_vals = ref_series.max(axis=1)
        top_indices = np.argsort(peak_vals)[::-1][: min(top_n_cases, len(inputs_np))]

        x_peaks = torch.from_numpy(inputs_np[top_indices]).float()
        attr_peak_z, pred_peak_z, _ = self.attribute_batch(
            inputs=x_peaks,
            n_steps=n_steps,
            baseline_mode=baseline_mode,
            target_mode="peak",
            internal_batch_size=internal_batch_size,
        )
        attr_peak_ug = self._delta_z_to_ugm3(attr_peak_z.numpy())  # [K, L, D]
        pred_peak_ug = self._to_ugm3(pred_peak_z.numpy())  # [K, H]

        logical_names = [map_column_to_logical_variable(c) for c in self.feature_cols]
        unique_vars = list(dict.fromkeys(logical_names))
        cases: List[Dict[str, Any]] = []

        for local_i, orig_idx in enumerate(top_indices):
            sample_attr_ug = attr_peak_ug[local_i]  # [L, D]
            win_var_contrib: List[Dict[str, Any]] = []
            for v_name in unique_vars:
                c_idxs = [i for i, lv in enumerate(logical_names) if lv == v_name]
                val_ug = float(sample_attr_ug[:, c_idxs].sum())
                win_var_contrib.append(
                    {
                        "variable": v_name,
                        "ig_peak_contrib_ugm3": round(val_ug, 3),
                        "abs_contrib_ugm3": round(abs(val_ug), 3),
                        "direction": "Đẩy tăng đỉnh (+)"
                        if val_ug >= 0
                        else "Giảm đỉnh (-)",
                    }
                )
            win_var_contrib.sort(key=lambda x: x["abs_contrib_ugm3"], reverse=True)

            # Các giờ quá khứ (lag_hours) đóng góp lớn nhất vào đỉnh ô nhiễm
            step_abs = np.abs(sample_attr_ug).sum(axis=1)  # [L]
            step_signed = sample_attr_ug.sum(axis=1)  # [L]
            tot_step = float(np.sum(step_abs))
            top_lags = np.argsort(step_abs)[::-1][:5]
            lag_hotspots = [
                {
                    "lag_hours": int(self.lookback - t_i),
                    "ig_contrib_ugm3": round(float(step_signed[t_i]), 3),
                    "share_pct": round(
                        (float(step_abs[t_i]) / max(tot_step, 1e-12)) * 100.0, 2
                    ),
                }
                for t_i in top_lags
            ]

            pred_h_idx = int(np.argmax(pred_peak_ug[local_i]))
            cases.append(
                {
                    "sample_index": int(orig_idx),
                    "predicted_peak_step": pred_h_idx + 1,
                    "predicted_peak_ugm3": round(
                        float(pred_peak_ug[local_i, pred_h_idx]), 2
                    ),
                    "actual_peak_ugm3": (
                        round(float(targets_ugm3[orig_idx].max()), 2)
                        if targets_ugm3 is not None
                        else None
                    ),
                    "top_variable_drivers": win_var_contrib[:8],
                    "temporal_lag_hotspots": lag_hotspots,
                }
            )

        return cases

    def _analyze_high_pollution_errors(
        self,
        attr_z: np.ndarray,
        attr_ugm3: np.ndarray,
        inputs_np: np.ndarray,
        preds_ugm3: np.ndarray,
        targets_ugm3: Optional[np.ndarray],
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        DoD #3: Chỉ ra nguyên nhân và trích xuất dữ liệu trực quan lúc dự báo lệch xa
        so với thực tế khi ô nhiễm cao (High-Pollution Error Analysis).
        """
        if targets_ugm3 is None:
            return {
                "available": False,
                "reason": "Không có nhãn thực tế y.",
            }, pd.DataFrame()

        actual_peaks = targets_ugm3.max(axis=1)
        high_mask = actual_peaks >= 150.0
        threshold_desc = "PM2.5 thực tế >= 150 µg/m³"
        if int(np.sum(high_mask)) < 6:
            q75 = float(np.quantile(actual_peaks, 0.75))
            high_mask = actual_peaks >= q75
            threshold_desc = f"Top-25% đỉnh cao nhất (>= {q75:.1f} µg/m³)"

        high_indices = np.where(high_mask)[0]
        if len(high_indices) < 4:
            return {
                "available": False,
                "reason": "Không đủ mẫu ô nhiễm cao để phân nhóm đối chứng sai số.",
            }, pd.DataFrame()

        win_mae = np.mean(
            np.abs(targets_ugm3[high_indices] - preds_ugm3[high_indices]), axis=1
        )
        win_bias = np.mean(
            targets_ugm3[high_indices] - preds_ugm3[high_indices], axis=1
        )
        peak_gap = targets_ugm3[high_indices].max(axis=1) - preds_ugm3[
            high_indices
        ].max(axis=1)

        # Tách nhóm 30% sai số lớn nhất vs 30% chính xác nhất trong các đợt ô nhiễm cao
        k_sub = max(2, int(round(len(high_indices) * 0.30)))
        order_err = np.argsort(win_mae)
        acc_local = order_err[:k_sub]
        err_local = order_err[-k_sub:]

        acc_idx = high_indices[acc_local]
        err_idx = high_indices[err_local]

        logical_names = [map_column_to_logical_variable(c) for c in self.feature_cols]
        unique_vars = list(dict.fromkeys(logical_names))

        err_win_ug = attr_ugm3[err_idx].sum(axis=1)  # [K_err, D]
        acc_win_ug = attr_ugm3[acc_idx].sum(axis=1)  # [K_acc, D]
        err_inp_mean = inputs_np[err_idx].mean(axis=1)  # [K_err, D]
        acc_inp_mean = inputs_np[acc_idx].mean(axis=1)  # [K_acc, D]

        cmp_rows = []
        for v_name in unique_vars:
            c_idxs = [i for i, lv in enumerate(logical_names) if lv == v_name]
            e_signed = float(err_win_ug[:, c_idxs].sum(axis=1).mean())
            a_signed = float(acc_win_ug[:, c_idxs].sum(axis=1).mean())
            e_abs = float(np.abs(err_win_ug[:, c_idxs].sum(axis=1)).mean())
            a_abs = float(np.abs(acc_win_ug[:, c_idxs].sum(axis=1)).mean())
            e_in_z = float(err_inp_mean[:, c_idxs].mean())
            a_in_z = float(acc_inp_mean[:, c_idxs].mean())

            cmp_rows.append(
                {
                    "variable": v_name,
                    "large_err_abs_ig_ugm3": round(e_abs, 3),
                    "accurate_abs_ig_ugm3": round(a_abs, 3),
                    "abs_ig_diff_err_minus_acc": round(e_abs - a_abs, 3),
                    "large_err_signed_ig_ugm3": round(e_signed, 3),
                    "accurate_signed_ig_ugm3": round(a_signed, 3),
                    "signed_ig_diff_err_minus_acc": round(e_signed - a_signed, 3),
                    "large_err_input_z": round(e_in_z, 3),
                    "accurate_input_z": round(a_in_z, 3),
                }
            )

        cmp_df = (
            pd.DataFrame(cmp_rows)
            .sort_values("abs_ig_diff_err_minus_acc", key=np.abs, ascending=False)
            .reset_index(drop=True)
        )

        # Phân tích 3 ca sai số nặng nhất khi ô nhiễm cao
        worst_k = min(3, len(err_local))
        worst_local_order = err_local[::-1][:worst_k]
        worst_cases: List[Dict[str, Any]] = []

        pm25_col_idx = (
            self.feature_cols.index("pm2.5") if "pm2.5" in self.feature_cols else 0
        )

        for loc_pos in worst_local_order:
            g_idx = int(high_indices[loc_pos])
            hist_pm25_ug = self._to_ugm3(inputs_np[g_idx, :, pm25_col_idx])
            act_fut_ug = targets_ugm3[g_idx]
            prd_fut_ug = preds_ugm3[g_idx]
            sample_ig_ug = attr_ugm3[g_idx]  # [L, D]

            # Đóng góp theo từng biến cho ca sai số nặng này
            var_drivers = []
            for v_name in unique_vars:
                c_idxs = [i for i, lv in enumerate(logical_names) if lv == v_name]
                ig_val = float(sample_ig_ug[:, c_idxs].sum())
                in_z_val = float(inputs_np[g_idx, :, c_idxs].mean())
                var_drivers.append(
                    {
                        "variable": v_name,
                        "ig_contrib_ugm3": round(ig_val, 3),
                        "abs_ig_ugm3": round(abs(ig_val), 3),
                        "mean_input_z": round(in_z_val, 3),
                    }
                )
            var_drivers.sort(key=lambda x: x["abs_ig_ugm3"], reverse=True)

            # Chẩn đoán nguyên nhân vật lý/mô hình tự động
            p_gap = float(act_fut_ug.max() - prd_fut_ug.max())
            last_hist_pm25 = float(hist_pm25_ug[-1])
            rapid_surge = float(act_fut_ug.max() - last_hist_pm25)
            causes: List[str] = []
            if p_gap > 35.0 and rapid_surge > 60.0:
                causes.append(
                    f"Bùng phát ô nhiễm đột ngột (+{rapid_surge:.1f} µg/m³ so với t=0h), "
                    f"mô hình bị ghìm bởi quán tính lịch sử thấp ({last_hist_pm25:.1f} µg/m³) nên dự báo hụt đỉnh {p_gap:.1f} µg/m³."
                )
            elif p_gap > 35.0:
                causes.append(
                    f"Dự báo thấp hơn đỉnh thực tế {p_gap:.1f} µg/m³ do suy giảm biên độ ở chân trời xa."
                )
            elif p_gap < -35.0:
                causes.append(
                    f"Dự báo vượt quá thực tế {abs(p_gap):.1f} µg/m³ do quán tính nền cao kéo dài khi thực tế đã giải tỏa."
                )

            neg_drivers = [d for d in var_drivers[:5] if d["ig_contrib_ugm3"] < -5.0]
            if neg_drivers and p_gap > 20.0:
                neg_names = ", ".join(
                    f"{d['variable']} ({d['ig_contrib_ugm3']:+.1f} µg/m³)"
                    for d in neg_drivers
                )
                causes.append(
                    f"Các yếu tố khí tượng/tiền chất kéo giảm dự báo ({neg_names}) lấn át tín hiệu tích tụ bụi."
                )
            if not causes:
                causes.append(
                    "Lệch pha thời điểm đạt đỉnh (Peak Timing Shift) giữa chuỗi dự báo và quan trắc thực tế."
                )

            worst_cases.append(
                {
                    "sample_index": g_idx,
                    "window_mae_ugm3": round(float(win_mae[loc_pos]), 2),
                    "mean_bias_ugm3": round(float(win_bias[loc_pos]), 2),
                    "peak_error_ugm3": round(p_gap, 2),
                    "last_observed_pm25_ugm3": round(last_hist_pm25, 2),
                    "actual_peak_ugm3": round(float(act_fut_ug.max()), 2),
                    "predicted_peak_ugm3": round(float(prd_fut_ug.max()), 2),
                    "diagnosed_causes": causes,
                    "top_ig_drivers": var_drivers[:8],
                    "history_pm25_ugm3": np.round(hist_pm25_ug, 2).tolist(),
                    "actual_future_ugm3": np.round(act_fut_ug, 2).tolist(),
                    "predicted_future_ugm3": np.round(prd_fut_ug, 2).tolist(),
                }
            )

        summary = {
            "available": True,
            "high_pollution_criterion": threshold_desc,
            "total_high_pollution_windows": int(len(high_indices)),
            "large_error_group_count": int(len(err_idx)),
            "accurate_group_count": int(len(acc_idx)),
            "large_error_mean_mae_ugm3": round(float(win_mae[err_local].mean()), 2),
            "accurate_mean_mae_ugm3": round(float(win_mae[acc_local].mean()), 2),
            "large_error_mean_peak_underprediction_ugm3": round(
                float(peak_gap[err_local].mean()), 2
            ),
            "top_divergent_variables": cmp_df.head(5).to_dict(orient="records"),
            "worst_error_cases": worst_cases,
        }
        return summary, cmp_df

    def _summarize_attributions(
        self,
        attr_z: np.ndarray,
        inputs_np: np.ndarray,
        preds_z: np.ndarray,
        targets_z: Optional[np.ndarray],
        completeness_dict: Dict[str, np.ndarray],
        station: str,
        mode: str,
        n_steps: int,
        baseline_mode: str,
        target_mode: str,
        target_step: Optional[int],
        internal_batch_size: int,
    ) -> IGExplanationResult:
        """Tổng hợp toàn bộ bảng định lượng toàn cục, cục bộ đỉnh ô nhiễm và phân tích sai số."""
        n_samples, seq_len, feat_dim = attr_z.shape
        attr_ugm3 = self._delta_z_to_ugm3(attr_z)
        preds_ugm3 = self._to_ugm3(preds_z)
        targets_ugm3 = self._to_ugm3(targets_z) if targets_z is not None else None

        # 1. Global Importance theo từng cột đặc trưng (D cột)
        win_abs_z = np.abs(attr_z).sum(axis=1)  # [N, D]
        win_signed_z = attr_z.sum(axis=1)  # [N, D]
        win_abs_ug = np.abs(attr_ugm3).sum(axis=1)  # [N, D]
        win_signed_ug = attr_ugm3.sum(axis=1)  # [N, D]

        mean_abs_z = win_abs_z.mean(axis=0)
        std_abs_z = win_abs_z.std(axis=0)
        mean_signed_z = win_signed_z.mean(axis=0)
        mean_abs_ug = win_abs_ug.mean(axis=0)
        mean_signed_ug = win_signed_ug.mean(axis=0)

        total_abs_mass = float(np.sum(mean_abs_z))
        share_pct = (
            (mean_abs_z / total_abs_mass) * 100.0
            if total_abs_mass > 1e-12
            else np.zeros_like(mean_abs_z)
        )

        win_input_mean = inputs_np.mean(axis=1)
        feat_rows = []
        for d_idx, col_name in enumerate(self.feature_cols):
            same_sign = np.sign(win_input_mean[:, d_idx]) == np.sign(
                win_signed_z[:, d_idx]
            )
            feat_rows.append(
                {
                    "feature": col_name,
                    "logical_variable": map_column_to_logical_variable(col_name),
                    "domain_group": map_feature_to_domain_group(col_name),
                    "mean_abs_ig_ugm3": round(float(mean_abs_ug[d_idx]), 4),
                    "mean_signed_ig_ugm3": round(float(mean_signed_ug[d_idx]), 4),
                    "mean_abs_ig_z": round(float(mean_abs_z[d_idx]), 6),
                    "std_abs_ig_z": round(float(std_abs_z[d_idx]), 6),
                    "mean_signed_ig_z": round(float(mean_signed_z[d_idx]), 6),
                    "importance_share_pct": round(float(share_pct[d_idx]), 4),
                    "directional_alignment_pct": round(
                        float(np.mean(same_sign) * 100.0), 2
                    ),
                }
            )
        feat_df = (
            pd.DataFrame(feat_rows)
            .sort_values("mean_abs_ig_z", ascending=False)
            .reset_index(drop=True)
        )
        feat_df.insert(0, "rank", np.arange(1, len(feat_df) + 1))

        # 2. Global Importance theo biến khí tượng hợp nhất (TEMP, DEWP, wd...)
        logical_var_df = self._aggregate_logical_variables(win_signed_z, win_signed_ug)

        # 3. Tổng hợp 6 nhóm yếu tố vật lý
        group_df = (
            feat_df.groupby("domain_group", as_index=False)
            .agg(
                num_features=("feature", "count"),
                group_abs_ig_ugm3=("mean_abs_ig_ugm3", "sum"),
                group_signed_ig_ugm3=("mean_signed_ig_ugm3", "sum"),
                group_abs_ig_z=("mean_abs_ig_z", "sum"),
                group_share_pct=("importance_share_pct", "sum"),
            )
            .sort_values("group_abs_ig_z", ascending=False)
            .reset_index(drop=True)
        )
        for col_r in ("group_abs_ig_ugm3", "group_signed_ig_ugm3"):
            group_df[col_r] = group_df[col_r].round(4)
        group_df["group_abs_ig_z"] = group_df["group_abs_ig_z"].round(6)
        group_df["group_share_pct"] = group_df["group_share_pct"].round(4)

        # 4. Hồ sơ đóng góp theo độ trễ thời gian (lag 1h -> L giờ)
        lag_abs = np.abs(attr_z).sum(axis=2).mean(axis=0)
        lag_signed = attr_z.sum(axis=2).mean(axis=0)
        tot_lag = float(np.sum(lag_abs))
        lag_rows = []
        for t_idx in range(seq_len):
            lag_h = seq_len - t_idx
            abs_v = float(lag_abs[t_idx])
            lag_rows.append(
                {
                    "time_step_idx": t_idx,
                    "lag_hours": lag_h,
                    "mean_abs_ig_z": round(abs_v, 6),
                    "mean_signed_ig_z": round(float(lag_signed[t_idx]), 6),
                    "lag_share_pct": round((abs_v / max(tot_lag, 1e-12)) * 100.0, 4),
                }
            )
        lag_df = pd.DataFrame(lag_rows).sort_values("lag_hours").reset_index(drop=True)

        # 5. Đối chiếu chế độ Smog nặng (>= 150 µg/m³) vs. Nền sạch (< 75 µg/m³)
        ref_ug = targets_ugm3 if targets_ugm3 is not None else preds_ugm3
        max_future_pm25 = ref_ug.max(axis=1)
        if self.target_mean is not None and self.target_scale is not None:
            smog_mask = max_future_pm25 >= 150.0
            clean_mask = max_future_pm25 < 75.0
            unit_label = "ug/m3"
        else:
            smog_mask = max_future_pm25 >= 0.84
            clean_mask = max_future_pm25 < 0.0
            unit_label = "z-score"

        regime_rows = []
        for d_idx, col_name in enumerate(self.feature_cols):
            all_sh = float(share_pct[d_idx])
            smog_sh = float("nan")
            clean_sh = float("nan")
            if np.any(smog_mask):
                s_abs = np.abs(attr_z[smog_mask]).sum(axis=1).mean(axis=0)
                smog_sh = (
                    float(s_abs[d_idx]) / max(float(np.sum(s_abs)), 1e-12)
                ) * 100.0
            if np.any(clean_mask):
                c_abs = np.abs(attr_z[clean_mask]).sum(axis=1).mean(axis=0)
                clean_sh = (
                    float(c_abs[d_idx]) / max(float(np.sum(c_abs)), 1e-12)
                ) * 100.0

            regime_rows.append(
                {
                    "feature": col_name,
                    "logical_variable": map_column_to_logical_variable(col_name),
                    "all_share_pct": round(all_sh, 4),
                    "smog_share_pct": round(smog_sh, 4)
                    if not math.isnan(smog_sh)
                    else None,
                    "clean_share_pct": (
                        round(clean_sh, 4) if not math.isnan(clean_sh) else None
                    ),
                    "shift_smog_minus_clean_pct": (
                        round(smog_sh - clean_sh, 4)
                        if (not math.isnan(smog_sh) and not math.isnan(clean_sh))
                        else None
                    ),
                }
            )
        regime_df = (
            pd.DataFrame(regime_rows)
            .sort_values("all_share_pct", ascending=False)
            .reset_index(drop=True)
        )

        # 6. Phân tích đóng góp cục bộ tại các đỉnh thời gian ô nhiễm (DoD #2)
        local_peaks = self._extract_local_peak_cases(
            inputs_np=inputs_np,
            preds_ugm3=preds_ugm3,
            targets_ugm3=targets_ugm3,
            n_steps=n_steps,
            baseline_mode=baseline_mode,  # type: ignore[arg-type]
            internal_batch_size=internal_batch_size,
        )

        # 7. Phân tích nguyên nhân sai số lớn khi ô nhiễm cao (DoD #3)
        err_analysis, err_cmp_df = self._analyze_high_pollution_errors(
            attr_z=attr_z,
            attr_ugm3=attr_ugm3,
            inputs_np=inputs_np,
            preds_ugm3=preds_ugm3,
            targets_ugm3=targets_ugm3,
        )

        abs_err = completeness_dict["abs_error"].numpy()
        rel_err = completeness_dict["rel_error"].numpy()
        delta_p = completeness_dict["delta_pred"].numpy()
        completeness_summary = {
            "n_samples": int(n_samples),
            "n_steps": int(n_steps),
            "mean_abs_delta_pred_z": round(float(np.mean(np.abs(delta_p))), 6),
            "completeness_mae_z": round(float(np.mean(abs_err)), 6),
            "completeness_max_abs_error_z": round(float(np.max(abs_err)), 6),
            "completeness_mean_rel_error_pct": round(
                float(np.mean(rel_err) * 100.0), 4
            ),
            "smog_episode_samples": int(np.sum(smog_mask)),
            "clean_background_samples": int(np.sum(clean_mask)),
            "threshold_unit": unit_label,
        }

        return IGExplanationResult(
            model_name=self.model_name,
            station=station,
            mode=mode,
            horizon=self.horizon,
            lookback=self.lookback,
            feature_cols=list(self.feature_cols),
            n_samples=n_samples,
            n_steps=n_steps,
            baseline_mode=baseline_mode,
            target_mode=target_mode,
            target_step=target_step,
            attributions_z=attr_z,
            attributions_ugm3=attr_ugm3,
            inputs=inputs_np,
            predictions_z=preds_z,
            predictions_ugm3=preds_ugm3,
            targets_ugm3=targets_ugm3,
            completeness_metrics=completeness_summary,
            feature_importance_df=feat_df,
            logical_variable_df=logical_var_df,
            group_importance_df=group_df,
            temporal_lag_df=lag_df,
            regime_comparison_df=regime_df,
            local_peak_cases=local_peaks,
            high_pollution_error_analysis=err_analysis,
            error_cause_comparison_df=err_cmp_df,
        )

    def explain_dataset(
        self,
        X: np.ndarray | torch.Tensor,
        y: Optional[np.ndarray | torch.Tensor] = None,
        station: str = "ALL_12_STATIONS",
        mode: str = "multivariate",
        max_samples: int = 256,
        batch_size: int = 32,
        n_steps: int = 50,
        baseline_mode: BaselineMode = "zero",
        target_mode: TargetReduceMode = "mean",
        target_step: Optional[int] = None,
        internal_batch_size: int = 16,
        seed: int = 42,
    ) -> IGExplanationResult:
        """Tính Integrated Gradients và chạy phân tích đỉnh ô nhiễm / sai số lớn trên `(X, y)`."""
        x_arr = (
            X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
        )
        y_arr = (
            (y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y))
            if y is not None
            else None
        )
        total_n = len(x_arr)
        if total_n == 0:
            raise ValueError(
                "Mảng đầu vào X rỗng, không thể tính Integrated Gradients."
            )

        if max_samples > 0 and total_n > max_samples:
            rng = np.random.default_rng(seed)
            if y_arr is not None:
                peak_scores = y_arr.max(axis=1)
                q_edges = np.quantile(peak_scores, [0.25, 0.50, 0.75, 0.90])
                strata = np.digitize(peak_scores, q_edges)
                parts: List[np.ndarray] = []
                per_s = max(1, max_samples // 5)
                for s_id in range(5):
                    cand = np.where(strata == s_id)[0]
                    if len(cand) > 0:
                        parts.append(
                            rng.choice(cand, size=min(len(cand), per_s), replace=False)
                        )
                chosen = np.concatenate(parts, axis=0)
                if len(chosen) < max_samples:
                    rem = np.setdiff1d(np.arange(total_n), chosen)
                    extra = rng.choice(
                        rem,
                        size=min(len(rem), max_samples - len(chosen)),
                        replace=False,
                    )
                    chosen = np.concatenate([chosen, extra], axis=0)
                chosen = np.sort(chosen[:max_samples])
            else:
                chosen = np.sort(rng.choice(total_n, size=max_samples, replace=False))
            x_arr = x_arr[chosen]
            if y_arr is not None:
                y_arr = y_arr[chosen]

        custom_base: Optional[torch.Tensor] = None
        if baseline_mode == "mean":
            custom_base = torch.from_numpy(x_arr.mean(axis=0)).float()

        attr_chunks: List[np.ndarray] = []
        pred_chunks: List[np.ndarray] = []
        comp_lists: Dict[str, List[torch.Tensor]] = {
            "delta_pred": [],
            "attr_sum": [],
            "abs_error": [],
            "rel_error": [],
        }

        for start in range(0, len(x_arr), batch_size):
            batch_x = torch.from_numpy(x_arr[start : start + batch_size]).float()
            attr_b, pred_b, comp_b = self.attribute_batch(
                inputs=batch_x,
                n_steps=n_steps,
                baseline_mode=baseline_mode,
                custom_baseline=custom_base,
                target_mode=target_mode,
                target_step=target_step,
                internal_batch_size=internal_batch_size,
            )
            attr_chunks.append(attr_b.numpy())
            pred_chunks.append(pred_b.numpy())
            for k in comp_lists:
                comp_lists[k].append(comp_b[k])

        attr_all = np.concatenate(attr_chunks, axis=0)
        preds_all = np.concatenate(pred_chunks, axis=0)
        comp_all = {k: torch.cat(v, dim=0) for k, v in comp_lists.items()}

        return self._summarize_attributions(
            attr_z=attr_all,
            inputs_np=x_arr,
            preds_z=preds_all,
            targets_z=y_arr,
            completeness_dict=comp_all,
            station=station,
            mode=mode,
            n_steps=n_steps,
            baseline_mode=baseline_mode,
            target_mode=target_mode,
            target_step=target_step,
            internal_batch_size=internal_batch_size,
        )

    @staticmethod
    def save_artifacts(
        result: IGExplanationResult,
        output_dir: str | Path = "outputs/xai/ig",
        top_k_plot: int = 15,
    ) -> Dict[str, Path]:
        """
        Lưu toàn bộ kết quả định lượng (CSV, JSON, NPZ) và 2 bộ biểu đồ 300 DPI:
        1. `ig_summary_*.png`: Global Importance (biến khí tượng hợp nhất), suy giảm độ trễ và Heatmap.
        2. `ig_high_pollution_errors_*.png`: Trực quan quỹ đạo lệch xa thực tế khi ô nhiễm cao & nguyên nhân IG.
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{result.model_name}_{result.station}_{result.mode}_H{result.horizon}_{result.target_mode}"

        feat_csv = out_dir / f"ig_feature_importance_{tag}.csv"
        var_csv = out_dir / f"ig_variable_importance_{tag}.csv"
        group_csv = out_dir / f"ig_group_importance_{tag}.csv"
        lag_csv = out_dir / f"ig_temporal_lag_{tag}.csv"
        regime_csv = out_dir / f"ig_regime_comparison_{tag}.csv"
        err_csv = out_dir / f"ig_error_cause_comparison_{tag}.csv"
        audit_json = out_dir / f"ig_completeness_audit_{tag}.json"
        err_json = out_dir / f"ig_high_pollution_errors_{tag}.json"
        tensor_npz = out_dir / f"ig_attribution_tensors_{tag}.npz"
        summary_png = out_dir / f"ig_summary_{tag}.png"
        error_png = out_dir / f"ig_high_pollution_errors_{tag}.png"

        result.feature_importance_df.to_csv(feat_csv, index=False, encoding="utf-8-sig")
        result.logical_variable_df.to_csv(var_csv, index=False, encoding="utf-8-sig")
        result.group_importance_df.to_csv(group_csv, index=False, encoding="utf-8-sig")
        result.temporal_lag_df.to_csv(lag_csv, index=False, encoding="utf-8-sig")
        result.regime_comparison_df.to_csv(
            regime_csv, index=False, encoding="utf-8-sig"
        )
        if not result.error_cause_comparison_df.empty:
            result.error_cause_comparison_df.to_csv(
                err_csv, index=False, encoding="utf-8-sig"
            )

        mean_abs_matrix = np.abs(result.attributions_ugm3).mean(axis=0)  # [L, D]
        mean_signed_matrix = result.attributions_ugm3.mean(axis=0)  # [L, D]
        np.savez_compressed(
            tensor_npz,
            mean_abs_ig_matrix=mean_abs_matrix.astype(np.float32),
            mean_signed_ig_matrix=mean_signed_matrix.astype(np.float32),
            feature_cols=np.array(result.feature_cols, dtype=object),
            lag_hours=np.arange(result.lookback, 0, -1, dtype=np.int32),
        )

        audit_json.write_text(
            json.dumps(
                {
                    "model_name": result.model_name,
                    "station": result.station,
                    "mode": result.mode,
                    "lookback": result.lookback,
                    "horizon": result.horizon,
                    "n_samples": result.n_samples,
                    "n_steps": result.n_steps,
                    "baseline_mode": result.baseline_mode,
                    "target_mode": result.target_mode,
                    "completeness_audit": result.completeness_metrics,
                    "top_logical_variables": result.logical_variable_df.head(
                        10
                    ).to_dict(orient="records"),
                    "domain_groups": result.group_importance_df.to_dict(
                        orient="records"
                    ),
                    "local_peak_cases": result.local_peak_cases,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        err_json.write_text(
            json.dumps(
                result.high_pollution_error_analysis, ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )

        # --- BIỂU ĐỒ 1: Global Importance (Biến hợp nhất), Suy giảm độ trễ & Heatmap ---
        fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8), dpi=300)

        top_vars = result.logical_variable_df.head(
            min(12, len(result.logical_variable_df))
        ).iloc[::-1]
        v_colors = [
            "#d95f02" if v >= 0 else "#1b9e77" for v in top_vars["mean_signed_ig_ugm3"]
        ]
        axes[0].barh(top_vars["variable"], top_vars["mean_abs_ig_ugm3"], color=v_colors)
        axes[0].set_title(
            "Global IG theo Biến Khí tượng (TEMP, DEWP, wd...)\n(Cam: Đẩy tăng PM2.5 | Xanh: Giảm PM2.5)",
            fontsize=10,
            fontweight="bold",
        )
        axes[0].set_xlabel("Mean |IG| (µg/m³)")
        axes[0].grid(axis="x", linestyle="--", alpha=0.4)

        lag_df = result.temporal_lag_df
        axes[1].plot(
            lag_df["lag_hours"],
            lag_df["lag_share_pct"],
            color="#2b5c8f",
            linewidth=2.0,
        )
        axes[1].fill_between(
            lag_df["lag_hours"], lag_df["lag_share_pct"], color="#2b5c8f", alpha=0.18
        )
        for mark in (24, 48, 72, 96):
            if mark <= result.lookback:
                axes[1].axvline(mark, color="#888888", linestyle=":", linewidth=1.0)
        axes[1].set_title(
            f"Đóng góp IG theo Độ trễ Quá khứ (1h – {result.lookback}h)",
            fontsize=10,
            fontweight="bold",
        )
        axes[1].set_xlabel("Độ trễ quá khứ (giờ)")
        axes[1].set_ylabel("Tỷ trọng đóng góp (%)")
        axes[1].grid(True, linestyle="--", alpha=0.4)

        top10_cols = result.feature_importance_df.head(
            min(10, len(result.feature_cols))
        )["feature"].tolist()
        top10_indices = [result.feature_cols.index(c) for c in top10_cols]
        recent_steps = min(48, result.lookback)
        heat_data = mean_abs_matrix[-recent_steps:, :][:, top10_indices].T
        im = axes[2].imshow(heat_data, aspect="auto", cmap="YlOrRd", origin="lower")
        axes[2].set_yticks(np.arange(len(top10_cols)))
        axes[2].set_yticklabels(top10_cols, fontsize=8.5)
        tick_pos = np.linspace(0, recent_steps - 1, num=min(6, recent_steps), dtype=int)
        axes[2].set_xticks(tick_pos)
        axes[2].set_xticklabels(
            [f"-{recent_steps - int(p)}h" for p in tick_pos], fontsize=8.5
        )
        axes[2].set_title(
            f"Heatmap |IG| ({recent_steps}h gần nhất × Top-{len(top10_cols)} Đặc trưng)",
            fontsize=10,
            fontweight="bold",
        )
        axes[2].set_xlabel("Thời gian quá khứ")
        fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

        rel_err = result.completeness_metrics.get(
            "completeness_mean_rel_error_pct", 0.0
        )
        fig.suptitle(
            f"Integrated Gradients XAI (T0402) — {result.model_name.upper()} | Trạm: {result.station} | "
            f"H={result.horizon}h | Completeness RelErr={rel_err:.3f}%",
            fontsize=11.5,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        plt.savefig(summary_png, bbox_inches="tight")
        plt.close(fig)

        # --- BIỂU ĐỒ 2 (DoD #3): Trực quan dự báo lệch xa thực tế khi ô nhiễm cao ---
        saved_paths: Dict[str, Path] = {
            "feature_csv": feat_csv,
            "variable_csv": var_csv,
            "group_csv": group_csv,
            "lag_csv": lag_csv,
            "regime_csv": regime_csv,
            "audit_json": audit_json,
            "error_json": err_json,
            "tensor_npz": tensor_npz,
            "summary_png": summary_png,
        }
        if not result.error_cause_comparison_df.empty:
            saved_paths["error_csv"] = err_csv

        err_info = result.high_pollution_error_analysis
        if err_info.get("available") and err_info.get("worst_error_cases"):
            worst_case = err_info["worst_error_cases"][0]
            fig_e, axes_e = plt.subplots(1, 3, figsize=(20.0, 5.8), dpi=300)

            # Panel 1: Quỹ đạo lịch sử (-48h..0h) + Dự báo vs Thực tế (+1h..+H) trên ca lệch lớn nhất
            hist_vals = np.asarray(worst_case["history_pm25_ugm3"], dtype=float)
            act_vals = np.asarray(worst_case["actual_future_ugm3"], dtype=float)
            prd_vals = np.asarray(worst_case["predicted_future_ugm3"], dtype=float)
            show_hist = min(48, len(hist_vals))
            t_hist = np.arange(-show_hist + 1, 1)
            t_fut = np.arange(1, len(act_vals) + 1)

            axes_e[0].plot(
                t_hist,
                hist_vals[-show_hist:],
                color="#555555",
                linewidth=1.6,
                label="Lịch sử quan trắc",
            )
            axes_e[0].plot(
                t_fut,
                act_vals,
                color="#d95f02",
                linewidth=2.2,
                marker="o",
                markersize=3,
                label="Thực tế (Smog Spike)",
            )
            axes_e[0].plot(
                t_fut,
                prd_vals,
                color="#2b5c8f",
                linewidth=2.2,
                linestyle="--",
                marker="s",
                markersize=3,
                label="Dự báo mô hình",
            )
            axes_e[0].fill_between(
                t_fut,
                act_vals,
                prd_vals,
                color="#d95f02",
                alpha=0.18,
                label="Khoảng sai số |y - ŷ|",
            )
            axes_e[0].axvline(0, color="#222222", linestyle=":", linewidth=1.2)
            axes_e[0].axhline(
                150.0, color="#b2182b", linestyle="--", linewidth=0.9, alpha=0.7
            )
            axes_e[0].set_title(
                f"Ca Lệch Lớn Nhất Khi Ô Nhiễm Cao (Sample #{worst_case['sample_index']})\n"
                f"MAE={worst_case['window_mae_ugm3']} µg/m³ | Hụt đỉnh={worst_case['peak_error_ugm3']} µg/m³",
                fontsize=9.8,
                fontweight="bold",
            )
            axes_e[0].set_xlabel("Thời gian tương đối so với mốc dự báo (giờ)")
            axes_e[0].set_ylabel("Nồng độ PM2.5 (µg/m³)")
            axes_e[0].legend(fontsize=8, loc="upper left")
            axes_e[0].grid(True, linestyle="--", alpha=0.4)

            # Panel 2: Phân rã nguyên nhân IG cục bộ trên chính ca dự báo lệch lớn này
            drv_df = pd.DataFrame(worst_case["top_ig_drivers"]).iloc[::-1]
            d_cols = [
                "#d95f02" if v >= 0 else "#1b9e77" for v in drv_df["ig_contrib_ugm3"]
            ]
            axes_e[1].barh(drv_df["variable"], drv_df["ig_contrib_ugm3"], color=d_cols)
            axes_e[1].axvline(0.0, color="#333333", linewidth=1.0)
            axes_e[1].set_title(
                "Đóng góp IG Cục bộ Trên Ca Sai Số Lớn (µg/m³)\n(Biến nào kéo dự báo lên / ghìm xuống)",
                fontsize=9.8,
                fontweight="bold",
            )
            axes_e[1].set_xlabel("Đóng góp IG có dấu (µg/m³)")
            axes_e[1].grid(axis="x", linestyle="--", alpha=0.4)

            # Panel 3: Đối chiếu IG giữa nhóm Ô nhiễm cao Sai số lớn vs Ô nhiễm cao Chính xác
            cmp_top = result.error_cause_comparison_df.head(8).iloc[::-1]
            y_pos = np.arange(len(cmp_top))
            bar_h = 0.36
            axes_e[2].barh(
                y_pos + bar_h / 2,
                cmp_top["large_err_signed_ig_ugm3"],
                height=bar_h,
                color="#d95f02",
                label=f"Ô nhiễm cao - Sai số lớn (MAE={err_info['large_error_mean_mae_ugm3']})",
            )
            axes_e[2].barh(
                y_pos - bar_h / 2,
                cmp_top["accurate_signed_ig_ugm3"],
                height=bar_h,
                color="#1b9e77",
                label=f"Ô nhiễm cao - Chính xác (MAE={err_info['accurate_mean_mae_ugm3']})",
            )
            axes_e[2].axvline(0.0, color="#333333", linewidth=1.0)
            axes_e[2].set_yticks(y_pos)
            axes_e[2].set_yticklabels(cmp_top["variable"], fontsize=9)
            axes_e[2].set_title(
                "So sánh Signed IG: Dự báo Lệch vs. Chính xác Khi Ô nhiễm Cao",
                fontsize=9.8,
                fontweight="bold",
            )
            axes_e[2].set_xlabel("Mean Signed IG (µg/m³)")
            axes_e[2].legend(fontsize=8, loc="lower right")
            axes_e[2].grid(axis="x", linestyle="--", alpha=0.4)

            fig_e.suptitle(
                f"High-Pollution Error Diagnosis (T0402) — {result.model_name.upper()} | "
                f"Trạm: {result.station} | H={result.horizon}h",
                fontsize=11.5,
                fontweight="bold",
                y=1.02,
            )
            plt.tight_layout()
            plt.savefig(error_png, bbox_inches="tight")
            plt.close(fig_e)
            saved_paths["error_png"] = error_png

        return saved_paths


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
        description="T0402: Integrated Gradients cho PyTorch Time-Series (Global, Peak & High-Pollution Error Analysis)."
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
    parser.add_argument("--lookback", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=24, choices=[24, 48, 96, 192])
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-steps", type=int, default=50)
    parser.add_argument("--internal-batch-size", type=int, default=16)
    parser.add_argument(
        "--baseline-mode",
        type=str,
        default="zero",
        choices=["zero", "mean", "last_step"],
    )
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

    df_split = scaled_splits[args.split]
    station_label = args.station if args.station else "ALL_12_STATIONS"
    if args.station:
        st_df = df_split[df_split["station"] == args.station].reset_index(drop=True)
        if st_df.empty:
            raise ValueError(
                f"Không tìm thấy trạm '{args.station}' trong tập '{args.split}'."
            )
        X_eval, y_eval = make_sliding_windows(
            st_df,
            feature_cols=feature_cols,
            target_col=TARGET_COL,
            lookback=args.lookback,
            horizon=args.horizon,
            stride=1,
        )
    else:
        x_parts, y_parts = [], []
        for _, st_df in df_split.groupby("station", sort=True):
            X_st, y_st = make_sliding_windows(
                st_df.reset_index(drop=True),
                feature_cols=feature_cols,
                target_col=TARGET_COL,
                lookback=args.lookback,
                horizon=args.horizon,
                stride=2,
            )
            if len(X_st) > 0:
                x_parts.append(X_st)
                y_parts.append(y_st)
        X_eval = np.concatenate(x_parts, axis=0)
        y_eval = np.concatenate(y_parts, axis=0)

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
        f"[T0402 INTEGRATED GRADIENTS] Model={args.model.upper()} | Station={station_label} "
        f"| Split={args.split} | H={args.horizon} | TargetMode={args.target_mode}"
    )
    print(f"Checkpoint: {ckpt_path}")
    print("=" * 84)

    explainer = IntegratedGradientsExplainer.from_checkpoint(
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
        station=station_label,
        mode=args.mode,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        n_steps=args.n_steps,
        baseline_mode=args.baseline_mode,  # type: ignore[arg-type]
        target_mode=args.target_mode,  # type: ignore[arg-type]
        target_step=args.target_step,
        internal_batch_size=args.internal_batch_size,
        seed=args.seed,
    )

    saved = IntegratedGradientsExplainer.save_artifacts(
        result=result, output_dir=args.output_dir / "xai" / "ig"
    )

    print("\n[1. GLOBAL IMPORTANCE THEO BIẾN KHÍ TƯỢNG (TEMP, DEWP, wd...)]")
    print(result.logical_variable_df.to_string(index=False))

    print("\n[2. ĐÓNG GÓP CỤC BỘ TẠI ĐỈNH Ô NHIỄM CAO NHẤT (LOCAL PEAK)]")
    if result.local_peak_cases:
        top_peak = result.local_peak_cases[0]
        print(
            f"  Sample #{top_peak['sample_index']} | Đỉnh dự báo: {top_peak['predicted_peak_ugm3']} µg/m³ "
            f"(Bước +{top_peak['predicted_peak_step']}h) | Đỉnh thực tế: {top_peak['actual_peak_ugm3']} µg/m³"
        )
        print(pd.DataFrame(top_peak["top_variable_drivers"]).to_string(index=False))

    print("\n[3. PHÂN TÍCH NGUYÊN NHÂN DỰ BÁO LỆCH XA KHI Ô NHIỄM CAO]")
    err_info = result.high_pollution_error_analysis
    if err_info.get("available"):
        print(
            f"  Tiêu chí: {err_info['high_pollution_criterion']} | "
            f"MAE nhóm lệch lớn: {err_info['large_error_mean_mae_ugm3']} µg/m³ vs. "
            f"Nhóm chính xác: {err_info['accurate_mean_mae_ugm3']} µg/m³"
        )
        worst_c = err_info["worst_error_cases"][0]
        print(f"  Nguyên nhân chẩn đoán (Sample #{worst_c['sample_index']}):")
        for cause in worst_c["diagnosed_causes"]:
            print(f"    * {cause}")
        print(result.error_cause_comparison_df.head(8).to_string(index=False))

    print("\n[ĐÃ LƯU TOÀN BỘ ARTIFACTS T0402]")
    for key, fpath in saved.items():
        print(f"  - {key}: {fpath}")


if __name__ == "__main__":
    main()

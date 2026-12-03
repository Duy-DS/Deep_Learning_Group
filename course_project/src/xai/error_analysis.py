"""
T0403 — Động cơ phân tích lỗi tại các đỉnh ô nhiễm (Smog Spikes) và đối chiếu chéo
SHAP (T0401) vs. Integrated Gradients (T0402) phục vụ `notebooks/02_xai_analysis.ipynb`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from src.data_pipeline.dataset import make_sliding_windows
from src.data_pipeline.preprocess import TARGET_COL
from src.xai.ig_explainer import (
    IGExplanationResult,
    IntegratedGradientsExplainer,
    _resolve_default_checkpoint,
    map_column_to_logical_variable,
)
from src.xai.shap_explainer import SHAPExplainer, SHAPExplanationResult
from training_loop import (
    DEFAULT_MODELS,
    apply_yaml_config,
    load_and_prepare_wp01_splits,
    load_model_configs,
    set_seed,
)

import sys

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")


def classify_pollution_regime(peak_ugm3: float) -> str:
    """Phân tầng mức độ ô nhiễm đỉnh theo chuẩn AQI / PM2.5 Bắc Kinh (µg/m³)."""
    if peak_ugm3 >= 250.0:
        return "4_Severe_Haze (>=250)"
    if peak_ugm3 >= 150.0:
        return "3_Heavy_Smog (150-250)"
    if peak_ugm3 >= 75.0:
        return "2_Moderate (75-150)"
    return "1_Clean (<75)"


def classify_spike_failure_mode(
    peak_error_ugm3: float,
    phase_lag_hours: int,
    amp_tol_ugm3: float = 40.0,
    phase_tol_hours: int = 4,
) -> str:
    """
    Phân loại cơ chế lỗi tại các cửa sổ Smog Spike (peak thực tế >= 150 µg/m³):
    - `peak_error_ugm3 = actual_peak - predicted_peak`
    - `phase_lag_hours = argmax(predicted) - argmax(actual)`
    """
    if (
        abs(phase_lag_hours) > phase_tol_hours
        and abs(peak_error_ugm3) <= amp_tol_ugm3 * 1.25
    ):
        return "Phase_Lag_Shift"
    if peak_error_ugm3 > amp_tol_ugm3:
        return "Severe_Underprediction"
    if peak_error_ugm3 < -amp_tol_ugm3:
        return "Overprediction_Persistence"
    if abs(phase_lag_hours) > phase_tol_hours:
        return "Phase_Lag_Shift"
    return "Accurate_Spike_Forecast"


@dataclass
class SmogErrorAnalysisResult:
    """Cấu trúc đóng gói toàn bộ kết quả phân tích lỗi Smog Spikes của T0403."""

    model_name: str
    station: str
    mode: str
    lookback: int
    horizon: int
    n_windows: int
    window_diagnostics_df: pd.DataFrame
    regime_metrics_df: pd.DataFrame
    failure_taxonomy_df: pd.DataFrame
    ig_failure_comparison_df: pd.DataFrame
    shap_vs_ig_df: pd.DataFrame
    shap_vs_ig_agreement: Dict[str, Any] = field(default_factory=dict)
    case_studies: List[Dict[str, Any]] = field(default_factory=list)


class SmogSpikeErrorAnalyzer:
    """
    Phân tích lỗi dự báo tại các đợt ô nhiễm nặng (Smog Spikes) kết hợp giải mã nguyên nhân
    bằng Integrated Gradients (T0402) và đối chiếu đồng thuận với SHAP (T0401).
    """

    def __init__(
        self,
        feature_cols: Sequence[str],
        lookback: int = 96,
        horizon: int = 24,
        target_mean: Optional[float] = None,
        target_scale: Optional[float] = None,
    ) -> None:
        self.feature_cols = list(feature_cols)
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.target_mean = float(target_mean) if target_mean is not None else None
        self.target_scale = float(target_scale) if target_scale is not None else None

    def _to_ugm3(self, z_arr: np.ndarray) -> np.ndarray:
        if self.target_mean is not None and self.target_scale is not None:
            return z_arr * self.target_scale + self.target_mean
        return z_arr

    @staticmethod
    def compare_shap_and_ig(
        shap_res: SHAPExplanationResult,
        ig_res: IGExplanationResult,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Đối chiếu mức độ đồng thuận giữa Global Importance từ SHAP (T0401)
        và Integrated Gradients (T0402) theo biến khí tượng hợp nhất (`TEMP`, `DEWP`, `wd`...).
        """
        s_df = shap_res.logical_variable_df.set_index("variable")
        i_df = ig_res.logical_variable_df.set_index("variable")
        common_vars = [v for v in s_df.index if v in i_df.index]

        rows = []
        for v in common_vars:
            rows.append(
                {
                    "variable": v,
                    "shap_rank": int(s_df.loc[v, "rank"]),
                    "ig_rank": int(i_df.loc[v, "rank"]),
                    "rank_diff": int(s_df.loc[v, "rank"] - i_df.loc[v, "rank"]),
                    "shap_share_pct": round(
                        float(s_df.loc[v, "importance_share_pct"]), 3
                    ),
                    "ig_share_pct": round(
                        float(i_df.loc[v, "importance_share_pct"]), 3
                    ),
                    "shap_abs_ugm3": round(float(s_df.loc[v, "mean_abs_shap_ugm3"]), 3),
                    "ig_abs_ugm3": round(float(i_df.loc[v, "mean_abs_ig_ugm3"]), 3),
                    "shap_signed_ugm3": round(
                        float(s_df.loc[v, "mean_signed_shap_ugm3"]), 3
                    ),
                    "ig_signed_ugm3": round(
                        float(i_df.loc[v, "mean_signed_ig_ugm3"]), 3
                    ),
                    "sign_consistent": bool(
                        np.sign(s_df.loc[v, "mean_signed_shap_ugm3"])
                        == np.sign(i_df.loc[v, "mean_signed_ig_ugm3"])
                    ),
                }
            )

        cmp_df = (
            pd.DataFrame(rows)
            .sort_values("shap_share_pct", ascending=False)
            .reset_index(drop=True)
        )
        rho, p_rho = spearmanr(cmp_df["shap_share_pct"], cmp_df["ig_share_pct"])
        tau, p_tau = kendalltau(cmp_df["shap_share_pct"], cmp_df["ig_share_pct"])
        top5_shap = set(cmp_df.sort_values("shap_rank").head(5)["variable"])
        top5_ig = set(cmp_df.sort_values("ig_rank").head(5)["variable"])
        jaccard_top5 = len(top5_shap & top5_ig) / max(len(top5_shap | top5_ig), 1)

        agreement = {
            "spearman_rho": round(float(rho), 4),
            "spearman_p_value": round(float(p_rho), 6),
            "kendall_tau": round(float(tau), 4),
            "kendall_p_value": round(float(p_tau), 6),
            "top5_jaccard": round(float(jaccard_top5), 4),
            "sign_agreement_rate_pct": round(
                float(cmp_df["sign_consistent"].mean() * 100.0), 2
            ),
        }
        return cmp_df, agreement

    def analyze(
        self,
        ig_res: IGExplanationResult,
        shap_res: Optional[SHAPExplanationResult] = None,
        station_labels: Optional[Sequence[str]] = None,
        smog_threshold_ugm3: float = 150.0,
    ) -> SmogErrorAnalysisResult:
        """
        Thực hiện phân tích lỗi toàn diện tại các đỉnh ô nhiễm từ kết quả Integrated Gradients
        và (tùy chọn) đối chiếu với kết quả SHAP.
        """
        if ig_res.targets_ugm3 is None:
            raise ValueError(
                "IGExplanationResult cần có `targets_ugm3` để phân tích lỗi."
            )

        inputs_np = ig_res.inputs  # [N, L, D]
        preds_ug = ig_res.predictions_ugm3  # [N, H]
        targets_ug = ig_res.targets_ugm3  # [N, H]
        attr_ug = ig_res.attributions_ugm3  # [N, L, D]
        n_samples = len(inputs_np)

        pm25_idx = (
            self.feature_cols.index("pm2.5") if "pm2.5" in self.feature_cols else 0
        )
        dewp_idx = (
            self.feature_cols.index("dewp") if "dewp" in self.feature_cols else None
        )
        temp_idx = (
            self.feature_cols.index("temp") if "temp" in self.feature_cols else None
        )
        wspm_idx = (
            self.feature_cols.index("wspm") if "wspm" in self.feature_cols else None
        )

        win_records: List[Dict[str, Any]] = []
        for i in range(n_samples):
            act = targets_ug[i]
            prd = preds_ug[i]
            mae_i = float(np.mean(np.abs(act - prd)))
            rmse_i = float(np.sqrt(np.mean((act - prd) ** 2)))
            bias_i = float(np.mean(act - prd))

            act_peak = float(np.max(act))
            prd_peak = float(np.max(prd))
            act_peak_step = int(np.argmax(act)) + 1
            prd_peak_step = int(np.argmax(prd)) + 1
            peak_err = act_peak - prd_peak
            phase_lag = prd_peak_step - act_peak_step
            capture_ratio = prd_peak / max(act_peak, 1.0)

            hist_pm25 = self._to_ugm3(inputs_np[i, :, pm25_idx])
            last_obs = float(hist_pm25[-1])
            hist_mean_24h = float(hist_pm25[-min(24, self.lookback) :].mean())
            surge_from_t0 = act_peak - last_obs

            regime = classify_pollution_regime(act_peak)
            is_smog = act_peak >= smog_threshold_ugm3
            failure_mode = (
                classify_spike_failure_mode(peak_err, phase_lag)
                if is_smog
                else "Non_Smog_Background"
            )

            # Biến động khí tượng 24h gần nhất trước dự báo (cuối cửa sổ - đầu 24h gần nhất)
            recent_start = max(0, self.lookback - 24)
            dewp_delta = (
                float(inputs_np[i, -1, dewp_idx] - inputs_np[i, recent_start, dewp_idx])
                if dewp_idx is not None
                else np.nan
            )
            temp_delta = (
                float(inputs_np[i, -1, temp_idx] - inputs_np[i, recent_start, temp_idx])
                if temp_idx is not None
                else np.nan
            )
            wspm_last = (
                float(inputs_np[i, -1, wspm_idx]) if wspm_idx is not None else np.nan
            )

            win_records.append(
                {
                    "sample_idx": i,
                    "station": (
                        station_labels[i]
                        if station_labels is not None
                        else ig_res.station
                    ),
                    "regime": regime,
                    "is_smog_spike": is_smog,
                    "failure_mode": failure_mode,
                    "mae_ugm3": round(mae_i, 2),
                    "rmse_ugm3": round(rmse_i, 2),
                    "mean_bias_ugm3": round(bias_i, 2),
                    "actual_peak_ugm3": round(act_peak, 2),
                    "predicted_peak_ugm3": round(prd_peak, 2),
                    "peak_error_ugm3": round(peak_err, 2),
                    "peak_capture_ratio": round(capture_ratio, 3),
                    "actual_peak_step": act_peak_step,
                    "predicted_peak_step": prd_peak_step,
                    "phase_lag_hours": phase_lag,
                    "last_obs_pm25_ugm3": round(last_obs, 2),
                    "hist_24h_mean_pm25_ugm3": round(hist_mean_24h, 2),
                    "surge_from_t0_ugm3": round(surge_from_t0, 2),
                    "recent_24h_dewp_delta_z": round(dewp_delta, 3),
                    "recent_24h_temp_delta_z": round(temp_delta, 3),
                    "last_wspm_z": round(wspm_last, 3),
                }
            )

        win_df = pd.DataFrame(win_records)

        # 1. Bảng hiệu năng theo 4 chế độ ô nhiễm
        regime_df = (
            win_df.groupby("regime", as_index=False)
            .agg(
                window_count=("sample_idx", "count"),
                mean_actual_peak_ugm3=("actual_peak_ugm3", "mean"),
                mean_mae_ugm3=("mae_ugm3", "mean"),
                mean_rmse_ugm3=("rmse_ugm3", "mean"),
                mean_peak_underpred_ugm3=("peak_error_ugm3", "mean"),
                mean_peak_capture_ratio=("peak_capture_ratio", "mean"),
                mean_abs_phase_lag_h=(
                    "phase_lag_hours",
                    lambda s: float(np.mean(np.abs(s))),
                ),
            )
            .sort_values("regime")
            .reset_index(drop=True)
        )
        for col in (
            "mean_actual_peak_ugm3",
            "mean_mae_ugm3",
            "mean_rmse_ugm3",
            "mean_peak_underpred_ugm3",
            "mean_abs_phase_lag_h",
        ):
            regime_df[col] = regime_df[col].round(2)
        regime_df["mean_peak_capture_ratio"] = regime_df[
            "mean_peak_capture_ratio"
        ].round(3)

        # 2. Phân loại cơ chế lỗi tại các đợt Smog Spikes (>= 150 µg/m³)
        smog_df = win_df[win_df["is_smog_spike"]].copy()
        if not smog_df.empty:
            tax_df = (
                smog_df.groupby("failure_mode", as_index=False)
                .agg(
                    spike_count=("sample_idx", "count"),
                    mean_mae_ugm3=("mae_ugm3", "mean"),
                    mean_actual_peak_ugm3=("actual_peak_ugm3", "mean"),
                    mean_predicted_peak_ugm3=("predicted_peak_ugm3", "mean"),
                    mean_peak_error_ugm3=("peak_error_ugm3", "mean"),
                    mean_phase_lag_h=("phase_lag_hours", "mean"),
                    mean_surge_from_t0_ugm3=("surge_from_t0_ugm3", "mean"),
                    mean_dewp_delta_z=("recent_24h_dewp_delta_z", "mean"),
                    mean_last_wspm_z=("last_wspm_z", "mean"),
                )
                .sort_values("spike_count", ascending=False)
                .reset_index(drop=True)
            )
            tax_df["share_of_spikes_pct"] = np.round(
                (tax_df["spike_count"] / len(smog_df)) * 100.0, 2
            )
            for col in (
                "mean_mae_ugm3",
                "mean_actual_peak_ugm3",
                "mean_predicted_peak_ugm3",
                "mean_peak_error_ugm3",
                "mean_phase_lag_h",
                "mean_surge_from_t0_ugm3",
            ):
                tax_df[col] = tax_df[col].round(2)
            for col in ("mean_dewp_delta_z", "mean_last_wspm_z"):
                tax_df[col] = tax_df[col].round(3)
        else:
            tax_df = pd.DataFrame()

        # 3. Đối chiếu phân bổ IG giữa các dạng lỗi Smog Spike vs. Accurate_Spike_Forecast
        logical_names = [map_column_to_logical_variable(c) for c in self.feature_cols]
        unique_vars = list(dict.fromkeys(logical_names))
        win_var_ig = np.zeros((n_samples, len(unique_vars)), dtype=np.float64)
        for v_i, v_name in enumerate(unique_vars):
            c_idxs = [j for j, lv in enumerate(logical_names) if lv == v_name]
            win_var_ig[:, v_i] = attr_ug[:, :, c_idxs].sum(axis=(1, 2))

        ig_cmp_rows: List[Dict[str, Any]] = []
        if not smog_df.empty:
            acc_mask = (win_df["failure_mode"] == "Accurate_Spike_Forecast").to_numpy()
            under_mask = (win_df["failure_mode"] == "Severe_Underprediction").to_numpy()
            lag_mask = (win_df["failure_mode"] == "Phase_Lag_Shift").to_numpy()
            over_mask = (
                win_df["failure_mode"] == "Overprediction_Persistence"
            ).to_numpy()

            for v_i, v_name in enumerate(unique_vars):
                ig_cmp_rows.append(
                    {
                        "variable": v_name,
                        "accurate_spike_ig_ugm3": (
                            round(float(win_var_ig[acc_mask, v_i].mean()), 3)
                            if np.any(acc_mask)
                            else np.nan
                        ),
                        "underpred_spike_ig_ugm3": (
                            round(float(win_var_ig[under_mask, v_i].mean()), 3)
                            if np.any(under_mask)
                            else np.nan
                        ),
                        "phase_lag_spike_ig_ugm3": (
                            round(float(win_var_ig[lag_mask, v_i].mean()), 3)
                            if np.any(lag_mask)
                            else np.nan
                        ),
                        "overpred_spike_ig_ugm3": (
                            round(float(win_var_ig[over_mask, v_i].mean()), 3)
                            if np.any(over_mask)
                            else np.nan
                        ),
                        "mean_abs_ig_all_spikes_ugm3": round(
                            float(
                                np.abs(win_var_ig[win_df["is_smog_spike"], v_i]).mean()
                            ),
                            3,
                        ),
                    }
                )
        ig_fail_df = (
            pd.DataFrame(ig_cmp_rows)
            .sort_values("mean_abs_ig_all_spikes_ugm3", ascending=False)
            .reset_index(drop=True)
            if ig_cmp_rows
            else pd.DataFrame()
        )

        # 4. Trích xuất 3 ca nghiên cứu điển hình (Worst Under-prediction, Worst Phase-Lag, Best Captured)
        case_studies: List[Dict[str, Any]] = []
        if not smog_df.empty:
            selected_specs = [
                (
                    "Worst_Peak_Underprediction",
                    smog_df.sort_values("peak_error_ugm3", ascending=False).head(1),
                ),
                (
                    "Worst_Phase_Lag_Shift",
                    smog_df.reindex(
                        smog_df["phase_lag_hours"]
                        .abs()
                        .sort_values(ascending=False)
                        .index
                    ).head(1),
                ),
                (
                    "Best_Captured_Smog_Spike",
                    smog_df.sort_values("mae_ugm3", ascending=True).head(1),
                ),
            ]
            seen_idxs = set()
            for label, sub_row in selected_specs:
                if sub_row.empty:
                    continue
                s_idx = int(sub_row["sample_idx"].iloc[0])
                if s_idx in seen_idxs:
                    continue
                seen_idxs.add(s_idx)
                hist_pm25 = self._to_ugm3(inputs_np[s_idx, :, pm25_idx])
                drivers = [
                    {
                        "variable": unique_vars[v_i],
                        "ig_ugm3": round(float(win_var_ig[s_idx, v_i]), 3),
                    }
                    for v_i in range(len(unique_vars))
                ]
                drivers.sort(key=lambda d: abs(d["ig_ugm3"]), reverse=True)
                case_studies.append(
                    {
                        "case_type": label,
                        "sample_idx": s_idx,
                        "metrics": sub_row.iloc[0].to_dict(),
                        "top_ig_drivers": drivers[:8],
                        "history_pm25_ugm3": np.round(hist_pm25, 2).tolist(),
                        "actual_future_ugm3": np.round(targets_ug[s_idx], 2).tolist(),
                        "predicted_future_ugm3": np.round(preds_ug[s_idx], 2).tolist(),
                        "ig_matrix_ugm3": attr_ug[s_idx].astype(np.float32),
                    }
                )

        if shap_res is not None:
            shap_ig_df, agreement = self.compare_shap_and_ig(shap_res, ig_res)
        else:
            shap_ig_df, agreement = pd.DataFrame(), {}

        return SmogErrorAnalysisResult(
            model_name=ig_res.model_name,
            station=ig_res.station,
            mode=ig_res.mode,
            lookback=self.lookback,
            horizon=self.horizon,
            n_windows=n_samples,
            window_diagnostics_df=win_df,
            regime_metrics_df=regime_df,
            failure_taxonomy_df=tax_df,
            ig_failure_comparison_df=ig_fail_df,
            shap_vs_ig_df=shap_ig_df,
            shap_vs_ig_agreement=agreement,
            case_studies=case_studies,
        )

    @staticmethod
    def save_artifacts(
        res: SmogErrorAnalysisResult,
        output_dir: str | Path = "outputs/xai/error_analysis",
    ) -> Dict[str, Path]:
        """Lưu toàn bộ bảng thống kê CSV, báo cáo JSON và biểu đồ phân tích lỗi Smog Spikes."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{res.model_name}_{res.station}_{res.mode}_H{res.horizon}"

        win_csv = out_dir / f"smog_window_diagnostics_{tag}.csv"
        reg_csv = out_dir / f"smog_regime_metrics_{tag}.csv"
        tax_csv = out_dir / f"smog_failure_taxonomy_{tag}.csv"
        ig_fail_csv = out_dir / f"smog_ig_failure_causes_{tag}.csv"
        cmp_csv = out_dir / f"shap_vs_ig_variables_{tag}.csv"
        summary_json = out_dir / f"smog_error_summary_{tag}.json"
        fig_png = out_dir / f"smog_spike_error_analysis_{tag}.png"

        res.window_diagnostics_df.to_csv(win_csv, index=False, encoding="utf-8-sig")
        res.regime_metrics_df.to_csv(reg_csv, index=False, encoding="utf-8-sig")
        if not res.failure_taxonomy_df.empty:
            res.failure_taxonomy_df.to_csv(tax_csv, index=False, encoding="utf-8-sig")
        if not res.ig_failure_comparison_df.empty:
            res.ig_failure_comparison_df.to_csv(
                ig_fail_csv, index=False, encoding="utf-8-sig"
            )
        if not res.shap_vs_ig_df.empty:
            res.shap_vs_ig_df.to_csv(cmp_csv, index=False, encoding="utf-8-sig")

        serializable_cases = [
            {k: v for k, v in c.items() if k != "ig_matrix_ugm3"}
            for c in res.case_studies
        ]
        summary_json.write_text(
            json.dumps(
                {
                    "model_name": res.model_name,
                    "station": res.station,
                    "mode": res.mode,
                    "horizon": res.horizon,
                    "n_windows": res.n_windows,
                    "regime_metrics": res.regime_metrics_df.to_dict(orient="records"),
                    "failure_taxonomy": res.failure_taxonomy_df.to_dict(
                        orient="records"
                    ),
                    "shap_vs_ig_agreement": res.shap_vs_ig_agreement,
                    "case_studies": serializable_cases,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Vẽ biểu đồ 3 khung hình tổng hợp T0403
        fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6), dpi=300)

        # Panel 1: Sai số MAE & Hụt đỉnh theo 4 chế độ ô nhiễm
        r_df = res.regime_metrics_df
        x_r = np.arange(len(r_df))
        w = 0.36
        axes[0].bar(
            x_r - w / 2,
            r_df["mean_mae_ugm3"],
            width=w,
            color="#2b5c8f",
            label="MAE (µg/m³)",
        )
        axes[0].bar(
            x_r + w / 2,
            r_df["mean_peak_underpred_ugm3"],
            width=w,
            color="#d95f02",
            label="Hụt đỉnh (Actual - Pred)",
        )
        axes[0].set_xticks(x_r)
        axes[0].set_xticklabels(r_df["regime"], rotation=18, ha="right", fontsize=8.5)
        axes[0].set_ylabel("Nồng độ (µg/m³)")
        axes[0].set_title(
            "Suy giảm Hiệu năng Theo Chế độ Ô nhiễm", fontsize=10, fontweight="bold"
        )
        axes[0].legend(fontsize=8.5)
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)

        # Panel 2: Phân bố các dạng lỗi tại Smog Spikes
        if not res.failure_taxonomy_df.empty:
            t_df = res.failure_taxonomy_df
            axes[1].barh(
                t_df["failure_mode"], t_df["share_of_spikes_pct"], color="#7570b3"
            )
            axes[1].set_xlabel("Tỷ lệ trong các đợt Smog Spikes (%)")
            axes[1].set_title(
                "Phân loại Cơ chế Lỗi Tại Đỉnh Ô nhiễm (>=150 µg/m³)",
                fontsize=10,
                fontweight="bold",
            )
            axes[1].grid(axis="x", linestyle="--", alpha=0.4)

        # Panel 3: Quỹ đạo ca Hụt đỉnh nặng nhất (Worst_Peak_Underprediction)
        if res.case_studies:
            c0 = res.case_studies[0]
            h_v = np.asarray(c0["history_pm25_ugm3"], dtype=float)
            a_v = np.asarray(c0["actual_future_ugm3"], dtype=float)
            p_v = np.asarray(c0["predicted_future_ugm3"], dtype=float)
            show_h = min(48, len(h_v))
            axes[2].plot(
                np.arange(-show_h + 1, 1),
                h_v[-show_h:],
                color="#555555",
                label="Lịch sử (-48h..0h)",
            )
            axes[2].plot(
                np.arange(1, len(a_v) + 1),
                a_v,
                color="#d95f02",
                linewidth=2.2,
                label="Thực tế Smog Spike",
            )
            axes[2].plot(
                np.arange(1, len(p_v) + 1),
                p_v,
                color="#2b5c8f",
                linestyle="--",
                linewidth=2.2,
                label="Dự báo mô hình",
            )
            axes[2].axvline(0, color="#222222", linestyle=":", linewidth=1.1)
            axes[2].set_title(
                f"{c0['case_type']} (Peak Err={c0['metrics']['peak_error_ugm3']} µg/m³)",
                fontsize=10,
                fontweight="bold",
            )
            axes[2].set_xlabel("Giờ tương đối so với thời điểm dự báo")
            axes[2].set_ylabel("PM2.5 (µg/m³)")
            axes[2].legend(fontsize=8)
            axes[2].grid(True, linestyle="--", alpha=0.4)

        fig.suptitle(
            f"T0403 Smog Spike Error Analysis — {res.model_name.upper()} | Trạm: {res.station} | H={res.horizon}h",
            fontsize=11.5,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()
        plt.savefig(fig_png, bbox_inches="tight")
        plt.close(fig)

        return {
            "window_csv": win_csv,
            "regime_csv": reg_csv,
            "taxonomy_csv": tax_csv,
            "ig_failure_csv": ig_fail_csv,
            "shap_vs_ig_csv": cmp_csv,
            "summary_json": summary_json,
            "figure_png": fig_png,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="T0403 CLI: Chạy phân tích lỗi Smog Spikes & đối chiếu SHAP vs. IG cho toàn bộ mô hình."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/preprocess"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lstm", "dlinear", "informer", "informer_full", "patchtst"],
        help="Danh sách mô hình cần phân tích XAI (mặc định: toàn bộ mô hình WP02 & WP03).",
    )
    parser.add_argument("--station", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--mode", type=str, default="multivariate")
    parser.add_argument("--lookback", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=24, choices=[24, 48, 96, 192])
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--n-steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    apply_yaml_config(parser, ["paths", "data", "xai"])
    args = parser.parse_args()
    args.data_dir = Path(args.data_dir)
    args.output_dir = Path(args.output_dir)
    return args


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    cfgs = load_model_configs(args.config)
    scaler_p = (
        args.output_dir
        / "checkpoints"
        / "global"
        / f"scaler_12stations_{args.mode}.joblib"
    )
    splits, scaler, feat_cols = load_and_prepare_wp01_splits(
        data_dir=args.data_dir, mode=args.mode, scaler_save_path=scaler_p
    )
    t_mean = float(scaler.mean_[0]) if hasattr(scaler, "mean_") else None
    t_scale = float(scaler.scale_[0]) if hasattr(scaler, "scale_") else None

    df_sp = splits[args.split]
    st_label = args.station if args.station else "ALL_12_STATIONS"
    if args.station:
        sub_df = df_sp[df_sp["station"] == args.station].reset_index(drop=True)
        X_ev, y_ev = make_sliding_windows(
            sub_df, feat_cols, TARGET_COL, args.lookback, args.horizon, stride=1
        )
        st_names = [args.station] * len(X_ev)
    else:
        xs, ys, sts = [], [], []
        for st_name, sub_df in df_sp.groupby("station", sort=True):
            x_s, y_s = make_sliding_windows(
                sub_df.reset_index(drop=True),
                feat_cols,
                TARGET_COL,
                args.lookback,
                args.horizon,
                stride=2,
            )
            if len(x_s) > 0:
                xs.append(x_s)
                ys.append(y_s)
                sts.extend([str(st_name)] * len(x_s))
        X_ev = np.concatenate(xs, axis=0)
        y_ev = np.concatenate(ys, axis=0)
        st_names = sts

    X_bg, _ = make_sliding_windows(
        splits["train"].iloc[:20000].reset_index(drop=True),
        feat_cols,
        TARGET_COL,
        args.lookback,
        args.horizon,
        stride=8,
    )

    analyzer = SmogSpikeErrorAnalyzer(
        feat_cols, args.lookback, args.horizon, t_mean, t_scale
    )
    cross_regime_rows: List[pd.DataFrame] = []
    cross_agreement_rows: List[Dict[str, Any]] = []

    for m_name in args.models:
        ckpt = _resolve_default_checkpoint(
            m_name, args.mode, args.horizon, args.station, args.output_dir, args.seed
        )
        if not ckpt.exists():
            print(
                f"[BỎ QUA] Không tìm thấy checkpoint cho mô hình '{m_name}' tại {ckpt}"
            )
            continue

        print(
            f"\n{'=' * 76}\n[XAI FULL PIPELINE] Mô hình: {m_name.upper()} | Checkpoint: {ckpt.name}\n{'=' * 76}"
        )
        ig_exp = IntegratedGradientsExplainer.from_checkpoint(
            ckpt, m_name, feat_cols, args.lookback, args.horizon, cfgs, t_mean, t_scale
        )
        ig_res = ig_exp.explain_dataset(
            X_ev,
            y_ev,
            station=st_label,
            mode=args.mode,
            max_samples=args.max_samples,
            n_steps=args.n_steps,
            seed=args.seed,
        )
        IntegratedGradientsExplainer.save_artifacts(
            ig_res, output_dir=args.output_dir / "xai" / "ig"
        )

        shap_exp = SHAPExplainer.from_checkpoint(
            ckpt, m_name, feat_cols, args.lookback, args.horizon, cfgs, t_mean, t_scale
        )
        shap_res = shap_exp.explain_dataset(
            X_ev,
            y_ev,
            X_background=X_bg,
            station=st_label,
            mode=args.mode,
            max_samples=min(160, args.max_samples),
            seed=args.seed,
        )
        SHAPExplainer.save_artifacts(
            shap_res, output_dir=args.output_dir / "xai" / "shap"
        )

        analysis_res = analyzer.analyze(ig_res=ig_res, shap_res=shap_res)
        saved = SmogSpikeErrorAnalyzer.save_artifacts(
            analysis_res, output_dir=args.output_dir / "xai" / "error_analysis"
        )

        reg_df = analysis_res.regime_metrics_df.copy()
        reg_df.insert(0, "model", m_name.upper())
        cross_regime_rows.append(reg_df)
        cross_agreement_rows.append(
            {"model": m_name.upper(), **analysis_res.shap_vs_ig_agreement}
        )
        print(f"  -> Đã xuất biểu đồ T0403: {saved['figure_png']}")

    if cross_regime_rows:
        out_err_dir = args.output_dir / "xai" / "error_analysis"
        tag = f"ALL_MODELS_{st_label}_{args.mode}_H{args.horizon}"
        pd.concat(cross_regime_rows, ignore_index=True).to_csv(
            out_err_dir / f"cross_model_regime_metrics_{tag}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(cross_agreement_rows).to_csv(
            out_err_dir / f"cross_model_shap_ig_agreement_{tag}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        print(
            f"\n[HOÀN TẤT XAI TOÀN BỘ MÔ HÌNH] Đã lưu bảng tổng hợp tại {out_err_dir}"
        )

"""
Công cụ trực quan hóa toàn bộ hệ thống mô hình (5 kiến trúc × 4 tầm dự báo H × 3 seeds × 2 chế độ).

Gồm 3 chế độ xuất biểu đồ:
1. `grid`   : Lưới 4 tầng (H=24, 48, 96, 192) trên cùng một mốc xuất phát t0, gộp trung bình
              và dải độ lệch chuẩn (±1 std) qua tất cả các seed hiện có.
2. `curves` : Biểu đồ tổng hợp định lượng toàn cục (RMSE, MAE theo H và Peak Capture Ratio)
              đọc trực tiếp từ `outputs/reports/*.json` (`global_pretrain_contracts_*.json`
              và `before_vs_after_*.json`).
3. `batch`  : Tự động duyệt mọi tổ hợp `(mode, horizon)` có checkpoint và xuất toàn bộ ảnh.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from fine_tune import extract_state_dict
from src.data_pipeline.preprocess import TARGET_COL
from training_loop import (
    ALL_SPLITS,
    ALL_SUPPORTED_MODELS,
    apply_yaml_config,
    build_model,
)
from visualize_forecast import ForecastLineVisualizer, MODEL_STYLES

ALL_HORIZONS: Tuple[int, ...] = (24, 48, 96, 192)
ALL_SEEDS: Tuple[int, ...] = (42, 1024, 2026)
ALL_MODES: Tuple[str, ...] = ("multivariate", "univariate")

MODEL_NAME_ALIASES: Dict[str, str] = {
    "informer_noprobsparse": "informer_full",
    "informer_full": "informer_full",
    "informer": "informer",
    "lstm": "lstm",
    "dlinear": "dlinear",
    "patchtst": "patchtst",
}


def _canonical_model_key(raw_name: str) -> str:
    """Chuẩn hóa tên mô hình trong JSON (`Informer_NoProbSparse` -> `informer_full`)."""
    low = str(raw_name).strip().lower()
    return MODEL_NAME_ALIASES.get(low, low)


def _infer_mode_from_contract(
    contract: Dict[str, Any], source_filename: str = ""
) -> str:
    """Suy luận `multivariate` / `univariate` từ các trường của JSON hoặc tên tệp."""
    for key in ("mode", "feature_mode", "input_mode"):
        if contract.get(key):
            val = str(contract[key]).strip().lower()
            if "uni" in val:
                return "univariate"
            if "multi" in val:
                return "multivariate"

    combined = " ".join(
        [
            str(contract.get("experiment_id", "")),
            str(contract.get("checkpoint_path", "")),
            str(contract.get("extra_notes", "")),
            source_filename,
        ]
    ).lower()
    if "univariate" in combined:
        return "univariate"
    return "multivariate"


def _extract_rows_from_report_json(
    payload: Any, source_filename: str = ""
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Trích xuất đồng thời:
    1. Các bản ghi `global_pretrain_contracts_*.json` (`seeds`, `mse_per_seed`, `mae_per_seed`)
    2. Các bản ghi `before_vs_after_*.json` (`model_summary` chứa `before_peak_capture_ratio`)
    """
    pretrain_rows: List[Dict[str, Any]] = []
    peak_rows: List[Dict[str, Any]] = []

    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict) or "model_name" not in item:
                continue
            m_key = _canonical_model_key(item["model_name"])
            mode = _infer_mode_from_contract(item, source_filename)
            horizon = int(item.get("horizon", 0))
            if horizon <= 0:
                continue

            seeds = item.get("seeds") or []
            mses = item.get("mse_per_seed") or []
            maes = item.get("mae_per_seed") or []

            if seeds and len(seeds) == len(mses) == len(maes):
                for sd, mse_v, mae_v in zip(seeds, mses, maes):
                    pretrain_rows.append(
                        {
                            "model_lower": m_key,
                            "mode": mode,
                            "horizon": horizon,
                            "seed": int(sd),
                            "test_mse": float(mse_v),
                            "test_rmse": math.sqrt(max(float(mse_v), 0.0)),
                            "test_mae": float(mae_v),
                        }
                    )
            elif item.get("mse_mean") is not None and item.get("mae_mean") is not None:
                rmse_val = math.sqrt(max(float(item["mse_mean"]), 0.0))
                note_match = re.search(
                    r"RMSE\s*=\s*([0-9.]+)", str(item.get("extra_notes", ""))
                )
                if note_match:
                    rmse_val = float(note_match.group(1))
                pretrain_rows.append(
                    {
                        "model_lower": m_key,
                        "mode": mode,
                        "horizon": horizon,
                        "seed": 0,
                        "test_mse": float(item["mse_mean"]),
                        "test_rmse": rmse_val,
                        "test_mae": float(item["mae_mean"]),
                    }
                )

    elif isinstance(payload, dict):
        # Đọc `station_details` trong `before_vs_after_*.json` để lấy Peak Capture Ratio
        details = payload.get("station_details")
        if isinstance(details, list):
            for row in details:
                if not isinstance(row, dict) or "model" not in row:
                    continue
                pcr = row.get("before_peak_capture_ratio")
                if pcr is None:
                    continue
                peak_rows.append(
                    {
                        "model_lower": _canonical_model_key(row["model"]),
                        "mode": _infer_mode_from_contract(row, source_filename),
                        "horizon": int(row.get("horizon", 0)),
                        "station": str(row.get("station", "")),
                        "peak_capture_ratio": float(pcr),
                    }
                )

    return pretrain_rows, peak_rows


class AllModelsVisualizer(ForecastLineVisualizer):
    """
    Mở rộng `ForecastLineVisualizer` để trực quan hóa đồng thời toàn bộ mô hình,
    tầm dự báo (H24 -> H192), đa hạt giống (Ensemble Mean ± Std) và biểu đồ tổng hợp.
    """

    def __init__(
        self,
        data_dir: Path = Path("data/preprocess"),
        ckpt_dir: Path = Path("outputs/checkpoints/global"),
        results_dir: Path = Path("outputs/reports"),
        config_path: Path = Path("configs/default.yaml"),
        mode: str = "multivariate",
        lookback: int = 96,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(
            data_dir=data_dir,
            ckpt_dir=ckpt_dir,
            config_path=config_path,
            mode=mode,
            lookback=lookback,
            horizon=24,
            seed=None,
            device=device,
        )
        self.results_dir = Path(results_dir)

    def _load_single_checkpoint(
        self, model_name: str, horizon: int, seed: int
    ) -> Optional[torch.nn.Module]:
        """Nạp 1 checkpoint `(model_name, mode, horizon, seed)`; trả về None nếu chưa huấn luyện."""
        ckpt_path = (
            self.ckpt_dir
            / f"{model_name}_{self.mode}_H{horizon}_seed{seed}_pretrained.pt"
        )
        if not ckpt_path.exists():
            return None

        state_dict, ckpt_meta, use_wrappers, use_residual_anchor = extract_state_dict(
            ckpt_path, self.device
        )
        if "feature_cols" in ckpt_meta:
            ckpt_cols = [str(c).lower() for c in ckpt_meta["feature_cols"]]
            if all(c in self.scaled_splits["train"].columns for c in ckpt_cols):
                self.feature_cols = ckpt_cols
                self.in_features = len(ckpt_cols)

        ckpt_in_features = int(ckpt_meta.get("in_features", self.in_features))
        ckpt_dropout = float(ckpt_meta.get("dropout", 0.20))

        ckpt_model_kwargs = (
            dict(ckpt_meta["model_kwargs"])
            if isinstance(ckpt_meta.get("model_kwargs"), dict)
            else dict(self.model_configs.get(model_name.lower(), {}))
        )
        has_revin_wrapper = any(
            k.startswith(("backbone.", "model.backbone.")) for k in state_dict.keys()
        )
        if "use_revin_wrapper" in ckpt_meta:
            ckpt_model_kwargs["use_revin_wrapper"] = bool(
                ckpt_meta["use_revin_wrapper"]
            )
        elif has_revin_wrapper:
            ckpt_model_kwargs["use_revin_wrapper"] = True
        else:
            ckpt_model_kwargs.setdefault("use_revin_wrapper", False)

        if model_name.strip().lower() == "patchtst":
            has_internal_revin = any(
                k.startswith(("revin.", "model.revin.")) for k in state_dict.keys()
            )
            ckpt_model_kwargs["use_revin"] = has_internal_revin

        model = build_model(
            model_name=model_name,
            lookback=self.lookback,
            horizon=horizon,
            in_features=ckpt_in_features,
            device=self.device,
            dropout=ckpt_dropout,
            use_wrappers=use_wrappers,
            use_residual_anchor=use_residual_anchor,
            use_revin_wrapper=bool(ckpt_model_kwargs["use_revin_wrapper"]),
            model_kwargs=ckpt_model_kwargs,
        )
        model.load_state_dict(state_dict)
        model.eval()
        return model

    def _get_station_frame(
        self, station: Optional[str], split: str
    ) -> Tuple[str, pd.DataFrame]:
        """Lấy DataFrame của 1 trạm cụ thể trong phân vùng `split`."""
        if split not in self.scaled_splits:
            raise ValueError(f"Phân vùng '{split}' không hợp lệ. Chọn từ {ALL_SPLITS}.")
        df_split = self.scaled_splits[split]
        if "station" in df_split.columns:
            available = sorted(df_split["station"].dropna().unique().tolist())
            chosen = (
                station
                if station is not None
                else ("Aotizhongxin" if "Aotizhongxin" in available else available[0])
            )
            st_df = df_split[df_split["station"] == chosen].reset_index(drop=True)
            if st_df.empty:
                raise ValueError(
                    f"Không tìm thấy trạm '{chosen}'. Các trạm hợp lệ: {available}"
                )
            return chosen, st_df
        return (station or "ALL_STATIONS"), df_split.reset_index(drop=True)

    @torch.no_grad()
    def plot_multi_horizon_ensemble_grid(
        self,
        models: Sequence[str] = ALL_SUPPORTED_MODELS,
        horizons: Sequence[int] = ALL_HORIZONS,
        seeds: Sequence[int] = ALL_SEEDS,
        station: Optional[str] = None,
        split: str = "test",
        origin_idx: Optional[int] = None,
        history_plot_len: int = 72,
        output_path: Optional[Path] = None,
        show: bool = False,
    ) -> Path:
        """
        Vẽ lưới biểu đồ đường 4 tầm dự báo (H=24, 48, 96, 192) trên cùng 1 mốc t0,
        gộp toàn bộ seeds của từng mô hình thành đường trung bình + dải ±1 std.
        """
        import matplotlib

        if not show or not os.environ.get("DISPLAY"):
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        chosen_station, st_df = self._get_station_frame(station=station, split=split)
        max_h = max(horizons)
        if len(st_df) <= self.lookback + max_h:
            raise ValueError(
                f"Trạm '{chosen_station}' không đủ độ dài ({len(st_df)}) cho L={self.lookback}, H={max_h}."
            )

        if origin_idx is None:
            target_phys = self.inverse_transform_pm25(
                st_df[TARGET_COL].to_numpy(dtype=np.float64), clip_non_negative=False
            )
            valid_origins = np.arange(self.lookback, len(st_df) - max_h)
            peak_scores = np.array(
                [target_phys[idx : idx + 48].max() for idx in valid_origins]
            )
            order = np.argsort(peak_scores)
            origin_idx = int(valid_origins[order[int(0.98 * (len(valid_origins) - 1))]])
        else:
            if not (self.lookback <= origin_idx <= len(st_df) - max_h):
                raise IndexError(
                    f"`origin_idx={origin_idx}` phải nằm trong [{self.lookback}, {len(st_df) - max_h}]."
                )

        hist_len = max(12, min(int(history_plot_len), self.lookback))
        x_hist_z = (
            st_df[self.feature_cols]
            .iloc[origin_idx - self.lookback : origin_idx]
            .to_numpy(dtype=np.float32)
        )
        x_tensor = torch.from_numpy(x_hist_z[None, :, :]).to(self.device)

        hist_val = self.inverse_transform_pm25(
            x_hist_z[-hist_len:, 0], clip_non_negative=False
        )
        timestamps = (
            pd.to_datetime(st_df["datetime"]) if "datetime" in st_df.columns else None
        )

        fig, axes = plt.subplots(
            len(horizons),
            1,
            figsize=(15, 4.4 * len(horizons)),
            dpi=150,
            squeeze=False,
        )

        total_loaded = 0
        for row_idx, h in enumerate(horizons):
            ax = axes[row_idx, 0]
            true_z = (
                st_df[TARGET_COL]
                .iloc[origin_idx : origin_idx + h]
                .to_numpy(dtype=np.float64)
            )
            true_val = self.inverse_transform_pm25(true_z, clip_non_negative=False)

            x_hist = np.arange(-hist_len, 0)
            x_fut_bridge = np.arange(-1, h)
            true_bridge = np.concatenate([[hist_val[-1]], true_val])

            ax.plot(
                x_hist,
                hist_val,
                color="#475569",
                linewidth=1.8,
                label=f"Lịch sử ({hist_len}h)",
            )
            ax.plot(
                x_fut_bridge,
                true_bridge,
                color="#0f172a",
                linewidth=2.4,
                label="Thực tế (Ground Truth)",
                zorder=6,
            )

            for m_name in models:
                seed_preds: List[np.ndarray] = []
                for sd in seeds:
                    model = self._load_single_checkpoint(
                        model_name=m_name, horizon=h, seed=sd
                    )
                    if model is None:
                        continue
                    total_loaded += 1
                    pred_z = (
                        model(x_tensor).squeeze(-1).squeeze(0).detach().cpu().numpy()
                    )
                    pred_val = self.inverse_transform_pm25(
                        pred_z, clip_non_negative=(self.target_scale is not None)
                    )
                    seed_preds.append(pred_val)
                    del model

                if not seed_preds:
                    continue

                stacked = np.stack(seed_preds, axis=0)
                mean_pred = stacked.mean(axis=0)
                std_pred = stacked.std(axis=0)

                rmse = math.sqrt(float(np.mean((mean_pred - true_val) ** 2)))
                mae = float(np.mean(np.abs(mean_pred - true_val)))

                style = MODEL_STYLES.get(
                    m_name.lower(),
                    {"label": m_name.upper(), "color": None, "linestyle": "-"},
                )
                mean_bridge = np.concatenate([[hist_val[-1]], mean_pred])
                ax.plot(
                    x_fut_bridge,
                    mean_bridge,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=2.0,
                    alpha=0.95,
                    label=f"{style['label']} (n={len(seed_preds)} seeds | RMSE={rmse:.1f}, MAE={mae:.1f})",
                )
                if len(seed_preds) > 1:
                    low_bridge = np.concatenate(
                        [[hist_val[-1]], np.maximum(mean_pred - std_pred, 0.0)]
                    )
                    high_bridge = np.concatenate([[hist_val[-1]], mean_pred + std_pred])
                    ax.fill_between(
                        x_fut_bridge,
                        low_bridge,
                        high_bridge,
                        color=style["color"],
                        alpha=0.13,
                    )

            ax.axvline(x=-0.5, color="#dc2626", linestyle="--", linewidth=1.3)
            ax.axvspan(-0.5, h - 0.5, color="#f1f5f9", alpha=0.65, zorder=0)
            if self.target_scale is not None:
                ax.axhline(
                    y=150.0,
                    color="#ef4444",
                    linestyle=":",
                    linewidth=1.1,
                    alpha=0.7,
                )

            t_info = ""
            if timestamps is not None:
                t0 = timestamps.iloc[origin_idx]
                t_end = timestamps.iloc[origin_idx + h - 1]
                t_info = f" | {t0:%Y-%m-%d %H:%M} → {t_end:%Y-%m-%d %H:%M}"

            ax.set_title(
                f"Tầm dự báo H = {h}h — Trạm {chosen_station} ({self.mode}){t_info}",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_ylabel("PM2.5 (µg/m³)" if self.target_scale else "PM2.5 (Z-score)")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="upper left", fontsize=8.5, ncol=2, frameon=True)

        axes[-1, 0].set_xlabel("Bước thời gian tương đối so với mốc dự báo t0 (giờ)")
        plt.tight_layout()

        if total_loaded == 0:
            plt.close(fig)
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint nào cho mode='{self.mode}' trong {self.ckpt_dir}."
            )

        if output_path is None:
            output_path = Path(
                f"outputs/figures/all_models/grid_all_horizons_{chosen_station}_{self.mode}.png"
            )
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        print(
            f"[ĐÃ LƯU LƯỚI ĐA MÔ HÌNH] {output_path} (tổng {total_loaded} checkpoints)"
        )

        if show and os.environ.get("DISPLAY"):
            plt.show()
        plt.close(fig)
        return output_path

    def plot_global_benchmark_curves(
        self,
        mode: Optional[str] = None,
        output_path: Optional[Path] = None,
        show: bool = False,
    ) -> Path:
        """
        Đọc toàn bộ tệp JSON trong `outputs/reports` (`global_pretrain_contracts_*.json`
        và `before_vs_after_*.json`) để vẽ biểu đồ đường tổng hợp định lượng:
        - Panel 1: Test RMSE theo H ∈ {24, 48, 96, 192} (Mean ± Std qua 3 seeds)
        - Panel 2: Test MAE theo H ∈ {24, 48, 96, 192} (Mean ± Std qua 3 seeds)
        - Panel 3: Peak Capture Ratio trên 12 trạm (từ `before_vs_after_*.json`)
        """
        import matplotlib

        if not show or not os.environ.get("DISPLAY"):
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        target_mode = (mode or self.mode).lower()
        all_pretrain: List[Dict[str, Any]] = []
        all_peak: List[Dict[str, Any]] = []

        search_dirs = [self.results_dir, Path("outputs/ablation")]
        seen_files: set[Path] = set()
        for folder in search_dirs:
            if not folder.exists():
                continue
            for jf in sorted(folder.rglob("*.json")):
                resolved = jf.resolve()
                if resolved in seen_files:
                    continue
                seen_files.add(resolved)
                try:
                    payload = json.loads(jf.read_text(encoding="utf-8"))
                    p_rows, pk_rows = _extract_rows_from_report_json(
                        payload, source_filename=jf.name
                    )
                    all_pretrain.extend(p_rows)
                    all_peak.extend(pk_rows)
                except Exception:
                    continue

        dedup_pretrain: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
        for r in all_pretrain:
            if r["mode"] != target_mode:
                continue
            dedup_pretrain[(r["model_lower"], r["mode"], r["horizon"], r["seed"])] = r

        if not dedup_pretrain:
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu `global_pretrain_contracts` cho mode='{target_mode}' "
                f"trong '{self.results_dir}'."
            )

        df_res = pd.DataFrame(list(dedup_pretrain.values()))
        horizons_present = sorted(df_res["horizon"].unique().tolist())

        dedup_peak: Dict[Tuple[str, str, int, str], Dict[str, Any]] = {}
        for r in all_peak:
            if r["mode"] != target_mode:
                continue
            dedup_peak[(r["model_lower"], r["mode"], r["horizon"], r["station"])] = r
        df_peak = (
            pd.DataFrame(list(dedup_peak.values())) if dedup_peak else pd.DataFrame()
        )

        fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=150)

        for m_name in ALL_SUPPORTED_MODELS:
            sub = df_res[df_res["model_lower"] == m_name]
            if sub.empty:
                continue
            style = MODEL_STYLES.get(
                m_name,
                {
                    "label": m_name.upper(),
                    "color": None,
                    "linestyle": "-",
                    "marker": "o",
                },
            )
            grouped = (
                sub.groupby("horizon")
                .agg(
                    rmse_mean=("test_rmse", "mean"),
                    rmse_std=("test_rmse", "std"),
                    mae_mean=("test_mae", "mean"),
                    mae_std=("test_mae", "std"),
                )
                .reset_index()
            )

            # Panel 1: Test RMSE
            axes[0].errorbar(
                grouped["horizon"],
                grouped["rmse_mean"],
                yerr=grouped["rmse_std"].fillna(0.0),
                label=style["label"],
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style.get("marker", "o"),
                linewidth=2.0,
                capsize=3.5,
            )
            # Panel 2: Test MAE
            axes[1].errorbar(
                grouped["horizon"],
                grouped["mae_mean"],
                yerr=grouped["mae_std"].fillna(0.0),
                label=style["label"],
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style.get("marker", "o"),
                linewidth=2.0,
                capsize=3.5,
            )

        # Panel 3: Peak Capture Ratio qua 12 trạm (từ `before_vs_after_*.json`)
        has_peak_plot = False
        if not df_peak.empty:
            peak_horizons = sorted(df_peak["horizon"].unique().tolist())
            if len(peak_horizons) == 1:
                # Nếu mới có 1 tầm H (ví dụ H=24), vẽ biểu đồ cột so sánh giữa các mô hình
                h_single = peak_horizons[0]
                bar_labels: List[str] = []
                bar_means: List[float] = []
                bar_stds: List[float] = []
                bar_colors: List[Any] = []
                for m_name in ALL_SUPPORTED_MODELS:
                    sub_pk = df_peak[df_peak["model_lower"] == m_name]
                    if sub_pk.empty:
                        continue
                    style = MODEL_STYLES.get(
                        m_name, {"label": m_name.upper(), "color": None}
                    )
                    bar_labels.append(style["label"])
                    bar_means.append(float(sub_pk["peak_capture_ratio"].mean()))
                    bar_stds.append(float(sub_pk["peak_capture_ratio"].std(ddof=0)))
                    bar_colors.append(style["color"])

                if bar_labels:
                    has_peak_plot = True
                    x_pos = np.arange(len(bar_labels))
                    bars = axes[2].bar(
                        x_pos,
                        bar_means,
                        yerr=bar_stds,
                        color=bar_colors,
                        alpha=0.88,
                        capsize=4,
                        width=0.55,
                    )
                    axes[2].set_xticks(x_pos)
                    axes[2].set_xticklabels(bar_labels)
                    axes[2].set_ylim(0.0, 1.05)
                    axes[2].set_title(
                        f"Peak Capture Ratio trên 12 trạm (H={h_single}h, {target_mode})",
                        fontsize=11,
                        fontweight="bold",
                    )
                    axes[2].set_xlabel("Kiến trúc mô hình")
                    for bar, val in zip(bars, bar_means):
                        axes[2].text(
                            bar.get_x() + bar.get_width() / 2.0,
                            val + 0.03,
                            f"{val:.3f}",
                            ha="center",
                            va="bottom",
                            fontsize=9,
                            fontweight="bold",
                        )
            else:
                for m_name in ALL_SUPPORTED_MODELS:
                    sub_pk = df_peak[df_peak["model_lower"] == m_name]
                    if sub_pk.empty:
                        continue
                    has_peak_plot = True
                    style = MODEL_STYLES.get(
                        m_name,
                        {
                            "label": m_name.upper(),
                            "color": None,
                            "linestyle": "-",
                            "marker": "o",
                        },
                    )
                    pk_grp = (
                        sub_pk.groupby("horizon")
                        .agg(
                            pcr_mean=("peak_capture_ratio", "mean"),
                            pcr_std=("peak_capture_ratio", "std"),
                        )
                        .reset_index()
                    )
                    axes[2].errorbar(
                        pk_grp["horizon"],
                        pk_grp["pcr_mean"],
                        yerr=pk_grp["pcr_std"].fillna(0.0),
                        label=style["label"],
                        color=style["color"],
                        linestyle=style["linestyle"],
                        marker=style.get("marker", "o"),
                        linewidth=2.0,
                        capsize=3.5,
                    )
                axes[2].set_xticks(peak_horizons)
                axes[2].set_xlabel("Tầm dự báo H (giờ)")
                axes[2].set_title(
                    f"Peak Capture Ratio theo tầm dự báo ({target_mode})",
                    fontsize=11,
                    fontweight="bold",
                )
                axes[2].legend(fontsize=8.5, frameon=True)

        for idx, (title, ylabel) in enumerate(
            [
                (f"Test RMSE theo tầm dự báo ({target_mode})", "Test RMSE (Z-score)"),
                (f"Test MAE theo tầm dự báo ({target_mode})", "Test MAE (Z-score)"),
            ]
        ):
            axes[idx].set_title(title, fontsize=11, fontweight="bold")
            axes[idx].set_xlabel("Tầm dự báo H (giờ)")
            axes[idx].set_ylabel(ylabel)
            axes[idx].set_xticks(horizons_present)
            axes[idx].grid(True, linestyle="--", alpha=0.35)
            axes[idx].legend(fontsize=8.5, frameon=True)

        axes[2].set_ylabel("Tỷ lệ bắt đỉnh (Peak / True)")
        axes[2].grid(True, linestyle="--", alpha=0.35)
        if has_peak_plot:
            axes[2].axhline(
                y=1.0, color="#0f172a", linestyle=":", linewidth=1.2, alpha=0.7
            )
        else:
            axes[2].set_title(
                f"Peak Capture Ratio ({target_mode})", fontsize=11, fontweight="bold"
            )
            axes[2].text(
                0.5,
                0.5,
                "Chưa có báo cáo `before_vs_after_*.json`\ncho chế độ này",
                ha="center",
                va="center",
                transform=axes[2].transAxes,
                fontsize=10,
                color="#64748b",
            )

        plt.tight_layout()

        if output_path is None:
            output_path = Path(
                f"outputs/figures/all_models/benchmark_curves_{target_mode}.png"
            )
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        print(
            f"[ĐÃ LƯU BIỂU ĐỒ TỔNG HỢP] {output_path} "
            f"(tổng {len(df_res)} điểm thực nghiệm từ outputs/reports)"
        )

        if show and os.environ.get("DISPLAY"):
            plt.show()
        plt.close(fig)
        return output_path


def run_batch_all(
    data_dir: Path,
    ckpt_dir: Path,
    results_dir: Path,
    config_path: Path,
    station: Optional[str],
    split: str,
) -> None:
    """Tự động quét mọi chế độ (`multivariate`, `univariate`) và xuất toàn bộ biểu đồ."""
    for mode in ALL_MODES:
        print(f"\n>>> ĐANG XỬ LÝ CHẾ ĐỘ: {mode.upper()} <<<")
        viz = AllModelsVisualizer(
            data_dir=data_dir,
            ckpt_dir=ckpt_dir,
            results_dir=results_dir,
            config_path=config_path,
            mode=mode,
        )
        try:
            viz.plot_multi_horizon_ensemble_grid(station=station, split=split)
        except FileNotFoundError as exc:
            print(f"[BỎ QUA GRID {mode}] {exc}")

        try:
            viz.plot_global_benchmark_curves(mode=mode)
        except FileNotFoundError as exc:
            print(f"[BỎ QUA CURVES {mode}] {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trực quan hóa toàn bộ mô hình (5 kiến trúc × 4 tầm H × 3 seeds × 2 modes)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/preprocess"))
    parser.add_argument(
        "--ckpt-dir", type=Path, default=Path("outputs/checkpoints/global")
    )
    parser.add_argument("--results-dir", type=Path, default=Path("outputs/reports"))
    parser.add_argument(
        "--action",
        type=str,
        default="grid",
        choices=["grid", "curves", "batch"],
        help=(
            "'grid': vẽ lưới 4 tầng H24..H192 gộp 3 seeds; "
            "'curves': vẽ biểu đồ đường cong RMSE/MAE/Peak từ JSON; "
            "'batch': xuất tự động tất cả."
        ),
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="multivariate",
        choices=list(ALL_MODES),
    )
    parser.add_argument("--station", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=list(ALL_SPLITS))
    parser.add_argument("--origin-idx", type=int, default=None)
    parser.add_argument("--history-plot-len", type=int, default=72)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--show", action="store_true")
    apply_yaml_config(parser, ["paths", "data"])
    args = parser.parse_args()
    args.data_dir = Path(args.data_dir)
    args.ckpt_dir = Path(args.ckpt_dir)
    args.results_dir = Path(args.results_dir)
    args.config = Path(args.config)
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.action == "batch":
        run_batch_all(
            data_dir=args.data_dir,
            ckpt_dir=args.ckpt_dir,
            results_dir=args.results_dir,
            config_path=args.config,
            station=args.station,
            split=args.split,
        )
    else:
        viz = AllModelsVisualizer(
            data_dir=args.data_dir,
            ckpt_dir=args.ckpt_dir,
            results_dir=args.results_dir,
            config_path=args.config,
            mode=args.mode,
        )
        if args.action == "grid":
            viz.plot_multi_horizon_ensemble_grid(
                station=args.station,
                split=args.split,
                origin_idx=args.origin_idx,
                history_plot_len=args.history_plot_len,
                output_path=args.output,
                show=args.show,
            )
        elif args.action == "curves":
            viz.plot_global_benchmark_curves(
                mode=args.mode,
                output_path=args.output,
                show=args.show,
            )

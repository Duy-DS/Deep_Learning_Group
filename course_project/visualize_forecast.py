"""
Công cụ trực quan hóa biểu đồ đường (Line Chart) so sánh hành vi dự báo của 4 mô hình
(LSTM, DLinear, Informer, PatchTST) từ các checkpoint Global Pre-trained (ví dụ: H=24, seed=42).

Chức năng chính:
- Nạp trọng số từ `outputs/checkpoints/global/{model}_{mode}_H{horizon}_seed{seed}_pretrained.pt`.
- Tự động lọc đúng tệp dữ liệu phân vùng WP01 có chứa cột mục tiêu `pm2.5` (tránh nạp nhầm
  tệp thống kê/metadata) và chuẩn hóa tên cột hoa/thường.
- Tái tạo đúng kiến trúc & cấu hình từ metadata checkpoint / `configs/default.yaml`.
- Giải chuẩn hóa ngược từ không gian Z-score về nồng độ thực tế (µg/m³).
- Vẽ biểu đồ đường nối mượt lịch sử quá khứ (L=96h) với đường dự báo (H=24h) trên
  cả kịch bản đỉnh ô nhiễm (Smog Spike) và diễn biến tiêu chuẩn, kèm chỉ số RMSE/MAE.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from fine_tune import extract_state_dict
from src.data_pipeline.dataset import make_sliding_windows
from src.data_pipeline.preprocess import TARGET_COL, scale_splits
from training_loop import (
    ALL_SPLITS,
    ALL_SUPPORTED_MODELS,
    CANONICAL_MULTIVARIATE_COLS,
    DEFAULT_MODELS,
    apply_yaml_config,
    build_model,
    get_feature_columns,
    load_model_configs,
)

MODEL_STYLES: Dict[str, Dict[str, Any]] = {
    "lstm": {
        "label": "LSTM",
        "color": "#2563eb",
        "linestyle": "--",
        "marker": "o",
        "markersize": 3.5,
    },
    "dlinear": {
        "label": "DLinear",
        "color": "#d97706",
        "linestyle": "-.",
        "marker": "s",
        "markersize": 3.5,
    },
    "informer": {
        "label": "Informer",
        "color": "#9333ea",
        "linestyle": ":",
        "marker": "^",
        "markersize": 4.0,
    },
    "patchtst": {
        "label": "PatchTST",
        "color": "#059669",
        "linestyle": "-",
        "marker": "D",
        "markersize": 3.5,
    },
    "informer_full": {
        "label": "Informer (Full)",
        "color": "#db2777",
        "linestyle": "--",
        "marker": "v",
        "markersize": 3.5,
    },
}


def _normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa tên cột đặc trưng và cột định danh về chữ thường để khớp hợp đồng WP01/WP03."""
    known_lower = set(CANONICAL_MULTIVARIATE_COLS) | {
        TARGET_COL.lower(),
        "station",
        "datetime",
        "year",
        "month",
        "day",
        "hour",
        "wd",
        "cbwd",
    }
    rename_map: Dict[str, str] = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if low in known_lower or low.startswith(("wd_", "cbwd_")):
            if col != low:
                rename_map[col] = low
    return df.rename(columns=rename_map) if rename_map else df


def load_valid_wp01_splits(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """
    Tìm và nạp đúng 4 tệp phân vùng (`train`, `train_dev`, `dev`, `test`) có chứa cột mục tiêu `pm2.5`,
    tự động bỏ qua các tệp phụ trợ (thống kê, log, metadata) trùng hậu tố `*_train.csv`.
    """
    base_dir = Path(data_dir)
    if not base_dir.exists():
        raise FileNotFoundError(f"Thư mục dữ liệu không tồn tại: {base_dir}")

    split_patterns = {
        "train": ["train.csv", "*_train.csv", "train_*.csv"],
        "train_dev": ["train_dev.csv", "*_train_dev.csv", "train_dev_*.csv"],
        "dev": ["dev.csv", "val.csv", "*_dev.csv", "*_val.csv"],
        "test": ["test.csv", "*_test.csv", "test_*.csv"],
    }

    splits: Dict[str, pd.DataFrame] = {}
    for split_name in ALL_SPLITS:
        seen_paths: set[Path] = set()
        ordered_candidates: List[Path] = []
        for pat in split_patterns[split_name]:
            for cand in sorted(base_dir.glob(pat)):
                if split_name == "train" and "train_dev" in cand.name:
                    continue
                if cand not in seen_paths:
                    seen_paths.add(cand)
                    ordered_candidates.append(cand)

        matched_df: Optional[pd.DataFrame] = None
        for cand in ordered_candidates:
            df_cand = _normalize_dataframe_columns(pd.read_csv(cand))
            if not df_cand.empty and TARGET_COL in df_cand.columns:
                matched_df = df_cand
                break

        if matched_df is None:
            all_csvs = sorted(p.name for p in base_dir.glob("*.csv"))
            sample_cols = ""
            if ordered_candidates:
                first_df = pd.read_csv(ordered_candidates[0], nrows=2)
                sample_cols = f" Tệp '{ordered_candidates[0].name}' chỉ có các cột: {list(first_df.columns)}."
            raise KeyError(
                f"Không tìm thấy tệp dữ liệu hợp lệ chứa cột '{TARGET_COL}' cho tập '{split_name}' "
                f"trong '{base_dir}'. Các tệp CSV hiện có: {all_csvs}.{sample_cols}"
            )

        splits[split_name] = matched_df
    return splits


class ForecastLineVisualizer:
    """
    Lớp nạp checkpoint đa mô hình và vẽ biểu đồ đường đối chứng chuỗi thời gian PM2.5.
    """

    def __init__(
        self,
        data_dir: Path = Path("data/preprocess"),
        ckpt_dir: Path = Path("outputs/checkpoints/global"),
        config_path: Path = Path("configs/default.yaml"),
        mode: str = "multivariate",
        lookback: int = 96,
        horizon: int = 24,
        seed: Optional[int] = 42,
        device: Optional[torch.device] = None,
    ) -> None:
        """
        Khởi tạo bộ trực quan hóa dự báo.

        Tham số:
            data_dir (Path): Thư mục dữ liệu đã chia 4 tập từ WP01.
            ckpt_dir (Path): Thư mục chứa checkpoint Global Pre-trained của WP03.
            config_path (Path): Đường dẫn tệp cấu hình YAML chuẩn.
            mode (str): Chế độ đặc trưng ('multivariate' hoặc 'univariate').
            lookback (int): Độ dài cửa sổ lịch sử L (mặc định 96 giờ).
            horizon (int): Tầm dự báo H (mặc định 24 giờ).
            seed (Optional[int]): Hạt giống cần lấy checkpoint (ví dụ 42; None = lấy bản tốt nhất).
            device (Optional[torch.device]): Thiết bị suy luận ('cuda' hoặc 'cpu').
        """
        self.data_dir = Path(data_dir)
        self.ckpt_dir = Path(ckpt_dir)
        self.mode = mode
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.seed = seed
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model_configs = load_model_configs(config_path)

        scaler_path = self.ckpt_dir / f"scaler_12stations_{self.mode}.joblib"
        self.scaled_splits, self.scaler, self.feature_cols = self._prepare_splits(
            scaler_path=scaler_path
        )
        self.in_features = len(self.feature_cols)

        has_scaler_stats = (
            hasattr(self.scaler, "mean_")
            and hasattr(self.scaler, "scale_")
            and len(self.scaler.mean_) > 0
            and float(self.scaler.scale_[0]) > 0
        )
        self.target_mean: Optional[float] = (
            float(self.scaler.mean_[0]) if has_scaler_stats else None
        )
        self.target_scale: Optional[float] = (
            float(self.scaler.scale_[0]) if has_scaler_stats else None
        )

    def _prepare_splits(
        self, scaler_path: Path
    ) -> Tuple[Dict[str, pd.DataFrame], StandardScaler, List[str]]:
        """Nạp 4 tập từ WP01, khôi phục scaler chuẩn và đảm bảo không chuẩn hóa 2 lần."""
        splits = load_valid_wp01_splits(self.data_dir)
        feature_cols = get_feature_columns(
            splits["train"], mode=self.mode, target_col=TARGET_COL
        )

        train_target = splits["train"][TARGET_COL].to_numpy(dtype=np.float64)
        already_scaled = (abs(float(np.nanmean(train_target))) < 0.05) and (
            0.95 < float(np.nanstd(train_target)) < 1.05
        )
        wp01_scalers = sorted(self.data_dir.glob("*scaler*.joblib")) + sorted(
            self.data_dir.glob("*scaler*.pkl")
        )

        if already_scaled:
            if scaler_path.exists():
                scaler: StandardScaler = joblib.load(scaler_path)
            elif wp01_scalers:
                scaler = joblib.load(wp01_scalers[0])
            else:
                scaler = StandardScaler()
            return splits, scaler, feature_cols

        if scaler_path.exists():
            scaler = joblib.load(scaler_path)
            if (
                hasattr(scaler, "feature_names_in_")
                and list(scaler.feature_names_in_) != feature_cols
            ):
                scaled_splits, scaler = scale_splits(
                    splits, feature_cols=feature_cols, scaler_path=scaler_path
                )
            else:
                scaled_splits = {}
                for split_name in ALL_SPLITS:
                    part = splits[split_name].copy()
                    part[feature_cols] = scaler.transform(part[feature_cols])
                    scaled_splits[split_name] = part
        else:
            scaled_splits, scaler = scale_splits(
                splits, feature_cols=feature_cols, scaler_path=scaler_path
            )

        return scaled_splits, scaler, feature_cols

    def _resolve_checkpoint_path(self, model_name: str) -> Path:
        """Xác định đường dẫn tệp checkpoint theo `(model_name, mode, horizon, seed)`."""
        if self.seed is not None:
            candidate = (
                self.ckpt_dir
                / f"{model_name}_{self.mode}_H{self.horizon}_seed{self.seed}_pretrained.pt"
            )
            if candidate.exists():
                return candidate
        return self.ckpt_dir / f"{model_name}_{self.mode}_H{self.horizon}_pretrained.pt"

    def load_models(self, models: Sequence[str]) -> Dict[str, nn.Module]:
        """
        Nạp danh sách các mô hình đã huấn luyện và chuyển sang chế độ `.eval()`.

        Tham số:
            models (Sequence[str]): Danh sách tên mô hình cần nạp.

        Trả về:
            Dict[str, nn.Module]: Từ điển `{model_name: model}` đã sẵn sàng suy luận.
        """
        loaded: Dict[str, nn.Module] = {}
        for model_name in models:
            ckpt_path = self._resolve_checkpoint_path(model_name)
            if not ckpt_path.exists():
                print(f"[CẢNH BÁO] Bỏ qua '{model_name}': không tìm thấy {ckpt_path}")
                continue

            state_dict, ckpt_meta, use_wrappers, use_residual_anchor = (
                extract_state_dict(ckpt_path, self.device)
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
                k.startswith(("backbone.", "model.backbone."))
                for k in state_dict.keys()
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
                horizon=self.horizon,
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
            loaded[model_name] = model
            print(
                f"[ĐÃ NẠP] {model_name.upper():<10} <- {ckpt_path.name} "
                f"(best_epoch={ckpt_meta.get('best_epoch', 'N/A')})"
            )

        if not loaded:
            raise FileNotFoundError(
                f"Không nạp được checkpoint nào trong {self.ckpt_dir}. "
                "Hãy chạy `training_loop.py` trước khi trực quan hóa."
            )
        return loaded

    def inverse_transform_pm25(
        self, arr: np.ndarray, clip_non_negative: bool = False
    ) -> np.ndarray:
        """Chuyển đổi chuỗi PM2.5 từ Z-score về đơn vị thực tế µg/m³ (nếu có scaler)."""
        if self.target_mean is None or self.target_scale is None:
            return arr.astype(np.float64)
        restored = arr.astype(np.float64) * self.target_scale + self.target_mean
        return np.maximum(restored, 0.0) if clip_non_negative else restored

    def prepare_station_windows(
        self, station: Optional[str] = None, split: str = "test"
    ) -> Tuple[str, np.ndarray, np.ndarray, Optional[pd.Series]]:
        """
        Tạo toàn bộ cửa sổ trượt `(X, y)` và mốc thời gian tương ứng cho 1 trạm cụ thể.
        """
        if split not in self.scaled_splits:
            raise ValueError(
                f"Tập dữ liệu '{split}' không hợp lệ. Chọn từ {ALL_SPLITS}."
            )

        df_split = self.scaled_splits[split]
        if "station" in df_split.columns:
            available = sorted(df_split["station"].dropna().unique().tolist())
            if station is None:
                chosen_station = (
                    "Aotizhongxin" if "Aotizhongxin" in available else available[0]
                )
            else:
                chosen_station = station
            st_df = df_split[df_split["station"] == chosen_station].reset_index(
                drop=True
            )
            if st_df.empty:
                raise ValueError(
                    f"Không tìm thấy trạm '{chosen_station}'. Các trạm hợp lệ: {available}"
                )
        else:
            chosen_station = station or "ALL_STATIONS"
            st_df = df_split.reset_index(drop=True)

        X, y = make_sliding_windows(
            st_df,
            feature_cols=self.feature_cols,
            target_col=TARGET_COL,
            lookback=self.lookback,
            horizon=self.horizon,
            stride=1,
        )
        if len(X) == 0:
            raise ValueError(
                f"Trạm '{chosen_station}' không đủ dữ liệu tạo cửa sổ (L={self.lookback}, H={self.horizon})."
            )

        timestamps = (
            pd.to_datetime(st_df["datetime"]) if "datetime" in st_df.columns else None
        )
        return chosen_station, X, y, timestamps

    def _select_windows(
        self, y_physical: np.ndarray, window_idx: Optional[int]
    ) -> List[Tuple[int, str]]:
        """
        Chọn chỉ số cửa sổ cần vẽ:
        - Nếu truyền `window_idx`: vẽ đúng cửa sổ đó.
        - Nếu để trống (`None`): tự động chọn 2 kịch bản tiêu biểu (Đỉnh Smog P98 & Trung vị P50).
        """
        num_windows = len(y_physical)
        if window_idx is not None:
            if not (0 <= window_idx < num_windows):
                raise IndexError(
                    f"`window_idx={window_idx}` nằm ngoài phạm vi [0, {num_windows - 1}]."
                )
            return [(window_idx, f"Cửa sổ tùy chọn #{window_idx}")]

        peak_per_win = y_physical.max(axis=1)
        order = np.argsort(peak_per_win)
        spike_idx = int(order[int(0.98 * (num_windows - 1))])
        median_idx = int(order[int(0.50 * (num_windows - 1))])
        return [
            (
                spike_idx,
                f"Kịch bản A: Đợt ô nhiễm đỉnh (Smog Spike — Window #{spike_idx})",
            ),
            (
                median_idx,
                f"Kịch bản B: Diễn biến tiêu chuẩn (Trung vị — Window #{median_idx})",
            ),
        ]

    @torch.no_grad()
    def plot_comparison(
        self,
        models: Sequence[str] = DEFAULT_MODELS,
        station: Optional[str] = None,
        split: str = "test",
        window_idx: Optional[int] = None,
        history_plot_len: int = 72,
        output_path: Optional[Path] = None,
        show: bool = False,
    ) -> Path:
        """
        Chạy suy luận các mô hình và xuất biểu đồ đường so sánh trực quan.

        Tham số:
            models (Sequence[str]): Danh sách mô hình cần vẽ.
            station (Optional[str]): Tên trạm quan trắc cần kiểm tra (None = tự chọn Aotizhongxin).
            split (str): Phân vùng dữ liệu ('train', 'train_dev', 'dev', 'test').
            window_idx (Optional[int]): Chỉ số cửa sổ cụ thể (None = tự chọn 2 kịch bản).
            history_plot_len (int): Số giờ quá khứ hiển thị trước mốc dự báo (<= lookback).
            output_path (Optional[Path]): Đường dẫn lưu ảnh PNG đầu ra.
            show (bool): Hiển thị cửa sổ tương tác matplotlib nếu có màn hình.

        Trả về:
            Path: Đường dẫn tệp ảnh biểu đồ đã lưu.
        """
        import matplotlib

        if not show or not os.environ.get("DISPLAY"):
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        loaded_models = self.load_models(models)
        chosen_station, X, y, timestamps = self.prepare_station_windows(
            station=station, split=split
        )

        y_physical = self.inverse_transform_pm25(y, clip_non_negative=False)
        selected_scenarios = self._select_windows(y_physical, window_idx=window_idx)

        hist_len = max(12, min(int(history_plot_len), self.lookback))
        unit_label = (
            "Nồng độ PM2.5 (µg/m³)"
            if self.target_scale is not None
            else "PM2.5 (Z-score)"
        )

        n_rows = len(selected_scenarios)
        fig, axes = plt.subplots(
            n_rows,
            1,
            figsize=(14, 5.2 * n_rows),
            dpi=150,
            squeeze=False,
        )

        print("\n" + "=" * 84)
        print(
            f"KẾT QUẢ DỰ BÁO TRÊN TRẠM '{chosen_station}' ({split.upper()}) | "
            f"L={self.lookback}, H={self.horizon}, Seed={self.seed}"
        )
        print("=" * 84)

        for row_idx, (w_idx, scenario_title) in enumerate(selected_scenarios):
            ax = axes[row_idx, 0]

            hist_z = X[w_idx, -hist_len:, 0]
            true_z = y[w_idx, :]

            hist_val = self.inverse_transform_pm25(hist_z, clip_non_negative=False)
            true_val = self.inverse_transform_pm25(true_z, clip_non_negative=False)

            x_hist = np.arange(-hist_len, 0)
            x_fut_bridge = np.arange(-1, self.horizon)
            true_bridge = np.concatenate([[hist_val[-1]], true_val])

            ax.plot(
                x_hist,
                hist_val,
                color="#475569",
                linewidth=2.0,
                label=f"Lịch sử quan trắc ({hist_len}h gần nhất)",
            )
            ax.plot(
                x_fut_bridge,
                true_bridge,
                color="#0f172a",
                linewidth=2.6,
                marker="o",
                markersize=3.8,
                label="Thực tế (Ground Truth)",
                zorder=5,
            )

            x_tensor = torch.from_numpy(X[w_idx : w_idx + 1]).to(self.device)
            print(f"\n[{scenario_title}]")

            for m_name, model in loaded_models.items():
                pred_z = model(x_tensor).squeeze(-1).squeeze(0).detach().cpu().numpy()
                pred_val = self.inverse_transform_pm25(
                    pred_z, clip_non_negative=(self.target_scale is not None)
                )

                rmse = math.sqrt(float(np.mean((pred_val - true_val) ** 2)))
                mae = float(np.mean(np.abs(pred_val - true_val)))
                print(f"  - {m_name:<12}: RMSE = {rmse:7.2f} | MAE = {mae:7.2f}")

                style = MODEL_STYLES.get(
                    m_name.lower(),
                    {
                        "label": m_name.upper(),
                        "color": None,
                        "linestyle": "-",
                        "marker": ".",
                    },
                )
                pred_bridge = np.concatenate([[hist_val[-1]], pred_val])
                ax.plot(
                    x_fut_bridge,
                    pred_bridge,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    markersize=style["markersize"],
                    linewidth=2.0,
                    alpha=0.92,
                    label=f"{style['label']} (RMSE={rmse:.1f}, MAE={mae:.1f})",
                )

            ax.axvline(
                x=-0.5,
                color="#dc2626",
                linestyle="--",
                linewidth=1.4,
                alpha=0.85,
            )
            ax.axvspan(-0.5, self.horizon - 0.5, color="#f1f5f9", alpha=0.65, zorder=0)

            if self.target_scale is not None:
                ax.axhline(
                    y=150.0,
                    color="#ef4444",
                    linestyle=":",
                    linewidth=1.2,
                    alpha=0.75,
                    label="Ngưỡng Smog Spike (150 µg/m³)",
                )

            time_subtitle = ""
            if timestamps is not None:
                t_start = timestamps.iloc[w_idx + self.lookback - hist_len]
                t_fcst = timestamps.iloc[w_idx + self.lookback]
                t_end = timestamps.iloc[w_idx + self.lookback + self.horizon - 1]
                time_subtitle = (
                    f"\nThời gian: {t_start:%Y-%m-%d %H:%M} → "
                    f"[Dự báo từ {t_fcst:%Y-%m-%d %H:%M} đến {t_end:%Y-%m-%d %H:%M}]"
                )

            ax.set_title(
                f"{scenario_title} — Trạm {chosen_station} (H={self.horizon}h, Seed={self.seed}){time_subtitle}",
                fontsize=11.5,
                fontweight="bold",
                pad=10,
            )
            ax.set_ylabel(unit_label, fontsize=10.5)
            ax.set_xlabel(
                "Bước thời gian tương đối so với thời điểm dự báo (giờ)", fontsize=10
            )
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="upper left", frameon=True, fontsize=9.0, ncol=2)

        plt.tight_layout()

        if output_path is None:
            seed_tag = f"seed{self.seed}" if self.seed is not None else "best"
            output_path = Path(
                f"outputs/figures/forecast_lines_{chosen_station}_{self.mode}_H{self.horizon}_{seed_tag}.png"
            )
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        print(f"\n[ĐÃ LƯU BIỂU ĐỒ] {output_path}")

        if show and os.environ.get("DISPLAY"):
            plt.show()
        plt.close(fig)
        return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vẽ biểu đồ đường so sánh 4 mô hình dự báo PM2.5 (mặc định H=24, seed=42)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/preprocess"))
    parser.add_argument(
        "--ckpt-dir", type=Path, default=Path("outputs/checkpoints/global")
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=ALL_SUPPORTED_MODELS,
        help="Danh sách mô hình cần vẽ (mặc định: lstm dlinear informer patchtst).",
    )
    parser.add_argument(
        "--station",
        type=str,
        default=None,
        help="Tên trạm quan trắc trong 12 trạm Bắc Kinh (bỏ trống = tự chọn Aotizhongxin).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=list(ALL_SPLITS),
        help="Tập dữ liệu đánh giá (mặc định: test).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="multivariate",
        choices=["multivariate", "univariate"],
    )
    parser.add_argument("--lookback", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=24, choices=[24, 48, 96, 192])
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed của checkpoint cần nạp (mặc định: 42).",
    )
    parser.add_argument(
        "--window-idx",
        type=int,
        default=None,
        help="Chỉ số cửa sổ cụ thể trong tập split (bỏ trống = tự chọn 2 kịch bản Đỉnh & Trung vị).",
    )
    parser.add_argument(
        "--history-plot-len",
        type=int,
        default=72,
        help="Số giờ quá khứ hiển thị trên biểu đồ (mặc định: 72h).",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Đường dẫn ảnh PNG xuất ra."
    )
    parser.add_argument("--show", action="store_true", help="Mở cửa sổ xem trực tiếp.")
    apply_yaml_config(parser, ["paths", "data"])
    args = parser.parse_args()
    args.data_dir = Path(args.data_dir)
    args.ckpt_dir = Path(args.ckpt_dir)
    args.config = Path(args.config)
    return args


if __name__ == "__main__":
    args = parse_args()
    visualizer = ForecastLineVisualizer(
        data_dir=args.data_dir,
        ckpt_dir=args.ckpt_dir,
        config_path=args.config,
        mode=args.mode,
        lookback=args.lookback,
        horizon=args.horizon,
        seed=args.seed,
    )
    visualizer.plot_comparison(
        models=args.models,
        station=args.station,
        split=args.split,
        window_idx=args.window_idx,
        history_plot_len=args.history_plot_len,
        output_path=args.output,
        show=args.show,
    )

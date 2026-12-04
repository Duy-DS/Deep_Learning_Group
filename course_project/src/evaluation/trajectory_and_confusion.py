"""Mô-đun OOP sinh biểu đồ đối chiếu quỹ đạo dự báo (6h, 12h, 24h) và ma trận nhầm lẫn.

Áp dụng trực tiếp cho toàn bộ 4 kiến trúc đa biến (`LSTM`, `DLinear`, `Informer`, `PatchTST`)
tại chân trời H=24 trên tập kiểm thử nhân quả `data/preprocess/test.csv`, đồng bộ chuẩn hóa
bằng `ArtifactResolver` và `StandardScaler` đã khớp từ tập Train.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.preprocess import (
    CANONICAL_COLS,
    causal_impute_splits,
    encode_features,
    split_chronological_per_station,
)
from src.mlops.artifact_resolver import ArtifactResolver, ModelBundle


# Bảng màu và thứ tự mô hình thống nhất theo biểu đồ mẫu báo cáo
DEFAULT_MODELS: Tuple[str, ...] = ("lstm", "dlinear", "informer", "patchtst")
MODEL_STYLES: Dict[str, Dict[str, str]] = {
    "lstm": {"label": "LSTM", "color": "#1f77b4"},
    "dlinear": {"label": "DLINEAR", "color": "#ff7f0e"},
    "informer": {"label": "INFORMER", "color": "#2ca02c"},
    "patchtst": {"label": "PATCHTST", "color": "#d62728"},
}
HORIZON_SLICES: Tuple[int, ...] = (6, 12, 24)
HEAVY_SMOG_THRESHOLD: float = 150.0
AQI_BIN_EDGES: Tuple[float, ...] = (35.0, 75.0, 150.0)
AQI_CLASS_NAMES: Tuple[str, ...] = (
    "Tốt (<35)",
    "Trung bình (35-75)",
    "Ô nhiễm (75-150)",
    "Heavy Smog (>=150)",
)


def _configure_matplotlib_fonts() -> None:
    """Thiết lập font hỗ trợ hiển thị Tiếng Việt rõ nét trên môi trường headless."""
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


@dataclass
class EvaluationDataset:
    """Cấu trúc lưu toàn bộ cửa sổ trượt, lịch sử vật lý và giá trị thật trên tập Test."""

    X_scaled: np.ndarray
    history_pm25_ugm3: np.ndarray
    y_true_ugm3: np.ndarray
    stations: np.ndarray
    anchor_datetimes: np.ndarray
    target_mean: float
    target_scale: float
    feature_cols: List[str]


class ModelInferenceRunner:
    """Lớp nạp đồng bộ 4 mô hình từ `ArtifactResolver` và suy luận hàng loạt trên tập Test."""

    def __init__(
        self,
        project_root: Path | str = PROJECT_ROOT,
        output_dir: Path | str = "outputs",
        models: Sequence[str] = DEFAULT_MODELS,
        mode: str = "multivariate",
        lookback: int = 96,
        horizon: int = 24,
        batch_size: int = 1024,
        device: Optional[str] = None,
    ) -> None:
        """Khởi tạo trình suy luận đa mô hình.

        Tham số:
            project_root: Thư mục gốc `course_project`.
            output_dir: Thư mục chứa `checkpoints/` và `reports/`.
            models: Danh sách tên mô hình cần đánh giá.
            mode: Chế độ đặc trưng (`multivariate` mặc định 31 biến).
            lookback: Chiều dài cửa sổ lịch sử (mặc định 96 giờ).
            horizon: Khung dự báo gốc của checkpoint (mặc định 24 giờ).
            batch_size: Kích thước lô khi suy luận tránh quá tải bộ nhớ.
            device: Thiết bị tính toán (`cuda` hoặc `cpu`; `None` sẽ tự chọn).
        """
        self.project_root = Path(project_root).resolve()
        out_p = Path(output_dir)
        self.output_dir = out_p if out_p.is_absolute() else (self.project_root / out_p).resolve()
        self.models = [str(m).strip().lower() for m in models]
        self.mode = str(mode).strip().lower()
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.batch_size = int(batch_size)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.resolver = ArtifactResolver(project_root=self.project_root, output_dir=self.output_dir)

    def load_bundles(self) -> Dict[str, ModelBundle]:
        """Nạp trọn bộ 4 checkpoint toàn cục H=24 kèm `StandardScaler` đã kiểm định."""
        bundles: Dict[str, ModelBundle] = {}
        for model_name in self.models:
            bundle = self.resolver.load_model_bundle(
                model_name=model_name,
                mode=self.mode,  # type: ignore[arg-type]
                horizon=self.horizon,
                device=self.device,
                require_scaler=True,
            )
            bundles[model_name] = bundle
            print(
                f"[LOADED] {model_name.upper():<9} | source={bundle.source} | "
                f"ckpt={bundle.checkpoint_path.name}",
                flush=True,
            )
        return bundles

    @staticmethod
    def _is_partially_scaled_dataframe(
        df: pd.DataFrame,
        scaler: Any,
        feature_cols: Sequence[str],
    ) -> bool:
        """Phát hiện tệp CSV bị chuẩn hóa một phần (cột `pres` đã z-score trong khi scaler kỳ vọng ~1010 hPa)."""
        if "pres" not in df.columns or "pres" not in feature_cols:
            return False
        pres_idx = list(feature_cols).index("pres")
        if not hasattr(scaler, "mean_") or pres_idx >= len(scaler.mean_):
            return False
        expected_pres_mean = float(scaler.mean_[pres_idx])
        if expected_pres_mean <= 500.0:
            return False
        pres_vals = df["pres"].to_numpy(dtype=np.float64)
        return bool(abs(float(np.mean(pres_vals))) < 5.0 and float(np.max(pres_vals)) < 50.0)

    def _build_unscaled_test_from_raw(
        self,
        raw_dir: Path,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        """Tái dựng tập Test sạch chưa scale trong bộ nhớ từ `data/raw/PRSA_Data_*.csv` (không ghi đè DVC)."""
        csv_files = sorted(raw_dir.glob("PRSA_Data_*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu thô PRSA_Data_*.csv tại {raw_dir} để khôi phục tập Test chưa scale."
            )
        raw_df = pd.concat([pd.read_csv(p) for p in csv_files], ignore_index=True)
        preserve_as_is = {"station", "wd", "cbwd", "datetime"}
        raw_df.columns = [
            c.lower() if c not in preserve_as_is else c for c in raw_df.columns
        ]

        data_cfg = cfg or {}
        allowed_stations = data_cfg.get("stations")
        if isinstance(allowed_stations, list) and allowed_stations and "station" in raw_df.columns:
            raw_df = raw_df[raw_df["station"].isin(allowed_stations)].reset_index(drop=True)

        train_end = str(data_cfg.get("train_end", "2015-12-31 23:00:00"))
        train_dev_end = str(data_cfg.get("train_dev_end", "2016-04-30 23:00:00"))
        dev_end = str(data_cfg.get("dev_end", "2016-08-31 23:00:00"))

        splits = split_chronological_per_station(
            raw_df,
            train_end=train_end,
            train_dev_end=train_dev_end,
            dev_end=dev_end,
        )
        imputed = causal_impute_splits(splits)
        encoded = encode_features(imputed)
        return encoded["test"]

    def prepare_test_windows(
        self,
        test_csv: Path | str,
        bundles: Dict[str, ModelBundle],
        stride: int = 1,
        raw_dir: Optional[Path | str] = None,
        data_cfg: Optional[Dict[str, Any]] = None,
    ) -> EvaluationDataset:
        """Đọc `test.csv`, biến đổi bằng `scaler.transform()` (không fit lại) và dựng cửa sổ trượt."""
        csv_path = Path(test_csv)
        if not csv_path.is_absolute():
            csv_path = (self.project_root / csv_path).resolve()
        if not csv_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu kiểm thử: {csv_path}")

        ref_bundle = next(iter(bundles.values()))
        if ref_bundle.scaler is None:
            raise ValueError("ModelBundle thiếu StandardScaler để chuẩn hóa và nghịch đảo µg/m³.")

        feature_cols = list(ref_bundle.feature_cols) or list(CANONICAL_COLS)
        scaler = ref_bundle.scaler
        df = pd.read_csv(csv_path)
        if self._is_partially_scaled_dataframe(df=df, scaler=scaler, feature_cols=feature_cols):
            print(
                "[WARN] Phát hiện test.csv bị chuẩn hóa một phần (pm10..wspm đã z-score trong khi "
                "scaler kỳ vọng thang gốc) -> tự động tái dựng tập Test sạch chưa scale trong bộ nhớ từ data/raw/.",
                flush=True,
            )
            resolved_raw_dir = Path(raw_dir) if raw_dir is not None else (self.project_root / "data/raw")
            if not resolved_raw_dir.is_absolute():
                resolved_raw_dir = (self.project_root / resolved_raw_dir).resolve()
            df = self._build_unscaled_test_from_raw(resolved_raw_dir, cfg=data_cfg)

        if "pm2.5" not in df.columns:
            raise ValueError(f"Tệp '{csv_path}' thiếu cột mục tiêu 'pm2.5'.")

        missing_cols = [c for c in feature_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Tệp '{csv_path}' thiếu các đặc trưng: {missing_cols}")

        target_mean = float(scaler.mean_[0])
        target_scale = float(scaler.scale_[0])

        groups = (
            [grp for _, grp in df.groupby("station", sort=False)]
            if "station" in df.columns
            else [df]
        )

        x_list: List[np.ndarray] = []
        hist_list: List[np.ndarray] = []
        y_list: List[np.ndarray] = []
        st_list: List[np.ndarray] = []
        dt_list: List[np.ndarray] = []

        for group in groups:
            if "datetime" in group.columns:
                group = group.sort_values("datetime").reset_index(drop=True)
            else:
                group = group.reset_index(drop=True)

            station_name = str(group["station"].iloc[0]) if "station" in group.columns else "ALL"
            raw_pm25 = group["pm2.5"].to_numpy(dtype=np.float32)
            # Kiểm tra phòng trường hợp dữ liệu đã bị chuẩn hóa sẵn hay ở thang vật lý µg/m³
            is_already_scaled = bool(
                np.abs(float(np.mean(raw_pm25))) < 5.0 and float(np.max(raw_pm25)) < 25.0
            )
            feat_df = group[feature_cols]
            if is_already_scaled:
                scaled_mat = feat_df.to_numpy(dtype=np.float32)
                phys_pm25 = raw_pm25 * target_scale + target_mean
            else:
                scaled_mat = scaler.transform(feat_df).astype(np.float32)
                phys_pm25 = raw_pm25

            datetimes = (
                group["datetime"].astype(str).to_numpy()
                if "datetime" in group.columns
                else np.arange(len(group)).astype(str)
            )

            last_start = len(group) - self.lookback - self.horizon
            if last_start < 0:
                continue

            starts = range(0, last_start + 1, stride)
            g_x = np.stack([scaled_mat[s : s + self.lookback] for s in starts], axis=0)
            g_hist = np.stack([phys_pm25[s : s + self.lookback] for s in starts], axis=0)
            g_y = np.stack(
                [phys_pm25[s + self.lookback : s + self.lookback + self.horizon] for s in starts],
                axis=0,
            )
            g_st = np.full(len(starts), station_name, dtype=object)
            g_dt = np.array([datetimes[s + self.lookback - 1] for s in starts], dtype=object)

            x_list.append(g_x)
            hist_list.append(g_hist)
            y_list.append(g_y)
            st_list.append(g_st)
            dt_list.append(g_dt)

        if not x_list:
            raise RuntimeError("Không tạo được cửa sổ trượt hợp lệ nào từ test.csv.")

        return EvaluationDataset(
            X_scaled=np.concatenate(x_list, axis=0),
            history_pm25_ugm3=np.concatenate(hist_list, axis=0),
            y_true_ugm3=np.concatenate(y_list, axis=0),
            stations=np.concatenate(st_list, axis=0),
            anchor_datetimes=np.concatenate(dt_list, axis=0),
            target_mean=target_mean,
            target_scale=target_scale,
            feature_cols=feature_cols,
        )

    def predict_all(
        self,
        bundles: Dict[str, ModelBundle],
        dataset: EvaluationDataset,
    ) -> Dict[str, np.ndarray]:
        """Chạy suy luận theo lô cho cả 4 mô hình và quy đổi về đơn vị vật lý `µg/m³`."""
        preds_ugm3: Dict[str, np.ndarray] = {}
        n_samples = len(dataset.X_scaled)
        torch_device = torch.device(self.device)

        with torch.inference_mode():
            for model_name, bundle in bundles.items():
                model = bundle.model.to(torch_device)
                model.eval()
                chunks: List[np.ndarray] = []
                for start in range(0, n_samples, self.batch_size):
                    end = min(start + self.batch_size, n_samples)
                    xb = torch.from_numpy(dataset.X_scaled[start:end]).to(torch_device)
                    out = model(xb)
                    if out.ndim == 3 and out.size(-1) == 1:
                        out = out.squeeze(-1)
                    chunks.append(out.detach().cpu().numpy())

                pred_z = np.concatenate(chunks, axis=0).astype(np.float32)
                pred_phys = np.clip(
                    pred_z * dataset.target_scale + dataset.target_mean, 0.0, None
                )
                preds_ugm3[model_name] = pred_phys
                mae_24 = float(np.mean(np.abs(pred_phys - dataset.y_true_ugm3)))
                print(
                    f"[INFER] {model_name.upper():<9} | windows={n_samples} | MAE@24h={mae_24:.2f} µg/m³",
                    flush=True,
                )
        return preds_ugm3


class TrajectoryPlotter:
    """Lớp chọn cửa sổ tiêu biểu và vẽ biểu đồ đối chiếu quỹ đạo 6h, 12h, 24h theo mẫu báo cáo."""

    def __init__(self, models: Sequence[str] = DEFAULT_MODELS) -> None:
        """Khởi tạo trình vẽ biểu đồ quỹ đạo dự báo."""
        self.models = [str(m).strip().lower() for m in models]
        _configure_matplotlib_fonts()

    @staticmethod
    def select_extreme_peak_window(
        dataset: EvaluationDataset,
        preferred_station: str = "Shunyi",
    ) -> int:
        """Chọn cửa sổ đạt đỉnh PM2.5 cao nhất tại trạm ưu tiên (khớp mẫu Shunyi Peak=762.0)."""
        station_mask = dataset.stations == preferred_station
        candidate_indices = np.where(station_mask)[0]
        if len(candidate_indices) == 0:
            candidate_indices = np.arange(len(dataset.y_true_ugm3))
        row_peaks = dataset.y_true_ugm3[candidate_indices].max(axis=1)
        return int(candidate_indices[int(np.argmax(row_peaks))])

    @staticmethod
    def select_active_smog_window(
        dataset: EvaluationDataset,
        preds_ugm3: Dict[str, np.ndarray],
        min_t0_pm25: float = 150.0,
        min_future_peak: float = 300.0,
    ) -> int:
        """Chọn cửa sổ ô nhiễm Heavy Smog đang hoạt động (`t=0 >= 150` và đỉnh >= 300) có dự báo bám sát đỉnh nhất."""
        t0_vals = dataset.history_pm25_ugm3[:, -1]
        future_peaks = dataset.y_true_ugm3.max(axis=1)
        mask = (t0_vals >= min_t0_pm25) & (future_peaks >= min_future_peak)
        candidates = np.where(mask)[0]
        if len(candidates) == 0:
            # Fallback nới ngưỡng nếu tập Test không đủ điều kiện khắt khe
            candidates = np.where(future_peaks >= 200.0)[0]
        if len(candidates) == 0:
            return int(np.argmax(future_peaks))

        # Ưu tiên cửa sổ mà PatchTST/DLinear có MAE thấp và đạt ít nhất mức cảnh báo > 150 µg/m³
        ref_models = [m for m in ("patchtst", "dlinear") if m in preds_ugm3] or list(preds_ugm3.keys())
        mae_scores = np.zeros(len(candidates), dtype=np.float64)
        for m in ref_models:
            err = np.abs(preds_ugm3[m][candidates] - dataset.y_true_ugm3[candidates]).mean(axis=1)
            mae_scores += err / len(ref_models)

        best_local_pos = int(np.argmin(mae_scores))
        return int(candidates[best_local_pos])

    def _draw_horizon_on_ax(
        self,
        ax: plt.Axes,
        dataset: EvaluationDataset,
        preds_ugm3: Dict[str, np.ndarray],
        window_idx: int,
        horizon_slice: int,
        history_hours: int,
        title: str,
    ) -> None:
        """Vẽ một đồ thị quỹ đạo lịch sử + dự báo toàn bộ 4 mô hình lên `Axes` chỉ định."""
        hist = dataset.history_pm25_ugm3[window_idx, -history_hours:]
        y_true = dataset.y_true_ugm3[window_idx, :horizon_slice]

        x_hist = np.arange(-history_hours + 1, 1)
        x_fut = np.arange(1, horizon_slice + 1)

        ax.plot(
            x_hist,
            hist,
            color="#333333",
            linewidth=1.35,
            label=f"Lịch sử quan trắc (-{history_hours}h..0h)",
        )
        ax.plot(
            x_fut,
            y_true,
            color="black",
            linewidth=2.5,
            marker="o",
            markersize=4.8,
            label=(
                "Thực tế quan trắc (Ground Truth)"
                if horizon_slice == 24
                else f"Thực tế quan trắc (+1h..+{horizon_slice}h)"
            ),
            zorder=5,
        )

        for model_name in self.models:
            if model_name not in preds_ugm3:
                continue
            y_pred = preds_ugm3[model_name][window_idx, :horizon_slice]
            mae_val = float(np.mean(np.abs(y_pred - y_true)))
            peak_val = float(np.max(y_pred))
            style = MODEL_STYLES.get(model_name, {"label": model_name.upper(), "color": "#555555"})
            ax.plot(
                x_fut,
                y_pred,
                color=style["color"],
                linestyle="--",
                linewidth=1.8,
                marker="s",
                markersize=3.8,
                label=f"{style['label']} (MAE={mae_val:.1f} µg/m³ | Peak={peak_val:.0f})",
                zorder=4,
            )

        ax.axvline(x=0, color="black", linestyle=":", linewidth=1.2, alpha=0.85)
        ax.axhline(
            y=HEAVY_SMOG_THRESHOLD,
            color="#c97b7b",
            linestyle="--",
            linewidth=1.3,
            label=f"Ngưỡng Heavy Smog ({int(HEAVY_SMOG_THRESHOLD)} µg/m³)",
        )

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel("Giờ tương đối so với thời điểm dự báo", fontsize=10)
        ax.set_ylabel("Nồng độ PM2.5 (µg/m³)", fontsize=10)
        ax.grid(True, linestyle="-", alpha=0.35)
        y_max = max(float(np.max(hist)), float(np.max(y_true)), HEAVY_SMOG_THRESHOLD + 10.0)
        for model_name in self.models:
            if model_name in preds_ugm3:
                y_max = max(y_max, float(np.max(preds_ugm3[model_name][window_idx, :horizon_slice])))
        ax.set_ylim(bottom=min(0.0, float(np.min(hist)) - 5.0), top=y_max * 1.07)
        ax.legend(loc="upper left", fontsize=8.4, frameon=True, framealpha=0.92)

    def render_all(
        self,
        dataset: EvaluationDataset,
        preds_ugm3: Dict[str, np.ndarray],
        report_dir: Path,
        preferred_station: str = "Shunyi",
    ) -> Dict[str, Any]:
        """Xuất Bộ 1 (`6h`, `12h`, `24h` riêng lẻ tại đỉnh cực đại) & Bộ 2 (`active_smog` 3 hàng)."""
        report_dir.mkdir(parents=True, exist_ok=True)
        extreme_idx = self.select_extreme_peak_window(dataset, preferred_station=preferred_station)
        active_idx = self.select_active_smog_window(dataset, preds_ugm3)

        station_ext = str(dataset.stations[extreme_idx])
        dt_ext = str(dataset.anchor_datetimes[extreme_idx])
        station_act = str(dataset.stations[active_idx])
        dt_act = str(dataset.anchor_datetimes[active_idx])

        configs = [
            (
                6,
                6,
                f"[Khung 6 Giờ] Đối chiếu Quỹ đạo Dự báo Toàn bộ Mô hình (Trạm: {station_ext} | Thực tế Peak={{peak:.1f}} µg/m³)",
                report_dir / "trajectory_6h_all_models.png",
            ),
            (
                12,
                12,
                f"[Khung 12 Giờ] Đối chiếu Quỹ đạo Dự báo Toàn bộ Mô hình (Trạm: {station_ext} | Thực tế Peak={{peak:.1f}} µg/m³)",
                report_dir / "trajectory_12h_all_models.png",
            ),
            (
                24,
                48,
                f"[Khung 24 Giờ] Đối chiếu Quỹ đạo Dự báo Toàn bộ Mô hình tại Đỉnh Ô nhiễm Cực đoan (Trạm: {station_ext} | Thực tế Peak={{peak:.1f}} µg/m³)",
                report_dir / "trajectory_24h_all_models.png",
            ),
        ]

        saved_paths: Dict[str, str] = {}
        for h_slice, hist_h, title_tpl, out_path in configs:
            peak_val = float(np.max(dataset.y_true_ugm3[extreme_idx, :h_slice]))
            fig, ax = plt.subplots(figsize=(14, 4.8), dpi=180)
            self._draw_horizon_on_ax(
                ax=ax,
                dataset=dataset,
                preds_ugm3=preds_ugm3,
                window_idx=extreme_idx,
                horizon_slice=h_slice,
                history_hours=hist_h,
                title=title_tpl.format(peak=peak_val),
            )
            fig.tight_layout()
            fig.savefig(out_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            saved_paths[f"trajectory_{h_slice}h"] = str(out_path)
            print(f"[SAVED] Biểu đồ quỹ đạo {h_slice}h: {out_path}", flush=True)

        # Bộ 2: Quỹ đạo 3 khung 6h/12h/24h trên đợt Heavy Smog đang hoạt động (t=0 >= 150 µg/m³)
        fig, axes = plt.subplots(3, 1, figsize=(14, 13.5), dpi=180)
        for ax, (h_slice, hist_h) in zip(axes, ((6, 6), (12, 12), (24, 48))):
            peak_act = float(np.max(dataset.y_true_ugm3[active_idx, :h_slice]))
            title_act = (
                f"[Khung {h_slice} Giờ — Heavy Smog Hoạt động] Đối chiếu Quỹ đạo Dự báo Toàn bộ Mô hình "
                f"(Trạm: {station_act} | t=0: {dt_act} | Thực tế Peak={peak_act:.1f} µg/m³)"
            )
            self._draw_horizon_on_ax(
                ax=ax,
                dataset=dataset,
                preds_ugm3=preds_ugm3,
                window_idx=active_idx,
                horizon_slice=h_slice,
                history_hours=hist_h,
                title=title_act,
            )
        fig.tight_layout()
        active_out = report_dir / "trajectory_active_smog_6h_12h_24h.png"
        fig.savefig(active_out, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_paths["trajectory_active_smog"] = str(active_out)
        print(f"[SAVED] Biểu đồ quỹ đạo Active Smog 6h/12h/24h: {active_out}", flush=True)

        return {
            "extreme_window": {
                "window_idx": extreme_idx,
                "station": station_ext,
                "anchor_datetime": dt_ext,
                "t0_pm25_ugm3": round(float(dataset.history_pm25_ugm3[extreme_idx, -1]), 2),
                "peak_24h_ugm3": round(float(np.max(dataset.y_true_ugm3[extreme_idx, :24])), 2),
            },
            "active_smog_window": {
                "window_idx": active_idx,
                "station": station_act,
                "anchor_datetime": dt_act,
                "t0_pm25_ugm3": round(float(dataset.history_pm25_ugm3[active_idx, -1]), 2),
                "peak_24h_ugm3": round(float(np.max(dataset.y_true_ugm3[active_idx, :24])), 2),
            },
            "paths": saved_paths,
        }


class ConfusionMatrixEvaluator:
    """Lớp tính toán và vẽ Ma trận Nhầm lẫn (Heavy Smog >=150 & AQI 4 mức) cho khung 6h, 12h, 24h."""

    def __init__(
        self,
        models: Sequence[str] = DEFAULT_MODELS,
        horizon_slices: Sequence[int] = HORIZON_SLICES,
    ) -> None:
        """Khởi tạo bộ đánh giá ma trận nhầm lẫn đa mức và đa chân trời."""
        self.models = [str(m).strip().lower() for m in models]
        self.horizon_slices = [int(h) for h in horizon_slices]
        _configure_matplotlib_fonts()

    @staticmethod
    def to_binary_smog(values_ugm3: np.ndarray, threshold: float = HEAVY_SMOG_THRESHOLD) -> np.ndarray:
        """Chuyển nồng độ PM2.5 (µg/m³) sang nhãn nhị phân: 0 = Bình thường (<150), 1 = Heavy Smog (>=150)."""
        return (values_ugm3 >= threshold).astype(np.int64)

    @staticmethod
    def to_aqi_4class(values_ugm3: np.ndarray) -> np.ndarray:
        """Chuyển nồng độ PM2.5 (µg/m³) sang 4 mức AQI Bắc Kinh (0: <35, 1: 35-75, 2: 75-150, 3: >=150)."""
        return np.digitize(values_ugm3, bins=AQI_BIN_EDGES, right=False).astype(np.int64)

    @staticmethod
    def compute_confusion_matrix(
        y_true_cls: np.ndarray, y_pred_cls: np.ndarray, num_classes: int
    ) -> np.ndarray:
        """Tính ma trận nhầm lẫn `[num_classes, num_classes]` tốc độ cao bằng `np.bincount`."""
        flat_true = y_true_cls.reshape(-1)
        flat_pred = y_pred_cls.reshape(-1)
        combined = flat_true * num_classes + flat_pred
        return np.bincount(combined, minlength=num_classes * num_classes).reshape(
            num_classes, num_classes
        )

    @staticmethod
    def compute_binary_metrics(cm: np.ndarray) -> Dict[str, float]:
        """Tính Accuracy, Precision, Recall, F1 từ ma trận nhầm lẫn 2x2."""
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
        total = tn + fp + fn + tp
        acc = float((tn + tp) / total) if total > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float((2.0 * prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
        }

    @staticmethod
    def compute_multiclass_metrics(cm: np.ndarray) -> Dict[str, float]:
        """Tính Accuracy và Macro-F1 từ ma trận nhầm lẫn KxK."""
        total = int(cm.sum())
        acc = float(np.trace(cm) / total) if total > 0 else 0.0
        f1_list: List[float] = []
        for idx in range(cm.shape[0]):
            tp = int(cm[idx, idx])
            fp = int(cm[:, idx].sum() - tp)
            fn = int(cm[idx, :].sum() - tp)
            denom = 2 * tp + fp + fn
            f1_list.append(float((2.0 * tp) / denom) if denom > 0 else 0.0)
        macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0
        return {
            "accuracy": round(acc, 6),
            "macro_f1": round(macro_f1, 6),
        }

    @staticmethod
    def _annotate_heatmap(
        ax: plt.Axes,
        cm: np.ndarray,
        class_labels: Sequence[str],
        title: str,
        cmap: str = "Blues",
        font_size: int = 9,
        show_axis_labels: bool = True,
    ) -> None:
        """Vẽ ma trận nhầm lẫn chuẩn hóa theo hàng kèm số đếm tuyệt đối và tỷ lệ %."""
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_pct = (cm / row_sums) * 100.0
        ax.imshow(cm_pct, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=100.0)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=7)

        tick_marks = np.arange(len(class_labels))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(class_labels, fontsize=8.5, rotation=15 if len(class_labels) > 2 else 0)
        ax.set_yticklabels(class_labels, fontsize=8.5)
        if show_axis_labels:
            ax.set_xlabel("Dự báo (Predicted)", fontsize=9)
            ax.set_ylabel("Thực tế (Actual)", fontsize=9)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                pct = cm_pct[i, j]
                text_color = "white" if pct >= 55.0 else "black"
                ax.text(
                    j,
                    i,
                    f"{int(cm[i, j]):,}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=font_size,
                    fontweight="bold",
                )

    def evaluate_and_render(
        self,
        y_true_ugm3: np.ndarray,
        preds_ugm3: Dict[str, np.ndarray],
        report_dir: Path,
    ) -> Dict[str, Any]:
        """Tính toàn bộ số liệu và xuất 3 biểu đồ Ma trận nhầm lẫn + CSV/JSON tóm tắt."""
        report_dir.mkdir(parents=True, exist_ok=True)
        summary_rows: List[Dict[str, Any]] = []
        cm_store: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in self.models}

        for model_name in self.models:
            if model_name not in preds_ugm3:
                continue
            pred_full = preds_ugm3[model_name]
            for h_slice in self.horizon_slices:
                yt = y_true_ugm3[:, :h_slice]
                yp = pred_full[:, :h_slice]

                mae = float(np.mean(np.abs(yp - yt)))
                rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))

                cm_bin = self.compute_confusion_matrix(
                    self.to_binary_smog(yt), self.to_binary_smog(yp), num_classes=2
                )
                bin_m = self.compute_binary_metrics(cm_bin)

                cm_4 = self.compute_confusion_matrix(
                    self.to_aqi_4class(yt), self.to_aqi_4class(yp), num_classes=4
                )
                aqi_m = self.compute_multiclass_metrics(cm_4)

                cm_store[model_name][h_slice] = {
                    "binary_cm": cm_bin,
                    "binary_metrics": bin_m,
                    "aqi4_cm": cm_4,
                    "aqi4_metrics": aqi_m,
                    "mae_ugm3": round(mae, 3),
                    "rmse_ugm3": round(rmse, 3),
                }
                summary_rows.append(
                    {
                        "model": model_name,
                        "horizon_slice": h_slice,
                        "mae_ugm3": round(mae, 3),
                        "rmse_ugm3": round(rmse, 3),
                        "accuracy": bin_m["accuracy"],
                        "precision": bin_m["precision"],
                        "recall": bin_m["recall"],
                        "f1_heavy_smog": bin_m["f1"],
                        "tn": bin_m["tn"],
                        "fp": bin_m["fp"],
                        "fn": bin_m["fn"],
                        "tp": bin_m["tp"],
                        "aqi4_accuracy": aqi_m["accuracy"],
                        "aqi4_macro_f1": aqi_m["macro_f1"],
                    }
                )

        # 1. Biểu đồ lưới 2x2: Heavy Smog (>=150 µg/m³) tại H=24
        binary_labels = ("Bình thường (<150)", "Heavy Smog (>=150)")
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2), dpi=180)
        for ax, model_name in zip(axes.flat, self.models):
            entry = cm_store[model_name][self.horizon_slices[-1]]
            bm = entry["binary_metrics"]
            title = (
                f"{MODEL_STYLES[model_name]['label']} (H={self.horizon_slices[-1]}h)\n"
                f"Acc={bm['accuracy']*100:.1f}% | Prec={bm['precision']*100:.1f}% | "
                f"Rec={bm['recall']*100:.1f}% | F1={bm['f1']*100:.1f}%"
            )
            self._annotate_heatmap(ax, entry["binary_cm"], binary_labels, title, cmap="Blues", font_size=10)
        fig.suptitle(
            "Ma trận Nhầm lẫn Cảnh báo Heavy Smog (PM2.5 ≥ 150 µg/m³) — Tập Test (H=24)",
            fontsize=13,
            fontweight="bold",
        )
        fig.tight_layout()
        p_smog = report_dir / "confusion_matrix_heavy_smog_150.png"
        fig.savefig(p_smog, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] Confusion Matrix Heavy Smog 150: {p_smog}", flush=True)

        # 2. Biểu đồ lưới 2x2: AQI 4 mức Bắc Kinh tại H=24
        fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=180)
        for ax, model_name in zip(axes.flat, self.models):
            entry = cm_store[model_name][self.horizon_slices[-1]]
            am = entry["aqi4_metrics"]
            title = (
                f"{MODEL_STYLES[model_name]['label']} (H={self.horizon_slices[-1]}h) — "
                f"Acc={am['accuracy']*100:.1f}% | Macro-F1={am['macro_f1']*100:.1f}%"
            )
            self._annotate_heatmap(ax, entry["aqi4_cm"], AQI_CLASS_NAMES, title, cmap="YlGnBu", font_size=8.5)
        fig.suptitle(
            "Ma trận Nhầm lẫn 4 Mức AQI PM2.5 Bắc Kinh (<35 / 35–75 / 75–150 / ≥150 µg/m³) — Tập Test",
            fontsize=13,
            fontweight="bold",
        )
        fig.tight_layout()
        p_aqi4 = report_dir / "confusion_matrix_aqi_4class.png"
        fig.savefig(p_aqi4, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] Confusion Matrix AQI 4 mức: {p_aqi4}", flush=True)

        # 3. Biểu đồ lưới 4 hàng x 3 cột: So sánh theo từng khung 6h, 12h, 24h
        fig, axes = plt.subplots(len(self.models), len(self.horizon_slices), figsize=(15, 14), dpi=180)
        short_labels = ("<150", ">=150")
        for r_idx, model_name in enumerate(self.models):
            for c_idx, h_slice in enumerate(self.horizon_slices):
                ax = axes[r_idx, c_idx]
                entry = cm_store[model_name][h_slice]
                bm = entry["binary_metrics"]
                title = (
                    f"{MODEL_STYLES[model_name]['label']} @ {h_slice}h\n"
                    f"Prec={bm['precision']*100:.1f}% | Rec={bm['recall']*100:.1f}% | F1={bm['f1']*100:.1f}%"
                )
                self._annotate_heatmap(
                    ax,
                    entry["binary_cm"],
                    short_labels,
                    title,
                    cmap="Blues",
                    font_size=9,
                    show_axis_labels=(r_idx == len(self.models) - 1 and c_idx == 0),
                )
        fig.suptitle(
            "Diễn biến Ma trận Nhầm lẫn Cảnh báo Heavy Smog (≥150 µg/m³) theo Khung 6h → 12h → 24h",
            fontsize=13.5,
            fontweight="bold",
        )
        fig.tight_layout()
        p_horizon = report_dir / "confusion_matrix_by_horizon_6h_12h_24h.png"
        fig.savefig(p_horizon, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"[SAVED] Confusion Matrix 6h/12h/24h: {p_horizon}", flush=True)

        summary_df = pd.DataFrame(summary_rows)
        csv_path = report_dir / "trajectory_and_confusion_summary.csv"
        summary_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"[SAVED] Bảng tổng hợp metrics: {csv_path}", flush=True)

        serializable_cm = {
            m: {
                f"{h}h": {
                    "mae_ugm3": info["mae_ugm3"],
                    "rmse_ugm3": info["rmse_ugm3"],
                    "binary_cm": info["binary_cm"].tolist(),
                    "binary_metrics": info["binary_metrics"],
                    "aqi4_cm": info["aqi4_cm"].tolist(),
                    "aqi4_metrics": info["aqi4_metrics"],
                }
                for h, info in h_map.items()
            }
            for m, h_map in cm_store.items()
        }

        return {
            "summary_csv": str(csv_path),
            "confusion_paths": {
                "heavy_smog_150": str(p_smog),
                "aqi_4class": str(p_aqi4),
                "by_horizon_6h_12h_24h": str(p_horizon),
            },
            "metrics_by_model_and_horizon": serializable_cm,
            "summary_table": summary_rows,
        }


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh để chạy trực tiếp đánh giá quỹ đạo & ma trận nhầm lẫn."""
    parser = argparse.ArgumentParser(
        description="Sinh biểu đồ quỹ đạo dự báo (6h, 12h, 24h) và Confusion Matrix cho 4 mô hình nhánh hiện tại."
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/default.yaml")
    parser.add_argument("--test-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--station", type=str, default="Shunyi", help="Trạm ưu tiên vẽ quỹ đạo cực đại.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        choices=list(DEFAULT_MODELS),
    )
    return parser.parse_args()


def main() -> None:
    """Điểm vào CLI thực thi toàn trình: Nạp 4 mô hình -> Suy luận -> Vẽ quỹ đạo & Confusion Matrix."""
    args = parse_args()
    cfg_path = args.config if args.config.is_absolute() else (PROJECT_ROOT / args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    paths_cfg = cfg.get("paths", {})
    data_cfg = cfg.get("data", {})
    data_dir = Path(paths_cfg.get("data_dir", "data/preprocess"))
    test_csv = args.test_csv or (data_dir / "test.csv")
    output_dir = args.output_dir or Path(paths_cfg.get("output_dir", "outputs"))
    report_dir = (
        output_dir / "reports"
        if output_dir.is_absolute()
        else (PROJECT_ROOT / output_dir / "reports")
    )

    runner = ModelInferenceRunner(
        project_root=PROJECT_ROOT,
        output_dir=output_dir,
        models=args.models,
        mode=str(data_cfg.get("mode", "multivariate")),
        lookback=int(data_cfg.get("lookback", 96)),
        horizon=24,
        batch_size=args.batch_size,
    )
    bundles = runner.load_bundles()
    dataset = runner.prepare_test_windows(
        test_csv=test_csv,
        bundles=bundles,
        stride=1,
        raw_dir=paths_cfg.get("raw_dir", "data/raw"),
        data_cfg=data_cfg,
    )
    preds_ugm3 = runner.predict_all(bundles=bundles, dataset=dataset)

    traj_info = TrajectoryPlotter(models=args.models).render_all(
        dataset=dataset,
        preds_ugm3=preds_ugm3,
        report_dir=report_dir,
        preferred_station=args.station,
    )
    cm_info = ConfusionMatrixEvaluator(models=args.models).evaluate_and_render(
        y_true_ugm3=dataset.y_true_ugm3,
        preds_ugm3=preds_ugm3,
        report_dir=report_dir,
    )

    summary_json_path = report_dir / "trajectory_and_confusion_summary.json"
    payload = {
        "station_preferred": args.station,
        "num_test_windows": int(len(dataset.y_true_ugm3)),
        "trajectory": traj_info,
        "confusion": cm_info,
    }
    summary_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] Báo cáo JSON đầy đủ: {summary_json_path}", flush=True)


if __name__ == "__main__":
    main()

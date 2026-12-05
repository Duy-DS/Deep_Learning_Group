"""Mô-đun OOP phân tích XAI đa mô hình (SHAP + Integrated Gradients) & Lỗi Smog Spikes.

Hỗ trợ:
1. Tái dựng tập Train/Test sạch từ dữ liệu thô khi phát hiện double/partial-scaling.
2. Ánh xạ 31 cột WP01 sang biến vật lý hợp nhất (`wd_*` -> `wd`, chu kỳ thời gian)
   kèm chiều tác động vật lý (`+` đẩy tăng vs `-` kìm hãm PM2.5) và phân rã 16 hướng gió.
3. Chạy đồng bộ Suy luận, Integrated Gradients, SHAP GradientExplainer và dịch chuyển
   đóng góp theo chân trời (`+6h -> +12h -> +24h`).
4. Phân tầng 4 chế độ ô nhiễm, 4 cơ chế lỗi Smog Spikes, Ma trận nhầm lẫn AQI 4 cấp độ,
   và suy giảm `< 24h` vs `= 24h`.
"""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import yaml
from captum.attr import IntegratedGradients
from scipy.stats import kendalltau, spearmanr

from src.data_pipeline.dataset import make_sliding_windows
from src.data_pipeline.preprocess import (
    CANONICAL_COLS,
    TARGET_COL,
    causal_impute_splits,
    encode_features,
    split_chronological_per_station,
)
from src.mlops.artifact_resolver import ArtifactResolver


LOGICAL_VAR_DESCRIPTIONS: Dict[str, str] = {
    "pm2.5": "Quán tính tự hồi quy PM2.5 lịch sử",
    "pm10": "Bụi thô đồng phát (PM10)",
    "dewp": "Điểm sương / độ ẩm ngưng tụ (DEWP)",
    "temp": "Nhiệt độ không khí (TEMP)",
    "wspm": "Tốc độ gió khuếch tán (WSPM)",
    "wd": "Hướng gió tổng hợp (16 hướng wd_*)",
    "no2": "Khí NO2 giao thông / đốt nhiên liệu",
    "co": "Khí CO đốt cháy không hoàn toàn",
    "o3": "Ozone tầng mặt / quang hóa (O3)",
    "so2": "Khí SO2 công nghiệp / sưởi ấm",
    "pres": "Áp suất khí quyển (PRES)",
    "rain": "Lượng mưa rửa trôi (RAIN)",
    "hour_cycle": "Chu kỳ giờ trong ngày (hour_sin/cos)",
    "month_cycle": "Chu kỳ mùa trong năm (month_sin/cos)",
}

AQI_4CLASS_LABELS: Tuple[str, ...] = (
    "Clean (<75)",
    "Moderate (75-150)",
    "Heavy Smog (150-250)",
    "Severe Haze (>=250)",
)


def map_column_to_logical_variable(col: str) -> str:
    """Ánh xạ tên cột chi tiết WP01 (31 cột) sang biến vật lý hợp nhất."""
    name = str(col).strip()
    if name.startswith("wd_"):
        return "wd"
    if name in ("hour_sin", "hour_cos"):
        return "hour_cycle"
    if name in ("month_sin", "month_cos"):
        return "month_cycle"
    return name


class LogicalFeatureMapper:
    """Gộp tỷ trọng attribution theo 14 biến vật lý hợp nhất và xác định chiều tác động."""

    def __init__(self, feature_cols: Sequence[str]) -> None:
        """Khởi tạo bộ ánh xạ với danh sách tên cột đầu vào của mô hình."""
        self.feature_cols = list(feature_cols)
        self.logical_vars = [map_column_to_logical_variable(c) for c in self.feature_cols]
        self.unique_logical_vars = list(dict.fromkeys(self.logical_vars))

    @staticmethod
    def _safe_signed_corr(x_vals: np.ndarray, attr_vals: np.ndarray) -> float:
        """Tính tương quan Pearson giữa giá trị chuẩn hóa đầu vào và attribution có dấu."""
        x_flat = x_vals.reshape(-1).astype(np.float64)
        a_flat = attr_vals.reshape(-1).astype(np.float64)
        if np.std(x_flat) < 1e-9 or np.std(a_flat) < 1e-9:
            return 0.0
        corr = float(np.corrcoef(x_flat, a_flat)[0, 1])
        return 0.0 if np.isnan(corr) else corr

    @staticmethod
    def _direction_label(signed_corr: float) -> str:
        """Gắn nhãn trực giác vật lý cho chiều tác động dựa trên hệ số tương quan."""
        if signed_corr >= 0.15:
            return "(+) Đẩy TĂNG PM2.5"
        if signed_corr <= -0.15:
            return "(-) Kìm hãm / Giảm PM2.5"
        return "(~) Tác động phi tuyến / Hỗn hợp"

    def aggregate_attributions(
        self,
        attributions: np.ndarray,
        inputs: np.ndarray,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Tổng hợp ma trận attribution `[N, L, D]` thành 3 bảng: biến logic, từng cột gốc, 16 hướng gió.

        Trả về:
            Tuple `(logical_df, feature_df, wind_df)`.
        """
        if attributions.ndim != 3:
            raise ValueError(f"Kỳ vọng mảng attribution 3D [N, L, D], nhận được {attributions.shape}")

        mean_abs_per_col = np.mean(np.abs(attributions), axis=(0, 1))
        total_abs = max(float(np.sum(mean_abs_per_col)), 1e-12)

        # 1. Bảng chi tiết 31 đặc trưng gốc
        feat_rows: List[Dict[str, Any]] = []
        for idx, col in enumerate(self.feature_cols):
            signed_c = self._safe_signed_corr(inputs[:, :, idx], attributions[:, :, idx])
            feat_rows.append(
                {
                    "feature": col,
                    "logical_variable": self.logical_vars[idx],
                    "mean_abs_attr": float(mean_abs_per_col[idx]),
                    "importance_share_pct": float(mean_abs_per_col[idx] / total_abs * 100.0),
                    "signed_corr": round(signed_c, 4),
                    "mean_signed_attr": float(np.mean(attributions[:, :, idx])),
                }
            )
        feature_df = (
            pd.DataFrame(feat_rows)
            .sort_values("mean_abs_attr", ascending=False)
            .reset_index(drop=True)
        )

        # 2. Bảng gộp theo biến vật lý hợp nhất (14 biến)
        logical_rows: List[Dict[str, Any]] = []
        for lvar in self.unique_logical_vars:
            idxs = [i for i, lv in enumerate(self.logical_vars) if lv == lvar]
            abs_sum = float(np.sum(mean_abs_per_col[idxs]))
            attr_group = attributions[:, :, idxs].sum(axis=2)  # [N, L]
            if len(idxs) == 1:
                signed_c = self._safe_signed_corr(inputs[:, :, idxs[0]], attributions[:, :, idxs[0]])
            else:
                # Với nhóm nhiều cột (wd_* hoặc chu kỳ): lấy trung bình có trọng số theo |attr|
                weights = mean_abs_per_col[idxs]
                w_sum = max(float(np.sum(weights)), 1e-12)
                corrs = [
                    self._safe_signed_corr(inputs[:, :, j], attributions[:, :, j]) for j in idxs
                ]
                signed_c = float(np.dot(weights, corrs) / w_sum)

            pos_mean = float(np.mean(np.clip(attr_group, 0.0, None)))
            neg_mean = float(np.mean(np.clip(-attr_group, 0.0, None)))
            logical_rows.append(
                {
                    "variable": lvar,
                    "description": LOGICAL_VAR_DESCRIPTIONS.get(lvar, lvar),
                    "mean_abs_attr": abs_sum,
                    "importance_share_pct": float(abs_sum / total_abs * 100.0),
                    "signed_corr": round(signed_c, 4),
                    "mean_pos_attr": round(pos_mean, 4),
                    "mean_neg_attr": round(neg_mean, 4),
                    "direction_label": self._direction_label(signed_c),
                }
            )
        logical_df = (
            pd.DataFrame(logical_rows)
            .sort_values("importance_share_pct", ascending=False)
            .reset_index(drop=True)
        )

        # 3. Bảng phân rã 16 hướng gió (nếu có)
        wind_rows: List[Dict[str, Any]] = []
        wind_idxs = [i for i, c in enumerate(self.feature_cols) if c.startswith("wd_")]
        if wind_idxs:
            wind_abs_total = max(float(np.sum(mean_abs_per_col[wind_idxs])), 1e-12)
            for idx in wind_idxs:
                col = self.feature_cols[idx]
                active_mask = inputs[:, :, idx] > 0.5
                active_signed = (
                    float(np.mean(attributions[:, :, idx][active_mask]))
                    if np.any(active_mask)
                    else float(np.mean(attributions[:, :, idx]))
                )
                wind_rows.append(
                    {
                        "wind_dir": col.replace("wd_", ""),
                        "feature": col,
                        "mean_abs_attr": float(mean_abs_per_col[idx]),
                        "active_signed_attr_ugm3": round(active_signed, 4),
                        "share_within_wind_pct": float(
                            mean_abs_per_col[idx] / wind_abs_total * 100.0
                        ),
                        "share_of_total_pct": float(mean_abs_per_col[idx] / total_abs * 100.0),
                    }
                )
        wind_df = (
            pd.DataFrame(wind_rows)
            .sort_values("mean_abs_attr", ascending=False)
            .reset_index(drop=True)
            if wind_rows
            else pd.DataFrame()
        )
        return logical_df, feature_df, wind_df


@dataclass
class SharedEvaluationBundle:
    """Bộ dữ liệu cửa sổ dùng chung cho mọi mô hình để bảo đảm so sánh công bằng 100%."""

    feature_cols: List[str]
    target_mean: float
    target_scale: float
    uni_target_mean: float
    uni_target_scale: float
    # Tập N_EVAL = 256 cửa sổ phân tầng
    X_eval_scaled: np.ndarray
    X_eval_uni_scaled: np.ndarray
    y_eval_scaled: np.ndarray
    y_eval_ugm3: np.ndarray
    stations_eval: np.ndarray
    datetimes_eval: np.ndarray
    # Tập con N_XAI = 64 cửa sổ lồng trong N_EVAL
    xai_local_indices: np.ndarray
    X_xai_scaled: np.ndarray
    y_xai_ugm3: np.ndarray
    stations_xai: np.ndarray
    # Tập nền SHAP từ Train
    X_train_bg_scaled: np.ndarray
    # Hai sự kiện mỏ neo bên trong N_EVAL và N_XAI
    extreme_spike_eval_idx: int
    active_smog_eval_idx: int
    extreme_spike_xai_idx: int
    active_smog_xai_idx: int
    rebuilt_from_raw: bool


class CleanDatasetBuilder:
    """Tạo bộ dữ liệu Train/Test sạch chuẩn khớp scaler Kaggle, chống lỗi double-scaling."""

    def __init__(
        self,
        project_root: Path | str = ".",
        config_path: Path | str = "configs/default.yaml",
        output_dir: Path | str = "outputs",
    ) -> None:
        """Khởi tạo bộ dựng dữ liệu sạch từ `configs/default.yaml` và `ArtifactResolver`."""
        resolved = Path(project_root).resolve()
        if (resolved / "course_project").is_dir() and not (resolved / "src").is_dir():
            resolved = resolved / "course_project"
        self.project_root = resolved

        cfg_p = Path(config_path)
        self.config_path = cfg_p if cfg_p.is_absolute() else (self.project_root / cfg_p).resolve()
        out_p = Path(output_dir)
        self.output_dir = out_p if out_p.is_absolute() else (self.project_root / out_p).resolve()

        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                self.cfg = yaml.safe_load(f) or {}
        else:
            self.cfg = {}

        self.resolver = ArtifactResolver(project_root=self.project_root, output_dir=self.output_dir)

    @classmethod
    def resolve_unscaled_dataframe_if_needed(
        cls,
        df: pd.DataFrame,
        csv_path: Path | str,
        feature_cols: Sequence[str],
        scaler: Any,
    ) -> pd.DataFrame:
        """Tự khôi phục split sạch từ `data/raw/` nếu CSV bị z-score một phần gây double-scaling."""
        if scaler is None or not cls.is_partially_scaled_dataframe(df, scaler, feature_cols):
            return df

        csv_resolved = Path(csv_path).resolve()
        candidate_raw_dirs = [
            csv_resolved.parent.parent / "raw",
            Path.cwd() / "data" / "raw",
        ]
        raw_dir = next(
            (d for d in candidate_raw_dirs if d.is_dir() and any(d.glob("PRSA_Data_*.csv"))),
            None,
        )
        if raw_dir is None:
            return df

        split_key = csv_resolved.stem.lower()
        if split_key not in {"train", "train_dev", "dev", "test"}:
            split_key = "test"
        print(
            f"[WARN] Phát hiện '{csv_resolved.name}' bị pre-scale một phần -> tự tái dựng split "
            f"'{split_key}' sạch trong bộ nhớ từ {raw_dir} để chống double-scaling.",
            flush=True,
        )
        builder = cls(project_root=raw_dir.parent.parent)
        unscaled_splits = builder._build_unscaled_splits_from_raw()
        return unscaled_splits[split_key]

    @staticmethod
    def is_partially_scaled_dataframe(
        df: pd.DataFrame,
        scaler: Any,
        feature_cols: Sequence[str],
    ) -> bool:
        """Phát hiện CSV bị chuẩn hóa sẵn 10 biến `pm10..wspm` trong khi `scaler` kỳ vọng thang gốc."""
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

    def _build_unscaled_splits_from_raw(self) -> Dict[str, pd.DataFrame]:
        """Tái dựng `train` và `test` sạch chưa scale trong bộ nhớ từ `data/raw/PRSA_Data_*.csv`."""
        raw_dir = self.project_root / "data" / "raw"
        csv_files = sorted(raw_dir.glob("PRSA_Data_*.csv"))
        if not csv_files:
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu thô PRSA_Data_*.csv tại {raw_dir} để khôi phục splits sạch."
            )
        raw_df = pd.concat([pd.read_csv(p) for p in csv_files], ignore_index=True)
        preserve_as_is = {"station", "wd", "cbwd", "datetime"}
        raw_df.columns = [c.lower() if c not in preserve_as_is else c for c in raw_df.columns]

        data_cfg = self.cfg.get("data", {})
        allowed_stations = data_cfg.get("stations")
        if isinstance(allowed_stations, list) and allowed_stations and "station" in raw_df.columns:
            raw_df = raw_df[raw_df["station"].isin(allowed_stations)].reset_index(drop=True)

        splits = split_chronological_per_station(
            raw_df,
            train_end=str(data_cfg.get("train_end", "2015-12-31 23:00:00")),
            train_dev_end=str(data_cfg.get("train_dev_end", "2016-04-30 23:00:00")),
            dev_end=str(data_cfg.get("dev_end", "2016-08-31 23:00:00")),
        )
        imputed = causal_impute_splits(splits)
        return encode_features(imputed)

    def build_shared_evaluation_bundle(
        self,
        lookback: int = 96,
        horizon: int = 24,
        n_eval: int = 256,
        n_xai: int = 64,
        n_bg: int = 48,
        stride: int = 2,
        seed: int = 42,
    ) -> SharedEvaluationBundle:
        """Tạo trọn bộ cửa sổ đánh giá + XAI phân tầng cố định dùng chung cho mọi mô hình."""
        # Nạp cặp scaler chuẩn từ checkpoints/global
        scaler_multi = self.resolver._load_and_validate_scaler(
            self.resolver._resolve_scaler_path("multivariate"), expected_features=31
        )
        scaler_uni_path = self.resolver._resolve_scaler_path("univariate")
        scaler_uni = (
            self.resolver._load_and_validate_scaler(scaler_uni_path, expected_features=1)
            if scaler_uni_path.exists()
            else None
        )

        # Lấy danh sách 31 cột chuẩn từ checkpoint PatchTST H24 (hoặc DLinear H24)
        ref_bundle = self.resolver.load_model_bundle(
            model_name="dlinear", mode="multivariate", horizon=horizon, device="cpu", require_scaler=False
        )
        feature_cols = list(ref_bundle.feature_cols) or list(CANONICAL_COLS)

        data_dir = self.project_root / self.cfg.get("paths", {}).get("data_dir", "data/preprocess")
        train_csv = data_dir / "train.csv"
        test_csv = data_dir / "test.csv"

        train_df = pd.read_csv(train_csv)
        test_df = pd.read_csv(test_csv)
        rebuilt = False
        if self.is_partially_scaled_dataframe(test_df, scaler_multi, feature_cols):
            print(
                "[WARN] Phát hiện data/preprocess/*.csv bị pre-scale một phần (`pres` mean ≈ 0.0) "
                "trong khi scaler Kaggle kỳ vọng thang vật lý (`pres` ≈ 1010 hPa). "
                "Đang tự động tái dựng `train` & `test` sạch chưa scale trong bộ nhớ từ data/raw/...",
                flush=True,
            )
            unscaled = self._build_unscaled_splits_from_raw()
            train_df = unscaled["train"]
            test_df = unscaled["test"]
            rebuilt = True

        # Chuẩn hóa bằng scaler Kaggle (không fit lại!)
        train_scaled = train_df.copy()
        test_scaled = test_df.copy()
        train_scaled[feature_cols] = scaler_multi.transform(train_df[feature_cols])
        test_scaled[feature_cols] = scaler_multi.transform(test_df[feature_cols])

        target_mean = float(scaler_multi.mean_[0])
        target_scale = float(scaler_multi.scale_[0])
        uni_mean = float(scaler_uni.mean_[0]) if scaler_uni is not None else target_mean
        uni_scale = float(scaler_uni.scale_[0]) if scaler_uni is not None else target_scale

        # Dựng toàn bộ cửa sổ trượt tập Test và ghi nhận trạm + thời điểm dự báo + lịch sử pm2.5 gốc
        x_parts, y_parts, y_raw_parts, hist_raw_parts = [], [], [], []
        station_tags: List[str] = []
        datetime_tags: List[str] = []

        for st_name, st_group in test_scaled.groupby("station", sort=True):
            if "datetime" in st_group.columns:
                st_group = st_group.sort_values("datetime").reset_index(drop=True)
            else:
                st_group = st_group.reset_index(drop=True)

            st_raw = test_df[test_df["station"] == st_name] if "station" in test_df.columns else test_df
            if "datetime" in st_raw.columns:
                st_raw = st_raw.sort_values("datetime").reset_index(drop=True)
            else:
                st_raw = st_raw.reset_index(drop=True)

            data_x = st_group[feature_cols].to_numpy(dtype=np.float32)
            data_y_scaled = st_group[TARGET_COL].to_numpy(dtype=np.float32)
            data_pm25_raw = st_raw[TARGET_COL].to_numpy(dtype=np.float32)
            dt_arr = (
                st_group["datetime"].astype(str).to_numpy()
                if "datetime" in st_group.columns
                else np.arange(len(st_group)).astype(str)
            )

            last_start = len(st_group) - lookback - horizon
            for start in range(0, last_start + 1, stride):
                x_end = start + lookback
                y_end = x_end + horizon
                x_parts.append(data_x[start:x_end])
                y_parts.append(data_y_scaled[x_end:y_end])
                y_raw_parts.append(data_pm25_raw[x_end:y_end])
                hist_raw_parts.append(data_pm25_raw[start:x_end])
                station_tags.append(str(st_name))
                datetime_tags.append(str(dt_arr[x_end - 1]))

        X_all = np.stack(x_parts)
        y_all_scaled = np.stack(y_parts)
        y_all_ugm3 = np.stack(y_raw_parts)
        hist_all_ugm3 = np.stack(hist_raw_parts)
        stations_arr = np.array(station_tags)
        datetimes_arr = np.array(datetime_tags)

        # Xác định 2 cửa sổ mỏ neo bắt buộc (1: Cực đoan Shunyi; 2: Active Heavy Smog lịch sử >=150)
        peak_all = y_all_ugm3.max(axis=1)
        extreme_global_idx = int(np.argmax(peak_all))

        hist24_mean = hist_all_ugm3[:, -24:].mean(axis=1)
        active_mask = (hist24_mean >= 150.0) & (peak_all >= 250.0)
        if np.any(active_mask):
            active_candidates = np.where(active_mask)[0]
            # Ưu tiên cửa sổ vừa có lịch sử cao (>=150) vừa có đỉnh tương lai >= 250 rõ nét
            active_global_idx = int(active_candidates[np.argmax(peak_all[active_candidates])])
        else:
            active_global_idx = int(np.argmax(hist24_mean + peak_all))

        anchors = list(dict.fromkeys([extreme_global_idx, active_global_idx]))

        # Lấy mẫu phân tầng N_EVAL = 256 theo 5 phân vị đỉnh PM2.5 + chèn 2 mỏ neo
        rng = np.random.default_rng(seed)
        q_edges = np.quantile(peak_all, [0.25, 0.50, 0.75, 0.90])
        strata = np.digitize(peak_all, q_edges)
        chosen: List[int] = list(anchors)
        target_per_s = n_eval // 5
        for s_id in range(5):
            cand = np.where(strata == s_id)[0]
            cand = np.setdiff1d(cand, np.array(chosen, dtype=int))
            already_in_s = sum(1 for a in chosen if strata[a] == s_id)
            need = max(0, target_per_s - already_in_s)
            if len(cand) > 0 and need > 0:
                picked = rng.choice(cand, size=min(len(cand), need), replace=False)
                chosen.extend(picked.tolist())

        if len(chosen) < n_eval:
            rem = np.setdiff1d(np.arange(len(X_all)), np.array(chosen, dtype=int))
            extra = rng.choice(rem, size=n_eval - len(chosen), replace=False)
            chosen.extend(extra.tolist())
        eval_global_idx = np.sort(np.array(chosen[:n_eval], dtype=int))

        X_eval_scaled = X_all[eval_global_idx]
        y_eval_scaled = y_all_scaled[eval_global_idx]
        y_eval_ugm3 = y_all_ugm3[eval_global_idx]
        stations_eval = stations_arr[eval_global_idx]
        datetimes_eval = datetimes_arr[eval_global_idx]

        extreme_eval_idx = int(np.where(eval_global_idx == extreme_global_idx)[0][0])
        active_eval_idx = int(np.where(eval_global_idx == active_global_idx)[0][0])

        # Tạo X_eval dạng Univariate (D=1) khớp đúng scaler_12stations_univariate.joblib
        pm25_idx = feature_cols.index("pm2.5") if "pm2.5" in feature_cols else 0
        raw_pm25_eval = X_eval_scaled[:, :, pm25_idx : pm25_idx + 1] * target_scale + target_mean
        X_eval_uni_scaled = ((raw_pm25_eval - uni_mean) / max(uni_scale, 1e-8)).astype(np.float32)

        # Lấy tập con lồng nhau N_XAI = 64 từ N_EVAL (bảo đảm chứa 2 mỏ neo & đủ 5 phân vị)
        eval_peaks = y_eval_ugm3.max(axis=1)
        eval_strata = np.digitize(eval_peaks, q_edges)
        xai_chosen: List[int] = list(dict.fromkeys([extreme_eval_idx, active_eval_idx]))
        xai_per_s = n_xai // 5
        for s_id in range(5):
            cand = np.where(eval_strata == s_id)[0]
            cand = np.setdiff1d(cand, np.array(xai_chosen, dtype=int))
            already = sum(1 for a in xai_chosen if eval_strata[a] == s_id)
            need = max(0, xai_per_s - already)
            if len(cand) > 0 and need > 0:
                picked = rng.choice(cand, size=min(len(cand), need), replace=False)
                xai_chosen.extend(picked.tolist())
        if len(xai_chosen) < n_xai:
            rem = np.setdiff1d(np.arange(n_eval), np.array(xai_chosen, dtype=int))
            xai_chosen.extend(rng.choice(rem, size=n_xai - len(xai_chosen), replace=False).tolist())
        xai_local_idx = np.sort(np.array(xai_chosen[:n_xai], dtype=int))

        extreme_xai_idx = int(np.where(xai_local_idx == extreme_eval_idx)[0][0])
        active_xai_idx = int(np.where(xai_local_idx == active_eval_idx)[0][0])

        # Lấy tập nền SHAP từ tập Train sạch (trải đều 12 trạm)
        bg_parts = []
        per_st_bg = max(1, (n_bg + 11) // 12)
        for _, st_grp in train_scaled.groupby("station", sort=True):
            X_st, _ = make_sliding_windows(
                st_grp.reset_index(drop=True),
                feature_cols=feature_cols,
                target_col=TARGET_COL,
                lookback=lookback,
                horizon=horizon,
                stride=96,
            )
            if len(X_st) > 0:
                take_idx = np.linspace(0, len(X_st) - 1, min(per_st_bg, len(X_st)), dtype=int)
                bg_parts.append(X_st[take_idx])
        X_bg_all = np.concatenate(bg_parts, axis=0)
        bg_pick = np.linspace(0, len(X_bg_all) - 1, min(n_bg, len(X_bg_all)), dtype=int)
        X_train_bg_scaled = X_bg_all[bg_pick].astype(np.float32)

        return SharedEvaluationBundle(
            feature_cols=feature_cols,
            target_mean=target_mean,
            target_scale=target_scale,
            uni_target_mean=uni_mean,
            uni_target_scale=uni_scale,
            X_eval_scaled=X_eval_scaled.astype(np.float32),
            X_eval_uni_scaled=X_eval_uni_scaled,
            y_eval_scaled=y_eval_scaled.astype(np.float32),
            y_eval_ugm3=y_eval_ugm3.astype(np.float32),
            stations_eval=stations_eval,
            datetimes_eval=datetimes_eval,
            xai_local_indices=xai_local_idx,
            X_xai_scaled=X_eval_scaled[xai_local_idx].astype(np.float32),
            y_xai_ugm3=y_eval_ugm3[xai_local_idx].astype(np.float32),
            stations_xai=stations_eval[xai_local_idx],
            X_train_bg_scaled=X_train_bg_scaled,
            extreme_spike_eval_idx=extreme_eval_idx,
            active_smog_eval_idx=active_eval_idx,
            extreme_spike_xai_idx=extreme_xai_idx,
            active_smog_xai_idx=active_xai_idx,
            rebuilt_from_raw=rebuilt,
        )


class _MeanHorizonWrapper(nn.Module):
    """Bọc mô hình để trả về trung bình dự báo trên toàn bộ H bước `[B, 1]`."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if out.ndim == 3:
            out = out[:, :, 0]
        return out.mean(dim=1, keepdim=True)


class _StepHorizonWrapper(nn.Module):
    """Bọc mô hình để trả về đúng 1 bước dự báo `step_idx` (`[B, 1]`)."""

    def __init__(self, model: nn.Module, step_idx: int) -> None:
        super().__init__()
        self.model = model
        self.step_idx = int(step_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if out.ndim == 3:
            out = out[:, :, 0]
        return out[:, self.step_idx : self.step_idx + 1]


@dataclass
class ModelXAIResult:
    """Kết quả suy luận (N=256) + XAI IG & SHAP (N=64) cho một mô hình cụ thể."""

    model_label: str
    model_name: str
    generation: str
    mode: str
    predictions_ugm3: np.ndarray  # [N_eval, H]
    targets_ugm3: np.ndarray      # [N_eval, H]
    stations: np.ndarray          # [N_eval]
    eval_indices_mask: Optional[np.ndarray] = None
    # Thuộc tính XAI (tùy chọn khi chạy mô hình phụ/univariate)
    ig_attributions_ugm3: Optional[np.ndarray] = None  # [N_xai, L, D]
    ig_deltas: Optional[np.ndarray] = None             # [N_xai]
    ig_logical_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    ig_feature_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    ig_wind_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    shap_attributions_ugm3: Optional[np.ndarray] = None  # [N_xai, L, D]
    shap_logical_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    shap_feature_df: pd.DataFrame = field(default_factory=pd.DataFrame)


class MultiModelXAIRunner:
    """Bộ thực thi đồng bộ Suy luận, Integrated Gradients và SHAP trên nhiều mô hình."""

    def __init__(self, device: str = "cpu") -> None:
        """Khởi tạo runner trên thiết bị chỉ định (`cpu` hoặc `cuda`)."""
        self.device = device
        self.torch_device = torch.device(device)

    @torch.no_grad()
    def predict_ugm3(
        self,
        model: nn.Module,
        X_scaled: np.ndarray,
        target_mean: float,
        target_scale: float,
        batch_size: int = 64,
    ) -> np.ndarray:
        """Suy luận hàng loạt và nghịch đảo chuẩn hóa ra `µg/m³`."""
        model = model.to(self.torch_device).eval()
        preds_list = []
        for start in range(0, len(X_scaled), batch_size):
            xb = torch.from_numpy(X_scaled[start : start + batch_size]).float().to(self.torch_device)
            out = model(xb)
            if out.ndim == 3:
                out = out[:, :, 0]
            preds_list.append(out.detach().cpu().numpy())
        preds_scaled = np.concatenate(preds_list, axis=0)
        return (preds_scaled * target_scale + target_mean).astype(np.float32)

    def compute_integrated_gradients(
        self,
        model: nn.Module,
        X_scaled: np.ndarray,
        target_scale: float,
        target_step: Optional[int] = None,
        n_steps: int = 24,
        batch_size: int = 16,
        internal_batch_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Tính Integrated Gradients (`µg/m³`) theo trung bình H bước hoặc theo 1 bước `target_step`."""
        model = model.to(self.torch_device).eval()
        wrapper = (
            _MeanHorizonWrapper(model)
            if target_step is None
            else _StepHorizonWrapper(model, step_idx=target_step)
        )
        wrapper.eval()
        ig = IntegratedGradients(wrapper)

        attrs_all, deltas_all = [], []
        for start in range(0, len(X_scaled), batch_size):
            xb = (
                torch.from_numpy(X_scaled[start : start + batch_size])
                .float()
                .to(self.torch_device)
                .requires_grad_(True)
            )
            baseline = torch.zeros_like(xb)
            ig_kwargs: Dict[str, Any] = {
                "baselines": baseline,
                "target": 0,
                "n_steps": n_steps,
                "return_convergence_delta": True,
            }
            if internal_batch_size is not None:
                ig_kwargs["internal_batch_size"] = max(len(xb), int(internal_batch_size))
            attr_b, delta_b = ig.attribute(xb, **ig_kwargs)
            attrs_all.append((attr_b.detach().cpu().numpy() * target_scale).astype(np.float32))
            deltas_all.append((delta_b.detach().cpu().numpy() * target_scale).astype(np.float32))
        return np.concatenate(attrs_all, axis=0), np.concatenate(deltas_all, axis=0)

    def compute_shap_values(
        self,
        model: nn.Module,
        X_xai_scaled: np.ndarray,
        X_bg_scaled: np.ndarray,
        target_scale: float,
        nsamples: int = 30,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Tính giá trị SHAP bằng GradientExplainer quy đổi sang `µg/m³`."""
        model = model.to(self.torch_device).eval()
        wrapper = _MeanHorizonWrapper(model).eval()
        bg_tensor = torch.from_numpy(X_bg_scaled).float().to(self.torch_device)
        explainer = shap.GradientExplainer(wrapper, bg_tensor)

        shap_chunks = []
        for start in range(0, len(X_xai_scaled), batch_size):
            xb = torch.from_numpy(X_xai_scaled[start : start + batch_size]).float().to(self.torch_device)
            sv = explainer.shap_values(xb, nsamples=nsamples)
            if isinstance(sv, list):
                sv = sv[0]
            sv_np = np.asarray(sv, dtype=np.float32)
            if sv_np.ndim == 4 and sv_np.shape[-1] == 1:
                sv_np = np.squeeze(sv_np, axis=-1)
            shap_chunks.append(sv_np * target_scale)
        return np.concatenate(shap_chunks, axis=0)

    def run_model(
        self,
        model: nn.Module,
        model_label: str,
        model_name: str,
        generation: str,
        bundle: SharedEvaluationBundle,
        mode: str = "multivariate",
        compute_xai: bool = True,
        compute_shap: bool = True,
        station_filter: Optional[str] = None,
        ig_steps: int = 24,
        shap_nsamples: int = 30,
    ) -> ModelXAIResult:
        """Chạy trọn bộ Suy luận & XAI cho một mô hình trên `SharedEvaluationBundle`."""
        is_uni = mode == "univariate"
        X_in = bundle.X_eval_uni_scaled if is_uni else bundle.X_eval_scaled
        t_mean = bundle.uni_target_mean if is_uni else bundle.target_mean
        t_scale = bundle.uni_target_scale if is_uni else bundle.target_scale

        mask: Optional[np.ndarray] = None
        if station_filter is not None:
            mask = bundle.stations_eval == station_filter
            X_eval_use = X_in[mask]
            y_eval_use = bundle.y_eval_ugm3[mask]
            st_use = bundle.stations_eval[mask]
        else:
            X_eval_use = X_in
            y_eval_use = bundle.y_eval_ugm3
            st_use = bundle.stations_eval

        preds_ugm3 = self.predict_ugm3(model, X_eval_use, t_mean, t_scale)
        res = ModelXAIResult(
            model_label=model_label,
            model_name=model_name,
            generation=generation,
            mode=mode,
            predictions_ugm3=preds_ugm3,
            targets_ugm3=y_eval_use,
            stations=st_use,
            eval_indices_mask=mask,
        )

        if compute_xai and not is_uni:
            mapper = LogicalFeatureMapper(bundle.feature_cols)
            if station_filter is not None:
                xai_mask = bundle.stations_xai == station_filter
                X_xai_use = bundle.X_xai_scaled[xai_mask]
            else:
                X_xai_use = bundle.X_xai_scaled

            ig_attrs, ig_deltas = self.compute_integrated_gradients(
                model, X_xai_use, target_scale=t_scale, n_steps=ig_steps
            )
            ig_log, ig_feat, ig_wind = mapper.aggregate_attributions(ig_attrs, X_xai_use)
            res.ig_attributions_ugm3 = ig_attrs
            res.ig_deltas = ig_deltas
            res.ig_logical_df = ig_log
            res.ig_feature_df = ig_feat
            res.ig_wind_df = ig_wind

            if compute_shap:
                shap_vals = self.compute_shap_values(
                    model, X_xai_use, bundle.X_train_bg_scaled, target_scale=t_scale, nsamples=shap_nsamples
                )
                sh_log, sh_feat, _ = mapper.aggregate_attributions(shap_vals, X_xai_use)
                res.shap_attributions_ugm3 = shap_vals
                res.shap_logical_df = sh_log
                res.shap_feature_df = sh_feat

        gc.collect()
        return res

    def compute_horizon_xai_shift(
        self,
        model: nn.Module,
        bundle: SharedEvaluationBundle,
        step_specs: Sequence[Tuple[int, str]] = (
            (5, "+6h (<24h)"),
            (11, "+12h (<24h)"),
            (23, "+24h (Mốc 24h)"),
        ),
        max_samples: int = 32,
        n_steps: int = 20,
    ) -> pd.DataFrame:
        """Tính dịch chuyển tỷ trọng IG (%) tại mốc `<24h` (`+6h`, `+12h`) sang `=24h` (`+24h`)."""
        mapper = LogicalFeatureMapper(bundle.feature_cols)
        X_sub = bundle.X_xai_scaled[: min(max_samples, len(bundle.X_xai_scaled))]

        step_shares: Dict[str, Dict[str, float]] = {}
        for s_idx, s_label in step_specs:
            attrs, _ = self.compute_integrated_gradients(
                model,
                X_sub,
                target_scale=bundle.target_scale,
                target_step=s_idx,
                n_steps=n_steps,
                batch_size=16,
            )
            log_df, _, _ = mapper.aggregate_attributions(attrs, X_sub)
            step_shares[s_label] = {
                str(r["variable"]): round(float(r["importance_share_pct"]), 2)
                for _, r in log_df.iterrows()
            }

        df = pd.DataFrame(step_shares)
        first_col = step_specs[0][1]
        last_col = step_specs[-1][1]
        df["Shift_24h_minus_6h_%"] = (df[last_col] - df[first_col]).round(2)
        return df.sort_values(last_col, ascending=False)


@dataclass
class SmogErrorAnalysisResult:
    """Kết quả chẩn đoán lỗi 4 chế độ, 4 cơ chế Smog Spikes, AQI 4x4 & `<24h vs =24h`."""

    model_label: str
    generation: str
    shap_vs_ig_agreement: Dict[str, Any]
    window_diagnostics_df: pd.DataFrame
    regime_metrics_df: pd.DataFrame
    failure_taxonomy_df: pd.DataFrame
    confusion_matrix_4x4: np.ndarray
    aqi_warning_summary: Dict[str, Any]
    hourly_curve_df: pd.DataFrame
    sub24_vs_24_summary: Dict[str, Any]


class SmogSpikeErrorAnalyzer:
    """Phân tích chuyên sâu lỗi Smog Spikes, đồng thuận XAI và cảnh báo AQI đa mô hình."""

    def __init__(self, spike_threshold: float = 150.0, horizon: int = 24) -> None:
        self.spike_threshold = float(spike_threshold)
        self.horizon = int(horizon)

    @staticmethod
    def classify_regime(peak_ugm3: float) -> str:
        """Phân loại cửa sổ theo 4 ngưỡng ô nhiễm đỉnh PM2.5."""
        if peak_ugm3 < 75.0:
            return "1_Clean (<75)"
        if peak_ugm3 < 150.0:
            return "2_Moderate (75-150)"
        if peak_ugm3 < 250.0:
            return "3_Heavy_Smog (150-250)"
        return "4_Severe_Haze (>=250)"

    @staticmethod
    def classify_failure_mode(peak_ratio: float, phase_lag_h: int) -> str:
        """Phân loại 4 cơ chế lỗi đặc trưng tại các đợt Smog Spikes (`actual_peak >= 150`)."""
        if peak_ratio < 0.75:
            return "Severe_Underprediction"
        if peak_ratio > 1.25:
            return "Overprediction_Persistence"
        if abs(phase_lag_h) >= 3:
            return "Phase_Lag_Shift"
        return "Accurate_Spike_Forecast"

    @staticmethod
    def compute_shap_ig_agreement(xai_res: ModelXAIResult) -> Dict[str, Any]:
        """Đo độ đồng thuận xếp hạng biến giữa SHAP (T0401) và Integrated Gradients (T0402)."""
        if xai_res.ig_logical_df.empty or xai_res.shap_logical_df.empty:
            return {}
        merged = pd.merge(
            xai_res.ig_logical_df[["variable", "importance_share_pct"]],
            xai_res.shap_logical_df[["variable", "importance_share_pct"]],
            on="variable",
            suffixes=("_ig", "_shap"),
        )
        rho, sp_p = spearmanr(merged["importance_share_pct_ig"], merged["importance_share_pct_shap"])
        tau, kt_p = kendalltau(merged["importance_share_pct_ig"], merged["importance_share_pct_shap"])
        top5_ig = set(xai_res.ig_logical_df.head(5)["variable"].tolist())
        top5_sh = set(xai_res.shap_logical_df.head(5)["variable"].tolist())
        overlap5 = len(top5_ig & top5_sh) / 5.0 * 100.0
        return {
            "spearman_rho": round(float(rho), 4),
            "spearman_p_value": round(float(sp_p), 6),
            "kendall_tau": round(float(tau), 4),
            "kendall_p_value": round(float(kt_p), 6),
            "top5_overlap_pct": round(float(overlap5), 1),
        }

    def analyze(self, xai_res: ModelXAIResult) -> SmogErrorAnalysisResult:
        """Thực hiện phân tích toàn diện trên kết quả dự báo & XAI của một mô hình."""
        preds = xai_res.predictions_ugm3
        targs = xai_res.targets_ugm3
        stations = xai_res.stations

        # 1. Thống kê từng cửa sổ
        diag_rows: List[Dict[str, Any]] = []
        for i in range(len(targs)):
            act = targs[i]
            prd = preds[i]
            act_peak = float(np.max(act))
            prd_peak = float(np.max(prd))
            ratio = prd_peak / max(act_peak, 1e-6)
            lag_h = int(np.argmax(prd) - np.argmax(act))
            regime = self.classify_regime(act_peak)
            f_mode = (
                self.classify_failure_mode(ratio, lag_h)
                if act_peak >= self.spike_threshold
                else "Non_Spike"
            )
            diag_rows.append(
                {
                    "window_idx": i,
                    "station": str(stations[i]),
                    "actual_peak_ugm3": act_peak,
                    "predicted_peak_ugm3": prd_peak,
                    "mae_ugm3": float(np.mean(np.abs(act - prd))),
                    "rmse_ugm3": float(np.sqrt(np.mean((act - prd) ** 2))),
                    "peak_capture_ratio": float(ratio),
                    "peak_underpred_ugm3": float(max(0.0, act_peak - prd_peak)),
                    "phase_lag_hours": lag_h,
                    "regime": regime,
                    "failure_mode": f_mode,
                }
            )
        win_df = pd.DataFrame(diag_rows)

        # 2. Tổng hợp 4 chế độ ô nhiễm
        regime_order = [
            "1_Clean (<75)",
            "2_Moderate (75-150)",
            "3_Heavy_Smog (150-250)",
            "4_Severe_Haze (>=250)",
        ]
        reg_rows: List[Dict[str, Any]] = []
        for reg_name in regime_order:
            sub = win_df[win_df["regime"] == reg_name]
            if sub.empty:
                continue
            reg_rows.append(
                {
                    "regime": reg_name,
                    "num_windows": int(len(sub)),
                    "mean_mae_ugm3": round(float(sub["mae_ugm3"].mean()), 2),
                    "mean_rmse_ugm3": round(float(sub["rmse_ugm3"].mean()), 2),
                    "mean_peak_capture_ratio": round(float(sub["peak_capture_ratio"].mean()), 3),
                    "mean_peak_underpred_ugm3": round(float(sub["peak_underpred_ugm3"].mean()), 2),
                    "mean_abs_phase_lag_h": round(float(sub["phase_lag_hours"].abs().mean()), 2),
                }
            )
        regime_df = pd.DataFrame(reg_rows)

        # 3. Cơ cấu 4 dạng lỗi trên Smog Spikes
        spikes_df = win_df[win_df["actual_peak_ugm3"] >= self.spike_threshold]
        tax_rows: List[Dict[str, Any]] = []
        if not spikes_df.empty:
            total_sp = len(spikes_df)
            for fm, grp in spikes_df.groupby("failure_mode"):
                tax_rows.append(
                    {
                        "failure_mode": str(fm),
                        "count": int(len(grp)),
                        "share_of_spikes_pct": round(float(len(grp) / total_sp * 100.0), 2),
                        "mean_mae_ugm3": round(float(grp["mae_ugm3"].mean()), 2),
                        "mean_peak_capture_ratio": round(float(grp["peak_capture_ratio"].mean()), 3),
                    }
                )
        taxonomy_df = pd.DataFrame(tax_rows)

        # 4. Ma trận nhầm lẫn AQI 4 cấp độ
        act_peaks = win_df["actual_peak_ugm3"].to_numpy()
        prd_peaks = win_df["predicted_peak_ugm3"].to_numpy()
        y_true_cls = np.digitize(act_peaks, bins=[75.0, 150.0, 250.0])
        y_pred_cls = np.digitize(prd_peaks, bins=[75.0, 150.0, 250.0])
        cm = np.zeros((4, 4), dtype=int)
        for tc, pc in zip(y_true_cls, y_pred_cls):
            cm[int(tc), int(pc)] += 1

        act_smog = act_peaks >= self.spike_threshold
        prd_smog = prd_peaks >= self.spike_threshold
        tp = int(np.sum(act_smog & prd_smog))
        fn = int(np.sum(act_smog & (~prd_smog)))
        fp = int(np.sum((~act_smog) & prd_smog))
        tn = int(np.sum((~act_smog) & (~prd_smog)))

        hit_rate = tp / max(tp + fn, 1) * 100.0
        miss_rate = fn / max(tp + fn, 1) * 100.0
        false_alarm = fp / max(fp + tn, 1) * 100.0
        precision = tp / max(tp + fp, 1) * 100.0
        f1_smog = (2 * tp) / max(2 * tp + fp + fn, 1)

        act_sev = act_peaks >= 250.0
        prd_sev = prd_peaks >= 250.0
        sev_hit = float(np.sum(act_sev & prd_sev) / max(np.sum(act_sev), 1) * 100.0)

        aqi_summary = {
            "Model": xai_res.model_label,
            "Generation": xai_res.generation,
            "Exact_4Class_Acc_%": round(float(np.mean(y_true_cls == y_pred_cls) * 100.0), 2),
            "Smog_Hit_Rate_Recall_%": round(float(hit_rate), 2),
            "Smog_Miss_Rate_%": round(float(miss_rate), 2),
            "Smog_False_Alarm_%": round(float(false_alarm), 2),
            "Smog_Precision_%": round(float(precision), 2),
            "Smog_F1_Score": round(float(f1_smog), 3),
            "Severe_Haze_Hit_Rate_%": round(float(sev_hit), 2),
            "Overall_MAE_ugm3": round(float(win_df["mae_ugm3"].mean()), 2),
            "Mean_Peak_Capture": round(float(spikes_df["peak_capture_ratio"].mean()), 3)
            if not spikes_df.empty
            else None,
        }

        # 5. Đánh giá < 24h vs = 24h theo từng giờ
        abs_err = np.abs(targs - preds)
        sq_err = (targs - preds) ** 2
        h_steps = targs.shape[1]
        h_last = h_steps - 1
        smog_mask_step = targs >= self.spike_threshold

        step_rows: List[Dict[str, Any]] = []
        for s_i in range(h_steps):
            smog_mae = (
                float(abs_err[smog_mask_step[:, s_i], s_i].mean())
                if np.any(smog_mask_step[:, s_i])
                else float("nan")
            )
            step_rows.append(
                {
                    "model": xai_res.model_label,
                    "lead_hour": s_i + 1,
                    "horizon_group": "< 24h (1-23h)" if (s_i + 1) < h_steps else "= 24h (Step 24)",
                    "mae_ugm3": float(abs_err[:, s_i].mean()),
                    "rmse_ugm3": float(np.sqrt(sq_err[:, s_i].mean())),
                    "smog_mae_ugm3": smog_mae,
                }
            )
        hourly_df = pd.DataFrame(step_rows)

        mae_lt24 = float(abs_err[:, :h_last].mean())
        mae_eq24 = float(abs_err[:, h_last].mean())
        rmse_lt24 = float(np.sqrt(sq_err[:, :h_last].mean()))
        rmse_eq24 = float(np.sqrt(sq_err[:, h_last].mean()))
        deg_pct = (mae_eq24 - mae_lt24) / max(mae_lt24, 1e-6) * 100.0

        act_lt24 = targs[:, :h_last] >= self.spike_threshold
        prd_lt24 = preds[:, :h_last] >= self.spike_threshold
        hit_lt24 = float(np.sum(act_lt24 & prd_lt24) / max(np.sum(act_lt24), 1) * 100.0)

        act_eq24 = targs[:, h_last] >= self.spike_threshold
        prd_eq24 = preds[:, h_last] >= self.spike_threshold
        hit_eq24 = float(np.sum(act_eq24 & prd_eq24) / max(np.sum(act_eq24), 1) * 100.0)

        sub24_summary = {
            "Model": xai_res.model_label,
            "MAE_1_6h": round(float(abs_err[:, 0:6].mean()), 2),
            "MAE_7_12h": round(float(abs_err[:, 6:12].mean()), 2),
            "MAE_13_23h": round(float(abs_err[:, 12:h_last].mean()), 2),
            "MAE_<24h_Overall": round(mae_lt24, 2),
            "MAE_=24h_Exact": round(mae_eq24, 2),
            "MAE_Degradation_%": round(deg_pct, 2),
            "RMSE_<24h": round(rmse_lt24, 2),
            "RMSE_=24h": round(rmse_eq24, 2),
            "Smog_Hit_<24h_%": round(hit_lt24, 2),
            "Smog_Hit_=24h_%": round(hit_eq24, 2),
        }

        return SmogErrorAnalysisResult(
            model_label=xai_res.model_label,
            generation=xai_res.generation,
            shap_vs_ig_agreement=self.compute_shap_ig_agreement(xai_res),
            window_diagnostics_df=win_df,
            regime_metrics_df=regime_df,
            failure_taxonomy_df=taxonomy_df,
            confusion_matrix_4x4=cm,
            aqi_warning_summary=aqi_summary,
            hourly_curve_df=hourly_df,
            sub24_vs_24_summary=sub24_summary,
        )

    @staticmethod
    def save_reports(
        xai_results: Dict[str, ModelXAIResult],
        err_results: Dict[str, SmogErrorAnalysisResult],
        output_dir: Path | str,
    ) -> Path:
        """Lưu các bảng tổng hợp XAI & AQI (JSON + CSV) vào thư mục `outputs/reports/xai_analysis`."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        summary_payload: Dict[str, Any] = {"models": {}}
        for label, err in err_results.items():
            xr = xai_results[label]
            summary_payload["models"][label] = {
                "generation": err.generation,
                "shap_vs_ig_agreement": err.shap_vs_ig_agreement,
                "aqi_warning_summary": err.aqi_warning_summary,
                "sub24_vs_24_summary": err.sub24_vs_24_summary,
                "mean_ig_delta_ugm3": round(float(np.mean(np.abs(xr.ig_deltas))), 4)
                if xr.ig_deltas is not None
                else None,
                "ig_top10_variables": xr.ig_logical_df.head(10)[
                    ["variable", "importance_share_pct", "signed_corr", "direction_label"]
                ].to_dict(orient="records")
                if not xr.ig_logical_df.empty
                else [],
                "shap_top10_variables": xr.shap_logical_df.head(10)[
                    ["variable", "importance_share_pct", "signed_corr", "direction_label"]
                ].to_dict(orient="records")
                if not xr.shap_logical_df.empty
                else [],
            }

        json_path = out_path / "multi_model_xai_summary.json"
        json_path.write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        aqi_df = pd.DataFrame([e.aqi_warning_summary for e in err_results.values()])
        aqi_df.to_csv(out_path / "aqi_warning_comparison.csv", index=False, encoding="utf-8-sig")

        sub24_df = pd.DataFrame([e.sub24_vs_24_summary for e in err_results.values()])
        sub24_df.to_csv(out_path / "sub24_vs_24_comparison.csv", index=False, encoding="utf-8-sig")
        return json_path

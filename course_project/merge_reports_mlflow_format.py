"""
Gộp toàn bộ kết quả thực nghiệm CSV trong `outputs/reports` (và `outputs/ablation`)
thành một tệp CSV duy nhất có cấu trúc 25 cột chuẩn MLflow Runs Export,
tương thích 100% với `mlflow_runs_export_261201_1806.csv` để đối chiếu trực tiếp.
"""

from __future__ import annotations

import argparse
import math
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

MLFLOW_EXPORT_COLUMNS: List[str] = [
    "Start Time",
    "Duration",
    "Run ID",
    "Name",
    "Source Name",
    "Status",
    "params.horizon",
    "params.in_features",
    "params.mode",
    "params.model",
    "params.seed",
    "params.stage",
    "params.station",
    "metrics.best_val_score",
    "metrics.dev_mse",
    "metrics.test_mae",
    "metrics.test_mse",
    "metrics.test_rmse",
    "metrics.train_dev_mse",
    "metrics.train_mse",
    "tags.horizon",
    "tags.mlflow.source.name",
    "tags.model",
    "tags.recovery_source",
    "tags.seed",
]

UUID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def _deterministic_run_id(stage: str, recovery_source: str, run_name: str) -> str:
    """Tạo Run ID 32 ký tự hex ổn định theo `(stage, recovery_source, run_name)`."""
    key = f"{stage}::{recovery_source}::{run_name}"
    return uuid.uuid5(UUID_NAMESPACE, key).hex


def _format_duration(seconds: Any) -> Any:
    """Định dạng thời gian chạy sang chuỗi `<s:.1f>s` giống MLflow Export."""
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return np.nan
    try:
        val = float(seconds)
        if math.isnan(val):
            return np.nan
        return f"{val:.1f}s"
    except (TypeError, ValueError):
        return np.nan


def _infer_mode_and_horizon(filename: str) -> tuple[Optional[str], Optional[int]]:
    """Suy luận `mode` (`multivariate`/`univariate`) và `horizon` từ tên tệp."""
    stem = Path(filename).stem.lower()
    mode: Optional[str] = None
    if "univariate" in stem:
        mode = "univariate"
    elif "multivariate" in stem:
        mode = "multivariate"

    m_h = re.search(r"(?:^|[_-])h(\d+)(?:$|[_-])", stem)
    horizon: Optional[int] = int(m_h.group(1)) if m_h else None
    return mode, horizon


def _convert_pretrain_runs(
    df: pd.DataFrame, csv_path: Path, start_time: str
) -> List[Dict[str, Any]]:
    """Chuyển đổi `global_pretrain_runs_*.csv` sang bản ghi MLflow `stage=pretrain`."""
    inferred_mode, inferred_h = _infer_mode_and_horizon(csv_path.name)
    records: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        model = str(row.get("model", "")).strip()
        mode = str(row.get("mode", inferred_mode or "multivariate")).strip()
        horizon = int(row.get("horizon", inferred_h or 0))
        seed = int(float(row["seed"])) if pd.notna(row.get("seed")) else 42
        station = (
            str(row.get("station", "ALL_12_STATIONS")).strip() or "ALL_12_STATIONS"
        )

        run_name = f"pretrain_{model}_{mode}_H{horizon}_seed{seed}"
        test_mse = float(row["test_mse"]) if pd.notna(row.get("test_mse")) else np.nan
        test_rmse = (
            float(row["test_rmse"])
            if pd.notna(row.get("test_rmse"))
            else (math.sqrt(max(test_mse, 0.0)) if not math.isnan(test_mse) else np.nan)
        )

        records.append(
            {
                "Start Time": start_time,
                "Duration": _format_duration(row.get("train_time_sec")),
                "Run ID": _deterministic_run_id("pretrain", csv_path.name, run_name),
                "Name": run_name,
                "Source Name": "training_loop.py",
                "Status": "FINISHED",
                "params.horizon": horizon,
                "params.in_features": (
                    float(row["in_features"])
                    if pd.notna(row.get("in_features"))
                    else np.nan
                ),
                "params.mode": mode,
                "params.model": model,
                "params.seed": float(seed),
                "params.stage": "pretrain",
                "params.station": station,
                "metrics.best_val_score": (
                    float(row["best_val_score"])
                    if pd.notna(row.get("best_val_score"))
                    else np.nan
                ),
                "metrics.dev_mse": (
                    float(row["dev_mse"]) if pd.notna(row.get("dev_mse")) else np.nan
                ),
                "metrics.test_mae": (
                    float(row["test_mae"]) if pd.notna(row.get("test_mae")) else np.nan
                ),
                "metrics.test_mse": test_mse,
                "metrics.test_rmse": test_rmse,
                "metrics.train_dev_mse": (
                    float(row["train_dev_mse"])
                    if pd.notna(row.get("train_dev_mse"))
                    else np.nan
                ),
                "metrics.train_mse": (
                    float(row["train_mse"])
                    if pd.notna(row.get("train_mse"))
                    else np.nan
                ),
                "tags.horizon": horizon,
                "tags.mlflow.source.name": "training_loop.py",
                "tags.model": model,
                "tags.recovery_source": csv_path.name,
                "tags.seed": float(seed),
            }
        )
    return records


def _convert_finetune_by_station(
    df: pd.DataFrame,
    csv_path: Path,
    start_time: str,
    include_finetune_test_metrics: bool = False,
) -> List[Dict[str, Any]]:
    """Chuyển đổi `before_vs_after_by_station_*.csv` sang bản ghi MLflow `stage=finetune`."""
    inferred_mode, inferred_h = _infer_mode_and_horizon(csv_path.name)
    records: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        model = str(row.get("model", "")).strip()
        station = str(row.get("station", "")).strip()
        mode = str(row.get("mode", inferred_mode or "multivariate")).strip()
        horizon = int(row.get("horizon", inferred_h or 0))
        seed = int(float(row["seed"])) if pd.notna(row.get("seed")) else 42

        run_name = f"finetune_{model}_{station}_{mode}_H{horizon}_seed{seed}"

        dev_mse = (
            float(row["after_dev_mse"])
            if pd.notna(row.get("after_dev_mse"))
            else (float(row["dev_mse"]) if pd.notna(row.get("dev_mse")) else np.nan)
        )
        train_dev_mse = (
            float(row["after_train_dev_mse"])
            if pd.notna(row.get("after_train_dev_mse"))
            else (
                float(row["train_dev_mse"])
                if pd.notna(row.get("train_dev_mse"))
                else np.nan
            )
        )
        train_mse = (
            float(row["after_train_mse"])
            if pd.notna(row.get("after_train_mse"))
            else (float(row["train_mse"]) if pd.notna(row.get("train_mse")) else np.nan)
        )

        test_mae = np.nan
        test_mse = np.nan
        test_rmse = np.nan
        if include_finetune_test_metrics:
            if pd.notna(row.get("after_mae")):
                test_mae = float(row["after_mae"])
            if pd.notna(row.get("after_mse")):
                test_mse = float(row["after_mse"])
            if pd.notna(row.get("after_rmse")):
                test_rmse = float(row["after_rmse"])

        records.append(
            {
                "Start Time": start_time,
                "Duration": _format_duration(row.get("finetune_time_sec")),
                "Run ID": _deterministic_run_id("finetune", csv_path.name, run_name),
                "Name": run_name,
                "Source Name": "fine_tune.py",
                "Status": "FINISHED",
                "params.horizon": horizon,
                "params.in_features": np.nan,
                "params.mode": mode,
                "params.model": model,
                "params.seed": float(seed),
                "params.stage": "finetune",
                "params.station": station,
                "metrics.best_val_score": np.nan,
                "metrics.dev_mse": dev_mse,
                "metrics.test_mae": test_mae,
                "metrics.test_mse": test_mse,
                "metrics.test_rmse": test_rmse,
                "metrics.train_dev_mse": train_dev_mse,
                "metrics.train_mse": train_mse,
                "tags.horizon": horizon,
                "tags.mlflow.source.name": "fine_tune.py",
                "tags.model": model,
                "tags.recovery_source": csv_path.name,
                "tags.seed": float(seed),
            }
        )
    return records


def _convert_ablation_table(
    df: pd.DataFrame, csv_path: Path, start_time: str
) -> List[Dict[str, Any]]:
    """Chuyển đổi `ablation1_*.csv`, `ablation2_*.csv`, `ablation3_*.csv` sang `stage=ablation`."""
    stem = csv_path.stem
    _, inferred_h = _infer_mode_and_horizon(csv_path.name)
    records: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        raw_model = row.get("model")
        has_model = pd.notna(raw_model) and str(raw_model).strip() != ""
        model_str = str(raw_model).strip() if has_model else ""
        horizon = int(row.get("horizon", inferred_h or 0))

        run_name = f"ablation_{stem}_{model_str}_H{horizon}"

        records.append(
            {
                "Start Time": start_time,
                "Duration": np.nan,
                "Run ID": _deterministic_run_id("ablation", csv_path.name, run_name),
                "Name": run_name,
                "Source Name": csv_path.name,
                "Status": "FINISHED",
                "params.horizon": horizon,
                "params.in_features": np.nan,
                "params.mode": np.nan,
                "params.model": model_str if has_model else np.nan,
                "params.seed": np.nan,
                "params.stage": "ablation",
                "params.station": np.nan,
                "metrics.best_val_score": np.nan,
                "metrics.dev_mse": np.nan,
                "metrics.test_mae": np.nan,
                "metrics.test_mse": np.nan,
                "metrics.test_rmse": np.nan,
                "metrics.train_dev_mse": np.nan,
                "metrics.train_mse": np.nan,
                "tags.horizon": horizon,
                "tags.mlflow.source.name": csv_path.name,
                "tags.model": model_str if has_model else np.nan,
                "tags.recovery_source": csv_path.name,
                "tags.seed": np.nan,
            }
        )
    return records


def merge_reports_to_mlflow_schema(
    search_dirs: Sequence[Path],
    output_path: Path,
    start_time: Optional[str] = None,
    include_finetune_test_metrics: bool = False,
) -> pd.DataFrame:
    """Quét các thư mục báo cáo, chuẩn hóa 25 cột chuẩn MLflow Export và xuất CSV."""
    ts_str = start_time or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out_resolved = Path(output_path).resolve()

    csv_files: List[Path] = []
    seen_paths: set[Path] = set()
    for folder in search_dirs:
        p_dir = Path(folder)
        if not p_dir.exists():
            continue
        for f in sorted(p_dir.rglob("*.csv")):
            resolved = f.resolve()
            if resolved == out_resolved or resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            csv_files.append(f)

    if not csv_files:
        raise FileNotFoundError(
            f"Không tìm thấy tệp CSV nào trong các thư mục: {[str(d) for d in search_dirs]}"
        )

    pretrain_records: List[Dict[str, Any]] = []
    finetune_records: List[Dict[str, Any]] = []
    ablation_records: List[Dict[str, Any]] = []
    skipped_files: List[str] = []

    for csv_path in csv_files:
        name_low = csv_path.name.lower()
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            skipped_files.append(f"{csv_path.name} (lỗi đọc: {exc})")
            continue

        if df.empty:
            skipped_files.append(f"{csv_path.name} (rỗng)")
            continue

        if name_low.startswith("global_pretrain_runs_"):
            rows = _convert_pretrain_runs(df, csv_path, ts_str)
            pretrain_records.extend(rows)
            print(f"[PRETRAIN] {csv_path.name} -> {len(rows)} dòng")
        elif name_low.startswith("before_vs_after_by_station_"):
            rows = _convert_finetune_by_station(
                df,
                csv_path,
                ts_str,
                include_finetune_test_metrics=include_finetune_test_metrics,
            )
            finetune_records.extend(rows)
            print(f"[FINETUNE] {csv_path.name} -> {len(rows)} dòng")
        elif re.match(r"^ablation[123]_", name_low):
            rows = _convert_ablation_table(df, csv_path, ts_str)
            ablation_records.extend(rows)
            print(f"[ABLATION] {csv_path.name} -> {len(rows)} dòng")
        else:
            skipped_files.append(
                f"{csv_path.name} (bảng tổng hợp phụ, không thuộc 280 runs MLflow)"
            )

    all_records = pretrain_records + finetune_records + ablation_records
    if not all_records:
        raise ValueError("Không trích xuất được bản ghi nào khớp mẫu MLflow Export.")

    merged_df = pd.DataFrame(all_records, columns=MLFLOW_EXPORT_COLUMNS)
    merged_df = merged_df.drop_duplicates(subset=["params.stage", "Name"]).reset_index(
        drop=True
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(out_path, index=False, encoding="utf-8")

    print("\n" + "=" * 76)
    print(f"[HOÀN TẤT] Đã xuất tệp chuẩn MLflow: {out_path}")
    print(
        f"Tổng số dòng: {len(merged_df)} "
        f"(pretrain={len(pretrain_records)}, finetune={len(finetune_records)}, ablation={len(ablation_records)})"
    )
    if skipped_files:
        print(f"Các tệp bỏ qua ({len(skipped_files)}): {', '.join(skipped_files)}")
    print("=" * 76)
    return merged_df


def compare_with_reference_csv(merged_df: pd.DataFrame, ref_csv: Path) -> None:
    """Đối chiếu trực tiếp bảng vừa gộp với tệp tham chiếu `mlflow_runs_export_*.csv`."""
    if not ref_csv.exists():
        print(f"[CẢNH BÁO] Không tìm thấy tệp đối chiếu: {ref_csv}")
        return

    ref_df = pd.read_csv(ref_csv)
    print("\n" + "=" * 76)
    print(f"ĐỐI CHIẾU VỚI TỆP MẪU: {ref_csv.name}")
    print("=" * 76)
    print(
        f"• Số cột: merged={len(merged_df.columns)} vs. reference={len(ref_df.columns)}"
    )
    print(
        f"• Khớp thứ tự & tên 25 cột: {list(merged_df.columns) == list(ref_df.columns)}"
    )
    print(f"• Số dòng: merged={len(merged_df)} vs. reference={len(ref_df)}")

    merged_names = set(merged_df["Name"].astype(str))
    ref_names = set(ref_df["Name"].astype(str))
    only_in_merged = sorted(merged_names - ref_names)
    only_in_ref = sorted(ref_names - merged_names)
    print(f"• Số run trùng khớp tên (`Name`): {len(merged_names & ref_names)}")
    if only_in_merged:
        print(f"  + Chỉ có trong bản mới ({len(only_in_merged)}): {only_in_merged[:5]}")
    if only_in_ref:
        print(
            f"  + Chỉ có trong bản tham chiếu ({len(only_in_ref)}): {only_in_ref[:5]}"
        )

    metric_cols = [
        "metrics.best_val_score",
        "metrics.dev_mse",
        "metrics.test_mae",
        "metrics.test_mse",
        "metrics.test_rmse",
        "metrics.train_dev_mse",
        "metrics.train_mse",
    ]
    joined = pd.merge(
        merged_df[["Name", "params.stage"] + metric_cols],
        ref_df[["Name", "params.stage"] + metric_cols],
        on=["Name", "params.stage"],
        suffixes=("_new", "_ref"),
    )
    if not joined.empty:
        print(
            "\n• Sai lệch tuyệt đối lớn nhất (Max |New - Ref|) trên các run trùng tên:"
        )
        for col in metric_cols:
            diff = (joined[f"{col}_new"] - joined[f"{col}_ref"]).abs().dropna()
            if diff.empty:
                print(f"  - {col:<24}: NaN (không có giá trị so sánh)")
            else:
                print(f"  - {col:<24}: {diff.max():.6e}")
    print("=" * 76)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gộp CSV trong outputs/reports theo đúng schema 25 cột của MLflow Export."
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("outputs/reports"),
        help="Thư mục báo cáo chính (mặc định: outputs/reports).",
    )
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=Path("outputs/ablation"),
        help="Thư mục chứa các bảng ablation1..3 (mặc định: outputs/ablation).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reports/merged_mlflow_format.csv"),
        help="Đường dẫn tệp CSV đầu ra (mặc định: outputs/reports/merged_mlflow_format.csv).",
    )
    parser.add_argument(
        "--compare-with",
        type=Path,
        default=None,
        help="Đường dẫn tệp MLflow Export gốc (ví dụ: mlflow_runs_export_261201_1806.csv) để so sánh tự động.",
    )
    parser.add_argument(
        "--include-finetune-test-metrics",
        action="store_true",
        help="Điền thêm `after_mae`, `after_mse`, `after_rmse` vào các dòng `finetune` (mặc định để NaN giống file export gốc).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    merged = merge_reports_to_mlflow_schema(
        search_dirs=[args.reports_dir, args.ablation_dir],
        output_path=args.output,
        include_finetune_test_metrics=args.include_finetune_test_metrics,
    )
    if args.compare_with is not None:
        compare_with_reference_csv(merged, args.compare_with)

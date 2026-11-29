"""
Công cụ kiểm tra toàn vẹn, giải nén và khôi phục nhật ký thực nghiệm (`mlflow_runs_export.csv`)
từ gói sao lưu `.zip` của dự án DL-PM25-BJ.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional
import zipfile

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.exp_backup import MLflowLogExporter


@dataclass
class BackupInspectionReport:
    """Báo cáo thống kê cấu trúc bên trong gói nén `.zip` sao lưu."""

    zip_path: Path
    total_files: int
    uncompressed_bytes: int
    group_counts: Dict[str, int]
    has_mlflow_runs: bool
    has_report_csvs: bool


class BackupInspector:
    """
    Lớp kiểm tra tính toàn vẹn của tệp `.zip` sao lưu và thống kê phân nhóm tài nguyên.
    """

    GROUPS: tuple[str, ...] = (
        "mlruns/",
        "outputs/logs/",
        "outputs/ablation/",
        "outputs/reports/",
        "outputs/checkpoints/",
        "docs/",
    )

    def __init__(self, zip_path: str | Path) -> None:
        """
        Khởi tạo trình kiểm tra cho tệp `.zip` chỉ định.

        Tham số:
            zip_path (str | Path): Đường dẫn tệp sao lưu `.zip`.
        """
        self.zip_path = Path(zip_path)

    def inspect(self) -> BackupInspectionReport:
        """
        Kiểm tra cấu trúc ZIP hợp lệ, thống kê số tệp theo nhóm và xác minh nguồn log.

        Trả về:
            BackupInspectionReport: Đối tượng chứa kết quả kiểm tra toàn vẹn.
        """
        if not self.zip_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp sao lưu: {self.zip_path}")

        counts: Dict[str, int] = {g.rstrip("/"): 0 for g in self.GROUPS}
        counts["other"] = 0
        total_files = 0
        uncompressed_bytes = 0
        has_mlflow_runs = False
        has_report_csvs = False

        with zipfile.ZipFile(self.zip_path, "r") as zf:
            bad_entry = zf.testzip()
            if bad_entry is not None:
                raise zipfile.BadZipFile(
                    f"Phát hiện tệp lỗi CRC trong gói nén ZIP: {bad_entry}"
                )

            for info in zf.infolist():
                if info.is_dir():
                    continue
                total_files += 1
                uncompressed_bytes += info.file_size
                norm = info.filename.replace("\\", "/")

                matched = False
                for g in self.GROUPS:
                    if norm.startswith(g):
                        counts[g.rstrip("/")] += 1
                        matched = True
                        break
                if not matched:
                    counts["other"] += 1

                if norm.startswith("mlruns/") and (
                    norm.endswith("/meta.yaml") or norm.endswith("mlflow.db")
                ):
                    has_mlflow_runs = True
                if norm.endswith(".csv") and (
                    norm.startswith("outputs/logs/")
                    or norm.startswith("outputs/ablation/")
                    or norm.startswith("outputs/reports/")
                ):
                    has_report_csvs = True

        return BackupInspectionReport(
            zip_path=self.zip_path,
            total_files=total_files,
            uncompressed_bytes=uncompressed_bytes,
            group_counts=counts,
            has_mlflow_runs=has_mlflow_runs,
            has_report_csvs=has_report_csvs,
        )


class BackupExtractor:
    """
    Lớp giải nén an toàn gói `.zip` vào thư mục đích và hỗ trợ đồng bộ vào `outputs/`.
    """

    def __init__(self, zip_path: str | Path) -> None:
        """
        Khởi tạo trình giải nén từ tệp `.zip`.

        Tham số:
            zip_path (str | Path): Đường dẫn tệp `.zip` nguồn.
        """
        self.zip_path = Path(zip_path)

    def extract(
        self,
        extract_dir: str | Path,
        merge_to_outputs: bool = False,
        outputs_root: str | Path = "outputs",
    ) -> Path:
        """
        Giải nén toàn bộ nội dung gói `.zip` (chống Zip Slip) và tùy chọn gộp vào `outputs/`.

        Tham số:
            extract_dir (str | Path): Thư mục đích để giải nén.
            merge_to_outputs (bool): Nếu `True`, đồng bộ các thư mục `logs/`, `ablation/`,
                `reports/`, `checkpoints/` vào `outputs_root`.
            outputs_root (str | Path): Thư mục `outputs/` chuẩn của dự án.

        Trả về:
            Path: Đường dẫn tuyệt đối tới thư mục đã giải nén.
        """
        dest = Path(extract_dir).resolve()
        dest.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(self.zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                target = (dest / info.filename).resolve()
                if not str(target).startswith(str(dest)):
                    raise ValueError(f"Đường dẫn không an toàn trong ZIP: {info.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)

        if merge_to_outputs:
            out_root = Path(outputs_root).resolve()
            extracted_out = dest / "outputs"
            for sub in ("logs", "ablation", "reports", "checkpoints"):
                src_sub = extracted_out / sub
                if not src_sub.exists():
                    continue
                for fp in src_sub.rglob("*"):
                    if not fp.is_file() or fp.name == ".gitkeep":
                        continue
                    rel = fp.relative_to(src_sub)
                    dst_fp = out_root / sub / rel
                    dst_fp.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(fp, dst_fp)

        return dest


class MLflowRecoveryExporter:
    """
    Lớp tái tạo `outputs/mlflow_runs_export.csv` chuẩn `Raw_MLflow_Logs` từ thư mục đã giải nén,
    tự động dự phòng tổng hợp từ `outputs/reports/`, `outputs/logs/` và `outputs/ablation/`
    nếu `mlruns/` không có run gốc.
    """

    def __init__(self, extracted_dir: str | Path) -> None:
        """
        Khởi tạo bộ khôi phục từ thư mục sao lưu đã giải nén.

        Tham số:
            extracted_dir (str | Path): Thư mục chứa dữ liệu giải nén (`mlruns/`, `outputs/`).
        """
        self.extracted_dir = Path(extracted_dir)

    @staticmethod
    def _synthetic_run_id(seed_text: str) -> str:
        """Sinh Run ID 32 ký tự hex tất định cho bản ghi tổng hợp từ CSV báo cáo."""
        return hashlib.md5(seed_text.encode("utf-8")).hexdigest()

    def _recover_from_csv_reports(self) -> pd.DataFrame:
        """
        Tổng hợp các bảng kết quả Pre-train (`global_pretrain_runs_*.csv`) và Fine-tune
        (`before_vs_after_by_station_*.csv`) thành bảng chuẩn `Raw_MLflow_Logs`.
        """
        rows: List[Dict[str, Any]] = []
        outputs_dir = self.extracted_dir / "outputs"
        reports_dir = outputs_dir / "reports"
        fallback_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        if reports_dir.exists():
            # 1. Phục hồi các run Pre-training (đa mô hình, đa horizon, đa seed)
            for csv_p in sorted(reports_dir.glob("global_pretrain_runs_*.csv")):
                try:
                    df = pd.read_csv(csv_p)
                except Exception:
                    continue
                for idx, rec in df.iterrows():
                    model = str(rec.get("model", ""))
                    mode = str(rec.get("mode", "multivariate"))
                    horizon = rec.get("horizon", "")
                    seed = rec.get("seed", "")
                    run_name = f"pretrain_{model}_{mode}_H{horizon}_seed{seed}"
                    dur = rec.get("train_time_sec", "")
                    dur_str = f"{float(dur):.1f}s" if pd.notna(dur) and dur != "" else ""
                    rows.append(
                        {
                            "Start Time": fallback_ts,
                            "Duration": dur_str,
                            "Run ID": self._synthetic_run_id(f"{csv_p.name}:{idx}:{run_name}"),
                            "Name": run_name,
                            "Source Name": "training_loop.py",
                            "Status": "FINISHED",
                            "params.stage": "pretrain",
                            "params.model": model,
                            "params.mode": mode,
                            "params.horizon": horizon,
                            "params.seed": seed,
                            "params.station": "ALL_12_STATIONS",
                            "params.in_features": rec.get("in_features", ""),
                            "metrics.train_mse": rec.get("train_mse", ""),
                            "metrics.train_dev_mse": rec.get("train_dev_mse", ""),
                            "metrics.dev_mse": rec.get("dev_mse", ""),
                            "metrics.test_mse": rec.get("test_mse", ""),
                            "metrics.test_rmse": rec.get("test_rmse", ""),
                            "metrics.test_mae": rec.get("test_mae", ""),
                            "metrics.best_val_score": rec.get("best_val_score", ""),
                            "tags.mlflow.source.name": "training_loop.py",
                            "tags.recovery_source": csv_p.name,
                            "tags.model": model,
                            "tags.horizon": str(horizon),
                            "tags.seed": str(seed),
                        }
                    )

            # 2. Phục hồi các run Fine-tuning từng trạm
            for csv_p in sorted(reports_dir.glob("before_vs_after_by_station_*.csv")):
                try:
                    df = pd.read_csv(csv_p)
                except Exception:
                    continue
                for idx, rec in df.iterrows():
                    model = str(rec.get("model", ""))
                    station = str(rec.get("station", ""))
                    mode = str(rec.get("mode", "multivariate"))
                    horizon = rec.get("horizon", "")
                    seed = rec.get("seed", 42)
                    run_name = f"finetune_{model}_{station}_{mode}_H{horizon}_seed{seed}"
                    dur = rec.get("finetune_time_sec", "")
                    dur_str = f"{float(dur):.1f}s" if pd.notna(dur) and dur != "" else ""
                    rows.append(
                        {
                            "Start Time": fallback_ts,
                            "Duration": dur_str,
                            "Run ID": self._synthetic_run_id(f"{csv_p.name}:{idx}:{run_name}"),
                            "Name": run_name,
                            "Source Name": "fine_tune.py",
                            "Status": "FINISHED",
                            "params.stage": "finetune",
                            "params.model": model,
                            "params.mode": mode,
                            "params.horizon": horizon,
                            "params.seed": seed,
                            "params.station": station,
                            "params.in_features": "",
                            "metrics.train_mse": rec.get("after_train_mse", ""),
                            "metrics.train_dev_mse": rec.get("after_train_dev_mse", ""),
                            "metrics.dev_mse": rec.get("after_dev_mse", ""),
                            "metrics.test_mse": rec.get("after_test_mse", ""),
                            "metrics.test_rmse": rec.get("after_test_rmse", ""),
                            "metrics.test_mae": rec.get("after_test_mae", ""),
                            "metrics.best_val_score": rec.get("after_test_mse", ""),
                            "tags.mlflow.source.name": "fine_tune.py",
                            "tags.recovery_source": csv_p.name,
                            "tags.model": model,
                            "tags.horizon": str(horizon),
                            "tags.seed": str(seed),
                        }
                    )

        # 3. Nếu chưa có trong reports/, quét trực tiếp outputs/logs/
        if not rows and (outputs_dir / "logs").exists():
            for log_csv in sorted((outputs_dir / "logs").glob("*.csv")):
                try:
                    df_l = pd.read_csv(log_csv)
                except Exception:
                    continue
                if df_l.empty:
                    continue
                last_row = df_l.iloc[-1]
                rows.append(
                    {
                        "Start Time": fallback_ts,
                        "Duration": "",
                        "Run ID": self._synthetic_run_id(log_csv.name),
                        "Name": log_csv.stem,
                        "Source Name": log_csv.name,
                        "Status": "FINISHED",
                        "params.stage": "log_recovery",
                        "params.model": "",
                        "params.mode": "",
                        "params.horizon": "",
                        "params.seed": "",
                        "params.station": "",
                        "params.in_features": "",
                        "metrics.train_mse": last_row.get("train_loss", ""),
                        "metrics.train_dev_mse": last_row.get("train_dev_mse", ""),
                        "metrics.dev_mse": last_row.get("dev_mse", ""),
                        "metrics.test_mse": "",
                        "metrics.test_rmse": "",
                        "metrics.test_mae": "",
                        "metrics.best_val_score": last_row.get("val_score", ""),
                        "tags.mlflow.source.name": log_csv.name,
                        "tags.recovery_source": log_csv.name,
                        "tags.model": "",
                        "tags.horizon": "",
                        "tags.seed": "",
                    }
                )

        if not rows:
            return pd.DataFrame(columns=MLflowLogExporter.BASE_COLUMNS)

        df_out = pd.DataFrame(rows)
        param_cols = sorted([c for c in df_out.columns if c.startswith("params.")])
        metric_cols = sorted([c for c in df_out.columns if c.startswith("metrics.")])
        tag_cols = sorted([c for c in df_out.columns if c.startswith("tags.")])
        ordered = MLflowLogExporter.BASE_COLUMNS + param_cols + metric_cols + tag_cols
        return df_out[ordered]

    def recover_to_csv(self, output_csv: str | Path = "outputs/mlflow_runs_export.csv") -> pd.DataFrame:
        """
        Xuất `mlflow_runs_export.csv` từ `mlruns/` giải nén hoặc tự động tổng hợp từ CSV báo cáo.

        Tham số:
            output_csv (str | Path): Đường dẫn tệp CSV đầu ra.

        Trả về:
            pd.DataFrame: Bảng runs đã khôi phục.
        """
        mlruns_sub = self.extracted_dir / "mlruns"
        df = pd.DataFrame()
        if mlruns_sub.exists():
            exporter = MLflowLogExporter(mlruns_sub)
            if exporter._has_mlflow_runs(mlruns_sub):
                df = exporter.collect_runs()

        source_kind = "mlruns/"
        if df.empty:
            df = self._recover_from_csv_reports()
            source_kind = "CSV báo cáo (outputs/reports & logs)"

        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8")

        models = (
            sorted({str(x) for x in df["params.model"].dropna().tolist() if str(x).strip()})
            if "params.model" in df.columns
            else []
        )
        horizons = (
            sorted({str(x) for x in df["params.horizon"].dropna().tolist() if str(x).strip()})
            if "params.horizon" in df.columns
            else []
        )
        print(f"[RECOVERED] Nguồn: {source_kind} -> {len(df)} runs đã ghi ra: {out_path}")
        print(f"[SUMMARY] Mô hình: {models} | Khung dự báo H: {horizons}")
        return df


def _find_latest_backup_zip(outputs_dir: Path) -> Path:
    """Tìm tệp `dl_pm25_bj_backup_*.zip` mới nhất trong `outputs/` hoặc `backups/`."""
    candidates = list(outputs_dir.glob("dl_pm25_bj_backup_*.zip")) + list(
        Path("backups").glob("dl_pm25_bj_backup_*.zip")
    )
    if not candidates:
        raise FileNotFoundError(
            "Không tìm thấy tệp dl_pm25_bj_backup_*.zip trong outputs/ hoặc backups/."
        )
    return sorted(candidates)[-1]


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho tác vụ kiểm tra, giải nén và khôi phục log."""
    parser = argparse.ArgumentParser(
        description="Kiểm tra, giải nén và khôi phục mlflow_runs_export.csv từ gói backup .zip."
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="Đường dẫn tới tệp .zip sao lưu (mặc định tự tìm dl_pm25_bj_backup_*.zip mới nhất).",
    )
    parser.add_argument(
        "--extract-dir",
        type=Path,
        default=None,
        help="Thư mục giải nén (mặc định: outputs/extracted_backup_<tag>/).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/mlflow_runs_export.csv"),
        help="Đường dẫn xuất tệp mlflow_runs_export.csv.",
    )
    parser.add_argument(
        "--merge-to-outputs",
        action="store_true",
        help="Đồng bộ trực tiếp logs/, ablation/, reports/, checkpoints/ vào outputs/.",
    )
    return parser.parse_args()


def main() -> None:
    """Điểm vào chính thực thi 3 bước: Kiểm tra -> Giải nén -> Khôi phục CSV MLflow."""
    args = parse_args()
    zip_path = args.zip_path or _find_latest_backup_zip(Path("outputs"))

    inspector = BackupInspector(zip_path)
    report = inspector.inspect()
    mb_size = report.uncompressed_bytes / (1024.0 * 1024.0)
    print("=" * 72)
    print(f"[INSPECT] Gói nén: {report.zip_path}")
    print(
        f"[INSPECT] Tổng số tệp: {report.total_files} | "
        f"Dung lượng giải nén: {mb_size:.2f} MB"
    )
    print(f"[INSPECT] Phân nhóm: {report.group_counts}")
    print(
        f"[INSPECT] Có MLflow runs gốc: {report.has_mlflow_runs} | "
        f"Có CSV báo cáo: {report.has_report_csvs}"
    )
    print("=" * 72)

    if args.extract_dir is not None:
        extract_dir = args.extract_dir
    else:
        stem_tag = zip_path.stem.replace("dl_pm25_bj_backup_", "")
        extract_dir = Path("outputs") / f"extracted_backup_{stem_tag}"

    extractor = BackupExtractor(zip_path)
    extracted_path = extractor.extract(
        extract_dir=extract_dir,
        merge_to_outputs=args.merge_to_outputs,
        outputs_root=Path("outputs"),
    )
    print(f"[EXTRACTED] Đã giải nén an toàn tại: {extracted_path}")

    recovery = MLflowRecoveryExporter(extracted_path)
    recovery.recover_to_csv(output_csv=args.output_csv)


if __name__ == "__main__":
    main()


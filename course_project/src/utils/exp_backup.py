"""
Mô-đun tiện ích ghi nhận MLflow, xuất CSV chuẩn `Raw_MLflow_Logs` và đóng gói
sao lưu nhật ký thực nghiệm cho dự án DL-PM25-BJ (Colab / Kaggle / Local).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import zipfile

import pandas as pd
import yaml


def load_env_file(env_path: str | Path = ".env") -> Dict[str, str]:
    """
    Nạp các biến môi trường từ tệp `.env` (dùng `python-dotenv` nếu có, hoặc parser tích hợp)
    mà không ghi đè các biến đã tồn tại trong `os.environ`.

    Tham số:
        env_path (str | Path): Đường dẫn tệp `.env`.

    Trả về:
        Dict[str, str]: Từ điển tên biến và giá trị đã nạp từ `.env`.
    """
    loaded: Dict[str, str] = {}
    target = Path(env_path)
    if not target.exists():
        return loaded

    try:
        from dotenv import dotenv_values  # type: ignore

        raw_map = dotenv_values(target)
        for k, v in raw_map.items():
            if k and v is not None:
                loaded[str(k)] = str(v)
                os.environ.setdefault(str(k), str(v))
        return loaded
    except Exception:
        pass

    for line in target.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            loaded[key] = val
            os.environ.setdefault(key, val)
    return loaded


class MLflowRunLogger:
    """
    Lớp bao bọc ghi nhận thực nghiệm MLflow an toàn theo biến môi trường `MLFLOW_TRACKING_URI`.

    Nếu thư viện `mlflow` chưa được cài đặt hoặc cấu hình URI gặp sự cố, lớp tự động
    bỏ qua mà không làm gián đoạn quá trình huấn luyện.
    """

    def __init__(
        self,
        experiment_name: Optional[str] = None,
        tracking_uri: Optional[str] = None,
    ) -> None:
        """
        Khởi tạo logger MLflow với tên thí nghiệm và Tracking URI động.

        Tham số:
            experiment_name (Optional[str]): Tên experiment trên MLflow (mặc định đọc từ `MLFLOW_EXPERIMENT_NAME`).
            tracking_uri (Optional[str]): URI lưu trữ MLflow; mặc định đọc từ `MLFLOW_TRACKING_URI` hoặc `mlruns`.
        """
        load_env_file()
        self.experiment_name = experiment_name or os.environ.get(
            "MLFLOW_EXPERIMENT_NAME", "DL-PM25-BJ"
        )
        self.tracking_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "mlruns")
        self._mlflow: Any = None
        try:
            import mlflow  # type: ignore

            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            self._mlflow = mlflow
        except Exception:
            self._mlflow = None

    def log_run(
        self,
        run_name: str,
        params: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, float]] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> Optional[str]:
        """
        Ghi nhận một run hoàn chỉnh (params, metrics, tags) lên MLflow.

        Tham số:
            run_name (str): Tên định danh run.
            params (Optional[Dict[str, Any]]): Từ điển siêu tham số.
            metrics (Optional[Dict[str, float]]): Từ điển độ đo đánh giá.
            tags (Optional[Dict[str, str]]): Từ điển thẻ phân loại (ví dụ `mlflow.source.name`).

        Trả về:
            Optional[str]: Run ID nếu ghi thành công, ngược lại trả về `None`.
        """
        if self._mlflow is None:
            return None
        try:
            with self._mlflow.start_run(run_name=run_name) as active_run:
                if tags:
                    clean_tags = {str(k): str(v) for k, v in tags.items() if v is not None}
                    if clean_tags:
                        self._mlflow.set_tags(clean_tags)
                if params:
                    clean_params = {
                        str(k): str(v) for k, v in params.items() if v is not None
                    }
                    if clean_params:
                        self._mlflow.log_params(clean_params)
                if metrics:
                    clean_metrics: Dict[str, float] = {}
                    for k, v in metrics.items():
                        try:
                            val = float(v)
                            if val == val:  # Loại bỏ NaN
                                clean_metrics[str(k)] = val
                        except (TypeError, ValueError):
                            continue
                    if clean_metrics:
                        self._mlflow.log_metrics(clean_metrics)
                return str(active_run.info.run_id)
        except Exception:
            return None


class MLflowLogExporter:
    """
    Lớp quét thư mục `mlruns/` và xuất toàn bộ nhật ký thực nghiệm sang CSV
    khớp 100% cấu trúc cột của sheet `Raw_MLflow_Logs`.
    """

    BASE_COLUMNS: List[str] = [
        "Start Time",
        "Duration",
        "Run ID",
        "Name",
        "Source Name",
        "Status",
    ]
    _STATUS_MAP: Dict[int, str] = {
        1: "RUNNING",
        2: "SCHEDULED",
        3: "FINISHED",
        4: "FAILED",
        5: "KILLED",
    }

    def __init__(self, mlruns_dir: Optional[str | Path] = None) -> None:
        """
        Khởi tạo bộ xuất log MLflow với cơ chế tự động dò tìm `MLFLOW_TRACKING_URI`
        và các thư mục dự phòng phổ biến (local, Colab, Kaggle, thư mục giải nén).

        Tham số:
            mlruns_dir (Optional[str | Path]): Đường dẫn thư mục gốc hoặc SQLite URI chứa MLflow runs.
        """
        self._explicit_dir = mlruns_dir is not None
        self.mlruns_dir = self._resolve_mlruns_dir(mlruns_dir)

    @staticmethod
    def _normalize_tracking_uri(uri: str) -> Path:
        """Chuẩn hóa `MLFLOW_TRACKING_URI` (hỗ trợ `file://`, `file:///`, `sqlite:///`) sang `Path`."""
        cleaned = uri.strip()
        if cleaned.startswith("sqlite:///"):
            cleaned = cleaned[len("sqlite:///") :]
        elif cleaned.startswith("file:///"):
            tail = cleaned[len("file:///") :]
            # Trên Windows dạng file:///F:/path -> giữ F:/path; trên POSIX giữ /path
            cleaned = tail if (len(tail) >= 2 and tail[1] == ":") else f"/{tail}"
        elif cleaned.startswith("file://"):
            cleaned = cleaned[len("file://") :]
        elif cleaned.startswith("file:"):
            cleaned = cleaned[len("file:") :]
        return Path(cleaned)

    def _has_mlflow_runs(self, candidate: Path) -> bool:
        """Kiểm tra ứng viên có chứa ít nhất 1 run MLflow hợp lệ (file-store hoặc SQLite) không."""
        if not candidate.exists():
            return False
        if candidate.is_file() and candidate.suffix == ".db":
            return True
        if (candidate / "mlflow.db").exists():
            return True
        for meta_path in candidate.glob("*/*/meta.yaml"):
            if not meta_path.parent.name.startswith(".") and not meta_path.parent.parent.name.startswith("."):
                return True
        return False

    def _resolve_mlruns_dir(self, mlruns_dir: Optional[str | Path]) -> Path:
        """Tự động dò tìm thư mục `mlruns` hoặc `mlflow.db` có dữ liệu thực tế."""
        load_env_file()
        candidates: List[Path] = []
        if mlruns_dir is not None:
            candidates.append(self._normalize_tracking_uri(str(mlruns_dir)))

        env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
        if env_uri:
            candidates.append(self._normalize_tracking_uri(env_uri))

        candidates.extend(
            [
                Path("mlruns"),
                Path("course_project/mlruns"),
                Path("/kaggle/working/course_project/mlruns"),
                Path("/kaggle/working/mlruns"),
            ]
        )
        outputs_root = Path("outputs")
        if outputs_root.exists():
            for extracted in sorted(outputs_root.glob("extracted_backup_*"), reverse=True):
                candidates.append(extracted / "mlruns")

        for cand in candidates:
            if self._has_mlflow_runs(cand):
                return cand
        return candidates[0] if candidates else Path("mlruns")

    @staticmethod
    def _format_timestamp_ms(ts_ms: Any) -> str:
        """Chuyển đổi timestamp mili-giây sang chuỗi UTC `YYYY-MM-DD HH:MM:SS`."""
        try:
            if ts_ms is None:
                return ""
            dt = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc)
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError, OSError):
            return ""

    @staticmethod
    def _format_duration(start_ms: Any, end_ms: Any) -> str:
        """Tính thời lượng chạy theo định dạng dễ đọc (giây hoặc phút)."""
        try:
            if start_ms is None or end_ms is None:
                return ""
            diff_sec = max(0.0, (float(end_ms) - float(start_ms)) / 1000.0)
            if diff_sec < 60.0:
                return f"{diff_sec:.1f}s"
            return f"{diff_sec / 60.0:.2f}min"
        except (TypeError, ValueError):
            return ""

    @staticmethod
    def _read_key_value_dir(folder: Path, prefix: str, is_metric: bool = False) -> Dict[str, Any]:
        """Đọc các tệp tham số, độ đo hoặc thẻ bên trong một thư mục run MLflow."""
        result: Dict[str, Any] = {}
        if not folder.exists() or not folder.is_dir():
            return result
        for item in sorted(folder.iterdir()):
            if not item.is_file():
                continue
            try:
                content = item.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if is_metric:
                # Mỗi dòng metric MLflow có dạng: "<timestamp> <value> <step>"
                lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
                if lines:
                    parts = lines[-1].split()
                    if len(parts) >= 2:
                        try:
                            result[f"{prefix}{item.name}"] = float(parts[1])
                        except ValueError:
                            result[f"{prefix}{item.name}"] = parts[1]
            else:
                result[f"{prefix}{item.name}"] = content
        return result

    def _collect_from_sqlite(self, db_path: Path) -> pd.DataFrame:
        """Đọc nhật ký runs từ cơ sở dữ liệu SQLite `mlflow.db` sang DataFrame chuẩn `Raw_MLflow_Logs`."""
        import sqlite3

        conn = sqlite3.connect(str(db_path))
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT run_uuid, name, status, start_time, end_time FROM runs "
                "WHERE lifecycle_stage != 'deleted' ORDER BY start_time ASC"
            )
            run_rows = cur.fetchall()
            if not run_rows:
                return pd.DataFrame(columns=self.BASE_COLUMNS)

            params_map: Dict[str, Dict[str, Any]] = {}
            for run_uuid, key, val in cur.execute("SELECT run_uuid, key, value FROM params"):
                params_map.setdefault(run_uuid, {})[f"params.{key}"] = val

            metrics_map: Dict[str, Dict[str, Any]] = {}
            try:
                metric_rows = cur.execute("SELECT run_uuid, key, value FROM latest_metrics")
            except sqlite3.OperationalError:
                metric_rows = cur.execute("SELECT run_uuid, key, value FROM metrics")
            for run_uuid, key, val in metric_rows:
                metrics_map.setdefault(run_uuid, {})[f"metrics.{key}"] = val

            tags_map: Dict[str, Dict[str, Any]] = {}
            for run_uuid, key, val in cur.execute("SELECT run_uuid, key, value FROM tags"):
                tags_map.setdefault(run_uuid, {})[f"tags.{key}"] = val
        finally:
            conn.close()

        rows: List[Dict[str, Any]] = []
        param_cols: set[str] = set()
        metric_cols: set[str] = set()
        tag_cols: set[str] = set()
        for run_uuid, name, status, start_ms, end_ms in run_rows:
            p_dict = params_map.get(run_uuid, {})
            m_dict = metrics_map.get(run_uuid, {})
            t_dict = tags_map.get(run_uuid, {})
            param_cols.update(p_dict.keys())
            metric_cols.update(m_dict.keys())
            tag_cols.update(t_dict.keys())
            row: Dict[str, Any] = {
                "Start Time": self._format_timestamp_ms(start_ms),
                "Duration": self._format_duration(start_ms, end_ms),
                "Run ID": str(run_uuid),
                "Name": str(name or t_dict.get("tags.mlflow.runName", "")),
                "Source Name": str(t_dict.get("tags.mlflow.source.name", "")),
                "Status": str(status),
            }
            row.update(p_dict)
            row.update(m_dict)
            row.update(t_dict)
            rows.append(row)

        ordered_cols = (
            self.BASE_COLUMNS + sorted(param_cols) + sorted(metric_cols) + sorted(tag_cols)
        )
        df = pd.DataFrame(rows)
        for col in ordered_cols:
            if col not in df.columns:
                df[col] = ""
        return df[ordered_cols]

    def collect_runs(self) -> pd.DataFrame:
        """
        Quét đệ quy thư mục `mlruns/` (hoặc SQLite `mlflow.db`) để tổng hợp tất cả run
        thành DataFrame chuẩn `Raw_MLflow_Logs`.

        Trả về:
            pd.DataFrame: Bảng dữ liệu gồm `Start Time`, `Duration`, `Run ID`, `Name`,
            `Source Name`, `Status`, `params.*`, `metrics.*`, `tags.*`.
        """
        if not self.mlruns_dir.exists():
            return pd.DataFrame(columns=self.BASE_COLUMNS)
        if self.mlruns_dir.is_file() and self.mlruns_dir.suffix == ".db":
            return self._collect_from_sqlite(self.mlruns_dir)
        if (self.mlruns_dir / "mlflow.db").exists() and not list(self.mlruns_dir.glob("*/*/meta.yaml")):
            return self._collect_from_sqlite(self.mlruns_dir / "mlflow.db")

        rows: List[Dict[str, Any]] = []
        param_cols: set[str] = set()
        metric_cols: set[str] = set()
        tag_cols: set[str] = set()

        for meta_path in sorted(self.mlruns_dir.glob("*/*/meta.yaml")):
            run_dir = meta_path.parent
            if run_dir.name.startswith(".") or run_dir.parent.name.startswith("."):
                continue
            try:
                meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            if not isinstance(meta, dict) or "run_id" not in meta:
                continue

            params = self._read_key_value_dir(run_dir / "params", "params.", is_metric=False)
            metrics = self._read_key_value_dir(run_dir / "metrics", "metrics.", is_metric=True)
            tags = self._read_key_value_dir(run_dir / "tags", "tags.", is_metric=False)

            param_cols.update(params.keys())
            metric_cols.update(metrics.keys())
            tag_cols.update(tags.keys())

            raw_status = meta.get("status", "")
            status_str = (
                self._STATUS_MAP.get(raw_status, str(raw_status))
                if isinstance(raw_status, int)
                else str(raw_status)
            )
            run_name = meta.get("run_name") or tags.get("tags.mlflow.runName", "")
            source_name = tags.get("tags.mlflow.source.name", "")

            row: Dict[str, Any] = {
                "Start Time": self._format_timestamp_ms(meta.get("start_time")),
                "Duration": self._format_duration(meta.get("start_time"), meta.get("end_time")),
                "Run ID": str(meta.get("run_id", run_dir.name)),
                "Name": str(run_name),
                "Source Name": str(source_name),
                "Status": status_str,
            }
            row.update(params)
            row.update(metrics)
            row.update(tags)
            rows.append(row)

        ordered_cols = (
            self.BASE_COLUMNS
            + sorted(param_cols)
            + sorted(metric_cols)
            + sorted(tag_cols)
        )
        if not rows:
            return pd.DataFrame(columns=ordered_cols)
        df = pd.DataFrame(rows)
        for col in ordered_cols:
            if col not in df.columns:
                df[col] = ""
        return df[ordered_cols]

    def export_csv(self, csv_path: str | Path = "outputs/mlflow_runs_export.csv") -> Path:
        """
        Xuất bảng log MLflow ra tệp CSV chuẩn `Raw_MLflow_Logs`.

        Tham số:
            csv_path (str | Path): Đường dẫn tệp CSV đầu ra.

        Trả về:
            Path: Đường dẫn tệp CSV vừa được ghi.
        """
        out_path = Path(csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df = self.collect_runs()
        df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"[EXPORTED] Đã xuất {len(df)} MLflow runs ra: {out_path}")
        return out_path


class ExperimentBackupManager:
    """
    Lớp đóng gói an toàn toàn bộ nhật ký thực nghiệm (`mlruns/`, `outputs/logs/`,
    `outputs/ablation/`, `outputs/reports/`, `docs/` và tùy chọn `outputs/checkpoints/`)
    thành tệp nén `.zip` gắn timestamp `dl_pm25_bj_backup_[YYMMDD]_[HHMM].zip`.
    """

    def __init__(
        self,
        project_root: str | Path = ".",
        mlruns_dir: Optional[str | Path] = None,
        output_dir: str | Path = "outputs",
        backup_dir: str | Path = "backups",
        gdrive_folder_id: Optional[str] = None,
    ) -> None:
        """
        Khởi tạo trình quản lý sao lưu thực nghiệm.

        Tham số:
            project_root (str | Path): Thư mục gốc dự án (`course_project/`).
            mlruns_dir (Optional[str | Path]): Thư mục lưu trữ MLflow runs (None = tự động dò).
            output_dir (str | Path): Thư mục đầu ra thực nghiệm (`outputs/`).
            backup_dir (str | Path): Thư mục chứa gói nén `.zip` đầu ra.
            gdrive_folder_id (Optional[str]): Folder ID Google Drive đích (mặc định đọc từ `.env`).
        """
        self.project_root = Path(project_root).resolve()
        self.mlruns_dir = (
            self._resolve_path(mlruns_dir)
            if mlruns_dir is not None
            else MLflowLogExporter(None).mlruns_dir
        )
        self.output_dir = self._resolve_path(output_dir)
        self.backup_dir = self._resolve_path(backup_dir)
        self.gdrive_folder_id = gdrive_folder_id or os.environ.get(
            "GDRIVE_BACKUP_FOLDER_ID", "1AaKHRC-_WUQ5eZSdY9nRcINfQkfcefJL"
        )

    def _resolve_path(self, target: str | Path) -> Path:
        """Chuẩn hóa đường dẫn tương đối dựa trên `project_root`."""
        p = Path(target)
        return p if p.is_absolute() else (self.project_root / p)

    def create_backup_archive(
        self,
        include_checkpoints: bool = False,
        include_docs: bool = True,
        export_mlflow_csv: bool = True,
        timestamp: Optional[str] = None,
        filename_prefix: str = "dl_pm25_bj_backup",
    ) -> Path:
        """
        Tạo tệp `.zip` sao lưu toàn bộ kết quả thực nghiệm và nhật ký MLflow.

        Tham số:
            include_checkpoints (bool): Có đính kèm `outputs/checkpoints/` vào gói nén hay không.
            include_docs (bool): Có đính kèm thư mục `docs/` hay không.
            export_mlflow_csv (bool): Có tự động xuất `mlflow_runs_export.csv` trước khi nén hay không.
            timestamp (Optional[str]): Chuỗi thời gian `[YYMMDD]_[HHMM]` tùy chỉnh.
            filename_prefix (str): Tiền tố tên tệp nén `.zip` (mặc định `dl_pm25_bj_backup`).

        Trả về:
            Path: Đường dẫn tuyệt đối tới tệp `.zip` vừa tạo.
        """
        ts = timestamp or datetime.now().strftime("%y%m%d_%H%M")
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        zip_path = self.backup_dir / f"{filename_prefix}_{ts}.zip"

        csv_path: Optional[Path] = None
        if export_mlflow_csv:
            exporter = MLflowLogExporter(self.mlruns_dir)
            csv_path = exporter.export_csv(self.output_dir / "mlflow_runs_export.csv")

        target_dirs: List[tuple[Path, str]] = [
            (self.mlruns_dir, "mlruns"),
            (self.output_dir / "logs", "outputs/logs"),
            (self.output_dir / "ablation", "outputs/ablation"),
            (self.output_dir / "reports", "outputs/reports"),
        ]
        if include_checkpoints:
            target_dirs.append((self.output_dir / "checkpoints", "outputs/checkpoints"))
        if include_docs:
            target_dirs.append((self.project_root / "docs", "docs"))

        packed_files = 0
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if csv_path is not None and csv_path.exists():
                zf.write(csv_path, arcname="outputs/mlflow_runs_export.csv")
                packed_files += 1

            for src_dir, arc_prefix in target_dirs:
                if not src_dir.exists():
                    continue
                for file_path in sorted(src_dir.rglob("*")):
                    if not file_path.is_file():
                        continue
                    rel = file_path.relative_to(src_dir)
                    zf.write(file_path, arcname=str(Path(arc_prefix) / rel))
                    packed_files += 1

        print(f"[BACKUP] Đã đóng gói {packed_files} tệp tại: {zip_path}")
        return zip_path

    def upload_to_gdrive(self, file_paths: List[Path]) -> List[str]:
        """
        Tải tệp lên Google Drive chỉ bằng credentials non-interactive đã cấu hình.

        Thứ tự nhận diện credentials không tương tác:
        1. OAuth refresh token cùng client ID/secret; token được làm mới qua HTTP.
        2. Service Account JSON dạng chuỗi hoặc đường dẫn tệp JSON.
        3. Access token trực tiếp.

        Hàm không gọi browser, `google.colab.auth`, `input()` hoặc bất kỳ luồng OAuth
        tương tác nào. Khi thiếu credentials, thiếu dependency hoặc gặp lỗi API,
        bản sao lưu cục bộ được giữ nguyên và hàm trả danh sách rỗng.

        Ngoại lệ:
            Không ném lỗi xác thực/upload ra caller; mọi lỗi được ghi cảnh báo `[SKIP]`.

        Tham số:
            file_paths (List[Path]): Danh sách đường dẫn tệp cần tải lên Google Drive.

        Trả về:
            List[str]: Danh sách File ID đã tải lên thành công trên Google Drive.
        """
        uploaded_ids: List[str] = []
        client_id = os.environ.get("GDRIVE_CLIENT_ID", "").strip()
        client_secret = os.environ.get("GDRIVE_CLIENT_SECRET", "").strip()
        refresh_token = os.environ.get("GDRIVE_REFRESH_TOKEN", "").strip()
        service_account_json = os.environ.get("GDRIVE_SERVICE_ACCOUNT_JSON", "").strip()
        access_token = os.environ.get("GDRIVE_OAUTH_TOKEN", "").strip()

        has_refresh_credentials = bool(client_id and client_secret and refresh_token)
        has_service_account = bool(service_account_json)
        has_access_token = bool(access_token)
        if not (has_refresh_credentials or has_service_account or has_access_token):
            print(
                "[SKIP] Không tìm thấy Google Drive non-interactive credentials; "
                "bỏ qua upload tự động và giữ nguyên gói .zip cục bộ."
            )
            return uploaded_ids

        try:
            from googleapiclient.discovery import build  # type: ignore
            from googleapiclient.http import MediaFileUpload  # type: ignore
            from google.auth.transport.requests import Request  # type: ignore
            from google.oauth2.credentials import Credentials  # type: ignore
            from google.oauth2 import service_account  # type: ignore
        except Exception as exc:
            print(
                "[SKIP] Không tìm thấy Google Drive non-interactive credentials; "
                "bỏ qua upload tự động và giữ nguyên gói .zip cục bộ. "
                f"Thư viện Google Drive không khả dụng ({type(exc).__name__})."
            )
            return uploaded_ids

        try:
            scopes = ["https://www.googleapis.com/auth/drive.file"]
            if has_refresh_credentials:
                creds = Credentials(
                    token=None,
                    refresh_token=refresh_token,
                    token_uri="https://oauth2.googleapis.com/token",
                    client_id=client_id,
                    client_secret=client_secret,
                    scopes=scopes,
                )
                creds.refresh(Request())
            elif has_service_account:
                service_account_path = Path(service_account_json).expanduser()
                if service_account_json.lstrip().startswith("{"):
                    service_account_info = json.loads(service_account_json)
                    if not isinstance(service_account_info, dict):
                        raise ValueError("Service Account JSON phải là một object JSON.")
                    creds = service_account.Credentials.from_service_account_info(
                        service_account_info, scopes=scopes
                    )
                elif service_account_path.suffix.lower() == ".json" and service_account_path.is_file():
                    creds = service_account.Credentials.from_service_account_file(
                        str(service_account_path), scopes=scopes
                    )
                else:
                    raise FileNotFoundError(
                        "GDRIVE_SERVICE_ACCOUNT_JSON phải là JSON hợp lệ "
                        "hoặc đường dẫn tới tệp .json tồn tại."
                    )
                creds.refresh(Request())
            else:
                creds = Credentials(token=access_token, scopes=scopes)

            drive_service = build("drive", "v3", credentials=creds, cache_discovery=False)
            for fp in file_paths:
                if not fp.exists():
                    continue
                mime = "application/zip" if fp.suffix == ".zip" else "text/csv"
                meta = {"name": fp.name, "parents": [self.gdrive_folder_id]}
                media = MediaFileUpload(str(fp), mimetype=mime, resumable=True)
                created = (
                    drive_service.files()
                    .create(body=meta, media_body=media, fields="id")
                    .execute()
                )
                fid = str(created.get("id", ""))
                uploaded_ids.append(fid)
                print(
                    f"[GDRIVE API] Đã upload {fp.name} -> file_id={fid} "
                    f"vào folder {self.gdrive_folder_id}"
                )
        except Exception as exc:
            print(
                "[SKIP] Không tìm thấy Google Drive non-interactive credentials; "
                "bỏ qua upload tự động và giữ nguyên gói .zip cục bộ. "
                f"Refresh/upload không thành công ({type(exc).__name__})."
            )
        return uploaded_ids


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho tác vụ xuất log MLflow và đóng gói sao lưu."""
    parser = argparse.ArgumentParser(
        description="Xuất mlflow_runs_export.csv và đóng gói backup thực nghiệm DL-PM25-BJ."
    )
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--mlruns-dir",
        type=Path,
        default=None,
        help="Thư mục MLflow runs (mặc định tự động dò từ MLFLOW_TRACKING_URI và các vị trí dự phòng).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--backup-dir", type=Path, default=Path("backups"))
    parser.add_argument(
        "--gdrive-folder-id",
        type=str,
        default=None,
        help="Google Drive Folder ID đích (mặc định đọc từ GDRIVE_BACKUP_FOLDER_ID trong .env).",
    )
    parser.add_argument(
        "--include-checkpoints",
        action="store_true",
        help="Đính kèm thư mục outputs/checkpoints/ vào tệp zip sao lưu.",
    )
    parser.add_argument(
        "--skip-docs",
        action="store_true",
        help="Bỏ qua thư mục docs/ khi đóng gói.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="dl_pm25_bj_backup",
        help="Tiền tố tên tệp zip backup (ví dụ: dl_pm25_bj_SMOKE_TEST).",
    )
    parser.add_argument(
        "--upload-gdrive",
        action="store_true",
        help="Tự động tải gói zip và mlflow_runs_export.csv lên Google Drive sau khi đóng gói.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    manager = ExperimentBackupManager(
        project_root=args.project_root,
        mlruns_dir=args.mlruns_dir,
        output_dir=args.output_dir,
        backup_dir=args.backup_dir,
        gdrive_folder_id=args.gdrive_folder_id,
    )
    zip_out = manager.create_backup_archive(
        include_checkpoints=args.include_checkpoints,
        include_docs=(not args.skip_docs),
        export_mlflow_csv=True,
        filename_prefix=args.prefix,
    )
    if args.upload_gdrive:
        csv_out = manager.output_dir / "mlflow_runs_export.csv"
        manager.upload_to_gdrive([zip_out, csv_out])


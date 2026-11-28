"""Trình quản lý kết nối MLflow Tracking tích hợp trên kho DagsHub riêng.

Hỗ trợ tự động xác thực bằng Basic Auth (`DAGSHUB_USER_TOKEN`) và chuyển
mạch dự phòng về cơ sở dữ liệu MLflow cục bộ khi chạy offline hoặc kiểm thử.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import mlflow
from mlflow.tracking import MlflowClient

from src.mlops.config import MLOpsConfig


class DagsHubMLflowTracker:
    """Lớp điều phối kết nối và phiên làm việc MLflow trên DagsHub hoặc cục bộ."""

    def __init__(
        self,
        config: MLOpsConfig,
        project_root: Path | str = ".",
    ) -> None:
        """Khởi tạo bộ quản lý kết nối MLflow.

        Tham số:
            config: Đối tượng `MLOpsConfig` đã kiểm định.
            project_root: Thư mục gốc của `course_project` để phân giải đường dẫn cục bộ.
        """
        self.config = config
        self.project_root = Path(project_root).resolve()
        self.is_remote: bool = False
        self.active_tracking_uri: str = ""
        self._configured: bool = False

    def _resolve_local_tracking_uri(self) -> str:
        """Chuẩn hóa đường dẫn MLflow cục bộ và tự tạo thư mục cha nếu chưa có."""
        raw_uri = self.config.local_tracking_uri.strip()
        if raw_uri.startswith("sqlite:///"):
            rel_or_abs = raw_uri[len("sqlite:///") :]
            db_path = Path(rel_or_abs)
            if not db_path.is_absolute():
                db_path = (self.project_root / db_path).resolve()
            db_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{db_path.as_posix()}"

        if raw_uri.startswith("file:"):
            return raw_uri

        local_dir = Path(raw_uri)
        if not local_dir.is_absolute():
            local_dir = (self.project_root / local_dir).resolve()
        local_dir.mkdir(parents=True, exist_ok=True)
        return local_dir.as_uri()

    def _resolve_local_artifact_uri(self) -> str:
        """Chuẩn hóa đường dẫn thư mục artifact cục bộ dạng URI hợp lệ."""
        art_path = Path(self.config.local_artifact_root)
        if not art_path.is_absolute():
            art_path = (self.project_root / art_path).resolve()
        art_path.mkdir(parents=True, exist_ok=True)
        return art_path.as_uri()

    def configure(self) -> str:
        """Thiết lập MLflow Tracking URI và thông tin xác thực tương ứng.

        Trả về:
            str: MLflow Tracking URI đang hoạt động (DagsHub remote hoặc local fallback).

        Ngoại lệ:
            ValueError: Nếu thiếu thông tin xác thực DagsHub khi `offline_fallback=False`.
        """
        if self.config.has_remote_credentials:
            remote_uri = self.config.resolved_remote_tracking_uri
            os.environ["MLFLOW_TRACKING_USERNAME"] = self.config.dagshub_owner.strip()
            os.environ["MLFLOW_TRACKING_PASSWORD"] = self.config.dagshub_token.strip()
            mlflow.set_tracking_uri(remote_uri)
            self.is_remote = True
            self.active_tracking_uri = remote_uri
            self._configured = True
            return remote_uri

        if not self.config.offline_fallback:
            raise ValueError(
                "Thiếu thông tin xác thực DagsHub (DAGSHUB_OWNER, DAGSHUB_REPO, DAGSHUB_USER_TOKEN) "
                "trong khi `offline_fallback=False`."
            )

        local_uri = self._resolve_local_tracking_uri()
        mlflow.set_tracking_uri(local_uri)
        self.is_remote = False
        self.active_tracking_uri = local_uri
        self._configured = True
        return local_uri

    def get_client(self) -> MlflowClient:
        """Trả về `MlflowClient` đã gắn đúng Tracking URI hiện hành."""
        if not self._configured:
            self.configure()
        return MlflowClient(tracking_uri=self.active_tracking_uri)

    def ensure_experiment(self, experiment_name: str) -> str:
        """Đảm bảo Experiment tồn tại trên MLflow và kích hoạt làm experiment hiện tại.

        Tham số:
            experiment_name: Tên experiment cần sử dụng.

        Trả về:
            str: Mã `experiment_id` tương ứng.
        """
        client = self.get_client()
        existing = client.get_experiment_by_name(experiment_name)
        if existing is not None:
            exp_id = existing.experiment_id
        else:
            artifact_loc: Optional[str] = (
                None if self.is_remote else self._resolve_local_artifact_uri()
            )
            exp_id = client.create_experiment(
                name=experiment_name, artifact_location=artifact_loc
            )
        mlflow.set_experiment(experiment_name)
        return exp_id

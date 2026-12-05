"""Trình quản lý kết nối MLflow Tracking tích hợp trên kho DagsHub riêng.

Hỗ trợ tự động xác thực bằng Basic Auth (`DAGSHUB_USER_TOKEN`) và chuyển
mạch dự phòng về cơ sở dữ liệu MLflow cục bộ khi chạy offline hoặc kiểm thử.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, Optional, TypeVar
import mlflow
from mlflow.exceptions import MlflowException

from mlflow.tracking import MlflowClient

from src.mlops.config import MLOpsConfig
_LOGGER = logging.getLogger(__name__)
_REMOTE_ERRORS = (ConnectionError, TimeoutError, OSError, MlflowException)
_LOCAL_STORE_ERRORS = (ConnectionError, TimeoutError, OSError, MlflowException)
_Result = TypeVar("_Result")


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
        self._remote_failure_reported: bool = False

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
        if self._configured:
            return self.active_tracking_uri

        if self.config.has_remote_credentials:
            remote_uri = self.config.resolved_remote_tracking_uri
            remote_owner = self.config.dagshub_owner.strip()
            remote_token = self.config.dagshub_token.strip()
            os.environ["MLFLOW_TRACKING_URI"] = remote_uri
            os.environ["MLFLOW_TRACKING_USERNAME"] = remote_owner
            os.environ["MLFLOW_TRACKING_PASSWORD"] = remote_token
            try:
                return self._configure_remote_with_fallback()
            except _REMOTE_ERRORS as exc:
                if not self.config.offline_fallback:
                    raise
                self._fallback_to_local(exc)
                return self.active_tracking_uri

        if not self.config.offline_fallback:
            raise ValueError(
                "Thiếu thông tin xác thực DagsHub (DAGSHUB_OWNER, DAGSHUB_REPO, DAGSHUB_USER_TOKEN) "
                "trong khi `offline_fallback=False`."
            )

        return self._fallback_to_local(
            ValueError("Thiếu credential DagsHub; dùng MLflow local theo cấu hình fallback.")
        )

    def _fallback_to_local(self, cause: Exception) -> str:
        """Chuyển URI tracking sang SQLite cục bộ, không ghi dữ liệu bí mật vào log."""
        local_uri = self._resolve_local_tracking_uri()
        mlflow.set_tracking_uri(local_uri)
        os.environ["MLFLOW_TRACKING_URI"] = local_uri
        os.environ.pop("MLFLOW_TRACKING_USERNAME", None)
        os.environ.pop("MLFLOW_TRACKING_PASSWORD", None)
        self.is_remote = False
        self.active_tracking_uri = local_uri
        self._configured = True
        if not self._remote_failure_reported:
            _LOGGER.warning(
                "MLflow DagsHub không sẵn sàng (%s); chuyển tracking sang local. Chi tiết: %s",
                self._describe_remote_error(cause),
                str(cause),
            )
            self._remote_failure_reported = True
        return local_uri

    @staticmethod
    def _describe_remote_error(error: Exception) -> str:
        """Phân loại lỗi remote MLflow mà không ghi thông tin bí mật vào nhật ký."""
        status = getattr(error, "http_status_code", None)
        response = getattr(error, "response", None)
        if status is None and response is not None:
            status = getattr(response, "status_code", None)
        error_code = getattr(error, "error_code", None)
        if status in {401, 403}:
            return f"HTTP {status} (kiểm tra DAGSHUB_OWNER/DAGSHUB_TOKEN)"
        if status == 404:
            return "HTTP 404 (kiểm tra DAGSHUB_REPO)"
        if status:
            return f"HTTP {status}"
        if error_code:
            return str(error_code)
        if isinstance(error, (ConnectionError, TimeoutError, OSError)):
            return "lỗi mạng/kết nối"
        return type(error).__name__

    def run_with_fallback(self, operation: Callable[[], _Result]) -> _Result:
        """Chạy lại thao tác trên SQLite cục bộ một lần nếu remote gặp lỗi mạng."""
        if not self._configured:
            self.configure()
        try:
            return operation()
        except _LOCAL_STORE_ERRORS as exc:
            if not self.is_remote or not self.config.offline_fallback:
                raise
            self._fallback_to_local(exc)
            try:
                return operation()
            except _LOCAL_STORE_ERRORS as local_exc:
                _LOGGER.warning(
                    "Thao tác MLflow cục bộ cũng lỗi (%s).",
                    type(local_exc).__name__,
                )
                raise

    def run_with_fallback_or_skip(
        self, operation: Callable[[], _Result], fallback_result: _Result
    ) -> _Result:
        """Thử remote rồi local; trả kết quả an toàn nếu đồng bộ vẫn lỗi."""
        try:
            return self.run_with_fallback(operation)
        except _REMOTE_ERRORS as exc:
            if not self.config.offline_fallback:
                raise
            if self.is_remote:
                try:
                    self._fallback_to_local(exc)
                    return self.run_with_fallback(operation)
                except _LOCAL_STORE_ERRORS as local_exc:
                    _LOGGER.warning(
                        "Thao tác MLflow cục bộ cũng lỗi (%s); bỏ qua đồng bộ tùy chọn.",
                        type(local_exc).__name__,
                    )
            _LOGGER.warning(
                "Bỏ qua thao tác MLflow sau lỗi %s; giữ nguyên kết quả huấn luyện local.",
                type(exc).__name__,
            )
            return fallback_result

    def _configure_remote_with_fallback(self) -> str:
        """Kiểm tra endpoint remote để phát hiện lỗi mạng/xác thực trước khi tiếp tục."""
        remote_uri = self.config.resolved_remote_tracking_uri
        os.environ["MLFLOW_TRACKING_URI"] = remote_uri
        os.environ["MLFLOW_TRACKING_USERNAME"] = self.config.dagshub_owner.strip()
        os.environ["MLFLOW_TRACKING_PASSWORD"] = self.config.dagshub_token.strip()
        mlflow.set_tracking_uri(remote_uri)
        self.is_remote = True
        self.active_tracking_uri = remote_uri
        client = MlflowClient(tracking_uri=remote_uri)
        client.search_experiments(max_results=1)
        self._configured = True
        return remote_uri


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
        def _ensure() -> str:
            client = self.get_client()
            existing = client.get_experiment_by_name(experiment_name)
            if existing is not None:
                experiment_id = existing.experiment_id
            else:
                artifact_loc: Optional[str] = (
                    None if self.is_remote else self._resolve_local_artifact_uri()
                )
                experiment_id = client.create_experiment(
                    name=experiment_name, artifact_location=artifact_loc
                )
            mlflow.set_experiment(experiment_name)
            return experiment_id
        return self.run_with_fallback(_ensure)

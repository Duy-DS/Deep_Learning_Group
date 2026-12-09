"""
Mô-đun ứng dụng FastAPI trung tâm (`ObservatoryAppFactory`, `ObservatoryApiService`)
cung cấp 12 REST endpoints và phục vụ tĩnh SPA `web/dist/` cho hệ thống
Beijing PM2.5 Atmospheric Observatory (Đặc tả §3.3, §3.4, §3.5, §3.6, §3.7, Cổng `V1`–`V6`).

Đảm bảo:
1. 100% lập trình hướng đối tượng (OOP) kèm docstring tiếng Việt chuẩn.
2. Tuyệt đối không import `torch` (`"torch" not in sys.modules` trên Cấp 0/1 & Live VPS).
3. Tuyệt đối không sử dụng câu lệnh `assert` trong mã nguồn sản phẩm.
4. Mọi tác vụ tính toán trên `/api/forecast/*` và `/api/csv/audit` đều đi qua
   `ComputeAdmissionMiddleware` và chạy tuần tự trên `SingleWorkerComputeExecutor`
   kèm kiểm tra hủy hợp tác `cancel_event: threading.Event`.
"""

from __future__ import annotations

import csv
import email.parser
import email.policy
import gc
import io
import json
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from src.app.asset_registry import AssetRegistry, ManifestStatus
from src.app.concurrency import (
    BoundedComputeGate,
    ComputeAdmissionMiddleware,
    ComputeCancelledError,
    ComputeRequestContext,
)
from src.app.config import ObservatoryConfig
from src.app.csv_validator import PRSAValidator
from src.app.data_repository import (
    ArenaMetricsRepository,
    SmogEpisodeCatalog,
    TelemetryRepository,
    TimestampNormalizer,
    XAIRepository,
)
from src.app.engine_base import (
    BaseForecastEngine,
    InferenceOutputError,
    ModelNotServableError,
)
from src.app.engine_factory import ForecastEngineFactory
from src.app.preprocessing_service import (
    PREPROCESSING_VERSION,
    CausalInferencePreprocessor,
    InferenceReadinessGate,
    PreprocessingContractError,
)
from src.app.schemas import (
    ApiErrorDetail,
    CsvAuditResponse,
    CsvForecastResponse,
    ForecastPoint,
    GroundTruthPoint,
    HealthResponse,
    ModelForecastSeries,
    StationForecastRequest,
    StationForecastResponse,
    StationInfoResponse,
)


class ApiDomainError(RuntimeError):
    """
    Ngoại lệ miền nghiệp vụ có cấu trúc dùng để trả phản hồi lỗi HTTP chuẩn hóa (`ApiErrorDetail`).
    """

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
        blocked_models: Optional[List[str]] = None,
        missing_assets: Optional[List[str]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        """Khởi tạo ngoại lệ `ApiDomainError` với mã trạng thái HTTP và chi tiết lỗi."""
        super().__init__(message)
        self.status_code: int = int(status_code)
        self.error_detail: ApiErrorDetail = ApiErrorDetail(
            error_code=str(error_code),
            message=str(message),
            details=dict(details or {}),
            blocked_models=list(blocked_models or []),
            missing_assets=list(missing_assets or []),
        )
        self.headers: Dict[str, str] = dict(headers or {})


@dataclass
class ParsedCsvUploadPayload:
    """Gói dữ liệu đã trích xuất từ request tải tệp CSV (`multipart/form-data` hoặc raw CSV)."""

    file_bytes: bytes
    filename: str
    station: Optional[str] = None
    origin_iso: Optional[str] = None
    horizon: int = 24
    models: List[str] = None  # type: ignore[assignment]
    variant: str = "pretrained"

    def __post_init__(self) -> None:
        """Khởi tạo danh sách mô hình mặc định nếu chưa được cung cấp."""
        if not self.models:
            self.models = ["patchtst"]


class ProcessMemoryInspector:
    """Lớp tiện ích đo mức tiêu thụ bộ nhớ RSS thực tế của tiến trình hiện tại (MiB)."""

    @staticmethod
    def get_current_rss_mib() -> float:
        """
        Trả về mức bộ nhớ RSS hiện tại của tiến trình tính theo MiB.

        Hỗ trợ đa nền tảng: ưu tiên `psutil`, fallback sang `/proc/self/status` trên Linux
        và Win32 API `K32GetProcessMemoryInfo` trên Windows (không cần gói cài đặt ngoài).
        """
        try:
            import psutil

            proc = psutil.Process(os.getpid())
            rss_bytes = float(proc.memory_info().rss)
            if rss_bytes > 0:
                return round(rss_bytes / (1024.0 * 1024.0), 3)
        except Exception:
            pass

        # Linux /proc/self/status fallback
        proc_status = Path("/proc/self/status")
        if proc_status.exists():
            try:
                for line in proc_status.read_text(encoding="utf-8").splitlines():
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            rss_kib = float(parts[1])
                            return round(rss_kib / 1024.0, 3)
            except Exception:
                pass

        # Windows Win32 API fallback (ctypes chuẩn)
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    """Cấu trúc bộ đếm bộ nhớ tiến trình Win32."""

                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                pmc = PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                handle = ctypes.windll.kernel32.GetCurrentProcess()
                ok = ctypes.windll.kernel32.K32GetProcessMemoryInfo(
                    handle, ctypes.byref(pmc), pmc.cb
                )
                if ok and pmc.WorkingSetSize > 0:
                    return round(float(pmc.WorkingSetSize) / (1024.0 * 1024.0), 3)
            except Exception:
                pass

        return 1.0


class MultipartCsvPayloadParser:
    """
    Bộ phân tích payload tải lên CSV chạy hoàn toàn trong bộ nhớ trên worker thread.

    Tránh việc Starlette tạo bản sao thứ hai qua `SpooledTemporaryFile` trước khi vào
    `SingleWorkerComputeExecutor`. Hỗ trợ cả `multipart/form-data`, `application/json`
    và `text/csv` trực tiếp.
    """

    @staticmethod
    def _parse_models_field(raw_val: Any) -> List[str]:
        """Chuẩn hóa danh sách mô hình từ chuỗi phân cách phẩy hoặc mảng JSON."""
        if raw_val is None:
            return ["patchtst"]
        if isinstance(raw_val, list):
            cleaned = [str(item).strip().lower() for item in raw_val if str(item).strip()]
            return cleaned or ["patchtst"]
        text = str(raw_val).strip()
        if not text:
            return ["patchtst"]
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    cleaned = [
                        str(item).strip().lower() for item in parsed if str(item).strip()
                    ]
                    return cleaned or ["patchtst"]
            except Exception:
                pass
        cleaned = [part.strip().lower() for part in text.split(",") if part.strip()]
        return cleaned or ["patchtst"]

    @staticmethod
    def _extract_multipart_boundary(content_type: str) -> Optional[str]:
        """Trích xuất giá trị `boundary=...` từ header `Content-Type` của biểu mẫu multipart."""
        match = re.search(
            r'boundary\s*=\s*(?:"([^"]+)"|([^;\s]+))',
            content_type,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        boundary = (match.group(1) or match.group(2) or "").strip()
        return boundary or None

    @classmethod
    def _parse_multipart_slice(
        cls, body_bytes: bytes, content_type: str
    ) -> Optional[ParsedCsvUploadPayload]:
        """
        Phân tích biểu mẫu `multipart/form-data` bằng lát cắt `memoryview` không cấp phát
        cây MIME trung gian (`BytesParser`), fallback an toàn nếu gặp mã hóa truyền tải
        đặc biệt (`base64`, `quoted-printable`) hoặc cấu trúc header bất thường.
        """
        boundary = cls._extract_multipart_boundary(content_type)
        if not boundary:
            return None

        boundary_marker = b"--" + boundary.encode("latin-1", errors="ignore")
        pos = body_bytes.find(boundary_marker)
        if pos < 0:
            return None

        header_parser = email.parser.HeaderParser(policy=email.policy.HTTP)
        mv = memoryview(body_bytes)
        file_bytes: Optional[bytes] = None
        filename = "upload.csv"
        fields: Dict[str, str] = {}
        models_list: List[str] = []
        total_len = len(body_bytes)

        while pos >= 0:
            pos += len(boundary_marker)
            if pos + 2 <= total_len and body_bytes[pos : pos + 2] == b"--":
                break
            if pos + 2 <= total_len and body_bytes[pos : pos + 2] == b"\r\n":
                pos += 2
            elif pos < total_len and body_bytes[pos : pos + 1] == b"\n":
                pos += 1
            else:
                return None

            next_pos = body_bytes.find(boundary_marker, pos)
            if next_pos < 0:
                return None

            hdr_limit = min(next_pos, pos + 8192)
            idx_crlf = body_bytes.find(b"\r\n\r\n", pos, hdr_limit)
            idx_lf = body_bytes.find(b"\n\n", pos, hdr_limit)
            if idx_crlf >= 0 and (idx_lf < 0 or idx_crlf < idx_lf):
                hdr_end = idx_crlf
                sep_len = 4
            elif idx_lf >= 0:
                hdr_end = idx_lf
                sep_len = 2
            else:
                return None

            header_text = bytes(mv[pos:hdr_end]).decode("latin-1", errors="replace")
            header_msg = header_parser.parsestr(header_text)
            cte = str(header_msg.get("content-transfer-encoding") or "").strip().lower()
            if cte not in {"", "binary", "7bit", "8bit"}:
                return None

            body_start = hdr_end + sep_len
            body_end = next_pos
            if body_end >= body_start + 2 and body_bytes[body_end - 2 : body_end] == b"\r\n":
                body_end -= 2
            elif body_end >= body_start + 1 and body_bytes[body_end - 1 : body_end] == b"\n":
                body_end -= 1

            field_name = header_msg.get_param("name", header="content-disposition")
            part_filename = header_msg.get_filename()
            if part_filename is not None or field_name == "file":
                file_bytes = bytes(mv[body_start:body_end])
                if part_filename:
                    filename = str(part_filename).strip()
            elif field_name:
                val_str = bytes(mv[body_start:body_end]).decode("utf-8", errors="replace").strip()
                key_str = str(field_name).strip()
                if key_str == "models":
                    models_list.extend(cls._parse_models_field(val_str))
                else:
                    fields[key_str] = val_str

            pos = next_pos

        if file_bytes is None:
            raise ApiDomainError(
                status_code=422,
                error_code="MISSING_CSV_FILE",
                message="Thiếu trường tệp 'file' trong biểu mẫu multipart/form-data.",
            )

        horizon_raw = fields.get("horizon", "24")
        try:
            horizon_val = int(horizon_raw)
        except ValueError as exc:
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_HORIZON",
                message=f"Giá trị horizon không hợp lệ: {horizon_raw!r}.",
            ) from exc

        return ParsedCsvUploadPayload(
            file_bytes=file_bytes,
            filename=filename,
            station=fields.get("station") or None,
            origin_iso=fields.get("origin_iso") or None,
            horizon=horizon_val,
            models=models_list or ["patchtst"],
            variant=(fields.get("variant") or "pretrained").strip().lower(),
        )

    @classmethod
    def parse(cls, body_bytes: bytes, content_type: str) -> ParsedCsvUploadPayload:
        """
        Giải mã `body_bytes` theo `content_type` thành `ParsedCsvUploadPayload`.

        Tham số:
            body_bytes (bytes): Nội dung body đã được `ComputeAdmissionMiddleware` đọc giới hạn `<= 5 MiB`.
            content_type (str): Giá trị header `Content-Type` của request.

        Trả về:
            ParsedCsvUploadPayload: Dữ liệu tệp CSV và các tham số truy vấn đi kèm.
        """
        ct_lower = str(content_type or "").strip().lower()

        if "multipart/form-data" in ct_lower:
            sliced = cls._parse_multipart_slice(
                body_bytes=body_bytes, content_type=content_type
            )
            if sliced is not None:
                return sliced

            mime_raw = (
                b"Content-Type: "
                + content_type.encode("latin-1", errors="ignore")
                + b"\r\nMIME-Version: 1.0\r\n\r\n"
                + body_bytes
            )
            msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                mime_raw
            )
            file_bytes: Optional[bytes] = None
            filename = "upload.csv"
            fields: Dict[str, str] = {}
            models_list: List[str] = []

            for part in msg.iter_parts():
                field_name = part.get_param("name", header="content-disposition")
                part_filename = part.get_filename()
                payload = part.get_payload(decode=True) or b""
                if part_filename is not None or field_name == "file":
                    file_bytes = bytes(payload)
                    if part_filename:
                        filename = str(part_filename).strip()
                elif field_name:
                    val_str = payload.decode("utf-8", errors="replace").strip()
                    key_str = str(field_name).strip()
                    if key_str == "models":
                        models_list.extend(cls._parse_models_field(val_str))
                    else:
                        fields[key_str] = val_str

            if file_bytes is None:
                raise ApiDomainError(
                    status_code=422,
                    error_code="MISSING_CSV_FILE",
                    message="Thiếu trường tệp 'file' trong biểu mẫu multipart/form-data.",
                )

            horizon_raw = fields.get("horizon", "24")
            try:
                horizon_val = int(horizon_raw)
            except ValueError as exc:
                raise ApiDomainError(
                    status_code=422,
                    error_code="INVALID_HORIZON",
                    message=f"Giá trị horizon không hợp lệ: {horizon_raw!r}.",
                ) from exc

            return ParsedCsvUploadPayload(
                file_bytes=file_bytes,
                filename=filename,
                station=fields.get("station") or None,
                origin_iso=fields.get("origin_iso") or None,
                horizon=horizon_val,
                models=models_list or ["patchtst"],
                variant=(fields.get("variant") or "pretrained").strip().lower(),
            )

        return ParsedCsvUploadPayload(
            file_bytes=body_bytes,
            filename="upload.csv",
            horizon=24,
            models=["patchtst"],
            variant="pretrained",
        )


class ObservatoryApiService:
    """
    Lớp dịch vụ trung tâm điều phối 12 REST endpoints của Beijing PM2.5 Atmospheric Observatory.

    Kết nối `AssetRegistry`, `TelemetryRepository`, `SmogEpisodeCatalog`, `ArenaMetricsRepository`,
    `XAIRepository`, `PRSAValidator`, `InferenceReadinessGate`, `CausalInferencePreprocessor`,
    `BaseForecastEngine` và `BoundedComputeGate`.
    """

    def __init__(
        self,
        config: Optional[ObservatoryConfig] = None,
        compute_gate: Optional[BoundedComputeGate] = None,
    ) -> None:
        """
        Khởi tạo `ObservatoryApiService`.

        Tham số:
            config (Optional[ObservatoryConfig]): Cấu hình trung tâm (tự tạo mặc định nếu None).
            compute_gate (Optional[BoundedComputeGate]): Cổng điều phối slot RAM (tự tạo nếu None).
        """
        self.config: ObservatoryConfig = (
            config if config is not None else ObservatoryConfig()
        )
        self.registry: AssetRegistry = AssetRegistry(self.config)
        self.compute_gate: BoundedComputeGate = (
            compute_gate
            if compute_gate is not None
            else BoundedComputeGate(
                max_waiting=self.config.MAX_WAITING_QUEUE,
                wait_timeout=self.config.QUEUE_WAIT_TIMEOUT_SEC,
                body_read_timeout=self.config.BODY_READ_TIMEOUT_SEC,
                compute_timeout=self.config.COMPUTE_TIMEOUT_SEC,
                max_upload_bytes=self.config.MAX_UPLOAD_BYTES,
                stream_chunk_bytes=self.config.STREAM_CHUNK_BYTES,
            )
        )
        self.telemetry_repo: TelemetryRepository = TelemetryRepository(self.registry)
        self.episode_catalog: SmogEpisodeCatalog = SmogEpisodeCatalog(self.registry)
        self.arena_repo: ArenaMetricsRepository = ArenaMetricsRepository(self.registry)
        self.xai_repo: XAIRepository = XAIRepository(self.registry)
        self.readiness_gate: InferenceReadinessGate = InferenceReadinessGate()
        self._engine: Optional[BaseForecastEngine] = None
        self._engine_lock: threading.Lock = threading.Lock()

    def get_engine(self) -> BaseForecastEngine:
        """Khởi tạo lười (lazy-init) và trả về đối tượng `BaseForecastEngine` an toàn đa luồng."""
        if self._engine is None:
            with self._engine_lock:
                if self._engine is None:
                    self._engine = ForecastEngineFactory.create(
                        registry=self.registry,
                        engine_mode=self.config.engine_mode,
                    )
        if self._engine is None:
            raise ApiDomainError(
                status_code=503,
                error_code="INFERENCE_ENGINE_UNAVAILABLE",
                message="Không có engine suy luận khả dụng trong môi trường hiện tại.",
                headers={"X-Error-Source": "app-missing-assets"},
            )
        return self._engine

    @staticmethod
    def _check_cancel(cancel_event: threading.Event) -> None:
        """Kiểm tra cờ hủy hợp tác giữa các chặng tính toán nặng trên worker thread."""
        if cancel_event.is_set():
            raise ComputeCancelledError()

    def _get_compute_context(self, request: Request) -> ComputeRequestContext:
        """Lấy `ComputeRequestContext` đã được `ComputeAdmissionMiddleware` gắn vào ASGI scope."""
        ctx = request.scope.get("observatory.compute_context")
        if isinstance(ctx, ComputeRequestContext):
            return ctx
        return ComputeRequestContext(
            request_tag="unwrapped",
            body_bytes=b"",
            content_type=request.headers.get("content-type", ""),
        )

    def _enforce_csv_post_parse_caps(self, csv_bytes: bytes) -> None:
        """
        Kiểm tra luồng `csv.reader` tuần tự (không cấp phát DataFrame pandas) cho các giới hạn
        an toàn của tệp CSV trước khi giải mã đầy đủ:
        - `MAX_ROWS = 50,000` dòng dữ liệu (không tính dòng tiêu đề).
        - `MAX_COLS = 40` cột trên mỗi dòng.
        - `MAX_CELL_CHARS = 64` ký tự tối đa cho tên cột và từng ô.

        Ném `ApiDomainError(status_code=422)` ngay khi phát hiện vượt ngưỡng.
        """
        if not csv_bytes:
            return

        for enc in PRSAValidator.ENCODINGS:
            bio = io.BytesIO(csv_bytes)
            text_stream = io.TextIOWrapper(bio, encoding=enc, errors="strict", newline="")
            try:
                reader = csv.reader(text_stream)
                header: Optional[List[str]] = None
                row_count = 0

                for row in reader:
                    if not row:
                        continue
                    if header is None:
                        header = row
                        col_count = len(header)
                        if col_count > self.config.MAX_COLS:
                            raise ApiDomainError(
                                status_code=422,
                                error_code="CSV_DIMENSION_LIMIT_EXCEEDED",
                                message=(
                                    f"Kích thước bảng CSV vượt giới hạn an toàn ({col_count} cột; "
                                    f"tối đa {self.config.MAX_ROWS} dòng x {self.config.MAX_COLS} cột)."
                                ),
                                details={
                                    "max_rows": self.config.MAX_ROWS,
                                    "max_cols": self.config.MAX_COLS,
                                    "observed_rows_at_least": 0,
                                    "observed_cols": col_count,
                                },
                            )
                        for col_name in header:
                            if len(col_name) > self.config.MAX_CELL_CHARS:
                                raise ApiDomainError(
                                    status_code=422,
                                    error_code="CSV_CELL_LENGTH_EXCEEDED",
                                    message=(
                                        f"Tên cột trong CSV vượt quá {self.config.MAX_CELL_CHARS} ký tự."
                                    ),
                                )
                        continue

                    row_count += 1
                    col_count = len(row)
                    if row_count > self.config.MAX_ROWS or col_count > self.config.MAX_COLS:
                        observed_cols = max(len(header), col_count)
                        raise ApiDomainError(
                            status_code=422,
                            error_code="CSV_DIMENSION_LIMIT_EXCEEDED",
                            message=(
                                f"Kích thước bảng CSV vượt giới hạn an toàn ({row_count} dòng x {observed_cols} cột; "
                                f"tối đa {self.config.MAX_ROWS} dòng x {self.config.MAX_COLS} cột)."
                            ),
                            details={
                                "max_rows": self.config.MAX_ROWS,
                                "max_cols": self.config.MAX_COLS,
                                "observed_rows_at_least": row_count,
                                "observed_cols": observed_cols,
                            },
                        )

                    for col_idx, cell in enumerate(row):
                        if len(cell) > self.config.MAX_CELL_CHARS:
                            col_label = (
                                header[col_idx] if col_idx < len(header) else f"col_{col_idx}"
                            )
                            raise ApiDomainError(
                                status_code=422,
                                error_code="CSV_CELL_LENGTH_EXCEEDED",
                                message=(
                                    f"Phát hiện ô văn bản ở cột '{col_label}' dài quá "
                                    f"{self.config.MAX_CELL_CHARS} ký tự."
                                ),
                                details={
                                    "column": str(col_label),
                                    "max_cell_chars": self.config.MAX_CELL_CHARS,
                                },
                            )
                return
            except UnicodeDecodeError:
                continue
            except csv.Error as exc:
                if "field larger than field limit" in str(exc).lower():
                    raise ApiDomainError(
                        status_code=422,
                        error_code="CSV_CELL_LENGTH_EXCEEDED",
                        message=(
                            f"Phát hiện ô văn bản trong CSV dài vượt quá giới hạn an toàn "
                            f"({self.config.MAX_CELL_CHARS} ký tự)."
                        ),
                        details={"max_cell_chars": self.config.MAX_CELL_CHARS},
                    ) from exc
                return
            finally:
                try:
                    text_stream.detach()
                except Exception:
                    pass
                bio.close()

    def _validate_models_allowlist(
        self,
        models: List[str],
        mode: str,
        horizon: int,
        variant: str,
        station: Optional[str],
        manifest_status: Optional[ManifestStatus] = None,
    ) -> None:
        """
        Kiểm tra toàn bộ danh sách `models` được yêu cầu với allowlist `servable == True`
        trong `onnx_manifest.json` (áp dụng đồng nhất cho cả ONNX và PyTorch).

        Ném `ApiDomainError(status_code=503, error_code="MODEL_NOT_SERVABLE")` nếu có bất kỳ
        khóa mô hình nào bị chặn hoặc không hợp lệ.
        """
        if horizon not in ObservatoryConfig.HORIZONS:
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_HORIZON",
                message=f"Tầm dự báo H={horizon} không hợp lệ. Chỉ hỗ trợ {ObservatoryConfig.HORIZONS}.",
            )

        var_clean = str(variant).strip().lower()
        mode_clean = str(mode).strip().lower()
        if var_clean not in {"pretrained", "finetuned"}:
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_VARIANT",
                message=f"Biến thể trọng số '{variant}' không hợp lệ ('pretrained' | 'finetuned').",
            )
        if var_clean == "finetuned" and (int(horizon) != 24 or mode_clean != "multivariate"):
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_VARIANT_CONFIGURATION",
                message="Chế độ trọng số tinh chỉnh theo trạm ('finetuned') chỉ hỗ trợ Multivariate H=24.",
            )

        blocked_keys: List[str] = []
        reasons: Dict[str, str] = {}
        station_arg = station if var_clean == "finetuned" else None

        for raw_m in models:
            m_clean = str(raw_m).strip().lower()
            if m_clean not in ObservatoryConfig.SUPPORTED_MODELS:
                raise ApiDomainError(
                    status_code=422,
                    error_code="UNSUPPORTED_MODEL_ARCHITECTURE",
                    message=(
                        f"Kiến trúc mô hình '{raw_m}' không tồn tại. "
                        f"Chỉ hỗ trợ {ObservatoryConfig.SUPPORTED_MODELS}."
                    ),
                )
            model_key = ObservatoryConfig.make_model_key(
                model=m_clean,
                mode=mode_clean,
                horizon=int(horizon),
                variant=var_clean,
                station=station_arg,
            )
            if manifest_status is not None:
                servable, reason = self.registry.check_model_servable_in_status(
                    status=manifest_status,
                    model=m_clean,
                    mode=mode_clean,
                    horizon=int(horizon),
                    variant=var_clean,
                    station=station_arg,
                )
            else:
                servable, reason = self.registry.is_model_servable(
                    model=m_clean,
                    mode=mode_clean,
                    horizon=int(horizon),
                    variant=var_clean,
                    station=station_arg,
                )
            if not servable:
                blocked_keys.append(model_key)
                reasons[model_key] = str(reason or "model_not_servable")

        if blocked_keys:
            first_reason = next(iter(reasons.values()), "model_not_servable")
            raise ApiDomainError(
                status_code=503,
                error_code="MODEL_NOT_SERVABLE",
                message=(
                    f"Một hoặc nhiều mô hình được yêu cầu không nằm trong danh sách phát hành "
                    f"cho phép phục vụ ({', '.join(blocked_keys)})."
                ),
                details={"reasons": reasons, "reason": first_reason},
                blocked_models=blocked_keys,
            )

    @staticmethod
    def _build_forecast_series(
        model_name: str,
        origin_iso: str,
        exec_res: Any,
        ground_truth: List[GroundTruthPoint],
        observed_mask_available: bool,
    ) -> ModelForecastSeries:
        """
        Đóng gói kết quả suy luận của một mô hình thành `ModelForecastSeries`,
        tính MAE/RMSE nghiêm ngặt chỉ trên các giờ Ground Truth có `is_observed is True`.
        """
        t0 = TimestampNormalizer.to_shanghai_ts(origin_iso)
        points: List[ForecastPoint] = []
        peak_val: Optional[float] = None
        peak_iso: Optional[str] = None
        spike_hours = 0

        for step_idx, raw_val in enumerate(exec_res.values_ugm3, start=1):
            ts_step = (t0 + pd.Timedelta(hours=step_idx)).isoformat()
            val_ugm3 = round(float(raw_val), 4)
            band = ObservatoryConfig.classify_pm25_severity_band(val_ugm3)
            points.append(
                ForecastPoint(
                    step=step_idx,
                    timestamp_iso=ts_step,
                    pm25_ugm3=val_ugm3,
                    severity_band=band,
                )
            )
            if peak_val is None or val_ugm3 > peak_val:
                peak_val = val_ugm3
                peak_iso = ts_step
            if val_ugm3 >= ObservatoryConfig.SMOG_SPIKE_THRESHOLD:
                spike_hours += 1

        mae_val: Optional[float] = None
        rmse_val: Optional[float] = None
        if observed_mask_available and ground_truth:
            gt_by_ts = {
                pt.timestamp_iso: pt
                for pt in ground_truth
                if pt.is_observed is True and pt.pm25_ugm3 is not None
            }
            abs_errors: List[float] = []
            sq_errors: List[float] = []
            for f_pt in points:
                gt_pt = gt_by_ts.get(f_pt.timestamp_iso)
                if gt_pt is not None and gt_pt.pm25_ugm3 is not None:
                    diff = float(f_pt.pm25_ugm3) - float(gt_pt.pm25_ugm3)
                    abs_errors.append(abs(diff))
                    sq_errors.append(diff * diff)
            if abs_errors:
                mae_val = round(float(np.mean(abs_errors)), 4)
                rmse_val = round(float(math.sqrt(float(np.mean(sq_errors)))), 4)

        return ModelForecastSeries(
            model=str(model_name).strip().lower(),
            model_key=exec_res.model_key,
            serving_variant=exec_res.serving_variant,
            latency_ms=exec_res.latency_ms,
            points=points,
            mae=mae_val,
            rmse=rmse_val,
            peak_pm25_ugm3=peak_val,
            peak_timestamp_iso=peak_iso,
            smog_spike_hours=spike_hours,
        )

    def get_health_payload(self) -> Dict[str, Any]:
        """Xây dựng phản hồi cho `GET /api/health` ở mọi cấp vận hành (Cấp 0 / 1 / 2)."""
        capabilities, missing, manifest_status = (
            self.registry.compute_capabilities_with_manifest()
        )

        active_engine = "none"
        if capabilities.live_inference:
            try:
                active_engine = self.get_engine().engine_name
            except Exception:
                active_engine = "none"
        elif self.config.engine_mode in {"onnx", "pytorch"}:
            active_engine = self.config.engine_mode

        if not capabilities.live_inference and not capabilities.map_replay:
            tier = "tier_0_zero_mount"
        elif active_engine == "pytorch":
            tier = "tier_2_pytorch_fallback"
        elif active_engine == "onnx":
            tier = "tier_1_onnx_runtime"
        else:
            tier = "tier_0_zero_mount"

        health_model = HealthResponse(
            status="ok",
            engine=active_engine,
            tier=tier,
            manifest_verified=manifest_status.verified,
            capabilities=capabilities,
            missing_assets=missing,
            servable_models_count=manifest_status.servable_models_count,
            informer_release_blocked=manifest_status.informer_release_blocked,
            selected_informer_adapter=manifest_status.selected_informer_adapter,
        )
        payload = health_model.model_dump()
        payload["available_models_count"] = manifest_status.servable_models_count
        payload["rss_mib"] = ProcessMemoryInspector.get_current_rss_mib()
        return payload

    def get_stations_payload(self) -> List[StationInfoResponse]:
        """Xây dựng danh sách 12 trạm kèm `test_stats` (hoặc `None` ở Cấp 0) cho `GET /api/stations`."""
        paths = self.registry.resolve_paths()
        station_metas = ObservatoryConfig.load_station_registry(paths.stations_wgs84_path)
        capabilities, _ = self.registry.compute_capabilities()
        stats_map = (
            self.telemetry_repo.get_station_test_stats()
            if capabilities.map_replay
            else None
        )

        results: List[StationInfoResponse] = []
        for meta in station_metas:
            st_stats = stats_map.get(meta.station_id) if stats_map is not None else None
            results.append(
                StationInfoResponse(
                    station_id=meta.station_id,
                    lat=meta.lat,
                    lon=meta.lon,
                    crs=meta.crs,
                    zone=meta.zone,
                    verification_status=meta.verification_status,
                    source_name=meta.source_name,
                    source_record_id=meta.source_record_id,
                    verified_date=meta.verified_date,
                    test_stats=st_stats,
                )
            )
        return results

    def require_map_replay_capability(self) -> None:
        """Kiểm tra cờ `capabilities.map_replay`; ném HTTP 503 nếu thiếu tài nguyên phát lại bản đồ."""
        capabilities, missing = self.registry.compute_capabilities()
        if not capabilities.map_replay:
            raise ApiDomainError(
                status_code=503,
                error_code="MAP_REPLAY_UNAVAILABLE",
                message=(
                    "Tính năng phát lại bản đồ khí quyển hiện không khả dụng do thiếu tệp "
                    "telemetry_test.parquet hoặc smog_episodes.json."
                ),
                missing_assets=missing,
                headers={"X-Error-Source": "app-missing-assets"},
            )

    def execute_station_forecast_sync(
        self,
        req: StationForecastRequest,
        cancel_event: threading.Event,
    ) -> StationForecastResponse:
        """Thực thi suy luận đa mô hình tuần tự trên dữ liệu trạm bên trong worker thread."""
        self._check_cancel(cancel_event)

        st_clean = str(req.station).strip()
        if st_clean not in ObservatoryConfig.PRSA_STATIONS:
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_STATION",
                message=f"Tên trạm '{req.station}' không thuộc 12 trạm PRSA chuẩn.",
            )

        capabilities, missing, manifest_status = (
            self.registry.compute_capabilities_with_manifest()
        )
        if not capabilities.live_inference:
            raise ApiDomainError(
                status_code=503,
                error_code="INFERENCE_ASSETS_MISSING",
                message="Máy chủ hiện chưa mount đủ tài nguyên mô hình/scaler để chạy suy luận.",
                missing_assets=missing,
                headers={"X-Error-Source": "app-missing-assets"},
            )

        self._validate_models_allowlist(
            models=req.models,
            mode=req.feature_mode,
            horizon=req.horizon,
            variant=req.variant,
            station=st_clean,
            manifest_status=manifest_status,
        )

        self._check_cancel(cancel_event)
        try:
            bundle = self.telemetry_repo.get_station_window_and_gt(
                station=st_clean,
                origin_iso=req.origin_iso,
                horizon=req.horizon,
            )
        except (KeyError, ValueError) as exc:
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_ORIGIN_WINDOW",
                message=str(exc),
            ) from exc

        engine = self.get_engine()
        x_scaled = (
            bundle.scaled_input_31
            if req.feature_mode == "multivariate"
            else bundle.scaled_input_1
        )
        station_for_engine = st_clean if req.variant == "finetuned" else None

        forecasts: List[ModelForecastSeries] = []
        for model_name in req.models:
            self._check_cancel(cancel_event)
            try:
                exec_res = engine.predict(
                    model=model_name,
                    mode=req.feature_mode,
                    horizon=req.horizon,
                    variant=req.variant,
                    station=station_for_engine,
                    x_scaled=x_scaled,
                )
            except ModelNotServableError as exc:
                raise ApiDomainError(
                    status_code=503,
                    error_code=exc.error_code,
                    message=exc.message,
                    blocked_models=exc.blocked_models,
                    details={"reason": exc.reason, "model_key": exc.model_key},
                ) from exc
            except InferenceOutputError as exc:
                raise ApiDomainError(
                    status_code=500,
                    error_code=exc.error_code,
                    message=exc.message,
                    details=exc.details,
                ) from exc

            series = self._build_forecast_series(
                model_name=model_name,
                origin_iso=bundle.origin_iso,
                exec_res=exec_res,
                ground_truth=bundle.ground_truth,
                observed_mask_available=bundle.observed_mask_available,
            )
            forecasts.append(series)

        primary_mae = forecasts[0].mae if forecasts else None
        primary_rmse = forecasts[0].rmse if forecasts else None

        return StationForecastResponse(
            station=st_clean,
            origin_iso=bundle.origin_iso,
            horizon=req.horizon,
            variant=req.variant,
            feature_mode=req.feature_mode,
            engine=engine.engine_name,
            history=bundle.history,
            forecasts=forecasts,
            ground_truth=bundle.ground_truth,
            observed_mask_available=bundle.observed_mask_available,
            observed_gt_count=bundle.observed_gt_count,
            mae=primary_mae,
            rmse=primary_rmse,
            kpi_unavailable_reason=bundle.kpi_unavailable_reason,
            meteorology_at_origin=bundle.meteorology_at_origin,
        )

    @staticmethod
    def _decode_csv_bytes_lean(
        raw_bytes: bytes, preferred_encoding: str = ""
    ) -> Tuple[Optional[pd.DataFrame], str, Optional[str]]:
        """
        Giải mã CSV trực tiếp từ `io.BytesIO` không tạo chuỗi `str` trung gian lớn trên RAM.
        """
        if not raw_bytes:
            return None, "", "Tệp CSV rỗng (0 byte)."

        enc_candidates: List[str] = []
        if preferred_encoding:
            enc_candidates.append(preferred_encoding)
        for enc in PRSAValidator.ENCODINGS:
            if enc not in enc_candidates:
                enc_candidates.append(enc)

        last_err = ""
        for enc in enc_candidates:
            bio = io.BytesIO(raw_bytes)
            try:
                df = pd.read_csv(bio, encoding=enc)
                return df, enc, None
            except UnicodeDecodeError as exc:
                last_err = f"Lỗi bảng mã {enc}: {exc}"
            except pd.errors.EmptyDataError:
                return None, enc, "Tệp CSV không có dòng dữ liệu hoặc thiếu header."
            except pd.errors.ParserError as exc:
                return None, enc, f"Cấu trúc CSV không hợp lệ ({exc})."
            finally:
                bio.close()
        return None, "", f"Không đọc được bảng mã tệp CSV ({last_err})."

    @staticmethod
    def _trim_process_heap_linux() -> None:
        """Trả lại các trang heap glibc đã giải phóng về nhân Linux (no-op trên Windows/macOS)."""
        if os.name != "posix":
            return
        try:
            import ctypes

            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass

    def _release_cached_sessions_for_large_csv(self, csv_byte_len: int) -> None:
        """
        Giải phóng tạm bộ nhớ đệm ONNX/PyTorch (và bộ đệm telemetry nạp từ đĩa khi >= 1 MiB)
        trước khi phân tích tệp CSV lớn để đỉnh RAM của pandas không chồng lấn với các bộ đệm
        tĩnh, giữ `VmHWM <= 240 MiB` ngay cả khi dịch vụ không sử dụng swap.
        """
        if csv_byte_len < 512 * 1024:
            return
        with self._engine_lock:
            engine = self._engine
        if engine is not None and hasattr(engine, "clear_cache"):
            engine.clear_cache()
        if csv_byte_len >= 1024 * 1024:
            self.telemetry_repo.clear_cache()
        gc.collect()
        self._trim_process_heap_linux()

    def execute_csv_audit_sync(
        self,
        body_bytes: bytes,
        content_type: str,
        cancel_event: threading.Event,
    ) -> CsvAuditResponse:
        """Thực thi kiểm toán CSV và cổng sẵn sàng suy luận nhân quả bên trong worker thread."""
        self._check_cancel(cancel_event)
        parsed = MultipartCsvPayloadParser.parse(
            body_bytes=body_bytes, content_type=content_type
        )
        body_bytes = b""
        gc.collect()
        self._enforce_csv_post_parse_caps(parsed.file_bytes)
        self._check_cancel(cancel_event)
        self._release_cached_sessions_for_large_csv(len(parsed.file_bytes))

        validator = PRSAValidator(lookback=self.config.LOOKBACK_HOURS)
        val_report = validator.validate_bytes(
            parsed.file_bytes, source_name=parsed.filename
        )

        target_station = (
            parsed.station
            or (val_report.stations[0] if val_report.stations else "Unknown")
        )
        valid_origins = (
            validator.get_valid_origins(target_station)
            if val_report.is_valid and val_report.stations
            else []
        )
        target_origin = (
            parsed.origin_iso
            or (valid_origins[-1] if valid_origins else (val_report.end_time or ""))
        )
        del validator
        gc.collect()
        if len(parsed.file_bytes) >= 512 * 1024:
            self._trim_process_heap_linux()

        self._check_cancel(cancel_event)
        df_raw_decoded, _, _ = self._decode_csv_bytes_lean(
            parsed.file_bytes, preferred_encoding=val_report.encoding_used
        )
        parsed.file_bytes = b""
        gc.collect()
        df_for_readiness = df_raw_decoded if df_raw_decoded is not None else pd.DataFrame()
        del df_raw_decoded

        readiness_report, df_le_t0 = self.readiness_gate.evaluate(
            df=df_for_readiness,
            station=target_station,
            origin_iso=target_origin,
            requested_horizon=parsed.horizon,
        )
        del df_for_readiness
        del df_le_t0
        gc.collect()
        capabilities, _ = self.registry.compute_capabilities()

        return CsvAuditResponse(
            audit_valid=val_report.is_valid,
            audit_report=val_report.model_dump(),
            data_readiness=readiness_report,
            runtime_inference_available=capabilities.live_inference,
            valid_origins=valid_origins,
            stations=val_report.stations,
        )

    def _run_csv_forecast_pipeline_sync(
        self,
        parsed: ParsedCsvUploadPayload,
        cancel_event: threading.Event,
    ) -> CsvForecastResponse:
        """Chuỗi xử lý chung cho `/api/forecast/csv` và `/api/forecast/csv/sample` trên worker thread."""
        self._check_cancel(cancel_event)

        capabilities, missing, manifest_status = (
            self.registry.compute_capabilities_with_manifest()
        )
        if not capabilities.live_inference:
            raise ApiDomainError(
                status_code=503,
                error_code="INFERENCE_ASSETS_MISSING",
                message="Máy chủ hiện chưa đủ tài nguyên model/scaler để suy luận trên CSV.",
                missing_assets=missing,
                headers={"X-Error-Source": "app-missing-assets"},
            )

        self._enforce_csv_post_parse_caps(parsed.file_bytes)
        self._check_cancel(cancel_event)
        self._release_cached_sessions_for_large_csv(len(parsed.file_bytes))

        validator = PRSAValidator(lookback=self.config.LOOKBACK_HOURS)
        val_report = validator.validate_bytes(
            parsed.file_bytes, source_name=parsed.filename
        )

        target_station = (
            parsed.station
            or (val_report.stations[0] if val_report.stations else "Dongsi")
        )
        valid_origins = (
            validator.get_valid_origins(target_station)
            if val_report.is_valid and val_report.stations
            else []
        )
        target_origin = (
            parsed.origin_iso
            or (valid_origins[-1] if valid_origins else (val_report.end_time or ""))
        )
        del validator
        gc.collect()
        if len(parsed.file_bytes) >= 512 * 1024:
            self._trim_process_heap_linux()

        self._check_cancel(cancel_event)
        df_raw_decoded, _, _ = self._decode_csv_bytes_lean(
            parsed.file_bytes, preferred_encoding=val_report.encoding_used
        )
        parsed.file_bytes = b""
        gc.collect()
        df_for_readiness = df_raw_decoded if df_raw_decoded is not None else pd.DataFrame()
        del df_raw_decoded

        readiness, df_le_t0 = self.readiness_gate.evaluate(
            df=df_for_readiness,
            station=target_station,
            origin_iso=target_origin,
            requested_horizon=parsed.horizon,
        )
        del df_for_readiness
        gc.collect()

        if not readiness.inference_ready or readiness.feature_mode == "blocked":
            del df_le_t0
            gc.collect()
            raise ApiDomainError(
                status_code=422,
                error_code=readiness.error_code or "CSV_NOT_INFERENCE_READY",
                message=(
                    "; ".join(readiness.errors)
                    if readiness.errors
                    else "Dữ liệu CSV không đạt điều kiện suy luận nhân quả tại mốc t₀."
                ),
                details={"data_readiness": readiness.model_dump()},
            )

        if readiness.feature_mode == "univariate_fallback":
            engine_mode_str = "univariate"
            effective_horizon = 24
            effective_variant = "pretrained"
        else:
            engine_mode_str = "multivariate"
            effective_horizon = int(readiness.effective_horizon)
            effective_variant = parsed.variant

        self._validate_models_allowlist(
            models=parsed.models,
            mode=engine_mode_str,
            horizon=effective_horizon,
            variant=effective_variant,
            station=target_station,
            manifest_status=manifest_status,
        )

        self._check_cancel(cancel_event)
        scalers = self.registry.load_scalers()
        try:
            imputation_stats = self.registry.load_imputation_stats()
        except FileNotFoundError:
            imputation_stats = {}

        preprocessor = CausalInferencePreprocessor(
            scalers=scalers,
            imputation_stats=imputation_stats,
            lookback_hours=self.config.LOOKBACK_HOURS,
        )
        try:
            prepared = preprocessor.build_inference_tensor(
                df_le_t0=df_le_t0,
                readiness=readiness,
                station=target_station,
                origin_iso=readiness.origin_iso,
            )
        except PreprocessingContractError as exc:
            raise ApiDomainError(
                status_code=422,
                error_code=exc.error_code,
                message=exc.message,
                details=exc.details,
            ) from exc
        finally:
            del df_le_t0
            gc.collect()

        engine = self.get_engine()
        station_for_engine = (
            target_station if effective_variant == "finetuned" else None
        )
        forecasts: List[ModelForecastSeries] = []

        for model_name in parsed.models:
            self._check_cancel(cancel_event)
            try:
                exec_res = engine.predict(
                    model=model_name,
                    mode=engine_mode_str,
                    horizon=effective_horizon,
                    variant=effective_variant,
                    station=station_for_engine,
                    x_scaled=prepared.tensor,
                )
            except ModelNotServableError as exc:
                raise ApiDomainError(
                    status_code=503,
                    error_code=exc.error_code,
                    message=exc.message,
                    blocked_models=exc.blocked_models,
                    details={"reason": exc.reason, "model_key": exc.model_key},
                ) from exc
            except InferenceOutputError as exc:
                raise ApiDomainError(
                    status_code=500,
                    error_code=exc.error_code,
                    message=exc.message,
                    details=exc.details,
                ) from exc

            series = self._build_forecast_series(
                model_name=model_name,
                origin_iso=prepared.origin_iso,
                exec_res=exec_res,
                ground_truth=[],
                observed_mask_available=False,
            )
            forecasts.append(series)

        combined_warnings = list(val_report.warnings) + list(readiness.warnings)
        return CsvForecastResponse(
            source_name=parsed.filename,
            station=target_station,
            origin_iso=prepared.origin_iso,
            requested_horizon=parsed.horizon,
            effective_horizon=effective_horizon,
            feature_mode=prepared.feature_mode,
            preprocessing_version=PREPROCESSING_VERSION,
            engine=engine.engine_name,
            audit_report=val_report.model_dump(),
            data_readiness=readiness,
            history=prepared.history,
            forecasts=forecasts,
            meteorology_at_origin=prepared.meteorology_at_origin,
            warnings=combined_warnings,
        )

    def execute_csv_forecast_sync(
        self,
        body_bytes: bytes,
        content_type: str,
        cancel_event: threading.Event,
    ) -> CsvForecastResponse:
        """Giải mã tệp CSV tải lên và thực thi suy luận nhân quả bên trong worker thread."""
        parsed = MultipartCsvPayloadParser.parse(
            body_bytes=body_bytes, content_type=content_type
        )
        body_bytes = b""
        gc.collect()
        return self._run_csv_forecast_pipeline_sync(
            parsed=parsed, cancel_event=cancel_event
        )

    def execute_sample_csv_forecast_sync(
        self,
        body_bytes: bytes,
        cancel_event: threading.Event,
    ) -> CsvForecastResponse:
        """Đọc tệp CSV mẫu PRSA chỉ đọc trên máy chủ và thực thi suy luận nhân quả."""
        self._check_cancel(cancel_event)
        capabilities, missing = self.registry.compute_capabilities()
        if not (capabilities.live_inference and capabilities.csv_sample_available):
            raise ApiDomainError(
                status_code=503,
                error_code="SAMPLE_CSV_UNAVAILABLE",
                message="Tệp CSV mẫu hoặc tài nguyên suy luận hiện không khả dụng trên máy chủ.",
                missing_assets=missing,
                headers={"X-Error-Source": "app-missing-assets"},
            )

        paths = self.registry.resolve_paths()
        sample_path = paths.sample_csv_path
        if sample_path is None or not sample_path.exists():
            raise ApiDomainError(
                status_code=503,
                error_code="SAMPLE_CSV_UNAVAILABLE",
                message="Không tìm thấy tệp CSV mẫu trên đĩa.",
                missing_assets=missing,
                headers={"X-Error-Source": "app-missing-assets"},
            )

        params: Dict[str, Any] = {}
        if body_bytes and body_bytes.strip():
            try:
                decoded_body = body_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ApiDomainError(
                    status_code=422,
                    error_code="INVALID_SAMPLE_FORECAST_PARAMS",
                    message="Thân JSON đầu vào phải sử dụng mã hóa UTF-8 hợp lệ.",
                ) from exc
            try:
                loaded = json.loads(decoded_body)
            except json.JSONDecodeError as exc:
                raise ApiDomainError(
                    status_code=422,
                    error_code="INVALID_SAMPLE_FORECAST_PARAMS",
                    message=f"Nội dung JSON không hợp lệ: {exc.msg}.",
                ) from exc
            if not isinstance(loaded, dict):
                raise ApiDomainError(
                    status_code=422,
                    error_code="INVALID_SAMPLE_FORECAST_PARAMS",
                    message="Thân request cho /api/forecast/csv/sample phải là một đối tượng JSON ({...}).",
                )
            params = loaded

        raw_horizon = params.get("horizon", 24)
        if isinstance(raw_horizon, bool):
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_HORIZON",
                message=f"Giá trị horizon không hợp lệ: {raw_horizon!r}.",
            )
        if isinstance(raw_horizon, int):
            horizon_val = raw_horizon
        elif isinstance(raw_horizon, str):
            stripped_h = raw_horizon.strip()
            try:
                horizon_val = int(stripped_h)
            except ValueError as exc:
                raise ApiDomainError(
                    status_code=422,
                    error_code="INVALID_HORIZON",
                    message=f"Giá trị horizon không hợp lệ: {raw_horizon!r}.",
                ) from exc
        else:
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_HORIZON",
                message=f"Giá trị horizon phải là số nguyên trong {ObservatoryConfig.HORIZONS}: {raw_horizon!r}.",
            )

        if horizon_val not in ObservatoryConfig.HORIZONS:
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_HORIZON",
                message=f"Tầm dự báo H={horizon_val} không hợp lệ. Chỉ hỗ trợ {ObservatoryConfig.HORIZONS}.",
            )

        raw_station = params.get("station")
        if raw_station is not None and not isinstance(raw_station, str):
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_SAMPLE_FORECAST_PARAMS",
                message="Tham số 'station' phải là chuỗi ký tự hợp lệ.",
            )
        station_val = raw_station.strip() or None if isinstance(raw_station, str) else None

        raw_origin = params.get("origin_iso")
        if raw_origin is not None and not isinstance(raw_origin, str):
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_SAMPLE_FORECAST_PARAMS",
                message="Tham số 'origin_iso' phải là chuỗi ký tự ISO hợp lệ.",
            )
        origin_val = raw_origin.strip() or None if isinstance(raw_origin, str) else None

        raw_variant = params.get("variant", "pretrained")
        if raw_variant is not None and not isinstance(raw_variant, str):
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_SAMPLE_FORECAST_PARAMS",
                message="Tham số 'variant' phải là chuỗi ('pretrained' | 'finetuned').",
            )
        variant_val = (
            raw_variant.strip().lower() or "pretrained"
            if isinstance(raw_variant, str)
            else "pretrained"
        )

        raw_models = params.get("models")
        if raw_models is not None and not isinstance(raw_models, (list, str)):
            raise ApiDomainError(
                status_code=422,
                error_code="INVALID_SAMPLE_FORECAST_PARAMS",
                message="Tham số 'models' phải là danh sách hoặc chuỗi tên mô hình.",
            )

        parsed = ParsedCsvUploadPayload(
            file_bytes=sample_path.read_bytes(),
            filename=sample_path.name,
            station=station_val,
            origin_iso=origin_val,
            horizon=horizon_val,
            models=MultipartCsvPayloadParser._parse_models_field(raw_models),
            variant=variant_val,
        )
        return self._run_csv_forecast_pipeline_sync(
            parsed=parsed, cancel_event=cancel_event
        )


class ObservatoryAppFactory:
    """
    Nhà máy khởi tạo ứng dụng `FastAPI` đã gắn `ComputeAdmissionMiddleware`,
    đăng ký đủ 12 REST endpoints và mount giao diện tĩnh SPA `web/dist/` (nếu tồn tại).
    """

    @classmethod
    def create_app(
        cls,
        config: Optional[ObservatoryConfig] = None,
        compute_gate: Optional[BoundedComputeGate] = None,
    ) -> FastAPI:
        """
        Tạo và cấu hình đối tượng `FastAPI` hoàn chỉnh.

        Tham số:
            config (Optional[ObservatoryConfig]): Cấu hình đường dẫn và tham số hệ thống.
            compute_gate (Optional[BoundedComputeGate]): Cổng điều phối slot RAM (tùy chọn cho test).

        Trả về:
            FastAPI: Ứng dụng FastAPI đã bọc `ComputeAdmissionMiddleware`.
        """
        service = ObservatoryApiService(config=config, compute_gate=compute_gate)

        fastapi_app = FastAPI(
            title=ObservatoryConfig.APP_TITLE,
            version="3.4.0",
            description="REST API cho hệ thống Beijing PM2.5 Atmospheric Observatory (WP05 & WP06).",
        )
        fastapi_app.state.observatory_service = service
        fastapi_app.state.compute_gate = service.compute_gate

        fastapi_app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )
        fastapi_app.add_middleware(
            ComputeAdmissionMiddleware,
            gate=service.compute_gate,
        )

        @fastapi_app.exception_handler(ApiDomainError)
        async def _handle_domain_error(
            request: Request, exc: ApiDomainError
        ) -> JSONResponse:
            return JSONResponse(
                status_code=exc.status_code,
                content=exc.error_detail.model_dump(),
                headers=exc.headers,
            )

        @fastapi_app.exception_handler(ComputeCancelledError)
        async def _handle_cancelled_error(
            request: Request, exc: ComputeCancelledError
        ) -> JSONResponse:
            err = ApiErrorDetail(
                error_code="COMPUTE_CANCELLED",
                message=exc.message,
            )
            return JSONResponse(status_code=499, content=err.model_dump())

        # 1. GET /api/health
        @fastapi_app.get("/api/health")
        def get_health() -> JSONResponse:
            return JSONResponse(status_code=200, content=service.get_health_payload())

        # 2. GET /api/stations
        @fastapi_app.get("/api/stations", response_model=List[StationInfoResponse])
        def get_stations() -> List[StationInfoResponse]:
            return service.get_stations_payload()

        # 3. GET /api/episodes
        @fastapi_app.get("/api/episodes")
        def get_episodes() -> Any:
            service.require_map_replay_capability()
            return service.episode_catalog.list_episodes()

        # 4. GET /api/map/frame
        @fastapi_app.get("/api/map/frame")
        def get_map_frame(
            timestamp: str = Query(..., description="Mốc thời gian khung giờ (ISO +08:00).")
        ) -> Any:
            service.require_map_replay_capability()
            try:
                return service.telemetry_repo.get_frame(timestamp)
            except KeyError as exc:
                raise ApiDomainError(
                    status_code=404,
                    error_code="FRAME_NOT_FOUND",
                    message=str(exc),
                ) from exc
            except ValueError as exc:
                raise ApiDomainError(
                    status_code=422,
                    error_code="INVALID_TIMESTAMP",
                    message=str(exc),
                ) from exc

        # 5. GET /api/map/episode/{episode_id}
        @fastapi_app.get("/api/map/episode/{episode_id}")
        def get_episode_frames(episode_id: str) -> Any:
            service.require_map_replay_capability()
            try:
                return service.telemetry_repo.get_episode_frames(episode_id)
            except KeyError as exc:
                raise ApiDomainError(
                    status_code=404,
                    error_code="EPISODE_NOT_FOUND",
                    message=str(exc),
                ) from exc

        # 6. POST /api/forecast/station
        @fastapi_app.post(
            "/api/forecast/station", response_model=StationForecastResponse
        )
        async def post_station_forecast(
            request: Request, payload: StationForecastRequest
        ) -> StationForecastResponse:
            ctx = service._get_compute_context(request)
            ctx.body_bytes = b""
            return await service.compute_gate.run_in_worker(
                context=ctx,
                work_fn=lambda cancel_ev: service.execute_station_forecast_sync(
                    req=payload, cancel_event=cancel_ev
                ),
            )

        # 7. POST /api/csv/audit
        @fastapi_app.post("/api/csv/audit", response_model=CsvAuditResponse)
        async def post_csv_audit(request: Request) -> CsvAuditResponse:
            ctx = service._get_compute_context(request)
            raw_body = ctx.body_bytes or await request.body()
            ctx.body_bytes = b""
            body_box = [raw_body]
            del raw_body
            content_type = ctx.content_type or request.headers.get("content-type", "")
            return await service.compute_gate.run_in_worker(
                context=ctx,
                work_fn=lambda cancel_ev: service.execute_csv_audit_sync(
                    body_bytes=body_box.pop(),
                    content_type=content_type,
                    cancel_event=cancel_ev,
                ),
            )

        # 8. POST /api/forecast/csv
        @fastapi_app.post("/api/forecast/csv", response_model=CsvForecastResponse)
        async def post_csv_forecast(request: Request) -> CsvForecastResponse:
            ctx = service._get_compute_context(request)
            raw_body = ctx.body_bytes or await request.body()
            ctx.body_bytes = b""
            body_box = [raw_body]
            del raw_body
            content_type = ctx.content_type or request.headers.get("content-type", "")
            return await service.compute_gate.run_in_worker(
                context=ctx,
                work_fn=lambda cancel_ev: service.execute_csv_forecast_sync(
                    body_bytes=body_box.pop(),
                    content_type=content_type,
                    cancel_event=cancel_ev,
                ),
            )

        # 9. POST /api/forecast/csv/sample
        @fastapi_app.post(
            "/api/forecast/csv/sample", response_model=CsvForecastResponse
        )
        async def post_sample_csv_forecast(request: Request) -> CsvForecastResponse:
            ctx = service._get_compute_context(request)
            raw_body = ctx.body_bytes or await request.body()
            ctx.body_bytes = b""
            body_box = [raw_body]
            del raw_body
            return await service.compute_gate.run_in_worker(
                context=ctx,
                work_fn=lambda cancel_ev: service.execute_sample_csv_forecast_sync(
                    body_bytes=body_box.pop(),
                    cancel_event=cancel_ev,
                ),
            )

        # 10. GET /api/xai/summary
        @fastapi_app.get("/api/xai/summary")
        def get_xai_summary() -> Any:
            return service.xai_repo.get_summary()

        # 11. GET /api/xai/figures/{filename:path}
        @fastapi_app.get("/api/xai/figures/{filename:path}")
        async def get_xai_figure(filename: str) -> FileResponse:
            try:
                target_path = service.xai_repo.resolve_whitelisted_figure(filename)
            except (KeyError, FileNotFoundError) as exc:
                raise ApiDomainError(
                    status_code=404,
                    error_code="XAI_FIGURE_NOT_FOUND",
                    message=str(exc),
                ) from exc
            return FileResponse(path=target_path, media_type="image/png")

        # 12. GET /api/arena/metrics
        @fastapi_app.get("/api/arena/metrics")
        def get_arena_metrics() -> Any:
            return service.arena_repo.get_metrics()

        # Phục vụ giao diện SPA tĩnh từ web/dist/ khi thư mục tồn tại
        paths = service.registry.resolve_paths()
        web_dist = paths.web_dist_dir
        if web_dist.exists() and (web_dist / "index.html").exists():
            dist_root = web_dist.resolve()

            @fastapi_app.get("/{spa_path:path}", include_in_schema=False)
            async def serve_spa(spa_path: str) -> Response:
                if spa_path.startswith("api/") or spa_path == "api":
                    err = ApiErrorDetail(
                        error_code="ENDPOINT_NOT_FOUND",
                        message=f"Không tìm thấy đường dẫn API: /{spa_path}",
                    )
                    return JSONResponse(status_code=404, content=err.model_dump())

                if spa_path:
                    candidate = (dist_root / spa_path).resolve()
                    if (
                        dist_root in candidate.parents
                        and candidate.is_file()
                    ):
                        return FileResponse(path=candidate)

                return FileResponse(path=dist_root / "index.html")

        return fastapi_app


# Đối tượng ứng dụng mặc định ở cấp mô-đun phục vụ Uvicorn (`uvicorn src.app.api:app`)
app: FastAPI = ObservatoryAppFactory.create_app()

"""
Mô-đun kiểm soát đồng thời giới hạn bộ nhớ (`BoundedComputeGate`), bộ thực thi đơn luồng
(`SingleWorkerComputeExecutor`) và Pure ASGI Middleware (`ComputeAdmissionMiddleware`)
cho hệ thống Beijing PM2.5 Atmospheric Observatory (Cổng xác minh `V6`, Đặc tả §3.3).

Đảm bảo các bất biến cốt lõi ở tầng ứng dụng:
1. `max_active_work <= 1` tuyệt đối ở mức tiến trình & OS thread (`ThreadPoolExecutor(max_workers=1)`).
2. Kiểm tra `Content-Length > 5 MiB` trả ngay `HTTP 413` trước khi gọi `receive()`.
3. Hàng đợi giới hạn `max_waiting = 4` với `wait_timeout = 15.0s` (không gọi `receive()` khi đang xếp hàng);
   khi đầy hoặc quá hạn chờ trả ngay `HTTP 429` kèm header `X-Overload-Source: app-compute-gate`
   và `Retry-After: 2`.
4. Bên trong slot đã giữ: đọc luồng body theo từng khối `64 KiB` với tổng hạn `body_read_timeout = 10.0s`
   và trần cứng `5 MiB` (bắt cả upload chunked không khai báo `Content-Length`). Nếu lỗi/hủy ở pha đọc body
   (chưa khởi chạy worker thread), xóa ngay `bytearray`, gọi `gc.collect()` và nhả slot lập tức.
5. Trong pha tính toán native (`compute_timeout = 30.0s`): chạy song song tác vụ `disconnect_watcher`
   lắng nghe `{"type": "http.disconnect"}` từ ASGI `receive()` thực:
   - Nếu client ngắt kết nối trước `30.0s`: bật ngay `cancel_event.set()`, hủy chờ phản hồi,
     KHÔNG gửi `HTTP 504` cho client đã rời, và giữ nguyên slot cho đến khi worker thread
     kết thúc và hoàn tất dọn dẹp (`del`, `gc.collect()`).
   - Nếu hết `compute_timeout = 30.0s` khi client còn kết nối: bật ngay `cancel_event.set()`,
     hủy `disconnect_watcher`, gửi `HTTP 504` (`COMPUTE_TIMEOUT`), và giữ nguyên slot cho đến khi
     worker thread thực sự kết thúc và hoàn tất dọn dẹp.
6. 100% lập trình hướng đối tượng (OOP), docstring tiếng Việt, 0 `import torch`, 0 câu lệnh `assert`.
"""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import gc
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple

from src.app.config import ObservatoryConfig
from src.app.schemas import ApiErrorDetail

ASGIApp = Callable[
    [
        Dict[str, Any],
        Callable[[], Awaitable[Dict[str, Any]]],
        Callable[[Dict[str, Any]], Awaitable[None]],
    ],
    Awaitable[None],
]


class ComputeCancelledError(RuntimeError):
    """
    Ngoại lệ nội bộ báo hiệu tác vụ tính toán trên worker thread đã dừng sớm hợp tác
    do `cancel_event` được kích hoạt bởi timeout hoặc client ngắt kết nối.
    """

    def __init__(
        self,
        message: str = "Tác vụ suy luận/kiểm toán đã dừng sớm do yêu cầu hủy hợp tác.",
    ) -> None:
        """Khởi tạo ngoại lệ `ComputeCancelledError`."""
        super().__init__(message)
        self.message: str = str(message)


@dataclass
class ComputeRequestContext:
    """
    Ngữ cảnh vòng đời của một yêu cầu tính toán đã vượt qua cổng admission và đang giữ slot.

    Lưu trữ bộ đệm body đã đọc an toàn, cờ hủy hợp tác `cancel_event` dành cho worker thread,
    và tham chiếu `work_future` để middleware bảo toàn slot cho tới khi worker dọn dẹp xong.
    """

    request_tag: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    body_bytes: bytes = b""
    content_type: str = ""
    work_future: Optional[asyncio.Future[Any]] = None


class SingleWorkerComputeExecutor:
    """
    Bộ thực thi tính toán đồng bộ trên duy nhất 1 OS worker thread (`max_workers=1`).

    Đảm bảo mọi thao tác nặng (giải mã multipart, đọc CSV, tiền xử lý nhân quả, suy luận
    tuần tự qua các mô hình ONNX/PyTorch) không bao giờ chạy chồng lấn giữa hai luồng.
    """

    def __init__(self, thread_name_prefix: str = "obs-compute") -> None:
        """
        Khởi tạo `SingleWorkerComputeExecutor` với `ThreadPoolExecutor(max_workers=1)`.

        Tham số:
            thread_name_prefix (str): Tiền tố tên luồng phục vụ chẩn đoán hệ thống.
        """
        self._pool: concurrent.futures.ThreadPoolExecutor = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix=thread_name_prefix,
            )
        )
        self._lock: threading.Lock = threading.Lock()
        self._active_workers: int = 0
        self._peak_active_work: int = 0

    @property
    def pool(self) -> concurrent.futures.ThreadPoolExecutor:
        """Trả về đối tượng `ThreadPoolExecutor` đơn luồng bên dưới."""
        return self._pool

    @property
    def active_workers(self) -> int:
        """Số lượng tác vụ đang thực sự chạy bên trong worker thread."""
        with self._lock:
            return self._active_workers

    @property
    def peak_active_work(self) -> int:
        """Số lượng tác vụ đồng thời cực đại từng ghi nhận trên worker (`<= 1`)."""
        with self._lock:
            return self._peak_active_work

    def mark_worker_enter(self) -> int:
        """Ghi nhận một đơn vị công việc bắt đầu chạy trên worker thread."""
        with self._lock:
            self._active_workers += 1
            if self._active_workers > self._peak_active_work:
                self._peak_active_work = self._active_workers
            return self._active_workers

    def mark_worker_exit(self) -> int:
        """Ghi nhận một đơn vị công việc trên worker thread đã hoàn tất cleanup."""
        with self._lock:
            self._active_workers = max(0, self._active_workers - 1)
            return self._active_workers

    def shutdown(self, wait: bool = False) -> None:
        """Đóng `ThreadPoolExecutor` khi dừng ứng dụng."""
        self._pool.shutdown(wait=wait)


class BoundedComputeGate:
    """
    Cổng điều phối slot tính toán đơn lẻ (`max_active = 1`) kèm hàng đợi giới hạn (`max_waiting = 4`)
    và các mốc callback phục vụ kiểm thử đồng bộ dương tính (Cổng `V6`).
    """

    def __init__(
        self,
        max_waiting: int = ObservatoryConfig.MAX_WAITING_QUEUE,
        wait_timeout: float = ObservatoryConfig.QUEUE_WAIT_TIMEOUT_SEC,
        body_read_timeout: float = ObservatoryConfig.BODY_READ_TIMEOUT_SEC,
        compute_timeout: float = ObservatoryConfig.COMPUTE_TIMEOUT_SEC,
        max_upload_bytes: int = ObservatoryConfig.MAX_UPLOAD_BYTES,
        stream_chunk_bytes: int = ObservatoryConfig.STREAM_CHUNK_BYTES,
        simulate_early_release_on_timeout: bool = False,
    ) -> None:
        """
        Khởi tạo `BoundedComputeGate`.

        Tham số:
            max_waiting (int): Số yêu cầu tối đa được phép xếp hàng chờ slot (mặc định 4).
            wait_timeout (float): Thời gian chờ slot tối đa trước khi trả HTTP 429 (mặc định 15.0s).
            body_read_timeout (float): Tổng thời gian tối đa để đọc hết request body (mặc định 10.0s).
            compute_timeout (float): Thời gian tính toán native tối đa trước khi trả HTTP 504 (mặc định 30.0s).
            max_upload_bytes (int): Dung lượng body tối đa cho phép (mặc định 5 MiB).
            stream_chunk_bytes (int): Kích thước mỗi khối đọc body (mặc định 64 KiB).
            simulate_early_release_on_timeout (bool): Cờ dành riêng cho ca kiểm thử đột biến âm tính
                (`V6(d)`) nhằm giả lập lỗi nhả slot sớm trước khi `A_cleanup_done`.
        """
        self.max_waiting: int = int(max_waiting)
        self.wait_timeout: float = float(wait_timeout)
        self.body_read_timeout: float = float(body_read_timeout)
        self.compute_timeout: float = float(compute_timeout)
        self.max_upload_bytes: int = int(max_upload_bytes)
        self.stream_chunk_bytes: int = int(stream_chunk_bytes)
        self.simulate_early_release_on_timeout: bool = bool(
            simulate_early_release_on_timeout
        )

        self.executor: SingleWorkerComputeExecutor = SingleWorkerComputeExecutor()
        self._active_slots: int = 0
        self._peak_active_slots: int = 0
        self._waiters: Deque[asyncio.Future[None]] = collections.deque()

        # Các hook tùy chọn phục vụ kiểm thử đồng bộ dương tính V6
        self._test_worker_hook: Optional[Callable[[threading.Event], None]] = None
        self._on_timeout_or_disconnect: Optional[Callable[[str, str], None]] = None
        self._on_cleanup_entered: Optional[Callable[[str], None]] = None
        self._on_cleanup_done: Optional[Callable[[str], None]] = None
        self._on_admission_waiting: Optional[Callable[[str], None]] = None
        self._on_worker_submitted: Optional[Callable[[str], None]] = None

    @property
    def active_slots(self) -> int:
        """Số lượng slot tính toán đang được giữ hiện tại (`0` hoặc `1`)."""
        return self._active_slots

    @property
    def waiting_count(self) -> int:
        """Số lượng request đang xếp hàng chờ lấy slot."""
        return len(self._waiters)

    @property
    def peak_active_work(self) -> int:
        """Số lượng đơn vị công việc active đồng thời cao nhất từng ghi nhận."""
        return max(self.executor.peak_active_work, min(1, self._peak_active_slots))

    def set_test_worker_hook(
        self, hook: Optional[Callable[[threading.Event], None]]
    ) -> None:
        """Đăng ký hàm hook tùy chọn chạy trên worker thread để điều khiển barrier trong kiểm thử."""
        self._test_worker_hook = hook

    def set_lifecycle_callbacks(
        self,
        on_timeout_or_disconnect: Optional[Callable[[str, str], None]] = None,
        on_cleanup_entered: Optional[Callable[[str], None]] = None,
        on_cleanup_done: Optional[Callable[[str], None]] = None,
        on_admission_waiting: Optional[Callable[[str], None]] = None,
        on_worker_submitted: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Đăng ký bộ callback quan sát trình tự vòng đời slot phục vụ kiểm thử `V6`."""
        self._on_timeout_or_disconnect = on_timeout_or_disconnect
        self._on_cleanup_entered = on_cleanup_entered
        self._on_cleanup_done = on_cleanup_done
        self._on_admission_waiting = on_admission_waiting
        self._on_worker_submitted = on_worker_submitted

    def notify_timeout_or_disconnect(self, request_tag: str, kind: str) -> None:
        """Thông báo sự kiện request đi vào nhánh timeout `504` hoặc `http.disconnect`."""
        if self._on_timeout_or_disconnect is not None:
            self._on_timeout_or_disconnect(request_tag, kind)

    async def try_acquire_slot(
        self, request_tag: str
    ) -> Tuple[bool, Optional[str]]:
        """
        Thử lấy slot tính toán duy nhất hoặc xếp hàng chờ có thời hạn `self.wait_timeout`.

        Quy tắc:
        - Nếu slot đang rảnh (`_active_slots == 0` và không có waiter): cấp phát ngay.
        - Nếu slot đang bận và `len(_waiters) >= max_waiting`: từ chối ngay với `'COMPUTE_QUEUE_FULL'`.
        - Nếu slot đang bận và còn chỗ trong hàng đợi: đưa vào hàng đợi FIFO, phát sự kiện
          `on_admission_waiting(request_tag)` và chờ tối đa `self.wait_timeout` giây
          (tuyệt đối không gọi `receive()` trong lúc chờ).

        Trả về:
            Tuple[bool, Optional[str]]: `(True, None)` nếu lấy được slot;
                `(False, error_code)` nếu bị từ chối do đầy hàng đợi hoặc hết thời gian chờ.
        """
        if self._active_slots == 0 and len(self._waiters) == 0:
            self._active_slots = 1
            if self._active_slots > self._peak_active_slots:
                self._peak_active_slots = self._active_slots
            return True, None

        if len(self._waiters) >= self.max_waiting:
            return False, "COMPUTE_QUEUE_FULL"

        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[None] = loop.create_future()
        self._waiters.append(waiter)

        if self._on_admission_waiting is not None:
            self._on_admission_waiting(request_tag)

        try:
            await asyncio.wait_for(waiter, timeout=self.wait_timeout)
            return True, None
        except asyncio.TimeoutError:
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            elif waiter.done() and not waiter.cancelled():
                # Trường hợp hiếm khi slot vừa được chuyển giao đúng lúc hết hạn chờ
                self.release_slot()
            return False, "QUEUE_WAIT_TIMEOUT"
        except asyncio.CancelledError:
            if waiter in self._waiters:
                self._waiters.remove(waiter)
            elif waiter.done() and not waiter.cancelled():
                self.release_slot()
            raise

    def release_slot(self) -> None:
        """
        Nhả slot tính toán hiện tại hoặc chuyển giao trực tiếp cho request tiếp theo
        đang chờ trong hàng đợi FIFO.
        """
        while self._waiters:
            next_waiter = self._waiters.popleft()
            if not next_waiter.done():
                self._active_slots = 1
                next_waiter.set_result(None)
                return
        self._active_slots = 0

    async def run_in_worker(
        self,
        context: ComputeRequestContext,
        work_fn: Callable[[threading.Event], Any],
    ) -> Any:
        """
        Gửi hàm tính toán đồng bộ `work_fn(cancel_event)` lên `SingleWorkerComputeExecutor`.

        Đảm bảo mọi tham chiếu cục bộ trong worker thread được xóa (`del`, `gc.collect()`)
        và các callback `on_cleanup_entered` / `on_cleanup_done` hoàn tất trước khi
        `work_future` kết thúc.
        """
        if self._on_worker_submitted is not None:
            self._on_worker_submitted(context.request_tag)

        loop = asyncio.get_running_loop()

        def _executed_unit() -> Any:
            self.executor.mark_worker_enter()
            result_ref: Any = None
            try:
                if self._test_worker_hook is not None:
                    self._test_worker_hook(context.cancel_event)
                if context.cancel_event.is_set():
                    raise ComputeCancelledError()
                result_ref = work_fn(context.cancel_event)
                return result_ref
            finally:
                result_ref = None
                gc.collect()
                if self._on_cleanup_entered is not None:
                    self._on_cleanup_entered(context.request_tag)
                self.executor.mark_worker_exit()
                if self._on_cleanup_done is not None:
                    self._on_cleanup_done(context.request_tag)

        work_future: asyncio.Future[Any] = loop.run_in_executor(
            self.executor.pool, _executed_unit
        )
        context.work_future = work_future
        return await asyncio.shield(work_future)


class ComputeAdmissionMiddleware:
    """
    Pure ASGI Middleware bảo vệ các endpoint tính toán nặng (`/api/forecast/*`, `/api/csv/audit`).

    Thực thi nghiêm ngặt quy trình 3 bước của Đặc tả §3.3:
    1. Kiểm tra `Content-Length` và xếp hàng `BoundedComputeGate` trước khi gọi `receive()`.
    2. Đọc luồng request body theo từng khối `64 KiB` bên trong slot đã giữ với hạn `body_read_timeout`
       và trần cứng `5 MiB`.
    3. Giám sát song song `disconnect_watcher` trên `receive()` thực và `compute_timeout`,
       giữ chặt slot cho tới khi `work_future` trên `SingleWorkerComputeExecutor` hoàn tất cleanup.
    """

    PROTECTED_PREFIXES: Tuple[str, ...] = (
        "/api/forecast",
        "/api/csv/audit",
    )

    def __init__(self, app: ASGIApp, gate: BoundedComputeGate) -> None:
        """
        Khởi tạo `ComputeAdmissionMiddleware`.

        Tham số:
            app (ASGIApp): Ứng dụng ASGI bên dưới (FastAPI/Starlette).
            gate (BoundedComputeGate): Cổng điều phối slot và hàng đợi tính toán.
        """
        self.app: ASGIApp = app
        self.gate: BoundedComputeGate = gate

    @staticmethod
    def _is_xai_figure_traversal(scope: Dict[str, Any]) -> bool:
        """
        Phát hiện sớm mọi nỗ lực Path Traversal (`..`, `%2e%2e`, dấu gạch chéo phụ)
        nhắm vào `/api/xai/figures/` ngay tại tầng Pure ASGI trước khi định tuyến.
        """
        from urllib.parse import unquote

        raw_bytes = scope.get("raw_path") or b""
        raw_str = (
            raw_bytes.decode("latin-1", errors="ignore")
            if isinstance(raw_bytes, (bytes, bytearray))
            else str(scope.get("path", ""))
        )
        path_str = str(scope.get("path", ""))
        for candidate in (raw_str, unquote(raw_str), path_str, unquote(path_str)):
            low = candidate.lower()
            if "/api/xai/figures/" in low:
                tail = low.split("/api/xai/figures/", maxsplit=1)[-1]
                if ".." in tail or "/" in tail or "\\" in tail:
                    return True
            if low.startswith("/api/configs/") or low == "/api/configs":
                return True
        return False

    @classmethod
    def is_protected_request(cls, scope: Dict[str, Any]) -> bool:
        """Kiểm tra xem request hiện tại có thuộc nhóm endpoint cần bảo vệ slot RAM hay không."""
        if scope.get("type") != "http":
            return False
        method = str(scope.get("method", "GET")).upper()
        if method == "OPTIONS":
            return False
        path = str(scope.get("path", ""))
        return any(path.startswith(prefix) for prefix in cls.PROTECTED_PREFIXES)

    @staticmethod
    def _extract_header(scope: Dict[str, Any], header_name_lower: bytes) -> Optional[str]:
        """Trích xuất giá trị header đầu tiên khớp tên chữ thường từ ASGI scope."""
        for raw_key, raw_val in scope.get("headers", []):
            if bytes(raw_key).lower() == header_name_lower:
                try:
                    return bytes(raw_val).decode("latin-1").strip()
                except Exception:
                    return None
        return None

    @staticmethod
    async def _send_json_error(
        send: Callable[[Dict[str, Any]], Awaitable[None]],
        status_code: int,
        error_detail: ApiErrorDetail,
        extra_headers: Optional[List[Tuple[bytes, bytes]]] = None,
    ) -> None:
        """Phát phản hồi lỗi JSON trực tiếp ở tầng Pure ASGI."""
        body_bytes = json.dumps(
            error_detail.model_dump(), ensure_ascii=False
        ).encode("utf-8")
        headers: List[Tuple[bytes, bytes]] = [
            (b"content-type", b"application/json; charset=utf-8"),
            (b"content-length", str(len(body_bytes)).encode("ascii")),
        ]
        if extra_headers:
            headers.extend(extra_headers)
        await send(
            {
                "type": "http.response.start",
                "status": int(status_code),
                "headers": headers,
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": body_bytes,
                "more_body": False,
            }
        )

    async def _stream_body_inside_slot(
        self,
        receive: Callable[[], Awaitable[Dict[str, Any]]],
    ) -> Tuple[str, bytes]:
        """
        Đọc toàn bộ request body bên trong slot đã giữ theo từng đoạn `64 KiB`
        với tổng thời gian không vượt quá `self.gate.body_read_timeout` và dung lượng
        không vượt quá `self.gate.max_upload_bytes`.

        Trả về:
            Tuple[str, bytes]: Cặp `(status, payload_bytes)` trong đó `status` là:
                - `'ok'`: Đọc thành công toàn bộ body.
                - `'too_large'`: Tổng dung lượng vượt quá `max_upload_bytes` (5 MiB).
                - `'timeout'`: Quá hạn `body_read_timeout` (10.0s).
                - `'disconnect'`: Client đóng kết nối giữa chừng (`http.disconnect`).
        """
        buffer = bytearray()
        deadline = time.monotonic() + self.gate.body_read_timeout
        more_body = True
        max_bytes = self.gate.max_upload_bytes
        chunk_step = max(1024, self.gate.stream_chunk_bytes)

        try:
            while more_body:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    buffer.clear()
                    del buffer
                    gc.collect()
                    return "timeout", b""

                try:
                    message = await asyncio.wait_for(receive(), timeout=remaining)
                except asyncio.TimeoutError:
                    buffer.clear()
                    del buffer
                    gc.collect()
                    return "timeout", b""

                msg_type = message.get("type")
                if msg_type == "http.disconnect":
                    buffer.clear()
                    del buffer
                    gc.collect()
                    return "disconnect", b""

                if msg_type == "http.request":
                    raw_chunk = bytes(message.get("body", b""))
                    offset = 0
                    raw_len = len(raw_chunk)
                    while offset < raw_len:
                        piece = raw_chunk[offset : offset + chunk_step]
                        offset += chunk_step
                        if len(buffer) + len(piece) > max_bytes:
                            buffer.clear()
                            del piece
                            del raw_chunk
                            del buffer
                            gc.collect()
                            return "too_large", b""
                        buffer.extend(piece)
                    del raw_chunk
                    more_body = bool(message.get("more_body", False))
                else:
                    more_body = False

            final_bytes = bytes(buffer)
            buffer.clear()
            del buffer
            return "ok", final_bytes
        except Exception:
            buffer.clear()
            gc.collect()
            raise

    @staticmethod
    async def _watch_client_disconnect(
        receive: Callable[[], Awaitable[Dict[str, Any]]],
    ) -> None:
        """Lắng nghe liên tục trên kênh ASGI `receive()` thực để bắt sự kiện `http.disconnect`."""
        while True:
            message = await receive()
            if message.get("type") == "http.disconnect":
                return

    async def __call__(
        self,
        scope: Dict[str, Any],
        receive: Callable[[], Awaitable[Dict[str, Any]]],
        send: Callable[[Dict[str, Any]], Awaitable[None]],
    ) -> None:
        """Thực thi chuỗi kiểm soát admission, đọc body và giám sát thực thi native."""
        if scope.get("type") == "http" and self._is_xai_figure_traversal(scope):
            await self._send_json_error(
                send=send,
                status_code=404,
                error_detail=ApiErrorDetail(
                    error_code="XAI_FIGURE_NOT_FOUND",
                    message="Tệp biểu đồ XAI không nằm trong danh sách trắng 10 ảnh PNG cho phép.",
                ),
            )
            return

        if not self.is_protected_request(scope):
            await self.app(scope, receive, send)
            return

        # Bước 1A: Kiểm tra Content-Length > 5 MiB TRƯỚC khi gọi receive() và TRƯỚC khi lấy slot
        content_length_str = self._extract_header(scope, b"content-length")
        if content_length_str is not None:
            try:
                declared_length = int(content_length_str)
            except ValueError:
                declared_length = -1
            if declared_length > self.gate.max_upload_bytes:
                await self._send_json_error(
                    send=send,
                    status_code=413,
                    error_detail=ApiErrorDetail(
                        error_code="UPLOAD_TOO_LARGE",
                        message=(
                            f"Dung lượng tải lên ({declared_length} bytes) vượt quá giới hạn an toàn "
                            f"{self.gate.max_upload_bytes} bytes (5 MiB)."
                        ),
                        details={
                            "declared_bytes": declared_length,
                            "max_upload_bytes": self.gate.max_upload_bytes,
                        },
                    ),
                )
                return

        request_tag = (
            self._extract_header(scope, b"x-test-request-tag")
            or uuid.uuid4().hex[:12]
        )

        # Bước 1B: Xếp hàng lấy slot tính toán (không gọi receive() khi đang chờ trong hàng đợi)
        acquired, reject_code = await self.gate.try_acquire_slot(request_tag)
        if not acquired:
            overload_headers: List[Tuple[bytes, bytes]] = [
                (b"x-overload-source", b"app-compute-gate"),
                (b"retry-after", b"2"),
            ]
            if reject_code == "QUEUE_WAIT_TIMEOUT":
                msg = (
                    f"Yêu cầu chờ slot tính toán quá thời hạn {self.gate.wait_timeout:.1f}s. "
                    "Vui lòng thử lại sau ít giây."
                )
            else:
                msg = (
                    f"Hàng đợi tính toán đã đầy (tối đa {self.gate.max_waiting} yêu cầu chờ). "
                    "Vui lòng thử lại sau ít giây."
                )
            await self._send_json_error(
                send=send,
                status_code=429,
                error_detail=ApiErrorDetail(
                    error_code=reject_code or "COMPUTE_QUEUE_FULL",
                    message=msg,
                    details={
                        "max_waiting": self.gate.max_waiting,
                        "wait_timeout_sec": self.gate.wait_timeout,
                    },
                ),
                extra_headers=overload_headers,
            )
            return

        # Từ thời điểm này request đã GIỮ slot tính toán duy nhất!
        slot_released = False
        context: Optional[ComputeRequestContext] = None
        app_task: Optional[asyncio.Task[None]] = None
        disconnect_task: Optional[asyncio.Task[None]] = None

        try:
            # Bước 2: Stream đọc body bên trong slot đã giữ
            read_status, body_bytes = await self._stream_body_inside_slot(receive)
            if read_status != "ok":
                # Chưa khởi chạy native worker thread -> giải phóng slot ngay lập tức
                slot_released = True
                self.gate.release_slot()

                if read_status == "too_large":
                    await self._send_json_error(
                        send=send,
                        status_code=413,
                        error_detail=ApiErrorDetail(
                            error_code="UPLOAD_TOO_LARGE",
                            message=(
                                f"Luồng dữ liệu tải lên vượt quá trần {self.gate.max_upload_bytes} bytes (5 MiB)."
                            ),
                            details={"max_upload_bytes": self.gate.max_upload_bytes},
                        ),
                    )
                elif read_status == "timeout":
                    await self._send_json_error(
                        send=send,
                        status_code=408,
                        error_detail=ApiErrorDetail(
                            error_code="BODY_READ_TIMEOUT",
                            message=(
                                f"Đọc dữ liệu tải lên quá thời hạn {self.gate.body_read_timeout:.1f}s."
                            ),
                            details={"body_read_timeout_sec": self.gate.body_read_timeout},
                        ),
                    )
                # Nếu read_status == 'disconnect': đóng kết nối êm, không gửi phản hồi
                return

            # Bước 3: Thực thi ứng dụng & worker thread với giám sát disconnect + compute_timeout
            content_type = self._extract_header(scope, b"content-type") or ""
            context = ComputeRequestContext(
                request_tag=request_tag,
                body_bytes=body_bytes,
                content_type=content_type,
            )
            body_bytes = b""
            scope["observatory.compute_context"] = context

            replay_delivered = False

            async def replay_receive() -> Dict[str, Any]:
                nonlocal replay_delivered
                if not replay_delivered:
                    replay_delivered = True
                    return {
                        "type": "http.request",
                        "body": context.body_bytes if context is not None else b"",
                        "more_body": False,
                    }
                # Giữ mở cho tới khi request kết thúc; disconnect thật do disconnect_task giám sát
                await asyncio.sleep(3600.0)
                return {"type": "http.disconnect"}

            response_suppressed = False
            response_started = False

            async def guarded_send(message: Dict[str, Any]) -> None:
                nonlocal response_started
                if response_suppressed:
                    return
                if message.get("type") == "http.response.start":
                    response_started = True
                await send(message)

            app_task = asyncio.create_task(
                self.app(scope, replay_receive, guarded_send)
            )
            disconnect_task = asyncio.create_task(
                self._watch_client_disconnect(receive)
            )

            done, _ = await asyncio.wait(
                {app_task, disconnect_task},
                timeout=self.gate.compute_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if app_task in done:
                # Hoàn tất bình thường trước compute_timeout và trước khi client disconnect
                disconnect_task.cancel()
                await asyncio.gather(disconnect_task, return_exceptions=True)
                exc = app_task.exception()
                if exc is not None and not isinstance(exc, ComputeCancelledError):
                    raise exc
            elif disconnect_task in done:
                # Client ngắt kết nối (http.disconnect) trong pha tính toán native!
                response_suppressed = True
                context.cancel_event.set()
                self.gate.notify_timeout_or_disconnect(request_tag, "disconnect")

                if self.gate.simulate_early_release_on_timeout and not slot_released:
                    slot_released = True
                    self.gate.release_slot()

                if context.work_future is not None and not context.work_future.done():
                    await asyncio.gather(context.work_future, return_exceptions=True)
                if not app_task.done():
                    await asyncio.gather(app_task, return_exceptions=True)
                else:
                    _ = app_task.exception()
            else:
                # Hết hạn compute_timeout (30.0s) trong khi client vẫn đang kết nối!
                response_suppressed = True
                context.cancel_event.set()
                disconnect_task.cancel()
                await asyncio.gather(disconnect_task, return_exceptions=True)

                if not response_started:
                    await self._send_json_error(
                        send=send,
                        status_code=504,
                        error_detail=ApiErrorDetail(
                            error_code="COMPUTE_TIMEOUT",
                            message=(
                                f"Thời gian xử lý vượt quá giới hạn {self.gate.compute_timeout:.1f}s."
                            ),
                            details={"compute_timeout_sec": self.gate.compute_timeout},
                        ),
                    )

                self.gate.notify_timeout_or_disconnect(request_tag, "timeout_504")

                if self.gate.simulate_early_release_on_timeout and not slot_released:
                    slot_released = True
                    self.gate.release_slot()

                # BẤT BIẾN GIỮ SLOT V6: Chờ worker thread thực sự kết thúc và hoàn tất cleanup!
                if context.work_future is not None and not context.work_future.done():
                    await asyncio.gather(context.work_future, return_exceptions=True)
                if not app_task.done():
                    await asyncio.gather(app_task, return_exceptions=True)
                else:
                    _ = app_task.exception()
        finally:
            if disconnect_task is not None and not disconnect_task.done():
                disconnect_task.cancel()
                await asyncio.gather(disconnect_task, return_exceptions=True)
            if (
                context is not None
                and context.work_future is not None
                and not context.work_future.done()
            ):
                await asyncio.gather(context.work_future, return_exceptions=True)
            if app_task is not None and not app_task.done():
                app_task.cancel()
                await asyncio.gather(app_task, return_exceptions=True)
            if context is not None:
                context.body_bytes = b""
                context.work_future = None
            scope.pop("observatory.compute_context", None)
            gc.collect()
            if not slot_released:
                slot_released = True
                self.gate.release_slot()

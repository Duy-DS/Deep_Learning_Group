"""
Kịch bản đánh giá hiệu năng Linux Runtime & Nginx Proxy thật (Cổng xác minh `V6`)
cho hệ thống Beijing PM2.5 Atmospheric Observatory trên `https://pm25.joiboi.app`.

Đo lường & kiểm chứng tự động:
1. Cold-start / Static & Read endpoints (`/`, `/api/health`, `/api/stations`,
   `/api/episodes`, `/api/xai/summary`, `/api/arena/metrics`).
2. Suy luận tuần tự 4 mô hình `H=192` (`patchtst`, `informer`, `dlinear`, `lstm`)
   qua `POST /api/forecast/station` kích hoạt LRU eviction (`MAX_CACHED_SESSIONS=2`).
3. Hoán đổi cache liên tục qua 6 trạm quan trắc (`variant="finetuned"`, `H=24`).
4. Tải lên CSV ~4.8 MiB dạng luồng chậm `Transfer-Encoding: chunked` qua Nginx thật
   (`proxy_http_version 1.1`, `proxy_request_buffering off`), ghi nhận Nginx worker RSS
   trước/trong/sau tải lên và kiểm tra dự báo hữu hạn.
5. Bùng nổ đồng thời 6 client hỗn hợp qua Nginx thật, tách bạch `HTTP 200`, `HTTP 429`
   (`X-Overload-Source: app-compute-gate`) và khẳng định `0` lỗi `502`/`503`/`500`/`504`.
6. Thu thập chỉ số nhân Linux (`VmHWM`, `memory.peak`, Nginx RSS, `MemAvailable`,
   `SwapUsed`) và đối chiếu ngưỡng cứng `<= 240.0 MiB`.

Tuân thủ:
- 100% lập trình hướng đối tượng (OOP), docstring và chú thích tiếng Việt.
- Chỉ dùng thư viện chuẩn Python (`http.client`, `ssl`, `concurrent.futures`, `subprocess`...).
- 0 câu lệnh `assert`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import io
import json
import math
import os
import re
import shlex
import ssl
import statistics
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse


class BenchmarkFailureError(RuntimeError):
    """Ngoại lệ báo hiệu một tiêu chí kiểm chứng V6 hoặc giao tiếp mạng không đạt."""

    def __init__(self, message: str) -> None:
        """Khởi tạo `BenchmarkFailureError` với thông báo chi tiết bằng tiếng Việt."""
        super().__init__(message)
        self.message: str = str(message)


@dataclass(frozen=True)
class BenchmarkConfig:
    """Cấu hình tham số thực thi cho bộ benchmark V6."""

    base_url: str
    direct_url: Optional[str] = None
    ssh_host: Optional[str] = None
    ssh_key: Optional[str] = None
    service_name: str = "pm25-observatory"
    memory_limit_mib: float = 240.0
    upload_target_bytes: int = 5_040_000
    chunk_bytes: int = 65_536
    chunk_delay_sec: float = 0.045
    concurrent_chunked_clients: int = 3
    concurrent_chunked_target_bytes: int = 2_600_000
    concurrent_chunked_chunk_bytes: int = 65_536
    concurrent_chunked_delay_sec: float = 0.025
    burst_clients: int = 6
    expected_servable_models: int = 68
    json_out: Optional[Path] = None
    insecure_tls: bool = False


@dataclass
class HttpResponseData:
    """Gói kết quả phản hồi HTTP/HTTPS thô qua `http.client`."""

    status: int
    headers: Dict[str, str]
    body: bytes
    latency_ms: float

    def json(self) -> Any:
        """Giải mã phần thân phản hồi dạng JSON UTF-8."""
        return json.loads(self.body.decode("utf-8"))


@dataclass
class LinuxMetricsSample:
    """Ảnh chụp tức thời tài nguyên bộ nhớ Linux của dịch vụ, Nginx và toàn máy chủ."""

    label: str
    timestamp_utc: str
    main_pid: Optional[int] = None
    process_vm_hwm_mib: Optional[float] = None
    process_vm_rss_mib: Optional[float] = None
    cgroup_memory_peak_mib: Optional[float] = None
    cgroup_memory_current_mib: Optional[float] = None
    cgroup_swap_peak_mib: Optional[float] = None
    cgroup_swap_current_mib: Optional[float] = None
    nginx_total_rss_mib: Optional[float] = None
    nginx_workers_rss_mib: List[float] = field(default_factory=list)
    nginx_worker_pid_rss_mib: Dict[str, float] = field(default_factory=dict)
    host_mem_total_mib: Optional[float] = None
    host_mem_used_mib: Optional[float] = None
    host_mem_available_mib: Optional[float] = None
    host_swap_used_mib: Optional[float] = None
    raw_error: Optional[str] = None


@dataclass
class BenchmarkPhaseResult:
    """Kết quả tóm tắt của từng pha kiểm thử hiệu năng V6."""

    phase_name: str
    passed: bool
    summary: str
    latencies_ms: List[float] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


class HttpClientHelper:
    """
    Lớp tiện ích gửi HTTP/HTTPS bằng thư viện chuẩn (`http.client`),
    hỗ trợ đầy đủ GET, POST JSON và truyền luồng `Transfer-Encoding: chunked`.
    """

    def __init__(self, base_url: str, insecure_tls: bool = False) -> None:
        """
        Khởi tạo `HttpClientHelper` cho một `base_url` đích.

        Tham số:
            base_url (str): Đường dẫn gốc (ví dụ `https://pm25.joiboi.app`).
            insecure_tls (bool): Bỏ qua xác thực chứng chỉ TLS nếu kiểm thử nội bộ.
        """
        parsed = urlparse(base_url.strip().rstrip("/"))
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise BenchmarkFailureError(f"URL gốc không hợp lệ: {base_url!r}")

        self.base_url: str = f"{parsed.scheme}://{parsed.netloc}"
        self.scheme: str = parsed.scheme
        self.host: str = parsed.hostname or ""
        self.port: int = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path: str = parsed.path.rstrip("/")
        if insecure_tls:
            self.ssl_context = ssl._create_unverified_context()
        else:
            self.ssl_context = ssl.create_default_context()

    def _open_connection(self, timeout_sec: float) -> http.client.HTTPConnection:
        """Mở kết nối HTTP hoặc HTTPS mới cho mỗi lần gọi an toàn đa luồng."""
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host,
                self.port,
                timeout=timeout_sec,
                context=self.ssl_context,
            )
        return http.client.HTTPConnection(
            self.host,
            self.port,
            timeout=timeout_sec,
        )

    def _full_path(self, path: str) -> str:
        """Ghép `base_path` với đường dẫn endpoint."""
        clean = path if path.startswith("/") else f"/{path}"
        return f"{self.base_path}{clean}"

    @staticmethod
    def _normalize_headers(raw_headers: List[Tuple[str, str]]) -> Dict[str, str]:
        """Chuẩn hóa toàn bộ tên header phản hồi về chữ thường."""
        out: Dict[str, str] = {}
        for k, v in raw_headers:
            out[str(k).strip().lower()] = str(v).strip()
        return out

    def request_raw(
        self,
        method: str,
        path: str,
        body: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout_sec: float = 65.0,
    ) -> HttpResponseData:
        """Gửi một HTTP request thông thường (có Content-Length) và đo độ trễ mili-giây."""
        conn = self._open_connection(timeout_sec=timeout_sec)
        req_headers = dict(headers or {})
        t_start = time.perf_counter()
        try:
            conn.request(method.upper(), self._full_path(path), body=body, headers=req_headers)
            resp = conn.getresponse()
            resp_body = resp.read()
            latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return HttpResponseData(
                status=int(resp.status),
                headers=self._normalize_headers(resp.getheaders()),
                body=resp_body,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            raise BenchmarkFailureError(
                f"Lỗi kết nối {method.upper()} {self.base_url}{path}: {exc}"
            ) from exc
        finally:
            conn.close()

    def get(self, path: str, timeout_sec: float = 30.0) -> HttpResponseData:
        """Thực thi yêu cầu `GET` tới `path`."""
        return self.request_raw("GET", path, timeout_sec=timeout_sec)

    def post_json(
        self, path: str, payload: Dict[str, Any], timeout_sec: float = 65.0
    ) -> HttpResponseData:
        """Thực thi yêu cầu `POST` thân `application/json` tới `path`."""
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return self.request_raw(
            "POST",
            path,
            body=body_bytes,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            timeout_sec=timeout_sec,
        )

    @staticmethod
    def build_multipart_csv_body(
        csv_bytes: bytes,
        filename: str,
        fields: Dict[str, str],
    ) -> Tuple[bytes, str]:
        """Đóng gói phần thân `multipart/form-data` chứa tệp CSV và các tham số."""
        boundary = f"----ObsV6Bench{uuid.uuid4().hex}"
        buf = io.BytesIO()
        for key, value in fields.items():
            buf.write(f"--{boundary}\r\n".encode("ascii"))
            buf.write(
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8")
            )
            buf.write(f"{value}\r\n".encode("utf-8"))

        buf.write(f"--{boundary}\r\n".encode("ascii"))
        buf.write(
            (
                f'Content-Disposition: form-data; name="file"; '
                f'filename="{filename}"\r\n'
                f"Content-Type: text/csv\r\n\r\n"
            ).encode("utf-8")
        )
        buf.write(csv_bytes)
        buf.write(f"\r\n--{boundary}--\r\n".encode("ascii"))
        content_type = f"multipart/form-data; boundary={boundary}"
        return buf.getvalue(), content_type

    def post_multipart_chunked(
        self,
        path: str,
        body_bytes: bytes,
        content_type: str,
        chunk_bytes: int = 65_536,
        chunk_delay_sec: float = 0.045,
        timeout_sec: float = 75.0,
    ) -> HttpResponseData:
        """
        Truyền luồng phần thân bằng HTTP/1.1 `Transfer-Encoding: chunked` thực thụ
        (từng khối `chunk_bytes` cách nhau `chunk_delay_sec` giây) qua proxy Nginx.
        """
        conn = self._open_connection(timeout_sec=timeout_sec)
        t_start = time.perf_counter()
        try:
            conn.putrequest("POST", self._full_path(path))
            conn.putheader("Content-Type", content_type)
            conn.putheader("Accept", "application/json")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.endheaders()

            total_len = len(body_bytes)
            offset = 0
            while offset < total_len:
                piece = body_bytes[offset : offset + chunk_bytes]
                offset += len(piece)
                chunk_header = f"{len(piece):x}\r\n".encode("ascii")
                conn.send(chunk_header + piece + b"\r\n")
                if offset < total_len and chunk_delay_sec > 0.0:
                    time.sleep(chunk_delay_sec)

            conn.send(b"0\r\n\r\n")
            resp = conn.getresponse()
            resp_body = resp.read()
            latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return HttpResponseData(
                status=int(resp.status),
                headers=self._normalize_headers(resp.getheaders()),
                body=resp_body,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            raise BenchmarkFailureError(
                f"Lỗi gửi chunked POST {self.base_url}{path}: {exc}"
            ) from exc
        finally:
            conn.close()


class SyntheticPrsaCsvGenerator:
    """
    Bộ sinh dữ liệu CSV PRSA hợp lệ hoàn toàn bằng thư viện chuẩn Python
    (không phụ thuộc pandas) nhằm tạo các tệp ~2–4.8 MiB đạt chuẩn `InferenceReadinessGate`.
    """

    @staticmethod
    def generate_prsa_csv(
        target_bytes: int,
        station: str = "Dongsi",
        start_dt: Optional[datetime] = None,
        max_rows: int = 48_000,
    ) -> Tuple[bytes, str, int]:
        """
        Sinh bảng CSV 18 cột chuẩn PRSA với số dòng <= `max_rows` sao cho dung lượng
        gần sát `target_bytes` mà không vượt trần `MAX_ROWS = 50,000`.

        Trả về:
            Tuple[bytes, str, int]: `(csv_bytes, origin_iso, row_count)`.
        """
        directions = (
            "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
        )
        t_cur = start_dt or datetime(2012, 1, 1, 0, 0, 0)
        header = (
            '"No","year","month","day","hour","PM2.5","PM10","SO2","NO2","CO","O3",'
            '"TEMP","PRES","DEWP","RAIN","wd","WSPM","station"\n'
        )
        sample_row = (
            f'1,2012,1,1,0,65.1234567890,95.1234567890,12.1234567890,42.1234567890,'
            f'950.1234567890,48.1234567890,12.1234567890,1016.1234567890,'
            f'2.1234567890,0.0000000000,"NW",2.1234567890,"{station}"\n'
        )
        est_row_len = len(sample_row.encode("utf-8"))
        approx_rows = max(120, min(max_rows, int((target_bytes - len(header)) / est_row_len)))

        # Nếu cần mật độ byte/dòng lớn hơn để giữ dưới 50k dòng cho payload ~4.8 MiB
        decimal_places = 10
        if approx_rows >= max_rows and (approx_rows * est_row_len) < target_bytes:
            decimal_places = 16

        lines: List[str] = [header]
        bytes_acc = len(header.encode("utf-8"))
        fmt = f"{{:.{decimal_places}f}}"
        last_dt = t_cur

        for idx in range(1, max_rows + 1):
            last_dt = t_cur + timedelta(hours=idx - 1)
            phase = idx % 24
            pm25 = 48.0 + (idx % 45) * 1.15 + math.sin(idx / 11.0) * 8.5
            pm10 = pm25 + 28.5
            so2 = 10.0 + (idx % 9) * 0.7
            no2 = 35.0 + (idx % 17) * 0.9
            co = 820.0 + (idx % 25) * 14.3
            o3 = 42.0 + (idx % 20) * 1.1
            temp = 10.0 + phase * 0.35
            pres = 1014.0 + (idx % 7) * 0.4
            dewp = 1.5 + (idx % 6) * 0.5
            rain = 0.0
            wd = directions[idx % 16]
            wspm = 1.5 + (idx % 5) * 0.45

            row_str = (
                f"{idx},{last_dt.year},{last_dt.month},{last_dt.day},{last_dt.hour},"
                f"{fmt.format(pm25)},{fmt.format(pm10)},{fmt.format(so2)},{fmt.format(no2)},"
                f"{fmt.format(co)},{fmt.format(o3)},{fmt.format(temp)},{fmt.format(pres)},"
                f"{fmt.format(dewp)},{fmt.format(rain)},\"{wd}\",{fmt.format(wspm)},\"{station}\"\n"
            )
            lines.append(row_str)
            bytes_acc += len(row_str.encode("utf-8"))
            if bytes_acc >= target_bytes and idx >= 120:
                break

        csv_bytes = "".join(lines).encode("utf-8")
        shanghai_tz = timezone(timedelta(hours=8))
        origin_iso = last_dt.replace(tzinfo=shanghai_tz).isoformat()
        row_count = len(lines) - 1
        return csv_bytes, origin_iso, row_count


class LinuxSystemMonitor:
    """
    Bộ thu thập chỉ số Linux thực tế (tại chỗ trên Linux hoặc qua SSH tới VPS):
    - `VmHWM` / `VmRSS` từ `/proc/<pid>/status`
    - `memory.peak` / `memory.current` từ `/sys/fs/cgroup/system.slice/<service>.service/`
    - RSS các tiến trình Nginx (`ps -o pid=,rss=,comm= -C nginx`)
    - RAM khả dụng và Swap đã dùng (`free -m`)
    """

    def __init__(
        self,
        service_name: str = "pm25-observatory",
        ssh_host: Optional[str] = None,
        ssh_key: Optional[str] = None,
    ) -> None:
        """Khởi tạo `LinuxSystemMonitor` cho dịch vụ systemd mục tiêu."""
        self.service_name: str = service_name
        self.ssh_host: Optional[str] = ssh_host.strip() if ssh_host else None
        self.ssh_key: Optional[str] = ssh_key.strip() if ssh_key else None

    def _run_shell(self, remote_cmd: str, timeout_sec: float = 25.0) -> str:
        """Thực thi lệnh thu thập số liệu tại chỗ trên Linux hoặc qua SSH tới VPS."""
        if self.ssh_host:
            cmd: List[str] = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
            ]
            if self.ssh_key:
                cmd.extend(["-i", self.ssh_key])
            cmd.extend([self.ssh_host, remote_cmd])
        else:
            if os.name == "nt":
                raise BenchmarkFailureError(
                    "Đang chạy trên Windows nhưng chưa cung cấp --ssh-host để đọc /proc & cgroup Linux."
                )
            cmd = ["bash", "-lc", remote_cmd]

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise BenchmarkFailureError(
                f"Không thu thập được thông số Linux ({proc.returncode}): {proc.stderr.strip()}"
            )
        return proc.stdout

    def probe_direct_health(self, direct_url: str = "http://127.0.0.1:8501") -> Dict[str, Any]:
        """Kiểm tra trực tiếp `GET /api/health` trên tiến trình backend (bỏ qua Nginx)."""
        clean_url = f"{direct_url.rstrip('/')}/api/health"
        if self.ssh_host:
            out = self._run_shell(f"curl -fsS {shlex.quote(clean_url)}")
            return json.loads(out)
        helper = HttpClientHelper(direct_url)
        resp = helper.get("/api/health")
        if resp.status != 200:
            raise BenchmarkFailureError(
                f"Direct backend {clean_url} trả mã HTTP {resp.status}"
            )
        return resp.json()

    def probe_direct_forecast(self, direct_url: str = "http://127.0.0.1:8501") -> float:
        """Kiểm tra trực tiếp 1 lượt suy luận `POST /api/forecast/station` bỏ qua Nginx và đo latency ms."""
        payload = {
            "station": "Dongsi",
            "origin_iso": "2016-12-15T12:00:00+08:00",
            "horizon": 24,
            "models": ["patchtst"],
            "variant": "pretrained",
            "feature_mode": "multivariate",
        }
        t_start = time.perf_counter()
        if self.ssh_host:
            payload_json = json.dumps(payload, separators=(",", ":"))
            clean_url = f"{direct_url.rstrip('/')}/api/forecast/station"
            out = self._run_shell(
                f"curl -fsS -X POST -H 'Content-Type: application/json' "
                f"-d {shlex.quote(payload_json)} {shlex.quote(clean_url)}"
            )
            data = json.loads(out)
            latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        else:
            resp = HttpClientHelper(direct_url).post_json("/api/forecast/station", payload)
            if resp.status != 200:
                raise BenchmarkFailureError(
                    f"Direct forecast {direct_url} trả mã HTTP {resp.status}"
                )
            data = resp.json()
            latency_ms = resp.latency_ms

        forecasts = data.get("forecasts")
        if not isinstance(forecasts, list) or len(forecasts) != 1:
            raise BenchmarkFailureError("Direct backend /api/forecast/station trả cấu trúc sai.")
        return latency_ms

    def sample(self, label: str) -> LinuxMetricsSample:
        """Lấy một ảnh chụp đầy đủ chỉ số RSS, cgroup memory.peak/swap.peak, Nginx RSS và free -m."""
        ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        unit = f"{self.service_name}.service"
        cg_dir = f"/sys/fs/cgroup/system.slice/{unit}"
        cmd = (
            f"PID=$(systemctl show -p MainPID --value '{unit}' 2>/dev/null || echo 0); "
            f"echo \"MAIN_PID=$PID\"; "
            f"if [ -r \"/proc/$PID/status\" ]; then "
            f"grep -E '^(VmHWM|VmRSS):' \"/proc/$PID/status\" || true; "
            f"fi; "
            f"if [ -r '{cg_dir}/memory.peak' ]; then "
            f"echo \"CGROUP_PEAK=$(cat '{cg_dir}/memory.peak')\"; "
            f"fi; "
            f"if [ -r '{cg_dir}/memory.current' ]; then "
            f"echo \"CGROUP_CURRENT=$(cat '{cg_dir}/memory.current')\"; "
            f"fi; "
            f"if [ -r '{cg_dir}/memory.swap.peak' ]; then "
            f"echo \"CGROUP_SWAP_PEAK=$(cat '{cg_dir}/memory.swap.peak')\"; "
            f"fi; "
            f"if [ -r '{cg_dir}/memory.swap.current' ]; then "
            f"echo \"CGROUP_SWAP_CURRENT=$(cat '{cg_dir}/memory.swap.current')\"; "
            f"fi; "
            f"echo 'NGINX_PS_START'; "
            f"ps -o pid=,rss=,args= -C nginx 2>/dev/null || true; "
            f"echo 'FREE_M_START'; "
            f"free -m"
        )
        raw: Optional[str] = None
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                raw = self._run_shell(cmd, timeout_sec=25.0)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.5)

        if raw is None:
            return LinuxMetricsSample(
                label=label,
                timestamp_utc=ts_utc,
                raw_error=str(last_exc) if last_exc else "Lỗi không xác định khi lấy mẫu",
            )

        sample = LinuxMetricsSample(label=label, timestamp_utc=ts_utc)
        section = "header"
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped == "NGINX_PS_START":
                section = "nginx"
                continue
            if stripped == "FREE_M_START":
                section = "free"
                continue

            if section == "header":
                if stripped.startswith("MAIN_PID="):
                    val = stripped.split("=", 1)[1].strip()
                    if val.isdigit() and int(val) > 0:
                        sample.main_pid = int(val)
                elif stripped.startswith("VmHWM:"):
                    m = re.search(r"(\d+)", stripped)
                    if m:
                        sample.process_vm_hwm_mib = round(int(m.group(1)) / 1024.0, 2)
                elif stripped.startswith("VmRSS:"):
                    m = re.search(r"(\d+)", stripped)
                    if m:
                        sample.process_vm_rss_mib = round(int(m.group(1)) / 1024.0, 2)
                elif stripped.startswith("CGROUP_PEAK="):
                    val = stripped.split("=", 1)[1].strip()
                    if val.isdigit():
                        sample.cgroup_memory_peak_mib = round(
                            int(val) / (1024.0 * 1024.0), 2
                        )
                elif stripped.startswith("CGROUP_CURRENT="):
                    val = stripped.split("=", 1)[1].strip()
                    if val.isdigit():
                        sample.cgroup_memory_current_mib = round(
                            int(val) / (1024.0 * 1024.0), 2
                        )
                elif stripped.startswith("CGROUP_SWAP_PEAK="):
                    val = stripped.split("=", 1)[1].strip()
                    if val.isdigit():
                        sample.cgroup_swap_peak_mib = round(
                            int(val) / (1024.0 * 1024.0), 2
                        )
                elif stripped.startswith("CGROUP_SWAP_CURRENT="):
                    val = stripped.split("=", 1)[1].strip()
                    if val.isdigit():
                        sample.cgroup_swap_current_mib = round(
                            int(val) / (1024.0 * 1024.0), 2
                        )
            elif section == "nginx":
                parts = stripped.split(None, 2)
                if len(parts) >= 2 and parts[1].isdigit():
                    pid_str = parts[0].strip()
                    rss_mib = round(int(parts[1]) / 1024.0, 2)
                    args_str = parts[2] if len(parts) > 2 else ""
                    if "worker process" in args_str:
                        sample.nginx_workers_rss_mib.append(rss_mib)
                        sample.nginx_worker_pid_rss_mib[pid_str] = rss_mib
                    current_total = sample.nginx_total_rss_mib or 0.0
                    sample.nginx_total_rss_mib = round(current_total + rss_mib, 2)
            elif section == "free":
                parts = stripped.split()
                if parts[0].startswith("Mem:") and len(parts) >= 7:
                    sample.host_mem_total_mib = float(parts[1])
                    sample.host_mem_used_mib = float(parts[2])
                    sample.host_mem_available_mib = float(parts[6])
                elif parts[0].startswith("Swap:") and len(parts) >= 3:
                    sample.host_swap_used_mib = float(parts[2])

        return sample


class V6RuntimeBenchmarkSuite:
    """
    Bộ điều phối chạy đủ 5 pha kiểm chứng Linux Runtime & Nginx thật cho Cổng `V6`.
    """

    CACHE_CHURN_STATIONS: Tuple[str, ...] = (
        "Aotizhongxin",
        "Changping",
        "Dingling",
        "Dongsi",
        "Guanyuan",
        "Tiantan",
    )

    def __init__(self, config: BenchmarkConfig) -> None:
        """Khởi tạo bộ benchmark với `BenchmarkConfig`."""
        self.config: BenchmarkConfig = config
        self.http: HttpClientHelper = HttpClientHelper(
            base_url=config.base_url,
            insecure_tls=config.insecure_tls,
        )
        self.monitor: Optional[LinuxSystemMonitor] = (
            LinuxSystemMonitor(
                service_name=config.service_name,
                ssh_host=config.ssh_host,
                ssh_key=config.ssh_key,
            )
            if (config.ssh_host or os.name != "nt")
            else None
        )
        self.samples: List[LinuxMetricsSample] = []
        self.phase_results: List[BenchmarkPhaseResult] = []
        self.all_latencies_ms: List[float] = []

    @staticmethod
    def _validate_forecast_series(
        payload: Dict[str, Any],
        expected_models: int,
        expected_horizon: int,
        context_label: str,
    ) -> None:
        """Kiểm tra chặt chẽ cấu trúc dự báo và tính hữu hạn của toàn bộ chuỗi µg/m³."""
        forecasts = payload.get("forecasts")
        if not isinstance(forecasts, list) or len(forecasts) != expected_models:
            raise BenchmarkFailureError(
                f"{context_label}: kỳ vọng {expected_models} mô hình, nhận được "
                f"{len(forecasts) if isinstance(forecasts, list) else 'không phải mảng'}."
            )
        for series in forecasts:
            points = series.get("points")
            if not isinstance(points, list) or len(points) != expected_horizon:
                raise BenchmarkFailureError(
                    f"{context_label} ({series.get('model')}): kỳ vọng {expected_horizon} bước, "
                    f"nhận được {len(points) if isinstance(points, list) else 'invalid'}."
                )
            for pt in points:
                val = pt.get("pm25_ugm3")
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise BenchmarkFailureError(
                        f"{context_label} ({series.get('model')}): phát hiện giá trị không hữu hạn {val!r}."
                    )

    @staticmethod
    def _percentile_95(values: List[float]) -> float:
        """Tính phân vị thứ 95 (`p95`) của danh sách độ trễ tính theo ms."""
        if not values:
            return 0.0
        ordered = sorted(values)
        idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
        return round(float(ordered[idx]), 2)

    def _capture_sample(self, label: str) -> Optional[LinuxMetricsSample]:
        """Ghi lại ảnh chụp tài nguyên hệ thống tại mốc `label` nếu giám sát Linux khả dụng."""
        if self.monitor is None:
            return None
        snap = self.monitor.sample(label)
        self.samples.append(snap)
        return snap

    def _run_phase_1_cold_start_and_reads(self) -> BenchmarkPhaseResult:
        """Pha 1: Kiểm tra cold-start, giao diện tĩnh, health, các endpoint đọc và độ trễ lạnh vs ấm."""
        latencies: List[float] = []
        r_root = self.http.get("/")
        latencies.append(r_root.latency_ms)
        if r_root.status != 200 or b"<html" not in r_root.body.lower():
            raise BenchmarkFailureError(
                f"GET / thất bại: HTTP {r_root.status}, len={len(r_root.body)}"
            )

        r_health = self.http.get("/api/health")
        latencies.append(r_health.latency_ms)
        if r_health.status != 200:
            raise BenchmarkFailureError(f"GET /api/health trả HTTP {r_health.status}")
        health = r_health.json()
        if health.get("engine") != "onnx" or health.get("manifest_verified") is not True:
            raise BenchmarkFailureError(f"/api/health không đạt chuẩn ONNX: {health}")
        if int(health.get("servable_models_count", 0)) != 68:
            raise BenchmarkFailureError(
                f"Kỳ vọng 68 mô hình servable, nhận được {health.get('servable_models_count')}"
            )

        stations_payload: Any = None
        for ep in ("/api/stations", "/api/episodes", "/api/xai/summary", "/api/arena/metrics"):
            resp = self.http.get(ep)
            latencies.append(resp.latency_ms)
            if resp.status != 200:
                raise BenchmarkFailureError(f"GET {ep} trả HTTP {resp.status}")
            if ep == "/api/stations":
                stations_payload = resp.json()

        if not isinstance(stations_payload, list) or len(stations_payload) != 12:
            raise BenchmarkFailureError("GET /api/stations không trả đủ 12 trạm.")

        # Đo độ trễ suy luận lạnh vs ấm đầu tiên
        fc_req = {
            "station": "Dongsi",
            "origin_iso": "2016-12-15T12:00:00+08:00",
            "horizon": 24,
            "models": ["patchtst"],
            "variant": "pretrained",
            "feature_mode": "multivariate",
        }
        r_cold = self.http.post_json("/api/forecast/station", fc_req)
        r_warm = self.http.post_json("/api/forecast/station", fc_req)
        for tag, r in (("cold_infer", r_cold), ("warm_infer", r_warm)):
            latencies.append(r.latency_ms)
            if r.status != 200:
                raise BenchmarkFailureError(f"{tag} thất bại: HTTP {r.status} {r.body[:200]!r}")
            self._validate_forecast_series(r.json(), expected_models=1, expected_horizon=24, context_label=tag)

        self.all_latencies_ms.extend(latencies)
        return BenchmarkPhaseResult(
            phase_name="phase_1_cold_start_and_reads",
            passed=True,
            summary=(
                f"HTTP 200 toàn bộ endpoint đọc + static SPA; "
                f"health=68 ONNX; cold_infer={r_cold.latency_ms}ms, warm_infer={r_warm.latency_ms}ms"
            ),
            latencies_ms=latencies,
            details={
                "servable_models_count": health.get("servable_models_count"),
                "selected_informer_adapter": health.get("selected_informer_adapter"),
                "cold_forecast_ms": r_cold.latency_ms,
                "warm_forecast_ms": r_warm.latency_ms,
                "health_ms": r_health.latency_ms,
            },
        )

    def _run_phase_2_four_model_h192(self) -> BenchmarkPhaseResult:
        """Pha 2: Suy luận 4 mô hình đồng thời tầm H=192 buộc LRU eviction bên trong 1 request."""
        req = {
            "station": "Dongsi",
            "origin_iso": "2016-12-15T12:00:00+08:00",
            "horizon": 192,
            "models": ["patchtst", "informer", "dlinear", "lstm"],
            "variant": "pretrained",
            "feature_mode": "multivariate",
        }
        resp = self.http.post_json("/api/forecast/station", req, timeout_sec=65.0)
        if resp.status != 200:
            raise BenchmarkFailureError(
                f"Pha 2 (4-model H=192) thất bại: HTTP {resp.status} - {resp.body[:300]!r}"
            )
        data = resp.json()
        self._validate_forecast_series(
            data, expected_models=4, expected_horizon=192, context_label="phase_2_4model_h192"
        )
        self.all_latencies_ms.append(resp.latency_ms)
        return BenchmarkPhaseResult(
            phase_name="phase_2_four_model_h192",
            passed=True,
            summary=f"4 mô hình H=192 thành công trong {resp.latency_ms}ms (kích hoạt LRU eviction)",
            latencies_ms=[resp.latency_ms],
            details={
                "model_keys": [f.get("model_key") for f in data.get("forecasts", [])],
                "model_latencies_ms": {
                    f.get("model"): f.get("latency_ms") for f in data.get("forecasts", [])
                },
            },
        )

    def _run_phase_3_six_station_churn(self) -> BenchmarkPhaseResult:
        """Pha 3: Hoán đổi liên tục qua 6 trạm (finetuned H=24) ép nạp/xả ONNX session liên hoàn."""
        latencies: List[float] = []
        per_station_ms: Dict[str, float] = {}
        for station in self.CACHE_CHURN_STATIONS:
            req = {
                "station": station,
                "origin_iso": "2016-12-15T12:00:00+08:00",
                "horizon": 24,
                "models": ["patchtst", "informer"],
                "variant": "finetuned",
                "feature_mode": "multivariate",
            }
            resp = self.http.post_json("/api/forecast/station", req, timeout_sec=65.0)
            if resp.status != 200:
                raise BenchmarkFailureError(
                    f"Pha 3 ({station}) thất bại: HTTP {resp.status} - {resp.body[:250]!r}"
                )
            self._validate_forecast_series(
                resp.json(),
                expected_models=2,
                expected_horizon=24,
                context_label=f"phase_3_{station}",
            )
            latencies.append(resp.latency_ms)
            per_station_ms[station] = resp.latency_ms

        self.all_latencies_ms.extend(latencies)
        return BenchmarkPhaseResult(
            phase_name="phase_3_six_station_cache_churn",
            passed=True,
            summary=(
                f"6 trạm x 2 mô hình finetuned = 12 lượt tải ONNX tuần tự đạt 100% HTTP 200; "
                f"mean={round(statistics.mean(latencies), 2)}ms"
            ),
            latencies_ms=latencies,
            details={"per_station_ms": per_station_ms},
        )

    def _run_phase_4_slow_chunked_csv_upload(self) -> BenchmarkPhaseResult:
        """
        Pha 4: Sinh tệp CSV ~4.8 MiB và truyền luồng chậm bằng HTTP/1.1 `Transfer-Encoding: chunked`
        qua Nginx thật; đo biến thiên RSS của Nginx worker trước, trong và sau khi tải lên.
        """
        snap_before = self._capture_sample("phase4_before_upload")
        csv_bytes, origin_iso, row_count = SyntheticPrsaCsvGenerator.generate_prsa_csv(
            target_bytes=self.config.upload_target_bytes,
            station="Dongsi",
        )
        multipart_body, content_type = self.http.build_multipart_csv_body(
            csv_bytes=csv_bytes,
            filename="benchmark_slow_48mib.csv",
            fields={
                "station": "Dongsi",
                "origin_iso": origin_iso,
                "horizon": "24",
                "models": "patchtst",
                "variant": "pretrained",
            },
        )

        # Kiểm tra không vượt trần 5 MiB (5,242,880 bytes)
        max_cap = 5 * 1024 * 1024
        if len(multipart_body) >= max_cap:
            raise BenchmarkFailureError(
                f"Multipart payload ({len(multipart_body)} B) chạm ngưỡng 5 MiB ({max_cap} B)."
            )

        stop_polling = threading.Event()
        mid_samples: List[LinuxMetricsSample] = []

        def _poll_during_upload() -> None:
            if self.monitor is None:
                return
            while not stop_polling.is_set():
                mid_samples.append(self.monitor.sample("phase4_during_upload"))
                stop_polling.wait(2.5)

        poller = threading.Thread(target=_poll_during_upload, daemon=True)
        poller.start()
        try:
            resp = self.http.post_multipart_chunked(
                path="/api/forecast/csv",
                body_bytes=multipart_body,
                content_type=content_type,
                chunk_bytes=self.config.chunk_bytes,
                chunk_delay_sec=self.config.chunk_delay_sec,
                timeout_sec=75.0,
            )
        finally:
            stop_polling.set()
            poller.join(timeout=3.0)

        snap_after = self._capture_sample("phase4_after_upload")
        self.samples.extend(mid_samples)

        if resp.status != 200:
            raise BenchmarkFailureError(
                f"Pha 4 (chunked ~4.8 MiB CSV) thất bại: HTTP {resp.status} - {resp.body[:300]!r}"
            )
        data = resp.json()
        self._validate_forecast_series(
            data, expected_models=1, expected_horizon=24, context_label="phase_4_chunked_csv"
        )
        self.all_latencies_ms.append(resp.latency_ms)

        nginx_before = snap_before.nginx_total_rss_mib if snap_before else None
        nginx_during_peaks = [
            s.nginx_total_rss_mib for s in mid_samples if s.nginx_total_rss_mib is not None
        ]
        nginx_after = snap_after.nginx_total_rss_mib if snap_after else None
        nginx_peak = (
            max([x for x in [nginx_before, nginx_after, *nginx_during_peaks] if x is not None])
            if any(x is not None for x in [nginx_before, nginx_after, *nginx_during_peaks])
            else None
        )

        return BenchmarkPhaseResult(
            phase_name="phase_4_slow_chunked_csv_upload",
            passed=True,
            summary=(
                f"Upload chunked {round(len(csv_bytes) / (1024 * 1024), 2)} MiB CSV "
                f"({len(multipart_body)} B multipart, {row_count} dòng) -> HTTP 200 trong {resp.latency_ms}ms; "
                f"Nginx RSS before={nginx_before} MiB, peak={nginx_peak} MiB, after={nginx_after} MiB"
            ),
            latencies_ms=[resp.latency_ms],
            details={
                "csv_bytes": len(csv_bytes),
                "multipart_bytes": len(multipart_body),
                "row_count": row_count,
                "nginx_total_rss_before_mib": nginx_before,
                "nginx_total_rss_peak_mib": nginx_peak,
                "nginx_total_rss_after_mib": nginx_after,
            },
        )

    def _run_phase_4b_concurrent_slow_chunked_uploads(self) -> BenchmarkPhaseResult:
        """
        Pha 4b: Phóng đồng thời nhiều luồng upload CSV chậm bằng `Transfer-Encoding: chunked`
        chồng lấn qua Nginx thật (`proxy_request_buffering off`), ghi nhận RSS từng worker Nginx
        và host swap trong suốt thời gian chồng lấn.
        """
        snap_before = self._capture_sample("phase4b_before_concurrent_chunked")
        csv_bytes, origin_iso, row_count = SyntheticPrsaCsvGenerator.generate_prsa_csv(
            target_bytes=self.config.concurrent_chunked_target_bytes,
            station="Dongsi",
        )
        multipart_body, content_type = self.http.build_multipart_csv_body(
            csv_bytes=csv_bytes,
            filename="benchmark_concurrent_chunked.csv",
            fields={
                "station": "Dongsi",
                "origin_iso": origin_iso,
                "horizon": "24",
                "models": "patchtst",
                "variant": "pretrained",
            },
        )
        max_cap = 5 * 1024 * 1024
        if len(multipart_body) >= max_cap:
            raise BenchmarkFailureError(
                f"Multipart payload Pha 4b ({len(multipart_body)} B) chạm trần 5 MiB."
            )

        n_clients = max(2, int(self.config.concurrent_chunked_clients))
        barrier = threading.Barrier(n_clients)
        stop_polling = threading.Event()
        mid_samples: List[LinuxMetricsSample] = []

        def _poll_during_overlap() -> None:
            if self.monitor is None:
                return
            while not stop_polling.is_set():
                mid_samples.append(self.monitor.sample("phase4b_during_concurrent_chunked"))
                stop_polling.wait(1.5)

        def _chunked_worker(idx: int) -> Dict[str, Any]:
            barrier.wait(timeout=15.0)
            resp = self.http.post_multipart_chunked(
                path="/api/forecast/csv",
                body_bytes=multipart_body,
                content_type=content_type,
                chunk_bytes=self.config.concurrent_chunked_chunk_bytes,
                chunk_delay_sec=self.config.concurrent_chunked_delay_sec,
                timeout_sec=75.0,
            )
            overload_hdr = resp.headers.get("x-overload-source")
            if resp.status == 200:
                self._validate_forecast_series(
                    resp.json(),
                    expected_models=1,
                    expected_horizon=24,
                    context_label=f"phase_4b_chunked_client_{idx}",
                )
            elif resp.status == 429:
                if overload_hdr != "app-compute-gate":
                    raise BenchmarkFailureError(
                        f"Pha 4b client {idx} nhận HTTP 429 nhưng thiếu X-Overload-Source: app-compute-gate ({overload_hdr!r})"
                    )
            else:
                raise BenchmarkFailureError(
                    f"Pha 4b client {idx} (concurrent chunked) gặp HTTP {resp.status}: {resp.body[:250]!r}"
                )
            return {
                "client_idx": idx,
                "status": resp.status,
                "latency_ms": resp.latency_ms,
                "overload_source": overload_hdr,
            }

        poller = threading.Thread(target=_poll_during_overlap, daemon=True)
        poller.start()
        results: List[Dict[str, Any]] = []
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_clients) as pool:
                futures = [pool.submit(_chunked_worker, i) for i in range(n_clients)]
                for fut in concurrent.futures.as_completed(futures):
                    results.append(fut.result())
        finally:
            stop_polling.set()
            poller.join(timeout=3.0)

        self.samples.extend(mid_samples)
        snap_after = self._capture_sample("phase4b_after_concurrent_chunked")

        status_200 = sum(1 for r in results if r["status"] == 200)
        status_429 = sum(1 for r in results if r["status"] == 429)
        status_other = sum(1 for r in results if r["status"] not in {200, 429})
        latencies = [float(r["latency_ms"]) for r in results]
        self.all_latencies_ms.extend(latencies)

        if status_200 < 1 or status_other > 0:
            raise BenchmarkFailureError(
                f"Pha 4b (chồng lấn slow chunked) thất bại: 200={status_200}, 429={status_429}, other={status_other}"
            )

        phase_snaps = [s for s in [snap_before, *mid_samples, snap_after] if s is not None]
        worker_rss_all = [r for s in phase_snaps for r in s.nginx_workers_rss_mib]
        worker_peak = max(worker_rss_all) if worker_rss_all else None
        host_swaps = [s.host_swap_used_mib for s in phase_snaps if s.host_swap_used_mib is not None]
        host_swap_peak = max(host_swaps) if host_swaps else None

        return BenchmarkPhaseResult(
            phase_name="phase_4b_concurrent_slow_chunked_uploads",
            passed=True,
            summary=(
                f"{n_clients} luồng chunked chậm chồng lấn (~{round(len(csv_bytes) / (1024 * 1024), 2)} MiB/luồng, "
                f"{row_count} dòng): 200={status_200}, 429(app-compute-gate)={status_429}; "
                f"Nginx worker peak={worker_peak} MiB, host swap peak={host_swap_peak} MiB"
            ),
            latencies_ms=latencies,
            details={
                "concurrent_clients": n_clients,
                "csv_bytes_per_client": len(csv_bytes),
                "multipart_bytes_per_client": len(multipart_body),
                "http_200_count": status_200,
                "http_429_count": status_429,
                "nginx_worker_rss_peak_mib": worker_peak,
                "host_swap_peak_mib": host_swap_peak,
                "clients": sorted(results, key=lambda x: x["client_idx"]),
            },
        )

    def _run_phase_5_six_client_burst(self) -> BenchmarkPhaseResult:
        """
        Pha 5: Phóng đồng thời 6 client hỗn hợp (3 station 4-model H=192 + 3 CSV ~2.5 MiB)
        qua Nginx thật; kiểm tra tách bạch `200`, `429` (`X-Overload-Source: app-compute-gate`)
        và `0` lỗi `502`/`503`/`500`/`504`.
        """
        csv_bytes, origin_iso, _ = SyntheticPrsaCsvGenerator.generate_prsa_csv(
            target_bytes=2_600_000,
            station="Dongsi",
        )
        csv_body, csv_ct = self.http.build_multipart_csv_body(
            csv_bytes=csv_bytes,
            filename="burst_mixed.csv",
            fields={
                "station": "Dongsi",
                "origin_iso": origin_iso,
                "horizon": "192",
                "models": "patchtst,informer,dlinear,lstm",
                "variant": "pretrained",
            },
        )
        station_req = {
            "station": "Dongsi",
            "origin_iso": "2016-12-15T12:00:00+08:00",
            "horizon": 192,
            "models": ["patchtst", "informer", "dlinear", "lstm"],
            "variant": "pretrained",
            "feature_mode": "multivariate",
        }

        total_clients = self.config.burst_clients
        barrier = threading.Barrier(total_clients)
        stop_polling = threading.Event()
        burst_samples: List[LinuxMetricsSample] = []

        def _poll_during_burst() -> None:
            if self.monitor is None:
                return
            while not stop_polling.is_set():
                burst_samples.append(self.monitor.sample("phase5_during_burst"))
                stop_polling.wait(2.5)

        def _worker(idx: int) -> Dict[str, Any]:
            barrier.wait(timeout=15.0)
            if idx % 2 == 0:
                resp = self.http.post_json(
                    "/api/forecast/station", station_req, timeout_sec=75.0
                )
                kind = "station_4model_h192"
            else:
                resp = self.http.request_raw(
                    "POST",
                    "/api/forecast/csv",
                    body=csv_body,
                    headers={"Content-Type": csv_ct, "Accept": "application/json"},
                    timeout_sec=75.0,
                )
                kind = "csv_25mib_4model_h192"

            overload_hdr = resp.headers.get("x-overload-source")
            if resp.status == 200:
                self._validate_forecast_series(
                    resp.json(),
                    expected_models=4,
                    expected_horizon=192,
                    context_label=f"phase_5_client_{idx}_{kind}",
                )
            elif resp.status == 429:
                if overload_hdr != "app-compute-gate":
                    raise BenchmarkFailureError(
                        f"Client {idx} nhận HTTP 429 nhưng thiếu header "
                        f"X-Overload-Source: app-compute-gate (nhận: {overload_hdr!r})"
                    )
            else:
                raise BenchmarkFailureError(
                    f"Client {idx} ({kind}) gặp mã lỗi không cho phép HTTP {resp.status}: "
                    f"{resp.body[:250]!r}"
                )

            return {
                "client_idx": idx,
                "kind": kind,
                "status": resp.status,
                "latency_ms": resp.latency_ms,
                "overload_source": overload_hdr,
            }

        poller = threading.Thread(target=_poll_during_burst, daemon=True)
        poller.start()
        results: List[Dict[str, Any]] = []
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=total_clients) as pool:
                futures = [pool.submit(_worker, i) for i in range(total_clients)]
                for fut in concurrent.futures.as_completed(futures):
                    results.append(fut.result())
        finally:
            stop_polling.set()
            poller.join(timeout=3.0)

        self.samples.extend(burst_samples)
        snap_after = self._capture_sample("phase5_after_burst")
        if snap_after:
            _ = snap_after.label

        status_200 = sum(1 for r in results if r["status"] == 200)
        status_429 = sum(1 for r in results if r["status"] == 429)
        status_502_503 = sum(1 for r in results if r["status"] in {502, 503})
        status_other = sum(1 for r in results if r["status"] not in {200, 429})
        latencies = [float(r["latency_ms"]) for r in results]
        self.all_latencies_ms.extend(latencies)

        if status_200 < 1 or status_502_503 > 0 or status_other > 0:
            raise BenchmarkFailureError(
                f"Pha 5 thất bại: 200={status_200}, 429={status_429}, "
                f"502/503={status_502_503}, other={status_other}"
            )

        return BenchmarkPhaseResult(
            phase_name="phase_5_six_client_mixed_burst",
            passed=True,
            summary=(
                f"{total_clients} client đồng thời: 200={status_200}, "
                f"429(app-compute-gate)={status_429}, 502/503={status_502_503}; "
                f"p95={self._percentile_95(latencies)}ms"
            ),
            latencies_ms=latencies,
            details={
                "http_200_count": status_200,
                "http_429_count": status_429,
                "http_502_503_count": status_502_503,
                "clients": sorted(results, key=lambda x: x["client_idx"]),
            },
        )

    def run(self) -> Dict[str, Any]:
        """Chạy toàn bộ 5 pha benchmark V6 và tổng hợp báo cáo định lượng."""
        direct_health: Optional[Dict[str, Any]] = None
        direct_forecast_ms: Optional[float] = None
        direct_target = self.config.direct_url or "http://127.0.0.1:8501"
        if self.monitor is not None:
            direct_health = self.monitor.probe_direct_health(direct_target)
        elif self.config.direct_url:
            direct_helper = HttpClientHelper(
                self.config.direct_url, insecure_tls=self.config.insecure_tls
            )
            direct_resp = direct_helper.get("/api/health")
            if direct_resp.status != 200:
                raise BenchmarkFailureError(
                    f"Direct backend {self.config.direct_url.rstrip('/')}/api/health trả mã HTTP {direct_resp.status}"
                )
            direct_health = direct_resp.json()

        self._capture_sample("baseline_before_benchmark")

        # Pha 1 chạy trước khi probe_direct_forecast() để cold_infer đo đúng lần nạp lạnh thực sự
        self.phase_results.append(self._run_phase_1_cold_start_and_reads())

        if self.monitor is not None:
            direct_forecast_ms = self.monitor.probe_direct_forecast(direct_target)
        elif self.config.direct_url:
            direct_helper = HttpClientHelper(
                self.config.direct_url, insecure_tls=self.config.insecure_tls
            )
            direct_resp = direct_helper.post_json(
                "/api/forecast/station",
                {
                    "station": "Dongsi",
                    "origin_iso": "2016-12-15T12:00:00+08:00",
                    "horizon": 24,
                    "models": ["patchtst"],
                    "variant": "pretrained",
                    "feature_mode": "multivariate",
                },
            )
            if direct_resp.status != 200:
                raise BenchmarkFailureError(
                    f"Direct forecast {self.config.direct_url} trả mã HTTP {direct_resp.status}"
                )
            direct_forecast_ms = direct_resp.latency_ms

        self.phase_results.append(self._run_phase_2_four_model_h192())
        self.phase_results.append(self._run_phase_3_six_station_churn())
        self.phase_results.append(self._run_phase_4_slow_chunked_csv_upload())
        self.phase_results.append(self._run_phase_4b_concurrent_slow_chunked_uploads())
        self.phase_results.append(self._run_phase_5_six_client_burst())

        final_snap = self._capture_sample("final_after_benchmark")
        return self._summarize_and_validate_report(
            direct_health=direct_health,
            direct_forecast_ms=direct_forecast_ms,
            final_snap=final_snap,
        )

    @staticmethod
    def _resolve_git_revision() -> str:
        """Đọc mã commit Git `HEAD` hiện tại để gắn dấu vết vào báo cáo JSON V6."""
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            pass
        return "unknown"

    def _summarize_and_validate_report(
        self,
        direct_health: Optional[Dict[str, Any]],
        direct_forecast_ms: Optional[float],
        final_snap: Optional[LinuxMetricsSample],
    ) -> Dict[str, Any]:
        """
        Tổng hợp chỉ số bộ nhớ, telemetry Nginx worker/host và kiểm tra nghiêm ngặt
        cả hai ngưỡng 240 MiB lẫn tính không rỗng của telemetry V6 bắt buộc.
        """
        hwm_values = [
            s.process_vm_hwm_mib for s in self.samples if s.process_vm_hwm_mib is not None
        ]
        cg_peak_values = [
            s.cgroup_memory_peak_mib
            for s in self.samples
            if s.cgroup_memory_peak_mib is not None
        ]
        cg_swap_peak_values = [
            s.cgroup_swap_peak_mib
            for s in self.samples
            if s.cgroup_swap_peak_mib is not None
        ]
        nginx_rss_values = [
            s.nginx_total_rss_mib for s in self.samples if s.nginx_total_rss_mib is not None
        ]
        nginx_worker_all_values = [
            rss for s in self.samples for rss in s.nginx_workers_rss_mib
        ]
        nginx_worker_peaks_by_pid: Dict[str, float] = {}
        for s in self.samples:
            for pid_str, rss in s.nginx_worker_pid_rss_mib.items():
                prev = nginx_worker_peaks_by_pid.get(pid_str)
                if prev is None or rss > prev:
                    nginx_worker_peaks_by_pid[pid_str] = rss
        mem_avail_values = [
            s.host_mem_available_mib
            for s in self.samples
            if s.host_mem_available_mib is not None
        ]
        swap_used_values = [
            s.host_swap_used_mib for s in self.samples if s.host_swap_used_mib is not None
        ]

        process_peak_rss_mib = max(hwm_values) if hwm_values else None
        cgroup_memory_peak_mib = max(cg_peak_values) if cg_peak_values else None
        cgroup_swap_peak_mib = max(cg_swap_peak_values) if cg_swap_peak_values else None
        nginx_rss_peak_mib = max(nginx_rss_values) if nginx_rss_values else None
        nginx_max_worker_rss_mib = (
            max(nginx_worker_all_values) if nginx_worker_all_values else None
        )
        nginx_rss_baseline_mib = (
            self.samples[0].nginx_total_rss_mib if self.samples else None
        )
        nginx_rss_final_mib = final_snap.nginx_total_rss_mib if final_snap else None
        min_mem_available_mib = min(mem_avail_values) if mem_avail_values else None
        host_swap_baseline_mib = (
            self.samples[0].host_swap_used_mib if self.samples else None
        )
        max_swap_used_mib = max(swap_used_values) if swap_used_values else None

        limit = self.config.memory_limit_mib
        memory_checks_passed = True
        memory_notes: List[str] = []
        if process_peak_rss_mib is None or process_peak_rss_mib > limit:
            memory_checks_passed = False
            memory_notes.append(
                f"process_peak_rss_mib={process_peak_rss_mib} vượt ngưỡng {limit} MiB"
            )
        if cgroup_memory_peak_mib is None or cgroup_memory_peak_mib > limit:
            memory_checks_passed = False
            memory_notes.append(
                f"cgroup_memory_peak_mib={cgroup_memory_peak_mib} vượt ngưỡng {limit} MiB"
            )

        telemetry_checks_passed = True
        telemetry_notes: List[str] = []
        if not nginx_rss_values:
            telemetry_checks_passed = False
            telemetry_notes.append("thiếu mẫu tổng RSS của tiến trình Nginx (nginx_total_rss_mib)")
        if not nginx_worker_all_values:
            telemetry_checks_passed = False
            telemetry_notes.append("thiếu mẫu RSS theo từng Nginx worker (nginx_workers_rss_mib rỗng)")
        if not mem_avail_values:
            telemetry_checks_passed = False
            telemetry_notes.append("thiếu mẫu RAM khả dụng của máy chủ (host_mem_available_mib)")
        if not swap_used_values:
            telemetry_checks_passed = False
            telemetry_notes.append("thiếu mẫu swap đã sử dụng của máy chủ (host_swap_used_mib)")

        phase5_details: Dict[str, Any] = {}
        phase4b_details: Dict[str, Any] = {}
        for phase in self.phase_results:
            if phase.phase_name == "phase_5_six_client_mixed_burst":
                phase5_details = phase.details
            elif phase.phase_name == "phase_4b_concurrent_slow_chunked_uploads":
                phase4b_details = phase.details

        total_200_burst = int(phase5_details.get("http_200_count", 0))
        total_429_burst = int(phase5_details.get("http_429_count", 0))
        total_502_503_burst = int(phase5_details.get("http_502_503_count", 0))

        report: Dict[str, Any] = {
            "benchmark_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_revision": self._resolve_git_revision(),
            "target_base_url": self.config.base_url,
            "run_config": {
                "service_name": self.config.service_name,
                "memory_limit_mib": self.config.memory_limit_mib,
                "upload_target_bytes": self.config.upload_target_bytes,
                "chunk_bytes": self.config.chunk_bytes,
                "chunk_delay_sec": self.config.chunk_delay_sec,
                "concurrent_chunked_clients": self.config.concurrent_chunked_clients,
                "concurrent_chunked_target_bytes": self.config.concurrent_chunked_target_bytes,
                "concurrent_chunked_chunk_bytes": self.config.concurrent_chunked_chunk_bytes,
                "concurrent_chunked_delay_sec": self.config.concurrent_chunked_delay_sec,
                "burst_clients": self.config.burst_clients,
                "expected_servable_models": self.config.expected_servable_models,
            },
            "direct_health_verified": direct_health is not None
            and direct_health.get("engine") == "onnx"
            and direct_health.get("manifest_verified") is True,
            "direct_forecast_latency_ms": direct_forecast_ms,
            "memory_limit_mib": limit,
            "process_peak_rss_mib": process_peak_rss_mib,
            "cgroup_memory_peak_mib": cgroup_memory_peak_mib,
            "cgroup_swap_peak_mib": cgroup_swap_peak_mib,
            "nginx_rss_baseline_mib": nginx_rss_baseline_mib,
            "nginx_rss_peak_mib": nginx_rss_peak_mib,
            "nginx_rss_final_mib": nginx_rss_final_mib,
            "nginx_max_worker_rss_mib": nginx_max_worker_rss_mib,
            "nginx_worker_rss_peaks_mib": nginx_worker_peaks_by_pid,
            "host_min_mem_available_mib": min_mem_available_mib,
            "host_swap_baseline_mib": host_swap_baseline_mib,
            "host_max_swap_used_mib": max_swap_used_mib,
            "overall_p95_latency_ms": self._percentile_95(self.all_latencies_ms),
            "concurrent_chunked_status_counts": {
                "http_200": int(phase4b_details.get("http_200_count", 0)),
                "http_429_app_compute_gate": int(phase4b_details.get("http_429_count", 0)),
            },
            "burst_status_counts": {
                "http_200": total_200_burst,
                "http_429_app_compute_gate": total_429_burst,
                "http_502_503": total_502_503_burst,
            },
            "memory_checks_passed": memory_checks_passed,
            "memory_notes": memory_notes,
            "telemetry_checks_passed": telemetry_checks_passed,
            "telemetry_notes": telemetry_notes,
            "phases": [asdict(p) for p in self.phase_results],
            "linux_samples": [asdict(s) for s in self.samples],
        }

        if not memory_checks_passed:
            raise BenchmarkFailureError(
                "Vi phạm ngưỡng bộ nhớ V6: " + "; ".join(memory_notes)
            )
        if not telemetry_checks_passed:
            raise BenchmarkFailureError(
                "Thiếu telemetry bắt buộc của cổng V6: " + "; ".join(telemetry_notes)
            )

        return report


class BenchmarkCliRunner:
    """Giao diện dòng lệnh OOP chạy `V6RuntimeBenchmarkSuite` và xuất kết quả."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        """Tạo bộ phân tích đối số dòng lệnh cho `benchmark_runtime.py`."""
        parser = argparse.ArgumentParser(
            description="Benchmark hiệu năng Linux ONNX & Nginx thật cho cổng V6."
        )
        parser.add_argument(
            "--base-url",
            default="https://pm25.joiboi.app",
            help="URL đích đi qua Nginx/HTTPS (mặc định: https://pm25.joiboi.app).",
        )
        parser.add_argument(
            "--direct-url",
            default=None,
            help="URL backend trực tiếp (mặc định kiểm tra http://127.0.0.1:8501 qua SSH/local).",
        )
        parser.add_argument(
            "--ssh-host",
            default=None,
            help="Chuỗi SSH user@ip để đọc /proc, cgroup và free -m từ xa (ví dụ azureuser@20.48.29.172).",
        )
        parser.add_argument(
            "--ssh-key",
            default=None,
            help="Đường dẫn khóa SSH .pem khi dùng --ssh-host.",
        )
        parser.add_argument(
            "--service-name",
            default="pm25-observatory",
            help="Tên systemd service (mặc định: pm25-observatory).",
        )
        parser.add_argument(
            "--memory-limit-mib",
            type=float,
            default=240.0,
            help="Ngưỡng trần bộ nhớ tối đa tính theo MiB (mặc định: 240.0).",
        )
        parser.add_argument(
            "--json-out",
            type=Path,
            default=None,
            help="Đường dẫn tệp JSON lưu báo cáo chi tiết (tùy chọn).",
        )
        parser.add_argument(
            "--insecure-tls",
            action="store_true",
            help="Bỏ qua kiểm tra chứng chỉ TLS (chỉ dùng cho môi trường thử nghiệm).",
        )
        return parser

    def run(self, argv: Optional[List[str]] = None) -> int:
        """Phân tích tham số, chạy benchmark và trả về mã thoát 0/1."""
        args = self.build_parser().parse_args(argv)
        config = BenchmarkConfig(
            base_url=args.base_url,
            direct_url=args.direct_url,
            ssh_host=args.ssh_host,
            ssh_key=args.ssh_key,
            service_name=args.service_name,
            memory_limit_mib=float(args.memory_limit_mib),
            json_out=args.json_out,
            insecure_tls=bool(args.insecure_tls),
        )
        suite = V6RuntimeBenchmarkSuite(config=config)
        try:
            report = suite.run()
        except BenchmarkFailureError as exc:
            print(f"[FAIL] {exc.message}", file=sys.stderr)
            if args.json_out and suite.samples:
                fallback_payload = {
                    "passed": False,
                    "error": exc.message,
                    "phases": [asdict(p) for p in suite.phase_results],
                    "linux_samples": [asdict(s) for s in suite.samples],
                }
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(
                    json.dumps(fallback_payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            return 1

        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        print("========================================================================")
        print("[V6 BENCHMARK PASS] Beijing PM2.5 Atmospheric Observatory")
        print("========================================================================")
        print(f"Git Revision            : {report['git_revision']}")
        print(f"Target URL              : {report['target_base_url']}")
        print(f"Direct Backend Verified : {report['direct_health_verified']} (direct forecast: {report['direct_forecast_latency_ms']} ms)")
        print(f"process_peak_rss_mib    : {report['process_peak_rss_mib']} MiB (limit <= {report['memory_limit_mib']})")
        print(f"cgroup_memory_peak_mib  : {report['cgroup_memory_peak_mib']} MiB (limit <= {report['memory_limit_mib']})")
        print(f"cgroup_swap_peak_mib    : {report['cgroup_swap_peak_mib']} MiB")
        print(
            f"Nginx Total RSS (MiB)   : before={report['nginx_rss_baseline_mib']}, "
            f"peak={report['nginx_rss_peak_mib']}, after={report['nginx_rss_final_mib']}"
        )
        print(
            f"Nginx Worker RSS Peaks  : max={report['nginx_max_worker_rss_mib']} MiB, "
            f"by_pid={report['nginx_worker_rss_peaks_mib']}"
        )
        print(
            f"VPS Host Memory (MiB)   : min_available={report['host_min_mem_available_mib']}, "
            f"swap_baseline={report['host_swap_baseline_mib']}, "
            f"max_swap_used={report['host_max_swap_used_mib']}"
        )
        print(f"Overall p95 Latency     : {report['overall_p95_latency_ms']} ms")
        print(f"Concurrent Chunked 4b   : {report['concurrent_chunked_status_counts']}")
        print(f"6-Client Burst Statuses : {report['burst_status_counts']}")
        for phase in report["phases"]:
            print(f"- {phase['phase_name']}: {phase['summary']}")
        return 0


if __name__ == "__main__":
    raise SystemExit(BenchmarkCliRunner().run())

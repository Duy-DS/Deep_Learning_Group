"""
Mô-đun kiểm định điều kiện sẵn sàng triển khai (Readiness & DNS Gate) cho `scripts/deploy_vps.sh`
và bộ kiểm thử tự động (Đóng phát hiện `P2-03` — không chỉ kiểm HTTP 2xx mà xác thực chặt payload
`/api/health` và đối chiếu đúng địa chỉ IPv4 VPS trước khi cấp chứng chỉ TLS Certbot).

Tuân thủ:
- 100% lập trình hướng đối tượng (OOP), chỉ dùng thư viện chuẩn Python (`ipaddress`, `json`, `urllib`, `socket`).
- 0 câu lệnh `assert`, docstring và thông báo lỗi tiếng Việt rõ ràng.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


class DeployCheckError(RuntimeError):
    """Ngoại lệ báo hiệu kiểm định readiness `/api/health` hoặc đối chiếu IP DNS thất bại."""

    def __init__(self, message: str) -> None:
        """Khởi tạo ngoại lệ với thông điệp chẩn đoán chi tiết."""
        super().__init__(message)
        self.message: str = str(message)


class DeployReadinessValidator:
    """
    Bộ kiểm định hợp đồng sẵn sàng production cho Beijing PM2.5 Atmospheric Observatory:
    1. Trích xuất số lượng mô hình servable kỳ vọng từ `onnx_manifest.json`.
    2. Xác thực chặt payload JSON của `/api/health` (chặn HTTP 200 suy giảm Cấp 0 / manifest hỏng).
    3. Đối chiếu chính xác IPv4 phân giải DNS của tên miền với IPv4 VPS dự kiến trước Certbot.
    """

    @staticmethod
    def expected_servable_count_from_manifest(manifest: Dict[str, Any]) -> int:
        """
        Đọc ngưỡng số mô hình `servable` kỳ vọng từ `onnx_manifest.json`.

        Tham số:
            manifest (Dict[str, Any]): Nội dung JSON đã giải mã của `onnx_manifest.json`.

        Trả về:
            int: Số mô hình phục vụ được đã khóa bởi cổng phát hành (`68` hoặc `51` khi chặn Informer).
        """
        if not isinstance(manifest, dict):
            raise DeployCheckError("Manifest ONNX phải là đối tượng JSON hợp lệ.")

        gate = manifest.get("release_gate_summary")
        if not isinstance(gate, dict) or gate.get("passed") is not True:
            raise DeployCheckError(
                f"Cổng phát hành ONNX trong manifest chưa đạt (passed={gate.get('passed') if isinstance(gate, dict) else None})."
            )

        passed_keys = gate.get("passed_keys")
        expected_keys = gate.get("expected_keys")
        if not isinstance(passed_keys, list) or not passed_keys:
            raise DeployCheckError("Manifest thiếu danh sách `release_gate_summary.passed_keys`.")

        if isinstance(expected_keys, list) and len(passed_keys) != len(expected_keys):
            raise DeployCheckError(
                f"Số mô hình đạt cổng ({len(passed_keys)}) không khớp expected_keys ({len(expected_keys)})."
            )

        informer_blocked = bool(manifest.get("informer_release_blocked", False))
        expected_count = 51 if informer_blocked else 68
        if len(passed_keys) != expected_count:
            raise DeployCheckError(
                f"Số lượng mô hình servable khóa trong manifest ({len(passed_keys)}) "
                f"không khớp hợp đồng allowlist ({expected_count}, informer_blocked={informer_blocked})."
            )
        return expected_count

    @staticmethod
    def validate_health_payload(
        payload: Any,
        expected_engine: str = "onnx",
        expected_tier: str = "tier_1_onnx_runtime",
        expected_servable_count: int = 68,
        allow_informer_blocked: bool = False,
    ) -> Dict[str, Any]:
        """
        Xác thực payload JSON của `GET /api/health` bắt buộc chế độ ONNX khỏe mạnh đầy đủ.

        Từ chối các trường hợp HTTP 200 suy giảm (Cấp 0 `tier_0_zero_mount`,
        `manifest_verified=False`, `capabilities.live_inference=False`, hoặc thiếu mô hình).
        """
        if not isinstance(payload, dict):
            raise DeployCheckError("Phản hồi /api/health không phải đối tượng JSON.")

        failures: List[str] = []

        if payload.get("status") != "ok":
            failures.append(f"status={payload.get('status')!r} (kỳ vọng 'ok')")

        if payload.get("engine") != expected_engine:
            failures.append(
                f"engine={payload.get('engine')!r} (kỳ vọng {expected_engine!r})"
            )

        if payload.get("tier") != expected_tier:
            failures.append(
                f"tier={payload.get('tier')!r} (kỳ vọng {expected_tier!r})"
            )

        if payload.get("manifest_verified") is not True:
            failures.append(
                f"manifest_verified={payload.get('manifest_verified')!r} (kỳ vọng True)"
            )

        capabilities = payload.get("capabilities")
        live_inf = (
            capabilities.get("live_inference") if isinstance(capabilities, dict) else None
        )
        if live_inf is not True:
            failures.append(
                f"capabilities.live_inference={live_inf!r} (kỳ vọng True)"
            )

        raw_servable = payload.get("servable_models_count")
        servable_count = (
            raw_servable
            if isinstance(raw_servable, int) and not isinstance(raw_servable, bool)
            else -1
        )
        if servable_count != expected_servable_count:
            failures.append(
                f"servable_models_count={raw_servable!r} (kỳ vọng {expected_servable_count})"
            )

        raw_avail = payload.get("available_models_count")
        avail_count = (
            raw_avail
            if isinstance(raw_avail, int) and not isinstance(raw_avail, bool)
            else -1
        )
        if avail_count < expected_servable_count:
            failures.append(
                f"available_models_count={raw_avail!r} (kỳ vọng >= {expected_servable_count})"
            )

        if not allow_informer_blocked and payload.get("informer_release_blocked") is not False:
            failures.append(
                f"informer_release_blocked={payload.get('informer_release_blocked')!r} (kỳ vọng False)"
            )

        if failures:
            raise DeployCheckError(
                "Kiểm định /api/health thất bại (phát hiện trạng thái suy giảm dù HTTP 200): "
                + "; ".join(failures)
            )

        return {
            "status": payload.get("status"),
            "engine": payload.get("engine"),
            "tier": payload.get("tier"),
            "manifest_verified": True,
            "live_inference": True,
            "servable_models_count": servable_count,
            "informer_release_blocked": bool(payload.get("informer_release_blocked", False)),
            "selected_informer_adapter": payload.get("selected_informer_adapter"),
            "rss_mib": payload.get("rss_mib"),
        }

    @staticmethod
    def extract_ipv4_from_ssh_host(vps_host: str) -> Optional[str]:
        """Trích xuất IPv4 trực tiếp từ chuỗi `USER@IP` hoặc `IP`; trả về `None` nếu là tên miền."""
        host_part = vps_host.strip().rsplit("@", 1)[-1].strip("[]")
        try:
            addr = ipaddress.IPv4Address(host_part)
            return str(addr)
        except ValueError:
            return None

    @staticmethod
    def parse_getent_ipv4_lines(raw_text: str) -> List[str]:
        """Phân tích đầu ra `getent ahostsv4` (hoặc danh sách IP phân cách bằng khoảng trắng/dấu phẩy)."""
        ips: List[str] = []
        seen = set()
        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            tokens = stripped.replace(",", " ").split()
            if not tokens:
                continue
            cand = tokens[0].strip()
            try:
                ip_str = str(ipaddress.IPv4Address(cand))
            except ValueError:
                continue
            if ip_str not in seen:
                seen.add(ip_str)
                ips.append(ip_str)
        return ips

    @classmethod
    def validate_dns_ips(
        cls,
        domain: str,
        resolved_ips: Sequence[str],
        expected_ip: str,
    ) -> str:
        """
        Đối chiếu tập IPv4 phân giải của `domain` với `expected_ip` của VPS đích.

        Yêu cầu:
        - `expected_ip` là địa chỉ IPv4 hợp lệ.
        - `resolved_ips` không rỗng và chứa duy nhất `expected_ip` (tránh trỏ nhầm hoặc thừa bản ghi A cũ).
        """
        clean_domain = domain.strip()
        if not clean_domain:
            raise DeployCheckError("Tên miền kiểm tra DNS không được rỗng.")

        try:
            expected_norm = str(ipaddress.IPv4Address(expected_ip.strip()))
        except ValueError as exc:
            raise DeployCheckError(
                f"Địa chỉ IPv4 kỳ vọng của VPS không hợp lệ: {expected_ip!r}"
            ) from exc

        normalized: List[str] = []
        for raw_ip in resolved_ips:
            for parsed in cls.parse_getent_ipv4_lines(str(raw_ip)):
                if parsed not in normalized:
                    normalized.append(parsed)

        if not normalized:
            raise DeployCheckError(
                f"Tên miền {clean_domain} không phân giải được bản ghi IPv4 nào (kỳ vọng {expected_norm})."
            )

        if set(normalized) != {expected_norm}:
            raise DeployCheckError(
                f"DNS của {clean_domain} không khớp IP VPS kỳ vọng: "
                f"phân giải={normalized}, kỳ vọng=[{expected_norm}]."
            )

        return expected_norm

    @classmethod
    def fetch_and_validate_health(
        cls,
        url: str,
        expected_engine: str = "onnx",
        expected_tier: str = "tier_1_onnx_runtime",
        expected_servable_count: int = 68,
        allow_informer_blocked: bool = False,
        timeout_sec: float = 10.0,
    ) -> Dict[str, Any]:
        """Gửi `GET` tới `url` và kiểm định chặt mã HTTP 200 cùng payload `/api/health`."""
        req = urllib.request.Request(
            url,
            headers={"Accept": "application/json"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status_code = int(getattr(resp, "status", 200))
                raw_body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise DeployCheckError(
                f"Endpoint {url} trả về HTTP {exc.code} thay vì HTTP 200."
            ) from exc
        except Exception as exc:
            raise DeployCheckError(
                f"Không thể kết nối tới {url}: {exc}"
            ) from exc

        if status_code != 200:
            raise DeployCheckError(
                f"Endpoint {url} trả về HTTP {status_code} (kỳ vọng 200)."
            )

        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise DeployCheckError(
                f"Phản hồi từ {url} không phải JSON hợp lệ: {exc}"
            ) from exc

        return cls.validate_health_payload(
            payload=payload,
            expected_engine=expected_engine,
            expected_tier=expected_tier,
            expected_servable_count=expected_servable_count,
            allow_informer_blocked=allow_informer_blocked,
        )

    @classmethod
    def resolve_and_validate_dns(cls, domain: str, expected_ip: str) -> str:
        """Phân giải IPv4 hệ thống cho `domain` và đối chiếu với `expected_ip`."""
        try:
            infos = socket.getaddrinfo(domain, None, socket.AF_INET)
            resolved = [str(item[4][0]) for item in infos if item and len(item) >= 5]
        except OSError as exc:
            raise DeployCheckError(
                f"Không thể phân giải DNS IPv4 cho {domain}: {exc}"
            ) from exc
        return cls.validate_dns_ips(
            domain=domain,
            resolved_ips=resolved,
            expected_ip=expected_ip,
        )


class DeployChecksCli:
    """Giao diện dòng lệnh OOP dùng trực tiếp bởi `deploy_vps.sh` và kiểm thử tự động."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        """Khởi tạo parser CLI với 3 lệnh con: `check-manifest`, `check-health`, `check-dns`."""
        parser = argparse.ArgumentParser(
            description="Kiểm định manifest, /api/health readiness và DNS IPv4 cho deploy_vps.sh."
        )
        sub = parser.add_subparsers(dest="command", required=True)

        p_manifest = sub.add_parser(
            "check-manifest",
            help="Kiểm tra onnx_manifest.json và in ra số lượng mô hình servable kỳ vọng.",
        )
        p_manifest.add_argument("--manifest", type=Path, required=True)

        p_health = sub.add_parser(
            "check-health",
            help="Kiểm tra chặt payload /api/health (từ URL hoặc JSON qua stdin).",
        )
        p_health.add_argument("--url", default=None)
        p_health.add_argument("--json-stdin", action="store_true")
        p_health.add_argument("--expected-engine", default="onnx")
        p_health.add_argument("--expected-tier", default="tier_1_onnx_runtime")
        p_health.add_argument("--expected-count", type=int, default=68)
        p_health.add_argument("--allow-informer-blocked", action="store_true")
        p_health.add_argument("--timeout", type=float, default=10.0)

        p_dns = sub.add_parser(
            "check-dns",
            help="Đối chiếu IPv4 DNS của tên miền với địa chỉ IPv4 VPS kỳ vọng.",
        )
        p_dns.add_argument("--domain", required=True)
        p_dns.add_argument("--expected-ip", required=True)
        p_dns.add_argument("--resolved-stdin", action="store_true")

        return parser

    @staticmethod
    def _configure_utf8_stdio() -> None:
        """Cố định mã hóa UTF-8 cho stdin/stdout/stderr trên Windows bất kể cấu hình PYTHONUTF8."""
        for stream_name in ("stdin", "stdout", "stderr"):
            stream = getattr(sys, stream_name, None)
            if stream is not None and hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except (OSError, ValueError):
                    pass

    @classmethod
    def run(cls, argv: Optional[Sequence[str]] = None) -> int:
        """Thực thi CLI và trả về mã thoát 0 (đạt) hoặc 1 (thất bại)."""
        cls._configure_utf8_stdio()
        args = cls.build_parser().parse_args(argv)
        try:
            if args.command == "check-manifest":
                manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
                count = DeployReadinessValidator.expected_servable_count_from_manifest(manifest)
                print(count)
                return 0

            if args.command == "check-health":
                if args.json_stdin:
                    payload = json.loads(sys.stdin.read())
                    summary = DeployReadinessValidator.validate_health_payload(
                        payload=payload,
                        expected_engine=args.expected_engine,
                        expected_tier=args.expected_tier,
                        expected_servable_count=args.expected_count,
                        allow_informer_blocked=args.allow_informer_blocked,
                    )
                elif args.url:
                    summary = DeployReadinessValidator.fetch_and_validate_health(
                        url=args.url,
                        expected_engine=args.expected_engine,
                        expected_tier=args.expected_tier,
                        expected_servable_count=args.expected_count,
                        allow_informer_blocked=args.allow_informer_blocked,
                        timeout_sec=args.timeout,
                    )
                else:
                    raise DeployCheckError("Cần chỉ định --url hoặc --json-stdin.")
                print(json.dumps(summary, ensure_ascii=False))
                return 0

            if args.command == "check-dns":
                if args.resolved_stdin:
                    resolved = DeployReadinessValidator.parse_getent_ipv4_lines(sys.stdin.read())
                    matched = DeployReadinessValidator.validate_dns_ips(
                        domain=args.domain,
                        resolved_ips=resolved,
                        expected_ip=args.expected_ip,
                    )
                else:
                    matched = DeployReadinessValidator.resolve_and_validate_dns(
                        domain=args.domain,
                        expected_ip=args.expected_ip,
                    )
                print(matched)
                return 0

            raise DeployCheckError(f"Lệnh không hỗ trợ: {args.command}")
        except (DeployCheckError, OSError, json.JSONDecodeError) as exc:
            print(f"[LỖI] {exc}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(DeployChecksCli.run())

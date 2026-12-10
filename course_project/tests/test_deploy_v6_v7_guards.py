"""
Kiểm thử tự động đóng các phát hiện Codex P2-02, P2-03 và P2-04:
- P2-03: Kiểm định readiness JSON `/api/health` (chặn HTTP 200 suy giảm Cấp 0 / sai count)
  và đối chiếu đúng địa chỉ IPv4 VPS trước khi gọi Certbot (`scripts/deploy_checks.py`),
  đảm bảo mã hóa UTF-8 xác định ở cả hai đầu subprocess trên Windows mặc định (`cp1252`).
- P2-02: Yêu cầu telemetry không rỗng (Nginx worker RSS, host MemAvailable, host SwapUsed)
  và cấu trúc báo cáo gắn `git_revision`/`run_config` trong `scripts/benchmark_runtime.py`.
- P2-04: Quy tắc `.gitignore` bắt `*.parquet` toàn cục, `data/raw/*`, `web/dist/*`, `*.pyc`,
  `outputs/checkpoints/*`, `outputs/extracted_backup_*/`, `output_train.log`, `.env`/`.env.*`
  (ngoại trừ `.env.example`) và `.dvc/config.local`; kiểm tra sạch toàn bộ cây tracked
  (`git ls-files -z`, loại trừ `.gitkeep`) và kiểm tra chặt cả lịch sử commit (`base_rev..HEAD`,
  mặc định commit gốc trên `main` `3c10678` hoặc biến môi trường `V7_BASE_REV`) lẫn staged index (`--cached`)
  bằng đầu ra phân tách NUL (`-z`, `--no-renames`) không bị escape bát phân trên tên tệp
  Unicode/tiếng Việt (ví dụ `course_project/data/raw/trạm.csv`), từ chối ngay khi thiếu `base_rev`.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import pytest

COURSE_PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = COURSE_PROJECT_DIR.parent


def _load_script_module(script_name: str):
    """Nạp mô-đun script trong `course_project/scripts/` mà không cần sửa `sys.path`."""
    script_path = COURSE_PROJECT_DIR / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(
        f"_obs_script_{script_path.stem}", script_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class V7GitHygieneVerifier:
    """
    Bộ kiểm định vệ sinh kho lưu trữ Git (`V7` / `P2-04`):
    1. Xác minh `.gitignore` chặn đầy đủ các đường dẫn dữ liệu/trọng số/build/cache cấm (gồm cả tên Unicode).
    2. Quét toàn bộ cây tệp đang bị Git theo dõi (`git ls-files -z`) trong phạm vi `course_project/`,
       `.venv`, `.env`, và `.dvc/config.local` (loại trừ `.gitkeep` và `.env.example`), bảo đảm 0 tệp vi phạm đang tồn tại trên cây tracked.
    3. Bắt buộc đọc thành công commit gốc `base_rev` (mặc định commit gốc trên `main` `3c10678` hoặc
       biến môi trường `V7_BASE_REV`; hỗ trợ tự `git fetch` nếu clone nông trên CI;
       ném `AssertionError` ngay nếu không truy xuất được lịch sử thay vì bỏ qua âm thầm).
    4. Quét cả dải lịch sử `base_rev..HEAD` lẫn staged index (`git diff --cached`) với `--no-renames -z`
       (phân tách bằng byte NUL `\x00`) để phát hiện chính xác mọi tệp cấm (bao gồm `BTL02/`) kể cả tên
       tiếng Việt/Unicode hoặc khoảng trắng mà không bị Git bọc ngoặc kép hay escape bát phân.
    """

    DEFAULT_BASE_REV: str = "3c10678"

    PROBE_PATHS: Sequence[str] = (
        "course_project/outputs/web_cache/review.parquet",
        "course_project/review.parquet",
        "course_project/trạm.parquet",
        "course_project/data/raw/review.csv",
        "course_project/data/raw/trạm.csv",
        "course_project/web/dist/review.js",
        "course_project/web/node_modules/pkg/index.js",
        "course_project/model_tmp.onnx",
        "course_project/model_tmp.pt",
        "course_project/src/__pycache__/leak.pyc",
        "course_project/outputs/extracted_backup_2026/leak.txt",
        "course_project/output_train.log",
        "course_project/outputs/checkpoints/global/scaler.joblib",
        "course_project/.env",
        "course_project/.env.local",
        "course_project/.dvc/config.local",
        "course_project/model_v3/leak.txt",
    )

    PROHIBITED_SUFFIXES: Sequence[str] = (".pt", ".pth", ".onnx", ".parquet", ".pyc")

    PROHIBITED_PREFIXES: Sequence[str] = (
        "course_project/data/raw/",
        "course_project/data/preprocess/",
        "course_project/outputs/checkpoints/",
        "course_project/outputs/onnx/",
        "course_project/outputs/web_cache/",
        "course_project/outputs/extracted_backup_",
        "course_project/model_v3/",
        "course_project/output_train.log",
        "course_project/.dvc/config.local",
        ".dvc/config.local",
        "course_project/web/dist/",
        "course_project/web/node_modules/",
        "course_project/.venv",
        "course_project/BTL02/",
        ".venv",
        "BTL02/",
    )

    TRACKED_TREE_SCOPE_PREFIXES: Sequence[str] = (
        "course_project/",
        ".venv",
        ".env",
        ".dvc/config.local",
    )

    @classmethod
    def is_prohibited_path(cls, rel_path: str) -> bool:
        """
        Kiểm tra một đường dẫn tương đối Git (đã tách theo NUL `-z`, không ngoặc kép)
        có thuộc danh mục tệp cấm của V7 hay không (so khớp không phân biệt hoa thường).
        Các tệp giữ khung thư mục `.gitkeep` bên trong `course_project/` và `.env.example`
        được cho phép.
        """
        if not rel_path:
            return False
        norm = rel_path.replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        if not norm:
            return False
        norm_lower = norm.lower()
        if norm_lower.startswith("course_project/") and norm_lower.endswith("/.gitkeep"):
            return False
        basename_lower = norm_lower.rsplit("/", 1)[-1]
        if basename_lower == ".env" or (
            basename_lower.startswith(".env.") and basename_lower != ".env.example"
        ):
            return True
        if norm_lower.endswith(tuple(s.lower() for s in cls.PROHIBITED_SUFFIXES)):
            return True
        return any(
            norm_lower.startswith(prefix.lower()) for prefix in cls.PROHIBITED_PREFIXES
        )

    @staticmethod
    def _parse_nul_delimited_paths(raw_stdout: str) -> List[str]:
        """Tách danh sách đường dẫn phân cách bằng ký tự NUL (`\x00`) từ đầu ra `git ... -z`."""
        return [entry for entry in raw_stdout.split("\x00") if entry != ""]

    @staticmethod
    def _run_git(
        repo_root: Path,
        args: Sequence[str],
        stdin_text: Optional[str] = None,
    ) -> subprocess.CompletedProcess[str]:
        """Chạy lệnh `git` với mã hóa UTF-8 xác định trên mọi hệ điều hành."""
        return subprocess.run(
            ["git", *args],
            cwd=repo_root,
            input=stdin_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="surrogateescape",
            check=False,
        )

    @classmethod
    def verify_gitignore_probes(cls, repo_root: Path) -> None:
        """Xác minh `git check-ignore --no-index -z --stdin` chặn đủ toàn bộ đường dẫn kiểm toán."""
        stdin_payload = "\x00".join(cls.PROBE_PATHS) + "\x00"
        proc = cls._run_git(
            repo_root,
            ["check-ignore", "--no-index", "-z", "--stdin"],
            stdin_text=stdin_payload,
        )
        assert proc.returncode == 0, (
            f"git check-ignore thất bại (rc={proc.returncode}): "
            f"{proc.stderr.strip()}\n{proc.stdout.strip()}"
        )
        ignored_targets = {
            p.replace("\\", "/")
            for p in cls._parse_nul_delimited_paths(proc.stdout)
        }
        for path in cls.PROBE_PATHS:
            assert path in ignored_targets, (
                f"Đường dẫn cấm chưa được .gitignore chặn: {path}"
            )

    @classmethod
    def ensure_base_commit_available(
        cls,
        repo_root: Path,
        base_rev: str,
        run_git_fn: Optional[
            Callable[[Path, Sequence[str]], subprocess.CompletedProcess[str]]
        ] = None,
    ) -> None:
        """
        Đảm bảo `base_rev` tồn tại trong kho Git; nếu đang ở shallow clone trên CI và có `origin`,
        thử `git fetch` mở rộng lịch sử trước khi kết luận lỗi.
        """
        runner = run_git_fn or cls._run_git
        rev_proc = runner(repo_root, ["rev-parse", "--verify", f"{base_rev}^{{commit}}"])
        if rev_proc.returncode == 0:
            return

        shallow_file = repo_root / ".git" / "shallow"
        remote_proc = runner(repo_root, ["remote"])
        remotes = {ln.strip() for ln in remote_proc.stdout.splitlines() if ln.strip()}
        if shallow_file.exists() and "origin" in remotes:
            runner(repo_root, ["fetch", "--no-tags", "--depth=250", "origin"])
            rev_proc = runner(
                repo_root, ["rev-parse", "--verify", f"{base_rev}^{{commit}}"]
            )
            if rev_proc.returncode == 0:
                return

        raise AssertionError(
            f"Không thể xác thực commit gốc {base_rev!r} để kiểm toán V7 "
            f"(rc={rev_proc.returncode}): {rev_proc.stderr.strip()}"
        )

    @classmethod
    def verify_tracked_tree_clean(
        cls,
        repo_root: Path,
        run_git_fn: Optional[
            Callable[[Path, Sequence[str]], subprocess.CompletedProcess[str]]
        ] = None,
        scope_prefixes: Optional[Sequence[str]] = None,
    ) -> None:
        """
        Quét toàn bộ cây tệp đang bị Git theo dõi bằng `git ls-files -z` và khẳng định
        không còn tệp vi phạm V7 nào trong phạm vi kiểm toán (`course_project/`, `.venv`, `.env`, `.dvc/config.local`),
        loại trừ các tệp giữ khung thư mục `.gitkeep` và `.env.example`.

        Lưu ý: Các thư mục bài tập khác cùng monorepo như `BTL02/` hoặc `Tuan02/` đã tồn tại
        sẵn ở gốc `group/main` nên không bị báo giả tại bước quét cây hiện tại, trong khi
        `verify_no_prohibited_additions` vẫn chặn nghiêm ngặt mọi hành vi thêm mới vào `BTL02/`.
        """
        runner = run_git_fn or cls._run_git
        ls_proc = runner(repo_root, ["ls-files", "-z"])
        assert ls_proc.returncode == 0, (
            f"git ls-files thất bại (rc={ls_proc.returncode}): "
            f"{ls_proc.stderr.strip()}"
        )
        tracked_paths = cls._parse_nul_delimited_paths(ls_proc.stdout)
        effective_scopes = tuple(
            s.lower()
            for s in (
                cls.TRACKED_TREE_SCOPE_PREFIXES
                if scope_prefixes is None
                else scope_prefixes
            )
        )

        prohibited: List[str] = []
        for raw_path in tracked_paths:
            norm = raw_path.replace("\\", "/")
            while norm.startswith("./"):
                norm = norm[2:]
            if not norm:
                continue
            norm_lower = norm.lower()
            if norm_lower == ".gitkeep" or norm_lower.endswith("/.gitkeep"):
                continue
            if effective_scopes and not any(
                norm_lower.startswith(prefix) for prefix in effective_scopes
            ):
                continue
            if cls.is_prohibited_path(norm):
                prohibited.append(norm)

        prohibited_sorted = sorted(set(prohibited))
        assert prohibited_sorted == [], (
            f"Phát hiện tệp cấm đang tồn tại trong cây tracked (git ls-files): "
            f"{prohibited_sorted}"
        )

    @classmethod
    def verify_no_prohibited_additions(
        cls,
        repo_root: Path,
        base_rev: Optional[str] = None,
        run_git_fn: Optional[
            Callable[[Path, Sequence[str]], subprocess.CompletedProcess[str]]
        ] = None,
    ) -> None:
        """
        Kiểm tra nghiêm ngặt cả dải lịch sử `base_rev..HEAD` lẫn staged index (`--cached`)
        bằng `--no-renames -z`, tuyệt đối không bỏ qua khi lệnh `git` trả mã lỗi khác 0.
        Khi `base_rev` là `None`, tự lấy `os.environ.get("V7_BASE_REV")` hoặc `DEFAULT_BASE_REV`.
        """
        resolved_base_rev = (
            base_rev
            if base_rev is not None
            else (os.environ.get("V7_BASE_REV") or cls.DEFAULT_BASE_REV)
        )
        runner = run_git_fn or cls._run_git
        cls.ensure_base_commit_available(repo_root, resolved_base_rev, run_git_fn=runner)

        log_proc = runner(
            repo_root,
            [
                "log",
                "--no-renames",
                "-z",
                "--format=",
                "--diff-filter=A",
                "--name-only",
                f"{resolved_base_rev}..HEAD",
            ],
        )
        assert log_proc.returncode == 0, (
            f"git log thất bại trên dải {resolved_base_rev}..HEAD (rc={log_proc.returncode}): "
            f"{log_proc.stderr.strip()}"
        )

        staged_proc = runner(
            repo_root,
            [
                "diff",
                "--no-renames",
                "-z",
                "--cached",
                "--diff-filter=A",
                "--name-only",
            ],
        )
        assert staged_proc.returncode == 0, (
            f"git diff --cached thất bại (rc={staged_proc.returncode}): "
            f"{staged_proc.stderr.strip()}"
        )

        committed_paths = cls._parse_nul_delimited_paths(log_proc.stdout)
        staged_paths = cls._parse_nul_delimited_paths(staged_proc.stdout)

        committed_prohibited = sorted(
            {p for p in committed_paths if cls.is_prohibited_path(p)}
        )
        staged_prohibited = sorted(
            {p for p in staged_paths if cls.is_prohibited_path(p)}
        )

        assert committed_prohibited == [] and staged_prohibited == [], (
            f"Phát hiện tệp cấm bị thêm/force-add (committed={committed_prohibited}, "
            f"staged={staged_prohibited})"
        )


def test_p2_03_deploy_health_rejects_http_200_degraded_and_accepts_healthy_onnx() -> None:
    """
    `DeployReadinessValidator.validate_health_payload` và CLI `deploy_checks.py` phải:
    - Chấp nhận payload HTTP 200 ONNX đầy đủ (68 models, manifest_verified=True, live_inference=True).
    - Từ chối HTTP 200 suy giảm (Cấp 0 `tier_0_zero_mount`, manifest_verified=False,
      live_inference=False, sai `servable_models_count`, hoặc sai `engine="pytorch"`).
    - Xuất thông báo tiếng Việt UTF-8 ổn định trên Windows ngay cả khi `PYTHONUTF8=0` / `cp1252`.
    """
    mod = _load_script_module("deploy_checks.py")
    validator = mod.DeployReadinessValidator
    err_cls = mod.DeployCheckError

    healthy_payload = {
        "status": "ok",
        "engine": "onnx",
        "tier": "tier_1_onnx_runtime",
        "manifest_verified": True,
        "capabilities": {
            "map_replay": True,
            "live_inference": True,
            "observed_gt_kpi": True,
            "xai_archived_summary": True,
            "xai_interactive_matrix": True,
            "arena_metrics": True,
            "csv_audit": True,
            "csv_sample_available": True,
        },
        "servable_models_count": 68,
        "available_models_count": 68,
        "informer_release_blocked": False,
        "selected_informer_adapter": "FixedIndexProbSparse",
        "rss_mib": 141.9,
    }
    res = validator.validate_health_payload(healthy_payload, expected_servable_count=68)
    assert res["manifest_verified"] is True
    assert res["live_inference"] is True
    assert res["servable_models_count"] == 68

    degraded_tier0 = dict(healthy_payload)
    degraded_tier0["tier"] = "tier_0_zero_mount"
    degraded_tier0["manifest_verified"] = False
    degraded_tier0["servable_models_count"] = 0
    degraded_tier0["available_models_count"] = 0
    degraded_tier0["capabilities"] = dict(
        healthy_payload["capabilities"], live_inference=False
    )
    with pytest.raises(err_cls, match="suy giảm dù HTTP 200"):
        validator.validate_health_payload(degraded_tier0, expected_servable_count=68)

    wrong_count = dict(
        healthy_payload, servable_models_count=51, available_models_count=51
    )
    with pytest.raises(err_cls, match="servable_models_count=51"):
        validator.validate_health_payload(wrong_count, expected_servable_count=68)

    wrong_engine = dict(
        healthy_payload, engine="pytorch", tier="tier_2_pytorch_fallback"
    )
    with pytest.raises(err_cls, match="engine='pytorch'"):
        validator.validate_health_payload(wrong_engine, expected_servable_count=68)

    cli_cmd = [
        sys.executable,
        str(COURSE_PROJECT_DIR / "scripts" / "deploy_checks.py"),
        "check-health",
        "--json-stdin",
        "--expected-count",
        "68",
    ]
    legacy_win_env = dict(os.environ)
    legacy_win_env["PYTHONUTF8"] = "0"
    legacy_win_env.pop("PYTHONIOENCODING", None)

    for run_env in (None, legacy_win_env):
        proc = subprocess.run(
            cli_cmd,
            input=json.dumps(degraded_tier0),
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=run_env,
            check=False,
        )
        assert proc.returncode == 1
        assert "suy giảm dù HTTP 200" in proc.stderr


def test_p2_03_deploy_dns_check_requires_exact_expected_vps_ip() -> None:
    """Cổng DNS trước Certbot phải đối chiếu đúng IPv4 VPS, từ chối IP lạ hoặc rỗng."""
    mod = _load_script_module("deploy_checks.py")
    validator = mod.DeployReadinessValidator
    err_cls = mod.DeployCheckError

    assert (
        validator.extract_ipv4_from_ssh_host("azureuser@20.48.29.172")
        == "20.48.29.172"
    )
    assert validator.extract_ipv4_from_ssh_host("azureuser@vps.example.com") is None

    getent_ok = "20.48.29.172    STREAM pm25.joiboi.app\n20.48.29.172    DGRAM\n"
    parsed_ok = validator.parse_getent_ipv4_lines(getent_ok)
    assert (
        validator.validate_dns_ips("pm25.joiboi.app", parsed_ok, "20.48.29.172")
        == "20.48.29.172"
    )

    with pytest.raises(err_cls, match="không khớp IP VPS kỳ vọng"):
        validator.validate_dns_ips("pm25.joiboi.app", ["1.2.3.4"], "20.48.29.172")

    with pytest.raises(err_cls, match="không khớp IP VPS kỳ vọng"):
        validator.validate_dns_ips(
            "pm25.joiboi.app", ["20.48.29.172", "9.9.9.9"], "20.48.29.172"
        )

    with pytest.raises(err_cls, match="không phân giải được"):
        validator.validate_dns_ips("pm25.joiboi.app", [], "20.48.29.172")

    legacy_win_env = dict(os.environ)
    legacy_win_env["PYTHONUTF8"] = "0"
    legacy_win_env.pop("PYTHONIOENCODING", None)

    for run_env in (None, legacy_win_env):
        proc_bad = subprocess.run(
            [
                sys.executable,
                str(COURSE_PROJECT_DIR / "scripts" / "deploy_checks.py"),
                "check-dns",
                "--domain",
                "pm25.joiboi.app",
                "--expected-ip",
                "20.48.29.172",
                "--resolved-stdin",
            ],
            input="198.51.100.7    STREAM pm25.joiboi.app\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=run_env,
            check=False,
        )
        assert proc_bad.returncode == 1
        assert "không khớp IP VPS kỳ vọng" in proc_bad.stderr


def test_p2_02_v6_benchmark_fails_when_worker_rss_or_host_swap_missing() -> None:
    """
    `V6RuntimeBenchmarkSuite._summarize_and_validate_report` phải thất bại rõ ràng
    khi thiếu `nginx_workers_rss_mib` hoặc `host_swap_used_mib` dù hai peak backend `<= 240 MiB`,
    và phải xuất đủ `git_revision`, `run_config`, `nginx_worker_rss_peaks_mib` khi đầy đủ.
    """
    mod = _load_script_module("benchmark_runtime.py")
    cfg = mod.BenchmarkConfig(base_url="https://pm25.joiboi.app")

    def _make_suite(samples: List[object]):
        suite = mod.V6RuntimeBenchmarkSuite(cfg)
        suite.samples = list(samples)
        suite.all_latencies_ms = [120.0, 250.0, 330.0]
        suite.phase_results = [
            mod.BenchmarkPhaseResult(
                phase_name="phase_4b_concurrent_slow_chunked_uploads",
                passed=True,
                summary="ok",
                details={"http_200_count": 3, "http_429_count": 0},
            ),
            mod.BenchmarkPhaseResult(
                phase_name="phase_5_six_client_mixed_burst",
                passed=True,
                summary="ok",
                details={"http_200_count": 5, "http_429_count": 1, "http_502_503_count": 0},
            ),
        ]
        return suite

    good_snap = mod.LinuxMetricsSample(
        label="final",
        timestamp_utc="2026-11-25T09:00:00Z",
        process_vm_hwm_mib=214.0,
        cgroup_memory_peak_mib=220.4,
        cgroup_swap_peak_mib=28.5,
        nginx_total_rss_mib=26.6,
        nginx_workers_rss_mib=[10.2, 10.4],
        nginx_worker_pid_rss_mib={"1001": 10.2, "1002": 10.4},
        host_mem_available_mib=415.0,
        host_swap_used_mib=168.0,
    )
    report = _make_suite([good_snap])._summarize_and_validate_report(
        direct_health={"engine": "onnx", "manifest_verified": True},
        direct_forecast_ms=210.0,
        final_snap=good_snap,
    )
    assert report["telemetry_checks_passed"] is True
    assert report["nginx_max_worker_rss_mib"] == 10.4
    assert report["nginx_worker_rss_peaks_mib"] == {"1001": 10.2, "1002": 10.4}
    assert report["host_max_swap_used_mib"] == 168.0
    assert report["git_revision"] != ""
    assert report["run_config"]["concurrent_chunked_clients"] == 3

    missing_worker = mod.LinuxMetricsSample(
        label="final",
        timestamp_utc="2026-11-25T09:00:00Z",
        process_vm_hwm_mib=210.0,
        cgroup_memory_peak_mib=218.0,
        nginx_total_rss_mib=26.6,
        nginx_workers_rss_mib=[],
        host_mem_available_mib=415.0,
        host_swap_used_mib=168.0,
    )
    with pytest.raises(mod.BenchmarkFailureError, match="nginx_workers_rss_mib"):
        _make_suite([missing_worker])._summarize_and_validate_report(
            direct_health={"engine": "onnx", "manifest_verified": True},
            direct_forecast_ms=210.0,
            final_snap=missing_worker,
        )

    missing_swap = mod.LinuxMetricsSample(
        label="final",
        timestamp_utc="2026-11-25T09:00:00Z",
        process_vm_hwm_mib=210.0,
        cgroup_memory_peak_mib=218.0,
        nginx_total_rss_mib=26.6,
        nginx_workers_rss_mib=[10.2],
        nginx_worker_pid_rss_mib={"1001": 10.2},
        host_mem_available_mib=415.0,
        host_swap_used_mib=None,
    )
    with pytest.raises(mod.BenchmarkFailureError, match="host_swap_used_mib"):
        _make_suite([missing_swap])._summarize_and_validate_report(
            direct_health={"engine": "onnx", "manifest_verified": True},
            direct_forecast_ms=210.0,
            final_snap=missing_swap,
        )


def test_p2_04_v7_gitignore_and_no_force_added_prohibited_files() -> None:
    """
    Kiểm tra quy tắc V7 trên kho lưu trữ thật:
    1. `git check-ignore --no-index -z --stdin` chặn đủ toàn bộ 16 đường dẫn kiểm toán
       (ASCII + tiếng Việt + `.pyc` + `outputs/checkpoints/` + `extracted_backup_*` +
       `output_train.log` + `.env`/`.env.local` + `.dvc/config.local`).
    2. Toàn bộ cây đang theo dõi (`git ls-files -z`) trong `course_project/`, `.venv`, `.env*`,
       `.dvc/config.local` sạch tuyệt đối (loại trừ `.gitkeep` và `.env.example`).
    3. Lịch sử thêm tệp (`--no-renames -z --diff-filter=A`) trên `base_rev..HEAD`
       (mặc định `3c10678`, hỗ trợ ghi đè qua `V7_BASE_REV`) và staged index (`--cached`)
       đọc thành công và không chứa bất kỳ tệp cấm nào (kể cả `BTL02/`).
    """
    base_rev = os.environ.get("V7_BASE_REV") or V7GitHygieneVerifier.DEFAULT_BASE_REV
    V7GitHygieneVerifier.verify_gitignore_probes(REPO_ROOT)
    V7GitHygieneVerifier.verify_tracked_tree_clean(REPO_ROOT)
    V7GitHygieneVerifier.verify_no_prohibited_additions(REPO_ROOT, base_rev=base_rev)


def test_p2_04_v7_tracked_tree_clean_rejects_prohibited_and_allows_gitkeep(
    tmp_path: Path,
) -> None:
    """
    Kiểm thử cô lập `verify_tracked_tree_clean` trên kho Git tạm (`tmp_path`):
    1. Chấp nhận `.gitkeep` trong `course_project/data/preprocess/`, `course_project/outputs/checkpoints/`,
       tệp mẫu `course_project/.env.example` / `.env.example`, và không báo giả các thư mục bài tập
       khác ở gốc monorepo (`BTL02/`, `Tuan02/`).
    2. Phát hiện và FAIL ngay nếu cây tracked chứa `.pyc`, `outputs/checkpoints/*`,
       `outputs/extracted_backup_*`, `output_train.log`, `data/raw/trạm.csv`, `.env`,
       `.env.local`, `.dvc/config.local`, hoặc `.venv/`.
    3. Phát hiện và FAIL ngay nếu `git ls-files` trả mã lỗi khác 0.
    4. `verify_no_prohibited_additions` vẫn chặn tuyệt đối mọi hành vi thêm mới vào `BTL02/`.
    """
    tmp_repo = tmp_path / "tracked_tree_repo"
    (tmp_repo / "course_project" / "data" / "preprocess").mkdir(parents=True)
    (tmp_repo / "course_project" / "outputs" / "checkpoints").mkdir(parents=True)
    (tmp_repo / "BTL02").mkdir(parents=True)
    (tmp_repo / "Tuan02" / "Lab02" / "models").mkdir(parents=True)

    (tmp_repo / "course_project" / "data" / "preprocess" / ".gitkeep").write_text(
        "", encoding="utf-8"
    )
    (tmp_repo / "course_project" / "outputs" / "checkpoints" / ".gitkeep").write_text(
        "", encoding="utf-8"
    )
    (tmp_repo / "course_project" / ".env.example").write_text(
        "DAGSHUB_OWNER=example\n", encoding="utf-8"
    )
    (tmp_repo / ".env.example").write_text("SAMPLE=1\n", encoding="utf-8")
    (tmp_repo / "BTL02" / "README.md").write_text("# Other coursework\n", encoding="utf-8")
    (tmp_repo / "Tuan02" / "Lab02" / "models" / "mlp_model.pth").write_bytes(b"lab2")

    def _git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=tmp_repo,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )

    _git("init")
    _git("config", "user.email", "ci-verify@example.com")
    _git("config", "user.name", "CI Verifier")
    _git("add", "-A")
    _git("commit", "-m", "chore: monorepo baseline with gitkeep, .env.example and sibling labs")
    base_sha = _git("rev-parse", "HEAD").stdout.strip()

    # Baseline có .gitkeep, .env.example và thư mục bài tập anh em ở gốc monorepo -> PHẢI PASS
    V7GitHygieneVerifier.verify_tracked_tree_clean(tmp_repo)
    assert V7GitHygieneVerifier.is_prohibited_path("course_project/.env.example") is False
    assert V7GitHygieneVerifier.is_prohibited_path(".env.example") is False
    assert (
        V7GitHygieneVerifier.is_prohibited_path("course_project/outputs/checkpoints/.gitkeep")
        is False
    )

    # Giả lập `git ls-files` trả mã lỗi 128 -> PHẢI FAIL
    def _broken_ls_files(
        repo: Path, args: Sequence[str]
    ) -> subprocess.CompletedProcess[str]:
        if args and args[0] == "ls-files":
            return subprocess.CompletedProcess(
                args=["git", *args], returncode=128, stdout="", stderr="fatal: not a git repo"
            )
        return V7GitHygieneVerifier._run_git(repo, args)

    with pytest.raises(AssertionError, match="git ls-files thất bại"):
        V7GitHygieneVerifier.verify_tracked_tree_clean(
            tmp_repo, run_git_fn=_broken_ls_files
        )

    # Kiểm tra từng loại tệp cấm mới trong cây tracked (bao gồm red line checkpoints, .env*, .dvc/config.local)
    prohibited_cases = [
        ("course_project/src/__pycache__/leak.pyc", b"\x00\x01pyc"),
        ("course_project/outputs/checkpoints/global/scaler.joblib", b"joblib-scaler"),
        ("course_project/outputs/extracted_backup_2026/metadata.txt", b"backup-meta\n"),
        ("course_project/output_train.log", b"epoch 1 loss 0.5\n"),
        ("course_project/data/raw/trạm.csv", "PM2.5\n50\n".encode("utf-8")),
        ("course_project/.env", b"DAGSHUB_TOKEN=secret\n"),
        ("course_project/.env.local", b"DAGSHUB_TOKEN=secret\n"),
        (".env", b"ROOT_SECRET=1\n"),
        (".env.production", b"PROD_SECRET=1\n"),
        ("course_project/.dvc/config.local", b"[remote \"dagshub\"]\naccess_key_id = tok\n"),
        (".dvc/config.local", b"[remote \"dagshub\"]\naccess_key_id = tok\n"),
        (".venv/pyvenv.cfg", b"home = /usr/bin\n"),
    ]
    for rel_path, payload in prohibited_cases:
        _git("reset", "--hard", base_sha)
        target = tmp_repo / Path(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        _git("add", "-f", rel_path)
        with pytest.raises(AssertionError, match="cây tracked") as exc_tracked:
            V7GitHygieneVerifier.verify_tracked_tree_clean(tmp_repo)
        assert rel_path in str(exc_tracked.value)
        with pytest.raises(AssertionError) as exc_staged:
            V7GitHygieneVerifier.verify_no_prohibited_additions(tmp_repo, base_rev=base_sha)
        assert rel_path in str(exc_staged.value)

    # Kiểm tra thêm tệp mới vào BTL02/ vẫn bị `verify_no_prohibited_additions` chặn
    _git("reset", "--hard", base_sha)
    (tmp_repo / "BTL02" / "new_leak.py").write_text("x = 1\n", encoding="utf-8")
    _git("add", "BTL02/new_leak.py")
    with pytest.raises(AssertionError) as exc_btl02:
        V7GitHygieneVerifier.verify_no_prohibited_additions(tmp_repo, base_rev=base_sha)
    assert "BTL02/new_leak.py" in str(exc_btl02.value)


def test_p2_04_v7_guard_fails_on_missing_base_and_force_added_or_staged_files(
    tmp_path: Path,
) -> None:
    """
    Kiểm thử âm tính độc lập trong kho Git tạm (`tmp_path`) theo đúng điều kiện Codex P2-04:
    1. Khi `base_rev` không tồn tại, guard PHẢI FAIL thay vì PASS.
    2. Khi `git log` trả mã lỗi 128, guard PHẢI FAIL thay vì PASS.
    3. Khi tệp cấm ASCII (`course_project/review.parquet`) bị `git add -f` ở staged index
       hoặc sau khi `git commit`, guard PHẢI FAIL ở cả hai trạng thái.
    4. Khi tệp cấm tên tiếng Việt (`course_project/data/raw/trạm.csv`) bị `git add -f` ở
       staged index hoặc sau khi `git commit`, guard đọc NUL (`-z`) PHẢI FAIL ở cả hai trạng thái.
    """
    tmp_repo = tmp_path / "isolated_repo"
    (tmp_repo / "course_project" / "data" / "raw").mkdir(parents=True)
    shutil.copy2(
        COURSE_PROJECT_DIR / ".gitignore",
        tmp_repo / "course_project" / ".gitignore",
    )
    (tmp_repo / "course_project" / "README.md").write_text(
        "# Clean baseline\n", encoding="utf-8"
    )

    def _git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=tmp_repo,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )

    _git("init")
    _git("config", "user.email", "ci-verify@example.com")
    _git("config", "user.name", "CI Verifier")
    _git("add", "course_project/.gitignore", "course_project/README.md")
    _git("commit", "-m", "chore: initial baseline")
    base_sha = _git("rev-parse", "HEAD").stdout.strip()

    # Kho tạm sạch đạt cả probe .gitignore lẫn kiểm tra lịch sử/index
    V7GitHygieneVerifier.verify_gitignore_probes(tmp_repo)
    V7GitHygieneVerifier.verify_no_prohibited_additions(tmp_repo, base_rev=base_sha)

    # Ca 1: Commit base không tồn tại (shallow clone thiếu base) -> PHẢI FAIL
    with pytest.raises(AssertionError, match="Không thể xác thực commit gốc"):
        V7GitHygieneVerifier.verify_no_prohibited_additions(
            tmp_repo, base_rev="deadbeef1234567890deadbeef1234567890dead"
        )

    # Ca 2: Mô phỏng trực tiếp `git log` trả mã lỗi 128 dù rev-parse qua -> PHẢI FAIL
    def _fake_broken_git_log(
        repo: Path, args: Sequence[str]
    ) -> subprocess.CompletedProcess[str]:
        if args and args[0] == "log":
            return subprocess.CompletedProcess(
                args=["git", *args],
                returncode=128,
                stdout="",
                stderr="fatal: Invalid revision range",
            )
        return V7GitHygieneVerifier._run_git(repo, args)

    with pytest.raises(AssertionError, match="git log thất bại"):
        V7GitHygieneVerifier.verify_no_prohibited_additions(
            tmp_repo, base_rev=base_sha, run_git_fn=_fake_broken_git_log
        )

    # Ca 3a: Force-add tệp cấm ASCII vào staged index (chưa commit) -> PHẢI FAIL ở staged
    prohibited_parquet = tmp_repo / "course_project" / "review.parquet"
    prohibited_parquet.write_bytes(b"PAR1fake")
    _git("add", "-f", "course_project/review.parquet")
    with pytest.raises(AssertionError) as exc_ascii_staged:
        V7GitHygieneVerifier.verify_no_prohibited_additions(tmp_repo, base_rev=base_sha)
    assert "staged=['course_project/review.parquet']" in str(exc_ascii_staged.value)

    # Ca 3b: Commit tệp cấm ASCII -> PHẢI FAIL ở committed
    _git("commit", "-m", "bad: force add ascii parquet")
    with pytest.raises(AssertionError) as exc_ascii_committed:
        V7GitHygieneVerifier.verify_no_prohibited_additions(tmp_repo, base_rev=base_sha)
    assert "committed=['course_project/review.parquet']" in str(
        exc_ascii_committed.value
    )

    # Reset kho tạm về base_sha sạch để kiểm tra độc lập ca tên tệp tiếng Việt `trạm.csv`
    _git("reset", "--hard", base_sha)
    V7GitHygieneVerifier.verify_no_prohibited_additions(tmp_repo, base_rev=base_sha)

    # Ca 4a: Force-add `course_project/data/raw/trạm.csv` vào staged index -> PHẢI FAIL ở staged
    unicode_csv = tmp_repo / "course_project" / "data" / "raw" / "trạm.csv"
    unicode_csv.write_text("year,month,day,hour,PM2.5\n2017,1,1,0,88.0\n", encoding="utf-8")
    _git("add", "-f", "course_project/data/raw/trạm.csv")
    with pytest.raises(AssertionError) as exc_vn_staged:
        V7GitHygieneVerifier.verify_no_prohibited_additions(tmp_repo, base_rev=base_sha)
    assert "staged=['course_project/data/raw/trạm.csv']" in str(exc_vn_staged.value)
    assert "committed=[]" in str(exc_vn_staged.value)

    # Ca 4b: Commit `course_project/data/raw/trạm.csv` -> PHẢI FAIL ở committed
    _git("commit", "-m", "bad: force add vietnamese raw csv")
    with pytest.raises(AssertionError) as exc_vn_committed:
        V7GitHygieneVerifier.verify_no_prohibited_additions(tmp_repo, base_rev=base_sha)
    assert "committed=['course_project/data/raw/trạm.csv']" in str(
        exc_vn_committed.value
    )
    assert "staged=[]" in str(exc_vn_committed.value)

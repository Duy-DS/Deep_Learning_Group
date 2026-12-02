"""Bộ điều phối đồng bộ một lệnh (One-Command Publisher) cho DagsHub + DVC + MLflow.

Tự động hóa trọn vẹn quy trình sau khi gộp mô hình mới từ nhánh đồng đội:
1. `dvc commit -f`: Khóa phiên bản dữ liệu và trọng số mới vào `dvc.lock`.
2. `dvc push`: Đẩy chỉ những tệp mới/thay đổi lên DagsHub S3 Storage.
3. `ExperimentSyncer.sync_all()`: Đẩy các thực nghiệm và Model Registry thay đổi lên DagsHub MLflow.
4. `ChampionPromoter.promote_all()`: So sánh MSE và tự động thăng hạng `champion` nếu tốt hơn.
5. Git push bị tắt mặc định; chỉ đẩy nhánh không phải `main` khi được bật tường minh.
"""

from __future__ import annotations

import base64
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.mlops.config import MLOpsConfig
from src.mlops.dvc_setup import resolve_dvc_executable
from src.mlops.promoter import ChampionPromoter
from src.mlops.sync_experiments import ExperimentSyncer
from src.mlops.tracker import DagsHubMLflowTracker


class DagsHubPipelinePublisher:
    """Lớp điều phối toàn trình đồng bộ DVC, MLflow, Champion Gate và DagsHub Git."""

    def __init__(
        self,
        config: MLOpsConfig,
        project_root: Path | str = ".",
        output_dir: Path | str = "outputs",
    ) -> None:
        """Khởi tạo bộ điều phối đồng bộ toàn trình.

        Tham số:
            config: Đối tượng `MLOpsConfig` đã nạp từ YAML và `.env`.
            project_root: Thư mục gốc của `course_project`.
            output_dir: Thư mục chứa đầu ra (`outputs`).
        """
        self.config = config
        self.project_root = Path(project_root).resolve()
        out_path = Path(output_dir)
        self.output_dir = (
            out_path if out_path.is_absolute() else (self.project_root / out_path)
        ).resolve()

    def _find_git_root(self) -> Path:
        """Xác định thư mục gốc chứa `.git` (hỗ trợ cả monorepo lẫn repo độc lập)."""
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=self.project_root,
                capture_output=True,
                text=True,
                check=True,
            )
            return Path(proc.stdout.strip()).resolve()
        except Exception:
            return self.project_root

    def _detect_current_branch(self, git_root: Path) -> str:
        """Lấy tên nhánh Git hiện tại (fallback về `main`)."""
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=git_root,
                capture_output=True,
                text=True,
                check=True,
            )
            name = proc.stdout.strip()
            return name if name and name != "HEAD" else "main"
        except Exception:
            return "main"

    def _sync_course_project_tree_to_dagshub(
        self,
        branch: str,
        also_update_main: bool = False,
    ) -> Dict[str, Any]:
        """Đẩy riêng cây thư mục sạch `course_project/` lên kho Git DagsHub bằng Basic Auth header."""
        owner = self.config.dagshub_owner.strip()
        repo = self.config.dagshub_repo.strip()
        token = self.config.dagshub_token.strip()
        if not (owner and repo and token):
            raise ValueError(
                "Thiếu DAGSHUB_OWNER, DAGSHUB_REPO hoặc DAGSHUB_USER_TOKEN trong `.env`."
            )

        normalized_branch = branch.strip().removeprefix("refs/heads/").lower()
        if also_update_main or not normalized_branch or normalized_branch == "main":
            raise ValueError("Từ chối push Git lên nhánh main; chỉ cho phép nhánh feature tường minh.")

        git_root = self._find_git_root()
        dagshub_git_url = f"https://dagshub.com/{owner}/{repo}.git"
        basic = base64.b64encode(
            f"{self.config.auth_username}:{token}".encode("utf-8")
        ).decode("ascii")
        auth_header = f"AUTHORIZATION: Basic {basic}"
        git_env = dict(os.environ)
        git_env["GIT_TERMINAL_PROMPT"] = "0"

        def _run_auth_git(args: List[str], check: bool = True) -> subprocess.CompletedProcess:
            proc = subprocess.run(
                ["git", "-c", f"http.extraHeader={auth_header}", *args],
                cwd=git_root,
                env=git_env,
                capture_output=True,
                text=True,
                check=False,
            )
            if check and proc.returncode != 0:
                stderr_msg = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(
                    f"Lệnh Git DagsHub `git {' '.join(args[:2])}` thất bại (exit={proc.returncode}): {stderr_msg}"
                )
            return proc

        try:
            rel_prefix = self.project_root.relative_to(git_root).as_posix()
        except ValueError:
            rel_prefix = "."

        tree_ref = "HEAD^{tree}" if rel_prefix in {"", "."} else f"HEAD:{rel_prefix}"
        local_tree = subprocess.run(
            ["git", "rev-parse", tree_ref],
            cwd=git_root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        # Ưu tiên bám theo chính nhánh feature trên DagsHub (để push liên tiếp luôn fast-forward),
        # chỉ fallback về `refs/heads/main` khi tạo nhánh lần đầu.
        parent_ref = f"refs/heads/{branch}"
        ls_parent = _run_auth_git(["ls-remote", dagshub_git_url, parent_ref], check=False)
        if ls_parent.returncode != 0 or not ls_parent.stdout.strip():
            parent_ref = "refs/heads/main"
            ls_parent = _run_auth_git(["ls-remote", dagshub_git_url, parent_ref], check=False)

        parent_args: List[str] = []
        target_sha = ""

        if ls_parent.returncode == 0 and ls_parent.stdout.strip():
            remote_parent_sha = ls_parent.stdout.strip().split()[0]
            _run_auth_git(["fetch", dagshub_git_url, parent_ref])
            remote_tree = subprocess.run(
                ["git", "rev-parse", "FETCH_HEAD^{tree}"],
                cwd=git_root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            if remote_tree == local_tree:
                target_sha = remote_parent_sha
            else:
                parent_args = ["-p", remote_parent_sha]

        if not target_sha:
            local_head_short = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=git_root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            msg = (
                f"[BPM25_T0602] sync(dagshub): cap nhat course_project "
                f"tu nhanh {branch} ({local_head_short})"
            )
            target_sha = subprocess.run(
                ["git", "commit-tree", local_tree, *parent_args, "-m", msg],
                cwd=git_root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()

        pushed_refs: List[str] = []
        _run_auth_git(["push", dagshub_git_url, f"{target_sha}:refs/heads/{branch}"])
        pushed_refs.append(f"refs/heads/{branch}")

        return {
            "dagshub_repo": f"https://dagshub.com/{owner}/{repo}",
            "mirror_commit": target_sha[:8],
            "pushed_refs": pushed_refs,
        }

    def run(
        self,
        branch: Optional[str] = None,
        dry_run: bool = False,
        skip_dvc: bool = False,
        skip_mlflow: bool = False,
        skip_promote: bool = False,
        skip_git: bool = False,
        force_sync: bool = False,
        force_promote: bool = False,
        enable_git_push: bool = False,
    ) -> Dict[str, Any]:
        """Thực thi chuỗi đồng bộ MLOps hoàn chỉnh (hoặc mô phỏng khi `dry_run=True`).

        Trả về:
            Dict tóm tắt kết quả từng bước (tuyệt đối không chứa token bí mật).
        """
        if dry_run:
            skip_dvc = False
            skip_mlflow = False
            skip_promote = False
            skip_git = False
        git_root = self._find_git_root()
        target_branch = branch or self._detect_current_branch(git_root)
        dvc_bin = resolve_dvc_executable()

        report: Dict[str, Any] = {
            "dry_run": dry_run,
            "branch": target_branch,
            "dagshub_repo": (
                f"https://dagshub.com/{self.config.dagshub_owner}/{self.config.dagshub_repo}"
                if self.config.dagshub_owner and self.config.dagshub_repo
                else ""
            ),
            "steps": {},
        }

        if not skip_dvc:
            if dry_run:
                report["steps"]["dvc_commit"] = f"[DRY-RUN] {dvc_bin} commit -f"
                report["steps"]["dvc_push"] = f"[DRY-RUN] {dvc_bin} push"
            else:
                subprocess.run([dvc_bin, "commit", "-f"], cwd=self.project_root, check=True)
                report["steps"]["dvc_commit"] = "ok"
                subprocess.run([dvc_bin, "push"], cwd=self.project_root, check=True)
                report["steps"]["dvc_push"] = "ok"

        tracker = DagsHubMLflowTracker(config=self.config, project_root=self.project_root)

        if not skip_mlflow:
            if dry_run:
                report["steps"]["mlflow_sync"] = (
                    f"[DRY-RUN] sync_experiments -> {self.config.resolved_remote_tracking_uri or self.config.local_tracking_uri}"
                )
            else:
                syncer = ExperimentSyncer(
                    tracker=tracker,
                    project_root=self.project_root,
                    output_dir=self.output_dir,
                )
                report["steps"]["mlflow_sync"] = syncer.sync_all(
                    force=force_sync,
                    summary_out=self.output_dir / "reports" / "mlops_sync_summary.json",
                )

        if not skip_promote:
            if dry_run:
                report["steps"]["promote_champion"] = (
                    "[DRY-RUN] ChampionPromoter.promote_all() -> outputs/reports/champion_registry.json"
                )
            else:
                promoter = ChampionPromoter(
                    tracker=tracker,
                    project_root=self.project_root,
                    output_dir=self.output_dir,
                )
                report["steps"]["promote_champion"] = promoter.promote_all(
                    force=force_promote
                )

        if enable_git_push and not skip_git:
            if dry_run:
                report["steps"]["dagshub_git_sync"] = (
                    f"[DRY-RUN] mirror HEAD:course_project -> DagsHub branch {target_branch}; main unchanged"
                )
            else:
                report["steps"]["dagshub_git_sync"] = self._sync_course_project_tree_to_dagshub(
                    branch=target_branch,
                    also_update_main=False,
                )
        else:
            report["steps"]["dagshub_git_sync"] = (
                "skipped (explicit --enable-git-push required; dry-run, no Git command executed)"
                if dry_run
                else "skipped (explicit --enable-git-push required)"
            )

        return report

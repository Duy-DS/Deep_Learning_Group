"""Trình cấu hình DVC Remote trỏ tới kho DagsHub riêng một cách an toàn.

Tách biệt hoàn toàn cấu hình công khai (lưu tại `.dvc/config`, theo dõi bởi Git)
và thông tin xác thực bí mật (lưu tại `.dvc/config.local`, luôn bị gitignore).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List

from src.mlops.config import MLOpsConfig


class DagsHubDVCConfigurator:
    """Lớp sinh và thực thi chuỗi lệnh cấu hình DVC remote kết nối DagsHub."""

    def __init__(self, config: MLOpsConfig, project_root: Path | str = ".") -> None:
        """Khởi tạo trình cấu hình DVC cho thư mục dự án.

        Tham số:
            config: Cấu hình MLOps đã nạp từ YAML và `.env`.
            project_root: Đường dẫn gốc của `course_project` nơi chứa `.dvc/`.
        """
        self.config = config
        self.project_root = Path(project_root).resolve()

    def build_remote_commands(self, dvc_bin: str = "dvc") -> List[List[str]]:
        """Xây dựng danh sách lệnh cấu hình DVC remote cho giao thức S3 hoặc HTTPS.

        Toàn bộ token/mật khẩu bắt buộc gắn cờ `--local` để DVC ghi vào
        `.dvc/config.local` thay vì `.dvc/config`.

        Tham số:
            dvc_bin: Đường dẫn tới tệp thực thi `dvc`.

        Trả về:
            Danh sách các lệnh CLI dưới dạng `List[List[str]]`.

        Ngoại lệ:
            ValueError: Nếu thiếu `dagshub_owner` hoặc `dagshub_repo`.
        """
        owner = self.config.dagshub_owner.strip()
        repo = self.config.dagshub_repo.strip()
        if not owner or not repo:
            raise ValueError(
                "Thiếu DAGSHUB_OWNER hoặc DAGSHUB_REPO. Hãy điền vào tệp `.env` hoặc `configs/default.yaml`."
            )

        remote = self.config.dvc_remote_name
        token = self.config.dagshub_token.strip()
        commands: List[List[str]] = []

        if self.config.dvc_protocol == "s3":
            commands.append([dvc_bin, "remote", "add", "-f", "-d", remote, self.config.dvc_remote_url])
            commands.append(
                [dvc_bin, "remote", "modify", remote, "endpointurl", self.config.dvc_s3_endpoint_url]
            )
            if token:
                commands.append(
                    [dvc_bin, "remote", "modify", remote, "--local", "access_key_id", token]
                )
                commands.append(
                    [dvc_bin, "remote", "modify", remote, "--local", "secret_access_key", token]
                )
        else:
            commands.append([dvc_bin, "remote", "add", "-f", "-d", remote, self.config.dvc_remote_url])
            commands.append([dvc_bin, "remote", "modify", remote, "auth", "basic"])
            if token:
                commands.append(
                    [dvc_bin, "remote", "modify", remote, "--local", "user", owner]
                )
                commands.append(
                    [dvc_bin, "remote", "modify", remote, "--local", "password", token]
                )

        return commands

    def _mask_command(self, cmd: List[str]) -> str:
        """Ẩn giá trị token trước khi in nhật ký ra terminal."""
        token = self.config.dagshub_token.strip()
        masked = ["***" if (token and part == token) else part for part in cmd]
        return " ".join(masked)

    def apply(self, dry_run: bool = False, dvc_bin: str = "dvc") -> List[List[str]]:
        """Thực thi các lệnh cấu hình DVC remote trong thư mục `course_project`.

        Tham số:
            dry_run: Nếu True, chỉ in các lệnh đã ẩn bí mật mà không thay đổi `.dvc/`.
            dvc_bin: Đường dẫn tới tệp thực thi `dvc`.

        Trả về:
            Danh sách lệnh đã được sinh/thực thi.
        """
        commands = self.build_remote_commands(dvc_bin=dvc_bin)
        for cmd in commands:
            print(f"[DVC SETUP] {'(DRY-RUN) ' if dry_run else ''}{self._mask_command(cmd)}")
            if not dry_run:
                subprocess.run(cmd, cwd=self.project_root, check=True)
        return commands

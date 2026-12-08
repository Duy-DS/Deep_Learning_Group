"""Hợp đồng cấu hình Pydantic v2 cho phân hệ MLOps (DagsHub + DVC + MLflow).

Đọc tập trung các thông số không bí mật từ `configs/default.yaml` (mục `mlops:`)
và nạp thông tin định danh/token từ `.env` hoặc biến môi trường hệ thống.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, Field


class MLOpsExperimentsConfig(BaseModel):
    """Tên các MLflow Experiment chuẩn hóa trên DagsHub cho từng giai đoạn."""

    pretrain: str = Field(
        default="BPM25_Global_Pretraining",
        description="Experiment theo dõi huấn luyện toàn cục 12 trạm (3 seeds).",
    )
    finetune: str = Field(
        default="BPM25_Station_Finetuning",
        description="Experiment theo dõi tinh chỉnh cục bộ cho từng trạm quan trắc.",
    )
    ablation_xai: str = Field(
        default="BPM25_Ablation_And_XAI",
        description="Experiment lưu trữ báo cáo Ablation Studies và trực quan hóa XAI.",
    )


class MLOpsRegistryConfig(BaseModel):
    """Cấu hình đăng ký mô hình (Model Registry) và gói artifact đồng bộ."""

    enabled: bool = Field(
        default=True,
        description="Bật/tắt tự động đăng ký mô hình vào MLflow Model Registry.",
    )
    model_prefix: str = Field(
        default="BPM25",
        description="Tiền tố chuẩn đặt tên mô hình đã đăng ký.",
    )
    default_alias: str = Field(
        default="candidate",
        description="Nhãn alias mặc định cho phiên bản mô hình mới đồng bộ.",
    )
    champion_alias: str = Field(
        default="champion",
        description="Nhãn alias dành cho mô hình đạt hiệu năng tốt nhất.",
    )
    log_checkpoint_artifact: bool = Field(
        default=False,
        description="Đính kèm cả file trọng số .pt vào artifact MLflow (False = lưu manifest trỏ DVC + scaler.joblib cho nhẹ).",
    )
    nested_runs: bool = Field(
        default=False,
        description="Tạo nested child runs riêng cho từng seed/trạm (mặc định False để tối ưu tốc độ trên DagsHub).",
    )


class MLOpsConfig(BaseModel):
    """Hợp đồng cấu hình tổng thể kết nối kho DagsHub riêng, DVC và MLflow."""

    dagshub_owner: str = Field(
        default="",
        description="Tên tài khoản hoặc tổ chức sở hữu kho DagsHub riêng.",
    )
    dagshub_repo: str = Field(
        default="",
        description="Tên kho DagsHub riêng dành cho course_project.",
    )
    dagshub_username: str = Field(
        default="",
        description="Tên tài khoản cá nhân để xác thực Basic Auth (collaborator khác chủ repo; trống = dùng dagshub_owner).",
    )
    dagshub_token: str = Field(
        default="",
        repr=False,
        description="Personal Access Token DagsHub (chỉ nạp từ .env/env, ẩn trong repr).",
    )
    run_owner: str = Field(
        default="",
        description="Định danh người chạy (vd: 'vy', 'duy', 'toan') để tách experiment debug, gắn tag và alias candidate_<owner>.",
    )
    experiment_scope: Literal["official", "personal"] = Field(
        default="official",
        description="'personal' = tách ngăn Experiment theo RUN_OWNER và khóa thăng hạng champion; 'official' = đẩy vào bảng chính thức.",
    )
    dvc_remote_name: str = Field(
        default="dagshub",
        description="Tên DVC remote lưu trữ dữ liệu và trọng số mô hình.",
    )
    dvc_protocol: Literal["s3", "https"] = Field(
        default="s3",
        description="Giao thức đồng bộ DVC với DagsHub ('s3' khuyến nghị hoặc 'https').",
    )
    tracking_uri: str = Field(
        default="",
        description="MLflow Tracking URI tùy chỉnh (để trống sẽ tự sinh từ owner/repo).",
    )
    offline_fallback: bool = Field(
        default=True,
        description="Tự động chuyển sang MLflow cục bộ khi thiếu token hoặc mất mạng.",
    )
    local_tracking_uri: str = Field(
        default="sqlite:///mlruns/mlflow.db",
        description="Đường dẫn MLflow Tracking cục bộ dự phòng.",
    )
    local_artifact_root: str = Field(
        default="mlruns/artifacts",
        description="Thư mục lưu artifact dự phòng khi chạy MLflow cục bộ.",
    )
    experiments: MLOpsExperimentsConfig = Field(default_factory=MLOpsExperimentsConfig)
    registry: MLOpsRegistryConfig = Field(default_factory=MLOpsRegistryConfig)

    @property
    def auth_username(self) -> str:
        """Trả về username dùng cho Basic Auth (ưu tiên tài khoản collaborator nếu khai báo)."""
        return self.dagshub_username.strip() or self.dagshub_owner.strip()

    @property
    def normalized_run_owner(self) -> str:
        """Chuẩn hóa định danh người chạy thành slug gọn `[a-z0-9_-]` an toàn cho MLflow/DagsHub."""
        raw = self.run_owner.strip().lower()
        if not raw:
            return ""
        slug = re.sub(r"[^a-z0-9_-]+", "-", raw).strip("-_")
        return slug

    def resolve_experiment_name(
        self, stage: Literal["pretrain", "finetune", "ablation_xai"]
    ) -> str:
        """Trả về tên MLflow Experiment tương ứng chế độ `personal` (theo RUN_OWNER) hoặc `official`."""
        base_name: str = getattr(self.experiments, stage)
        owner = self.normalized_run_owner
        if self.experiment_scope == "personal" and owner:
            if base_name.startswith("BPM25_"):
                return f"BPM25_{owner}_{base_name[len('BPM25_') :]}"
            return f"{base_name}_{owner}"
        return base_name

    def resolve_candidate_alias(self) -> str:
        """Trả về alias Model Registry mặc định (`candidate_<owner>` khi có RUN_OWNER)."""
        base_alias = self.registry.default_alias.strip()
        owner = self.normalized_run_owner
        if base_alias and owner:
            return f"{base_alias}_{owner}"
        return base_alias

    def format_run_name(self, base_name: str) -> str:
        """Gắn tiền tố `[<owner>] ` vào tên MLflow run khi có khai báo RUN_OWNER."""
        owner = self.normalized_run_owner
        return f"[{owner}] {base_name}" if owner else base_name

    @property
    def has_remote_credentials(self) -> bool:
        """Kiểm tra đã có đầy đủ thông tin xác thực để kết nối MLflow trên DagsHub chưa."""
        has_repo = bool(self.dagshub_owner.strip() and self.dagshub_repo.strip())
        has_uri = bool(self.tracking_uri.strip()) or has_repo
        return bool(has_uri and self.dagshub_token.strip() and self.dagshub_owner.strip())

    @property
    def resolved_remote_tracking_uri(self) -> str:
        """Trả về MLflow Tracking URI của kho DagsHub riêng."""
        if self.tracking_uri.strip():
            return self.tracking_uri.strip()
        if self.dagshub_owner.strip() and self.dagshub_repo.strip():
            return f"https://dagshub.com/{self.dagshub_owner.strip()}/{self.dagshub_repo.strip()}.mlflow"
        return ""

    @property
    def dvc_remote_url(self) -> str:
        """Trả về URL đích cho lệnh `dvc remote add` tùy theo giao thức đã chọn."""
        if self.dvc_protocol == "s3":
            return "s3://dvc"
        return f"https://dagshub.com/{self.dagshub_owner.strip()}/{self.dagshub_repo.strip()}.dvc"

    @property
    def dvc_s3_endpoint_url(self) -> str:
        """Trả về S3-compatible endpoint của DagsHub khi sử dụng giao thức `s3`."""
        return f"https://dagshub.com/{self.dagshub_owner.strip()}/{self.dagshub_repo.strip()}.s3"

    @classmethod
    def load_kaggle_secrets(cls) -> Dict[str, str]:
        """Nạp bí mật Kaggle tùy chọn và lấy thông tin mà không in bí mật.

        Trả về:
            Dict[str, str]: Các khóa môi trường đã nạp, chỉ chứa trạng thái ``present``.
        """
        loaded: Dict[str, str] = {}
        try:
            from kaggle_secrets import UserSecretsClient
        except ImportError:
            return loaded
        try:
            client = UserSecretsClient()
        except Exception:
            return loaded
        secret_aliases = {
            "DAGSHUB_TOKEN": ("DAGSHUB_TOKEN", "DAGSHUB_USER_TOKEN"),
            "DAGSHUB_USER_TOKEN": ("DAGSHUB_USER_TOKEN", "DAGSHUB_TOKEN"),
            "DAGSHUB_OWNER": ("DAGSHUB_OWNER",),
            "DAGSHUB_REPO": ("DAGSHUB_REPO",),
            "DAGSHUB_USERNAME": ("DAGSHUB_USERNAME",),
            "RUN_OWNER": ("RUN_OWNER", "MLOPS_RUN_OWNER"),
            "MLOPS_SCOPE": ("MLOPS_SCOPE", "MLOPS_EXPERIMENT_SCOPE"),
        }
        for env_key, candidates in secret_aliases.items():
            if os.environ.get(env_key, "").strip():
                loaded[env_key] = "present"
                continue
            for secret_name in candidates:
                try:
                    value = client.get_secret(secret_name)
                except Exception:
                    continue
                if isinstance(value, str) and value.strip():
                    os.environ[env_key] = value.strip()
                    loaded[env_key] = "present"
                    break
        return loaded

    @classmethod
    def from_yaml_and_env(
        cls,
        config_path: Path | str = "configs/default.yaml",
        env_path: Optional[Path | str] = ".env",
        load_kaggle_secrets: bool = True,
    ) -> MLOpsConfig:
        """Khởi tạo MLOpsConfig từ tệp YAML kết hợp ghi đè qua `.env` và biến môi trường.

        Thứ tự ưu tiên từ cao xuống thấp:
        1. Biến môi trường hệ thống (`os.environ`).
        2. Tệp `.env` cục bộ (nếu tồn tại).
        3. Phần `mlops:` trong `configs/default.yaml`.

        Tham số:
            config_path: Đường dẫn tới tệp cấu hình YAML chuẩn.
            env_path: Đường dẫn tới tệp `.env` chứa thông tin DagsHub (có thể bỏ qua).

        Trả về:
            MLOpsConfig: Đối tượng cấu hình đã được kiểm định bởi Pydantic v2.
        """
        if load_kaggle_secrets:
            cls.load_kaggle_secrets()

        raw_mlops: Dict[str, Any] = {}
        cfg_file = Path(config_path)
        if cfg_file.exists():
            loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
            raw_mlops = dict(loaded.get("mlops", {}) or {})

        file_env: Dict[str, str] = {}
        if env_path is not None:
            env_file = Path(env_path)
            if env_file.exists():
                file_env = {
                    k: v for k, v in dotenv_values(env_file).items() if v is not None
                }

        def _get_env(key: str, *aliases: str) -> Optional[str]:
            for name in (key, *aliases):
                if name in os.environ and os.environ[name].strip() != "":
                    return os.environ[name].strip()
                if name in file_env and file_env[name].strip() != "":
                    return file_env[name].strip()
            return None

        owner = _get_env("DAGSHUB_OWNER")
        repo = _get_env("DAGSHUB_REPO")
        auth_user = _get_env("DAGSHUB_USERNAME")
        token = _get_env("DAGSHUB_USER_TOKEN", "DAGSHUB_TOKEN")
        run_owner = _get_env("RUN_OWNER", "MLOPS_RUN_OWNER")
        scope_raw = _get_env("MLOPS_SCOPE", "MLOPS_EXPERIMENT_SCOPE")
        protocol = _get_env("DAGSHUB_DVC_PROTOCOL")
        tracking_uri = _get_env("MLFLOW_TRACKING_URI")
        offline_raw = _get_env("MLFLOW_OFFLINE_FALLBACK")

        if owner is not None:
            raw_mlops["dagshub_owner"] = owner
        if repo is not None:
            raw_mlops["dagshub_repo"] = repo
        if auth_user is not None:
            raw_mlops["dagshub_username"] = auth_user
        if token is not None:
            raw_mlops["dagshub_token"] = token
        if run_owner is not None:
            raw_mlops["run_owner"] = run_owner
        if scope_raw is not None:
            normalized_scope = scope_raw.strip().lower()
            if normalized_scope in {"official", "personal"}:
                raw_mlops["experiment_scope"] = normalized_scope
        if protocol is not None:
            raw_mlops["dvc_protocol"] = protocol.lower()
        if tracking_uri is not None:
            raw_mlops["tracking_uri"] = tracking_uri
        if offline_raw is not None:
            raw_mlops["offline_fallback"] = offline_raw.lower() in {"1", "true", "yes"}

        return cls.model_validate(raw_mlops)

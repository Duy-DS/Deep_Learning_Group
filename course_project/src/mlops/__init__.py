"""Phân hệ MLOps tích hợp DagsHub + DVC + MLflow cho dự án DL-PM25-BJ.

Cung cấp các lớp hướng đối tượng (OOP) chuẩn hóa quản lý cấu hình, theo dõi
thực nghiệm, đồng bộ hóa kết quả đa hạt giống, đăng ký mô hình (Model Registry)
và nạp đồng bộ cặp (checkpoint, scaler) phục vụ WP04 (XAI) & WP05 (Dashboard).
"""

from src.mlops.artifact_resolver import ArtifactResolver, ModelBundle
from src.mlops.config import MLOpsConfig, MLOpsExperimentsConfig, MLOpsRegistryConfig
from src.mlops.dvc_setup import DagsHubDVCConfigurator
from src.mlops.sync_experiments import ExperimentSyncer
from src.mlops.tracker import DagsHubMLflowTracker

__all__ = [
    "ArtifactResolver",
    "DagsHubDVCConfigurator",
    "DagsHubMLflowTracker",
    "ExperimentSyncer",
    "MLOpsConfig",
    "MLOpsExperimentsConfig",
    "MLOpsRegistryConfig",
    "ModelBundle",
]

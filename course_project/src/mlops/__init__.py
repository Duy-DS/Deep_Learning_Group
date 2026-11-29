"""Phân hệ MLOps tích hợp DagsHub + DVC + MLflow cho dự án DL-PM25-BJ.

Sử dụng lazy import (`__getattr__`) để tránh cảnh báo `runpy` khi chạy trực tiếp
các module CLI bằng `python -m src.mlops.<module>`.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORT_MAP = {
    "ArtifactResolver": ("src.mlops.artifact_resolver", "ArtifactResolver"),
    "ModelBundle": ("src.mlops.artifact_resolver", "ModelBundle"),
    "MLOpsConfig": ("src.mlops.config", "MLOpsConfig"),
    "MLOpsExperimentsConfig": ("src.mlops.config", "MLOpsExperimentsConfig"),
    "MLOpsRegistryConfig": ("src.mlops.config", "MLOpsRegistryConfig"),
    "DagsHubDVCConfigurator": ("src.mlops.dvc_setup", "DagsHubDVCConfigurator"),
    "DagsHubPipelinePublisher": ("src.mlops.dagshub_sync", "DagsHubPipelinePublisher"),
    "ChampionPromoter": ("src.mlops.promoter", "ChampionPromoter"),
    "ExperimentSyncer": ("src.mlops.sync_experiments", "ExperimentSyncer"),
    "DagsHubMLflowTracker": ("src.mlops.tracker", "DagsHubMLflowTracker"),
}

__all__ = sorted(_EXPORT_MAP.keys())


def __getattr__(name: str) -> Any:
    """Nạp lười các lớp công khai khi được import từ `src.mlops`."""
    if name in _EXPORT_MAP:
        mod_name, attr_name = _EXPORT_MAP[name]
        module = import_module(mod_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module 'src.mlops' has no attribute {name!r}")

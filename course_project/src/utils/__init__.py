"""
Gói tiện ích MLOps cho dự án DL-PM25-BJ.

Sử dụng cơ chế nạp trễ (lazy import theo PEP 562) để tránh cảnh báo `RuntimeWarning`
khi chạy trực tiếp `python -m src.utils.exp_backup`.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ExperimentBackupManager",
    "MLflowLogExporter",
    "MLflowRunLogger",
]


def __getattr__(name: str) -> Any:
    """Nạp trễ các lớp tiện ích từ `src.utils.exp_backup` khi được truy xuất."""
    if name in __all__:
        from src.utils import exp_backup

        return getattr(exp_backup, name)
    raise AttributeError(f"module 'src.utils' has no attribute {name!r}")

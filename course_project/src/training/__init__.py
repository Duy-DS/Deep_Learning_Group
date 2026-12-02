"""Gói hỗ trợ chiến lược huấn luyện và tinh chỉnh (Fine-Tuning) cho dự án DL-PM25-BJ."""

from __future__ import annotations

from typing import Any

__all__ = [
    "BENCHMARK_FOUR_STRATEGIES",
    "VALID_FINETUNE_STRATEGIES",
    "FineTuneStrategyConfigurator",
    "L2SPRegularizer",
    "LoRAAdapterManager",
    "LoRALinear",
]


def __getattr__(name: str) -> Any:
    """Nạp lười các lớp chiến lược fine-tuning để tránh cảnh báo runpy."""
    if name in __all__:
        from src.training import finetune_strategies as _mod

        return getattr(_mod, name)
    raise AttributeError(f"module 'src.training' has no attribute {name!r}")

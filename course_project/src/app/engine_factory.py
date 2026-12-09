"""
Mô-đun nhà máy khởi tạo Engine suy luận (`ForecastEngineFactory`) tuân thủ ranh giới Torch-Free.

Đảm bảo:
- 0% `import torch` ở cấp mô-đun hoặc khi khởi tạo ở chế độ `'onnx'` / `'auto'` (ưu tiên ONNX).
- Chỉ nạp lười (lazy-import) `PyTorchForecastEngine` từ `src.app.pytorch_engine` khi
  `engine_mode == 'pytorch'` hoặc khi môi trường không có `onnxruntime` nhưng có `torch`.
- 100% lập trình hướng đối tượng (OOP) kèm docstring tiếng Việt chuẩn, 0 câu lệnh `assert`.
"""

from __future__ import annotations

import importlib.util
from typing import Optional

from src.app.asset_registry import AssetRegistry
from src.app.engine_base import BaseForecastEngine
from src.app.onnx_engine import OnnxForecastEngine


class ForecastEngineFactory:
    """
    Nhà máy khởi tạo đối tượng `BaseForecastEngine` theo cấu hình `engine_mode` (`'onnx'`, `'pytorch'`, `'auto'`).
    """

    SUPPORTED_MODES = ("auto", "onnx", "pytorch", "none")

    @classmethod
    def _resolve_requested_mode(cls, registry: AssetRegistry, engine_mode: str) -> str:
        """Chuẩn hóa chế độ engine được yêu cầu từ tham số truyền vào hoặc `ObservatoryConfig`."""
        mode_clean = str(engine_mode or "auto").strip().lower()
        if mode_clean == "auto":
            cfg_mode = str(getattr(registry.config, "engine_mode", "auto") or "auto").strip().lower()
            if cfg_mode in {"onnx", "pytorch", "none"}:
                mode_clean = cfg_mode
        if mode_clean not in cls.SUPPORTED_MODES:
            raise ValueError(
                f"Chế độ engine_mode không hợp lệ: {engine_mode!r}. "
                f"Chỉ hỗ trợ {cls.SUPPORTED_MODES}."
            )
        return mode_clean

    @classmethod
    def create(
        cls,
        registry: AssetRegistry,
        engine_mode: str = "auto",
    ) -> Optional[BaseForecastEngine]:
        """
        Khởi tạo Engine suy luận phù hợp mà không làm rò rỉ `import torch` vào môi trường ONNX/VPS.

        Quy tắc lựa chọn:
        - `engine_mode == 'onnx'`: trả về `OnnxForecastEngine(registry=registry)`.
        - `engine_mode == 'pytorch'`: lazy-import `PyTorchForecastEngine` và trả về đối tượng.
        - `engine_mode == 'none'`: trả về `None` (dùng cho kịch bản tắt suy luận).
        - `engine_mode == 'auto'`:
          - Nếu `registry.config.engine_mode == 'pytorch'`, lazy-import `PyTorchForecastEngine`.
          - Ngược lại, ưu tiên khởi tạo `OnnxForecastEngine(registry=registry)` (giữ nguyên
            `"torch" not in sys.modules`). Nếu không có `onnxruntime` nhưng có `torch`,
            mới fallback sang `PyTorchForecastEngine`.

        Tham số:
            registry (AssetRegistry): Bộ đăng ký tài nguyên trung tâm.
            engine_mode (str): Chế độ khởi tạo (`'auto'`, `'onnx'`, `'pytorch'`, `'none'`).

        Trả về:
            Optional[BaseForecastEngine]: Đối tượng engine suy luận hoặc `None`.
        """
        resolved_mode = cls._resolve_requested_mode(registry=registry, engine_mode=engine_mode)

        if resolved_mode == "none":
            return None

        if resolved_mode == "onnx":
            return OnnxForecastEngine(registry=registry)

        if resolved_mode == "pytorch":
            from src.app.pytorch_engine import PyTorchForecastEngine

            return PyTorchForecastEngine(registry=registry)

        # Chế độ 'auto': ưu tiên tuyệt đối OnnxForecastEngine để không nạp torch
        if importlib.util.find_spec("onnxruntime") is not None:
            return OnnxForecastEngine(registry=registry)

        if importlib.util.find_spec("torch") is not None:
            from src.app.pytorch_engine import PyTorchForecastEngine

            return PyTorchForecastEngine(registry=registry)

        return None

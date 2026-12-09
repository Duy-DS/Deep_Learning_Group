"""
Mô-đun Engine suy luận bằng ONNX Runtime hoàn toàn không phụ thuộc PyTorch (`OnnxForecastEngine`).

Thiết kế chuyên biệt cho máy chủ VPS giới hạn 837 MiB RAM (`MemoryMax=256M`):
- Bảo vệ bộ nhớ đệm LRU bằng `threading.Lock()`.
- Kích thước cache mặc định `maxsize = int(os.getenv("OBSERVATORY_MAX_CACHED_SESSIONS", "2"))`.
- Tuân thủ tuyệt đối bất biến **Evict-Before-Load**: khi cache đầy, bắt buộc
  `popitem(last=False)` -> `del old_session` -> `gc.collect()` **TRƯỚC** khi khởi tạo
  `ort.InferenceSession` mới để không bao giờ giữ đồng thời `maxsize + 1` session trong RAM.
- Cấu hình `ort.SessionOptions`: `intra_op_num_threads=2`, `inter_op_num_threads=1`,
  `ORT_SEQUENTIAL`, `enable_cpu_mem_arena=False`, `enable_mem_pattern=False`.
- Tuyệt đối không import `torch` và không dùng câu lệnh `assert`.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import onnxruntime as ort

from src.app.asset_registry import AssetRegistry
from src.app.engine_base import BaseForecastEngine, ForecastExecutionResult


class OnnxForecastEngine(BaseForecastEngine):
    """
    Engine suy luận dự báo PM2.5 sử dụng ONNX Runtime (Cấp 1 / Live VPS, 0% `torch`).

    Quản lý vòng đời `ort.InferenceSession` theo cơ chế LRU Evict-Before-Load an toàn luồng.
    """

    engine_name: str = "onnx"

    def __init__(
        self,
        registry: AssetRegistry,
        max_cached_sessions: Optional[int] = None,
    ) -> None:
        """
        Khởi tạo `OnnxForecastEngine` với bộ nhớ đệm LRU giới hạn chặt số session sống.

        Tham số:
            registry (AssetRegistry): Bộ đăng ký tài nguyên và kiểm định manifest SHA-256.
            max_cached_sessions (Optional[int]): Giới hạn số session ONNX tối đa trong bộ nhớ
                                                 (mặc định đọc `OBSERVATORY_MAX_CACHED_SESSIONS`, bằng 2).
        """
        super().__init__(registry=registry)
        self._lock: threading.Lock = threading.Lock()
        self._max_cached_sessions: int = self._resolve_max_cached_sessions(
            registry=registry,
            explicit_limit=max_cached_sessions,
        )
        self._cache: OrderedDict[str, Any] = OrderedDict()

    @staticmethod
    def _resolve_max_cached_sessions(
        registry: AssetRegistry,
        explicit_limit: Optional[int],
    ) -> int:
        """Xác định giới hạn số session tối đa giữ trong bộ nhớ LRU."""
        if explicit_limit is not None:
            return max(1, int(explicit_limit))
        env_raw = os.getenv("OBSERVATORY_MAX_CACHED_SESSIONS", "").strip()
        if env_raw:
            try:
                return max(1, int(env_raw))
            except ValueError:
                return 2
        cfg_limit = getattr(registry.config, "max_cached_sessions", 2)
        return max(1, int(cfg_limit))

    @property
    def max_cached_sessions(self) -> int:
        """Trả về số lượng session ONNX tối đa được giữ đồng thời trong bộ nhớ đệm."""
        return self._max_cached_sessions

    @staticmethod
    def _build_session_options() -> Any:
        """
        Tạo `ort.SessionOptions` tối ưu chống phân mảnh và chống phình bộ nhớ arena trên VPS:
        - `intra_op_num_threads = 2`
        - `inter_op_num_threads = 1`
        - `execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL`
        - `enable_cpu_mem_arena = False`
        - `enable_mem_pattern = False`
        """
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.enable_cpu_mem_arena = False
        sess_options.enable_mem_pattern = False
        return sess_options

    def _get_or_load_session_unlocked(self, model_key: str, onnx_path: Path) -> Any:
        """
        Trích xuất session từ bộ nhớ đệm LRU hoặc nạp mới với quy tắc Evict-Before-Load.

        Yêu cầu người gọi đã giữ `self._lock`. Khi cache đạt ngưỡng `self._max_cached_sessions`,
        session cũ nhất bị loại khỏi `OrderedDict`, xóa tham chiếu `del old_session` và gọi
        `gc.collect()` **trước khi** khởi tạo `ort.InferenceSession` mới.
        """
        if model_key in self._cache:
            self._cache.move_to_end(model_key)
            return self._cache[model_key]

        while len(self._cache) >= self._max_cached_sessions:
            _, old_session = self._cache.popitem(last=False)
            del old_session
            gc.collect()

        sess_options = self._build_session_options()
        new_session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self._cache[model_key] = new_session
        return new_session

    def loaded_keys(self) -> List[str]:
        """Trả về danh sách khóa mô hình đang nạp trong LRU cache theo thứ tự từ cũ đến mới."""
        with self._lock:
            return list(self._cache.keys())

    def clear_cache(self) -> None:
        """Giải phóng chủ động toàn bộ session ONNX trong bộ nhớ đệm và thu gom rác."""
        with self._lock:
            while self._cache:
                _, old_session = self._cache.popitem(last=False)
                del old_session
            gc.collect()

    def predict(
        self,
        model: str,
        mode: str,
        horizon: int,
        variant: str,
        station: Optional[str],
        x_scaled: np.ndarray,
    ) -> ForecastExecutionResult:
        """
        Chạy suy luận dự báo PM2.5 bằng ONNX Runtime cho cấu hình mô hình được yêu cầu.

        Tham số:
            model (str): Tên kiến trúc (`'patchtst'`, `'informer'`, `'dlinear'`, `'lstm'`).
            mode (str): Chế độ đặc trưng (`'multivariate'` hoặc `'univariate'`).
            horizon (int): Tầm dự báo H ∈ {24, 48, 96, 192}.
            variant (str): Biến thể (`'pretrained'` hoặc `'finetuned'`).
            station (Optional[str]): Tên trạm quan trắc (khi `variant == 'finetuned'`).
            x_scaled (np.ndarray): Cửa sổ đầu vào đã chuẩn hóa kích thước `(96, D)` hoặc `(1, 96, D)`.

        Trả về:
            ForecastExecutionResult: Dự báo nồng độ PM2.5 vật lý (`µg/m³`) và z-score.
        """
        t_start = time.perf_counter()
        model_key, _, entry = self._resolve_model_key_and_check_servable(
            model=model,
            mode=mode,
            horizon=horizon,
            variant=variant,
            station=station,
        )
        x_input = self._prepare_input_array(x_scaled=x_scaled)
        onnx_path = self.registry.resolve_onnx_model_path(model_key, entry=entry)

        with self._lock:
            session = self._get_or_load_session_unlocked(
                model_key=model_key,
                onnx_path=onnx_path,
            )
            inputs_meta = session.get_inputs() if hasattr(session, "get_inputs") else []
            input_name = str(inputs_meta[0].name) if inputs_meta else "input"
            raw_outputs = session.run(None, {input_name: x_input})
            raw_first = raw_outputs[0]
            del session

        values_z, values_ugm3 = self._validate_and_inverse_transform(
            raw_output=raw_first,
            horizon=horizon,
            mode=mode,
            model_key=model_key,
        )
        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        serving_variant = self._resolve_serving_variant(model=model, manifest_entry=entry)

        return ForecastExecutionResult(
            values_ugm3=values_ugm3,
            values_z=values_z,
            serving_variant=serving_variant,
            latency_ms=latency_ms,
            model_key=model_key,
            engine_name=self.engine_name,
        )

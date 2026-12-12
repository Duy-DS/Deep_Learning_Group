"""
Mô-đun cơ sở cho kiến trúc Engine suy luận dự báo PM2.5 (`BaseForecastEngine`),
kết quả thực thi (`ForecastExecutionResult`) và các ngoại lệ kiểm soát hợp đồng đầu ra
(`InferenceOutputError`, `ModelNotServableError`).

Đảm bảo:
- 100% lập trình hướng đối tượng (OOP) kèm docstring tiếng Việt chuẩn.
- Tuyệt đối không import `torch` và không dùng câu lệnh `assert` trong mã nguồn sản phẩm.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.app.asset_registry import AssetRegistry
from src.app.config import ObservatoryConfig


class InferenceOutputError(RuntimeError):
    """
    Ngoại lệ ném ra khi đầu ra dự báo của mô hình chứa giá trị không hữu hạn (`NaN`, `±Inf`)
    hoặc vi phạm hợp đồng kích thước tầm dự báo `horizon`.
    """

    def __init__(
        self,
        message: str = "Đầu ra mô hình chứa giá trị không hữu hạn (NaN/Inf).",
        error_code: str = "NON_FINITE_MODEL_OUTPUT",
        model_key: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Khởi tạo ngoại lệ `InferenceOutputError`.

        Tham số:
            message (str): Thông báo lỗi chi tiết.
            error_code (str): Mã lỗi chuẩn hóa (mặc định `'NON_FINITE_MODEL_OUTPUT'`).
            model_key (Optional[str]): Khóa định danh mô hình gây lỗi.
            details (Optional[Dict[str, Any]]): Thông tin chẩn đoán bổ sung.
        """
        self.error_code: str = str(error_code)
        self.model_key: Optional[str] = str(model_key) if model_key is not None else None
        self.message: str = str(message)
        self.details: Dict[str, Any] = dict(details or {})
        super().__init__(f"[{self.error_code}] {self.message}")

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi thông tin ngoại lệ sang từ điển có cấu trúc phục vụ phản hồi HTTP 500."""
        return {
            "error_code": self.error_code,
            "message": self.message,
            "model_key": self.model_key,
            "details": self.details,
        }


class ModelNotServableError(RuntimeError):
    """
    Ngoại lệ ném ra khi mô hình được yêu cầu không nằm trong allowlist `servable == True`
    của `onnx_manifest.json` hoặc không vượt qua kiểm định toàn vẹn SHA-256.
    """

    def __init__(
        self,
        model_key: str,
        reason: str = "model_not_servable",
        error_code: str = "MODEL_NOT_SERVABLE",
        blocked_models: Optional[List[str]] = None,
        message: Optional[str] = None,
    ) -> None:
        """
        Khởi tạo ngoại lệ `ModelNotServableError`.

        Tham số:
            model_key (str): Khóa định danh canonical của mô hình bị từ chối.
            reason (str): Mã nguyên nhân từ chối (ví dụ: `'blocked_no_common_adapter'`).
            error_code (str): Mã lỗi chuẩn hóa (mặc định `'MODEL_NOT_SERVABLE'`).
            blocked_models (Optional[List[str]]): Danh sách các khóa mô hình bị chặn.
            message (Optional[str]): Thông điệp mô tả lỗi tùy chỉnh.
        """
        self.model_key: str = str(model_key)
        self.reason: str = str(reason or "model_not_servable")
        self.error_code: str = str(error_code)
        self.blocked_models: List[str] = (
            list(blocked_models) if blocked_models is not None else [self.model_key]
        )
        self.message: str = str(
            message
            or (
                f"Khóa mô hình '{self.model_key}' không được phép phục vụ "
                f"(reason={self.reason})."
            )
        )
        super().__init__(f"[{self.error_code}] {self.message}")

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi thông tin ngoại lệ sang từ điển có cấu trúc phục vụ phản hồi HTTP 503."""
        return {
            "error_code": self.error_code,
            "blocked_models": self.blocked_models,
            "reason": self.reason,
            "model_key": self.model_key,
            "message": self.message,
        }


@dataclass
class ForecastExecutionResult:
    """
    Kết quả thực thi suy luận đơn mô hình từ `BaseForecastEngine.predict`.

    Thuộc tính:
        values_ugm3 (List[float]): Danh sách H giá trị dự báo nồng độ PM2.5 vật lý (µg/m³, >= 0.0).
        values_z (np.ndarray): Mảng 1 chiều kích thước `(H,)` ở không gian chuẩn hóa z-score.
        serving_variant (str): Nhãn biến thể mô hình phục vụ (ví dụ: `'Informer_DeterministicServing'`).
        latency_ms (float): Thời gian thực thi suy luận tính bằng mili-giây.
        model_key (str): Khóa định danh canonical của mô hình đã thực thi.
        engine_name (str): Tên engine đã thực thi (`'onnx'` hoặc `'pytorch'`).
    """

    values_ugm3: List[float]
    values_z: np.ndarray
    serving_variant: str
    latency_ms: float
    model_key: str = ""
    engine_name: str = ""

    def __getitem__(self, key: str) -> Any:
        """Hỗ trợ truy cập thuộc tính theo cú pháp từ điển để tương thích linh hoạt."""
        return getattr(self, key)

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển kết quả suy luận sang từ điển tuần tự hóa được."""
        return {
            "values_ugm3": list(self.values_ugm3),
            "values_z": self.values_z.tolist(),
            "serving_variant": self.serving_variant,
            "latency_ms": float(self.latency_ms),
            "model_key": self.model_key,
            "engine_name": self.engine_name,
        }


class BaseForecastEngine(ABC):
    """
    Lớp cơ sở trừu tượng cho mọi Engine suy luận dự báo PM2.5 (`OnnxForecastEngine`, `PyTorchForecastEngine`).

    Định nghĩa quy trình chuẩn gồm:
    1. Kiểm tra allowlist `is_model_servable` từ `AssetRegistry` trước khi nạp/chạy mô hình.
    2. Chuẩn hóa hình học tensor đầu vào về `[1, L, D]` (`float32`).
    3. Kiểm định nghiêm ngặt tính hữu hạn của đầu ra (`np.isfinite(y_z).all()`).
    4. Giải chuẩn hóa từ không gian z-score về đơn vị vật lý `µg/m³` bằng `s2` hoặc `s2_uni`
       và cắt ngưỡng không âm `np.clip(y_z * scale + mean, 0.0, None)`.
    """

    engine_name: str = "base"

    def __init__(self, registry: AssetRegistry) -> None:
        """
        Khởi tạo Engine suy luận với bộ đăng ký tài nguyên `AssetRegistry`.

        Tham số:
            registry (AssetRegistry): Bộ đăng ký tài nguyên và xác thực manifest.
        """
        self.registry: AssetRegistry = registry

    @abstractmethod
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
        Thực thi dự báo cho một cấu hình mô hình trên cửa sổ lịch sử đã chuẩn hóa `x_scaled`.

        Tham số:
            model (str): Kiến trúc mô hình (`'patchtst'`, `'informer'`, `'dlinear'`, `'lstm'`).
            mode (str): Chế độ đặc trưng (`'multivariate'` hoặc `'univariate'`).
            horizon (int): Tầm dự báo H ∈ {24, 48, 96, 192}.
            variant (str): Biến thể trọng số (`'pretrained'` hoặc `'finetuned'`).
            station (Optional[str]): Tên trạm quan trắc (khi `variant == 'finetuned'`).
            x_scaled (np.ndarray): Cửa sổ đầu vào đã chuẩn hóa kích thước `(L, D)` hoặc `(1, L, D)`.

        Trả về:
            ForecastExecutionResult: Kết quả dự báo ở cả không gian z-score và vật lý µg/m³.
        """

    @abstractmethod
    def loaded_keys(self) -> List[str]:
        """Trả về danh sách các khóa mô hình hiện đang được giữ trong bộ nhớ đệm LRU."""

    def _resolve_model_key_and_check_servable(
        self,
        model: str,
        mode: str,
        horizon: int,
        variant: str,
        station: Optional[str],
    ) -> Tuple[str, Optional[str], Dict[str, Any]]:
        """
        Chuẩn hóa khóa mô hình và kiểm tra allowlist `registry.is_model_servable(...)`.

        Ném `ModelNotServableError` nếu mô hình bị chặn hoặc chưa xác thực trong manifest.
        """
        var_clean = str(variant).strip().lower()
        station_arg = (
            str(station).strip()
            if (var_clean == "finetuned" and station is not None and str(station).strip())
            else None
        )
        model_key = ObservatoryConfig.make_model_key(
            model=model,
            mode=mode,
            horizon=int(horizon),
            variant=var_clean,
            station=station_arg,
        )
        servable, reason, entry = self.registry.check_model_servable_and_get_entry(
            model=model,
            mode=mode,
            horizon=int(horizon),
            variant=var_clean,
            station=station_arg,
        )
        if not servable:
            raise ModelNotServableError(
                model_key=model_key,
                reason=str(reason or "model_not_servable"),
                blocked_models=[model_key],
            )
        return model_key, station_arg, (entry or {})

    @staticmethod
    def _prepare_input_array(x_scaled: np.ndarray) -> np.ndarray:
        """
        Chuẩn hóa mảng đầu vào `x_scaled` về mảng liên tục `np.float32` kích thước `(1, L, D)`.

        Tham số:
            x_scaled (np.ndarray): Mảng đầu vào 1D `(L,)`, 2D `(L, D)` hoặc 3D `(1, L, D)`.

        Trả về:
            np.ndarray: Tensor đầu vào `float32` kích thước `(1, L, D)`.
        """
        arr = np.asarray(x_scaled, dtype=np.float32)
        if arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(
                "Tensor đầu vào x_scaled phải khác rỗng và chỉ chứa giá trị số hữu hạn."
            )
        if arr.ndim == 1:
            arr = arr.reshape(1, arr.shape[0], 1)
        elif arr.ndim == 2:
            arr = arr.reshape(1, arr.shape[0], arr.shape[1])
        elif arr.ndim == 3:
            if arr.shape[0] != 1:
                raise ValueError(
                    f"Chiều batch của x_scaled phải bằng 1 khi suy luận đơn lẻ, nhận được: {arr.shape}"
                )
        else:
            raise ValueError(
                f"Số chiều của x_scaled không hợp lệ (chỉ hỗ trợ 1D/2D/3D): {arr.shape}"
            )
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _resolve_pm25_inverse_params(self, mode: str) -> Tuple[float, float]:
        """
        Lấy cặp hệ số `(mean, scale)` của mục tiêu `pm2.5` từ `s2` (multivariate)
        hoặc `s2_uni` (univariate), fallback về hằng số bit-exact đã kiểm định nếu chạy
        trong fixture test không mount tệp scaler.
        """
        mode_clean = str(mode).strip().lower()
        try:
            scalers = self.registry.load_scalers()
            if mode_clean == "univariate":
                return float(scalers.s2_uni.mean_[0]), float(scalers.s2_uni.scale_[0])
            return float(scalers.s2.mean_[0]), float(scalers.s2.scale_[0])
        except FileNotFoundError:
            return (
                float(self.registry.config.S2_PM25_MEAN),
                float(self.registry.config.S2_PM25_SCALE),
            )

    def _validate_and_inverse_transform(
        self,
        raw_output: Any,
        horizon: int,
        mode: str,
        model_key: str,
    ) -> Tuple[np.ndarray, List[float]]:
        """
        Kiểm tra tính hữu hạn của đầu ra z-score và quy đổi sang đơn vị vật lý µg/m³ (`>= 0.0`).

        Ném `InferenceOutputError` với `error_code = 'NON_FINITE_MODEL_OUTPUT'` nếu phát hiện
        bất kỳ giá trị `NaN` hoặc `±Inf` nào.
        """
        raw_arr = np.asarray(raw_output, dtype=np.float64)
        if raw_arr.size == 0 or not np.isfinite(raw_arr).all():
            raise InferenceOutputError(
                message=f"Đầu ra mô hình '{model_key}' chứa giá trị không hữu hạn (NaN hoặc Inf).",
                error_code="NON_FINITE_MODEL_OUTPUT",
                model_key=model_key,
            )

        y_z = raw_arr.reshape(-1)
        if y_z.size != int(horizon):
            raise InferenceOutputError(
                message=(
                    f"Kích thước đầu ra dự báo của '{model_key}' ({y_z.size}) "
                    f"không khớp với horizon={horizon}."
                ),
                error_code="INVALID_OUTPUT_HORIZON",
                model_key=model_key,
            )

        mean, scale = self._resolve_pm25_inverse_params(mode=mode)
        y_ugm3 = np.clip(y_z * scale + mean, 0.0, None)
        if not np.isfinite(y_ugm3).all():
            raise InferenceOutputError(
                message=f"Đầu ra quy đổi µg/m³ của '{model_key}' chứa giá trị không hữu hạn.",
                error_code="NON_FINITE_MODEL_OUTPUT",
                model_key=model_key,
            )

        return np.asarray(y_z, dtype=np.float32), [float(v) for v in y_ugm3.tolist()]

    @staticmethod
    def _resolve_serving_variant(model: str, manifest_entry: Dict[str, Any]) -> str:
        """Xác định nhãn biến thể phục vụ (`serving_variant`) cho chuỗi dự báo."""
        explicit = manifest_entry.get("serving_variant")
        if explicit is not None and str(explicit).strip():
            return str(explicit).strip()
        m_clean = str(model).strip().lower()
        if m_clean == "informer":
            return "Informer_DeterministicServing"
        default_map = {
            "patchtst": "PatchTST_Standard",
            "dlinear": "DLinear_Standard",
            "lstm": "LSTM_Standard",
        }
        return default_map.get(m_clean, f"{m_clean.upper()}_Standard")

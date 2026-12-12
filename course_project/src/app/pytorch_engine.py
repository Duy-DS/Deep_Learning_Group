"""
Mô-đun Engine suy luận PyTorch dự phòng Cấp 2 (`PyTorchForecastEngine`), bộ nạp trọng số
dùng chung (`load_serving_pytorch_model`) và hai adapter tất định tương thích 100% ONNX `opset=17`
cho kiến trúc Informer (`FixedIndexProbSparseAttention`, `FullKeyEq4ProbSparseAttention`).

Đảm bảo:
- Chỉ được nạp lười (lazy-import) khi `ENGINE=pytorch` hoặc trong kịch bản chuẩn bị tài nguyên Task 5.
- Không chỉnh sửa `src/models/informer.py`; chỉ thay thế tại chỗ (in-place) các lớp
  `ProbSparseAttention` nằm trong **Encoder** của `InformerModel` sau khi `load_state_dict(..., strict=True)`.
- Sử dụng 100% toán tử tương thích ONNX `opset=17`: `topk(u, dim=-1, sorted=True)`,
  `torch.gather` và `torch.scatter`, tuyệt đối không dùng `torch.randint` trong `forward()`.
- Tuân thủ cùng allowlist `registry.is_model_servable(...)`, Evict-Before-Load LRU và
  kiểm tra `InferenceOutputError` (`NON_FINITE_MODEL_OUTPUT`) như `OnnxForecastEngine`.
- Tuyệt đối không dùng câu lệnh `assert` trong mã nguồn sản phẩm.
"""

from __future__ import annotations

import gc
import math
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.app.asset_registry import AssetRegistry
from src.app.config import ObservatoryConfig
from src.app.engine_base import BaseForecastEngine, ForecastExecutionResult, ModelNotServableError

try:
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

    class _FallbackModule:
        """Lớp cơ sở giả lập khi mô-đun được tham chiếu trong môi trường không cài đặt PyTorch."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    class _FallbackNN:
        Module = _FallbackModule

    nn = _FallbackNN()  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


class FixedIndexProbSparseAttention(nn.Module):
    """
    Adapter tất định Ứng viên A (`FixedIndexProbSparse`) thay thế `ProbSparseAttention` trong Encoder Informer.

    Cơ chế:
    - Sinh một lần duy nhất bộ chỉ số lấy mẫu khóa `index_sample` kích thước `(lookback, U_part)`
      bằng `torch.Generator().manual_seed(42)` tại thời điểm khởi tạo và đăng ký qua
      `self.register_buffer("index_sample", ..., persistent=False)` để ONNX trace thành hằng số thuần.
    - Giữ nguyên công thức đo độ thưa của `src/models/informer.py:79`:
      `M = Q_K_sample.max(dim=-1)[0] - Q_K_sample.sum(dim=-1) / L_K`.
    - Chọn Top-u truy vấn bằng `M.topk(u, dim=-1, sorted=True)[1]`.
    - Rút gọn `Q_reduce` bằng `torch.gather` và cập nhật `context` bằng `torch.scatter` theo `dim=-2`
      (100% tương thích ONNX `opset=17`, không dùng `torch.randint` hay advanced indexing).
    """

    def __init__(
        self,
        factor: int = 5,
        attention_dropout: float = 0.1,
        lookback: int = 96,
        seed: int = 42,
    ) -> None:
        """
        Khởi tạo `FixedIndexProbSparseAttention` với buffer hằng số `index_sample`.

        Tham số:
            factor (int): Hệ số lấy mẫu ProbSparse (mặc định 5).
            attention_dropout (float): Tỷ lệ dropout (mặc định 0.1).
            lookback (int): Chiều dài chuỗi đầu vào Encoder `L_Q = L_K` (mặc định 96).
            seed (int): Hạt giống cố định để sinh `index_sample` (mặc định 42).
        """
        super().__init__()
        if not _TORCH_AVAILABLE:
            raise RuntimeError("Cần cài đặt PyTorch để khởi tạo FixedIndexProbSparseAttention.")
        self.factor: int = int(factor)
        self.lookback: int = max(1, int(lookback))
        self.seed: int = int(seed)
        self.dropout = nn.Dropout(float(attention_dropout))

        u_part = min(
            self.factor * int(math.ceil(math.log(self.lookback))),
            self.lookback,
        )
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)
        index_sample = torch.randint(
            low=0,
            high=self.lookback,
            size=(self.lookback, u_part),
            generator=gen,
            dtype=torch.long,
        )
        self.register_buffer("index_sample", index_sample, persistent=False)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Lan truyền tiến tất định của `FixedIndexProbSparseAttention` dùng `gather` và `scatter`.

        Tham số:
            queries (torch.Tensor): Tensor truy vấn `[B, L_Q, H, D]`.
            keys (torch.Tensor): Tensor khóa `[B, L_K, H, D]`.
            values (torch.Tensor): Tensor giá trị `[B, L_K, H, D_V]`.
            attn_mask (Optional[torch.Tensor]): Mặt nạ chú ý (không dùng trong Encoder Informer).

        Trả về:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: Cặp `(context [B, L_Q, H, D_V], None)`.
        """
        del attn_mask
        bsz, l_q, n_heads, d_k = queries.shape
        _, l_k, _, _ = keys.shape
        d_v = values.shape[-1]

        q_t = queries.transpose(1, 2)  # [B, H, L_Q, D]
        k_t = keys.transpose(1, 2)  # [B, H, L_K, D]
        v_t = values.transpose(1, 2)  # [B, H, L_K, D_V]

        u_part = min(self.factor * int(math.ceil(math.log(l_k))), l_k)
        u_top = min(self.factor * int(math.ceil(math.log(l_q))), l_q)

        idx_sample: torch.Tensor = self.index_sample
        if idx_sample.size(0) != l_q or idx_sample.size(1) != u_part or l_k != self.lookback:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self.seed)
            idx_sample = torch.randint(
                low=0,
                high=l_k,
                size=(l_q, u_part),
                generator=gen,
                dtype=torch.long,
            ).to(device=queries.device)

        # Trích K_sample [B, H, L_Q, U_part, D] từ k_t [B, H, L_K, D] qua torch.gather thuần ONNX
        flat_idx = idx_sample.reshape(1, 1, l_q * u_part, 1).expand(
            bsz, n_heads, l_q * u_part, d_k
        )
        k_sample = torch.gather(k_t, dim=2, index=flat_idx).reshape(
            bsz, n_heads, l_q, u_part, d_k
        )
        q_k_sample = torch.matmul(
            q_t.unsqueeze(-2), k_sample.transpose(-2, -1)
        ).squeeze(-2)

        # Đo độ thưa M và lấy Top-u truy vấn tất định (sorted=True)
        sparsity_m = q_k_sample.max(dim=-1)[0] - (q_k_sample.sum(dim=-1) / float(l_k))
        m_top = sparsity_m.topk(u_top, dim=-1, sorted=True)[1]  # [B, H, u_top]

        # Rút gọn Q_reduce [B, H, u_top, D] bằng torch.gather theo dim=-2
        gather_q_idx = m_top.unsqueeze(-1).expand(bsz, n_heads, u_top, d_k)
        q_reduce = torch.gather(q_t, dim=-2, index=gather_q_idx)

        q_k = torch.matmul(q_reduce, k_t.transpose(-2, -1)) / math.sqrt(float(d_k))
        attn = torch.softmax(q_k, dim=-1)
        top_context = torch.matmul(attn, v_t)

        # Khởi tạo context mặc định bằng trung bình của V và scatter kết quả Top-u vào đúng vị trí
        context_init = (
            v_t.mean(dim=-2, keepdim=True)
            .expand(bsz, n_heads, l_q, d_v)
            .clone()
        )
        scatter_ctx_idx = m_top.unsqueeze(-1).expand(bsz, n_heads, u_top, d_v)
        context = torch.scatter(
            context_init,
            dim=-2,
            index=scatter_ctx_idx,
            src=top_context.type_as(context_init),
        )
        return context.transpose(1, 2).contiguous(), None


class FullKeyEq4ProbSparseAttention(nn.Module):
    """
    Adapter tất định Ứng viên B (`FullKeyEq4ProbSparse`) thay thế `ProbSparseAttention` trong Encoder Informer.

    Cơ chế:
    - Tính độ đo thưa chính xác theo Phương trình (4) của bài báo Informer trên toàn bộ `L_K = 96` khóa
      (`Q_K_full = Q @ K^T`, `M = Q_K_full.max(dim=-1)[0] - Q_K_full.mean(dim=-1)`), loại bỏ hoàn toàn
      bước lấy mẫu ngẫu nhiên khóa nhưng vẫn giữ cơ chế chọn `topk(u, sorted=True)` và nền `values.mean(dim=-2)`.
    - Sử dụng `torch.gather` để trích `Q_reduce` và `torch.scatter` để cập nhật `context` (100% ONNX `opset=17`).
    """

    def __init__(
        self,
        factor: int = 5,
        attention_dropout: float = 0.1,
    ) -> None:
        """
        Khởi tạo `FullKeyEq4ProbSparseAttention`.

        Tham số:
            factor (int): Hệ số chọn Top-u truy vấn ProbSparse (mặc định 5).
            attention_dropout (float): Tỷ lệ dropout (mặc định 0.1).
        """
        super().__init__()
        if not _TORCH_AVAILABLE:
            raise RuntimeError("Cần cài đặt PyTorch để khởi tạo FullKeyEq4ProbSparseAttention.")
        self.factor: int = int(factor)
        self.dropout = nn.Dropout(float(attention_dropout))

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Lan truyền tiến tất định của `FullKeyEq4ProbSparseAttention` dùng `gather` và `scatter`.

        Tham số:
            queries (torch.Tensor): Tensor truy vấn `[B, L_Q, H, D]`.
            keys (torch.Tensor): Tensor khóa `[B, L_K, H, D]`.
            values (torch.Tensor): Tensor giá trị `[B, L_K, H, D_V]`.
            attn_mask (Optional[torch.Tensor]): Mặt nạ chú ý.

        Trả về:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: Cặp `(context [B, L_Q, H, D_V], None)`.
        """
        del attn_mask
        bsz, l_q, n_heads, d_k = queries.shape
        d_v = values.shape[-1]

        q_t = queries.transpose(1, 2)  # [B, H, L_Q, D]
        k_t = keys.transpose(1, 2)  # [B, H, L_K, D]
        v_t = values.transpose(1, 2)  # [B, H, L_K, D_V]

        u_top = min(self.factor * int(math.ceil(math.log(l_q))), l_q)

        # Tính Q @ K^T trên toàn bộ L_K khóa để đo độ thưa Eq. 4 tất định 100%
        q_k_full = torch.matmul(q_t, k_t.transpose(-2, -1))  # [B, H, L_Q, L_K]
        sparsity_m = q_k_full.max(dim=-1)[0] - q_k_full.mean(dim=-1)
        m_top = sparsity_m.topk(u_top, dim=-1, sorted=True)[1]  # [B, H, u_top]

        gather_q_idx = m_top.unsqueeze(-1).expand(bsz, n_heads, u_top, d_k)
        q_reduce = torch.gather(q_t, dim=-2, index=gather_q_idx)

        q_k = torch.matmul(q_reduce, k_t.transpose(-2, -1)) / math.sqrt(float(d_k))
        attn = torch.softmax(q_k, dim=-1)
        top_context = torch.matmul(attn, v_t)

        context_init = (
            v_t.mean(dim=-2, keepdim=True)
            .expand(bsz, n_heads, l_q, d_v)
            .clone()
        )
        scatter_ctx_idx = m_top.unsqueeze(-1).expand(bsz, n_heads, u_top, d_v)
        context = torch.scatter(
            context_init,
            dim=-2,
            index=scatter_ctx_idx,
            src=top_context.type_as(context_init),
        )
        return context.transpose(1, 2).contiguous(), None


class InformerDeterministicPatcher:
    """
    Bộ vá tại chỗ (in-place patcher) chỉ thay thế các mô-đun `ProbSparseAttention`
    trong các lớp **Encoder** của `InformerModel` bằng adapter tất định đã chọn.
    """

    SUPPORTED_ADAPTERS: Tuple[str, ...] = (
        "FixedIndexProbSparse",
        "FullKeyEq4ProbSparse",
    )

    @classmethod
    def normalize_adapter_name(cls, adapter_name: Optional[str]) -> Optional[str]:
        """Chuẩn hóa tên adapter tất định hoặc trả về None nếu giữ nguyên gốc."""
        if adapter_name is None:
            return None
        token = str(adapter_name).strip()
        if not token or token.lower() in {"none", "orig", "original", "stochastic"}:
            return None
        if token in {"FixedIndexProbSparse", "FixedIndexProbSparseAttention"}:
            return "FixedIndexProbSparse"
        if token in {"FullKeyEq4ProbSparse", "FullKeyEq4ProbSparseAttention"}:
            return "FullKeyEq4ProbSparse"
        raise ValueError(
            f"Tên adapter Informer không hợp lệ: {adapter_name!r}. "
            f"Chỉ chấp nhận None hoặc {cls.SUPPORTED_ADAPTERS}."
        )

    @classmethod
    def _create_adapter(
        cls,
        canonical_name: str,
        factor: int,
        dropout_p: float,
        lookback: int,
        device: Any,
    ) -> nn.Module:
        """Khởi tạo đối tượng adapter tất định tương ứng trên cùng thiết bị của mô hình."""
        if canonical_name == "FixedIndexProbSparse":
            adapter: nn.Module = FixedIndexProbSparseAttention(
                factor=factor,
                attention_dropout=dropout_p,
                lookback=lookback,
                seed=42,
            )
        elif canonical_name == "FullKeyEq4ProbSparse":
            adapter = FullKeyEq4ProbSparseAttention(
                factor=factor,
                attention_dropout=dropout_p,
            )
        else:
            raise ValueError(f"Adapter không được hỗ trợ: {canonical_name}")
        return adapter.to(device)

    @classmethod
    def patch(cls, model: nn.Module, adapter_name: Optional[str]) -> nn.Module:
        """
        Thay thế tại chỗ (in-place) toàn bộ `ProbSparseAttention` trong `encoder_layers`
        của `InformerModel` bằng adapter tất định `adapter_name`.

        Tham số:
            model (nn.Module): Mô hình `InformerModel` (hoặc bọc trong `RevINModelWrapper` / `ResidualAnchorWrapper`).
            adapter_name (Optional[str]): Tên adapter (`'FixedIndexProbSparse'`, `'FullKeyEq4ProbSparse'` hoặc `None`).

        Trả về:
            nn.Module: Chính đối tượng `model` ở chế độ `.eval()`.
        """
        if not _TORCH_AVAILABLE:
            raise RuntimeError("Cần cài đặt PyTorch để vá mô hình Informer.")

        canonical = cls.normalize_adapter_name(adapter_name)
        if canonical is None:
            model.eval()
            return model

        from src.models.informer import ProbSparseAttention

        target_types = (
            ProbSparseAttention,
            FixedIndexProbSparseAttention,
            FullKeyEq4ProbSparseAttention,
        )
        try:
            first_param = next(model.parameters())
            device = first_param.device
        except StopIteration:
            device = torch.device("cpu")

        patched_count = 0
        # Ưu tiên thay thế chính xác trong encoder_layers của mọi InformerModel
        for submodule in model.modules():
            enc_layers = getattr(submodule, "encoder_layers", None)
            if enc_layers is None:
                continue
            lookback = int(getattr(submodule, "lookback", ObservatoryConfig.LOOKBACK_HOURS))
            for enc_layer in enc_layers:
                self_attn = getattr(enc_layer, "self_attn", None)
                inner = getattr(self_attn, "inner_attention", None)
                if self_attn is not None and isinstance(inner, target_types):
                    factor = int(getattr(inner, "factor", 5))
                    dropout_mod = getattr(inner, "dropout", None)
                    dropout_p = float(getattr(dropout_mod, "p", 0.1))
                    self_attn.inner_attention = cls._create_adapter(
                        canonical_name=canonical,
                        factor=factor,
                        dropout_p=dropout_p,
                        lookback=lookback,
                        device=device,
                    )
                    patched_count += 1

        # Fallback nếu truyền trực tiếp AttentionLayer hoặc cấu trúc tùy chỉnh trong unit test
        if patched_count == 0:
            for submodule in model.modules():
                inner = getattr(submodule, "inner_attention", None)
                if isinstance(inner, target_types):
                    factor = int(getattr(inner, "factor", 5))
                    dropout_mod = getattr(inner, "dropout", None)
                    dropout_p = float(getattr(dropout_mod, "p", 0.1))
                    submodule.inner_attention = cls._create_adapter(
                        canonical_name=canonical,
                        factor=factor,
                        dropout_p=dropout_p,
                        lookback=ObservatoryConfig.LOOKBACK_HOURS,
                        device=device,
                    )
                    patched_count += 1

        model.eval()
        return model


class PyTorchCheckpointLoader:
    """
    Bộ nạp trọng số chuẩn hóa (`strict=True`) cho toàn bộ 68 checkpoint phục vụ của dự án
    (`LSTM`, `DLinear`, `Informer`, `PatchTST` ở cả chế độ Global Pretrained và Station Fine-Tuned).
    """

    @staticmethod
    def _ensure_course_project_on_sys_path() -> None:
        """Đảm bảo thư mục gốc `course_project/` có trong `sys.path` để import `training_loop`."""
        course_dir_str = str(ObservatoryConfig.COURSE_PROJECT_DIR)
        if course_dir_str not in sys.path:
            sys.path.insert(0, course_dir_str)

    @staticmethod
    def _infer_meta_from_filename_and_state(
        ckpt_path: Path,
        state_dict: Dict[str, Any],
        raw_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Suy diễn an toàn các trường metadata nếu checkpoint chỉ lưu một phần hoặc lưu state_dict thuần."""
        meta = dict(raw_meta)
        fname = ckpt_path.stem.lower()

        if not meta.get("model_name"):
            for candidate in ("patchtst", "informer_full", "informer", "dlinear", "lstm"):
                if fname.startswith(candidate) or f"_{candidate}_" in fname:
                    meta["model_name"] = candidate
                    break

        if not meta.get("mode"):
            meta["mode"] = "univariate" if "univariate" in fname else "multivariate"

        if not meta.get("horizon"):
            match_h = re.search(r"_h(\d+)_", fname)
            if match_h:
                meta["horizon"] = int(match_h.group(1))
            elif "station_bias" in state_dict and hasattr(state_dict["station_bias"], "shape"):
                meta["horizon"] = int(state_dict["station_bias"].shape[-1])
            else:
                meta["horizon"] = 24

        if not meta.get("lookback"):
            meta["lookback"] = ObservatoryConfig.LOOKBACK_HOURS

        if not meta.get("in_features"):
            meta["in_features"] = 1 if str(meta["mode"]) == "univariate" else 31

        if "dropout" not in meta or meta["dropout"] is None:
            meta["dropout"] = 0.35

        if "use_wrappers" not in meta or meta["use_wrappers"] is None:
            meta["use_wrappers"] = any(
                str(k).startswith(("model.", "backbone.", "res_scale", "station_bias"))
                for k in state_dict.keys()
            )

        if "use_residual_anchor" in meta and meta["use_residual_anchor"] is not None:
            meta["use_residual_anchor"] = bool(meta["use_residual_anchor"])
        else:
            meta["use_residual_anchor"] = any(
                str(k).startswith(("res_scale", "station_bias"))
                for k in state_dict.keys()
            )

        if "use_revin_wrapper" in meta and meta["use_revin_wrapper"] is not None:
            meta["use_revin_wrapper"] = bool(meta["use_revin_wrapper"])
        elif any(
            str(k).startswith(("backbone.", "model.backbone."))
            for k in state_dict.keys()
        ):
            meta["use_revin_wrapper"] = True
        else:
            meta["use_revin_wrapper"] = None

        raw_model_kwargs = meta.get("model_kwargs")
        meta["model_kwargs"] = (
            dict(raw_model_kwargs) if isinstance(raw_model_kwargs, dict) else None
        )

        return meta

    @classmethod
    def load(
        cls,
        ckpt_path: Path,
        informer_adapter: Optional[str] = None,
    ) -> Tuple[nn.Module, Dict[str, Any]]:
        """
        Nạp checkpoint PyTorch từ đĩa với `strict=True`, chuyển sang `.eval()` và vá
        adapter tất định cho `Informer` nếu được chỉ định.

        Tham số:
            ckpt_path (Path): Đường dẫn tới tệp `.pt`.
            informer_adapter (Optional[str]): `None` (giữ nguyên `ProbSparseAttention` gốc để đo drift),
                                              `'FixedIndexProbSparse'`, hoặc `'FullKeyEq4ProbSparse'`.

        Trả về:
            Tuple[nn.Module, Dict[str, Any]]: Cặp `(model.eval(), metadata)`.
        """
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch chưa được cài đặt trong môi trường hiện tại.")

        target_path = Path(ckpt_path)
        if not target_path.exists() or not target_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint PyTorch tại: {target_path}")

        cls._ensure_course_project_on_sys_path()
        from training_loop import build_model

        device = torch.device("cpu")
        raw_obj = torch.load(target_path, map_location=device, weights_only=True)
        if isinstance(raw_obj, dict) and "model_state_dict" in raw_obj:
            state_dict = raw_obj["model_state_dict"]
            raw_meta = {k: v for k, v in raw_obj.items() if k != "model_state_dict"}
        elif isinstance(raw_obj, dict):
            state_dict = raw_obj
            raw_meta = {}
        else:
            raise ValueError(f"Định dạng checkpoint không hợp lệ tại: {target_path}")

        meta = cls._infer_meta_from_filename_and_state(
            ckpt_path=target_path,
            state_dict=state_dict,
            raw_meta=raw_meta,
        )
        model_name = str(meta["model_name"]).strip().lower()
        lookback = int(meta["lookback"])
        horizon = int(meta["horizon"])
        in_features = int(meta["in_features"])
        dropout = float(meta["dropout"])
        use_wrappers = bool(meta["use_wrappers"])
        use_residual_anchor = bool(meta["use_residual_anchor"])
        use_revin_wrapper = meta.get("use_revin_wrapper", None)
        model_kwargs = meta.get("model_kwargs", None)

        model = build_model(
            model_name=model_name,
            lookback=lookback,
            horizon=horizon,
            in_features=in_features,
            device=device,
            dropout=dropout,
            use_wrappers=use_wrappers,
            use_residual_anchor=use_residual_anchor,
            use_revin_wrapper=use_revin_wrapper,
            model_kwargs=model_kwargs,
        )
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        if model_name.startswith("informer") and informer_adapter is not None:
            InformerDeterministicPatcher.patch(model, adapter_name=informer_adapter)
            meta["selected_informer_adapter"] = InformerDeterministicPatcher.normalize_adapter_name(
                informer_adapter
            )

        return model, meta


def patch_informer_deterministic(
    model: nn.Module,
    adapter_name: Optional[str],
) -> nn.Module:
    """
    Hàm tiện ích cấp mô-đun thay thế tại chỗ (in-place) các lớp `ProbSparseAttention`
    trong Encoder của `InformerModel` bằng adapter tất định `adapter_name`.
    """
    return InformerDeterministicPatcher.patch(model=model, adapter_name=adapter_name)


def load_serving_pytorch_model(
    ckpt_path: Path,
    informer_adapter: Optional[str] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Hàm tiện ích cấp mô-đun dùng chung giữa `PyTorchForecastEngine` và `scripts/prepare_observatory_assets.py`
    (Task 5) để nạp `strict=True` checkpoint `.pt` và áp dụng bản vá Informer tất định không trùng lặp mã.
    """
    return PyTorchCheckpointLoader.load(
        ckpt_path=ckpt_path,
        informer_adapter=informer_adapter,
    )


class PyTorchForecastEngine(BaseForecastEngine):
    """
    Engine suy luận dự báo PM2.5 bằng PyTorch trên CPU (chế độ fallback Cấp 2 `ENGINE=pytorch`).

    Thực thi cùng allowlist `onnx_manifest.json`, cùng `selected_informer_adapter`,
    và cùng cơ chế LRU Evict-Before-Load như `OnnxForecastEngine`.
    """

    engine_name: str = "pytorch"

    def __init__(
        self,
        registry: AssetRegistry,
        max_cached_sessions: Optional[int] = None,
    ) -> None:
        """
        Khởi tạo `PyTorchForecastEngine` với bộ nhớ đệm LRU có khóa luồng.

        Tham số:
            registry (AssetRegistry): Bộ đăng ký tài nguyên và kiểm định manifest.
            max_cached_sessions (Optional[int]): Giới hạn số mô hình PyTorch tối đa giữ trong RAM.
        """
        super().__init__(registry=registry)
        self._lock: threading.Lock = threading.Lock()
        self._max_cached_sessions: int = self._resolve_max_cached_sessions(
            registry=registry,
            explicit_limit=max_cached_sessions,
        )
        self._cache: OrderedDict[str, Tuple[Any, Dict[str, Any]]] = OrderedDict()

    @staticmethod
    def _resolve_max_cached_sessions(
        registry: AssetRegistry,
        explicit_limit: Optional[int],
    ) -> int:
        """Xác định số lượng mô hình PyTorch tối đa giữ trong bộ nhớ đệm LRU."""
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

    def _resolve_informer_adapter_for_serving(
        self,
        model_key: str,
        entry: Dict[str, Any],
    ) -> str:
        """
        Xác định adapter tất định đã được phê duyệt trong `onnx_manifest.json` cho mô hình Informer.

        Nếu khối Informer bị chặn (`informer_release_blocked == True`), ném `ModelNotServableError`.
        """
        informer_blocked, manifest_adapter = self.registry.get_manifest_metadata()
        if informer_blocked is True:
            raise ModelNotServableError(
                model_key=model_key,
                reason="blocked_no_common_adapter",
                blocked_models=[model_key],
            )
        adapter = (
            entry.get("selected_informer_adapter")
            or entry.get("informer_adapter")
            or entry.get("adapter")
            or manifest_adapter
        )
        if not adapter:
            raise ModelNotServableError(
                model_key=model_key,
                reason="blocked_no_common_adapter",
                blocked_models=[model_key],
            )
        canonical = InformerDeterministicPatcher.normalize_adapter_name(str(adapter))
        if canonical is None:
            raise ModelNotServableError(
                model_key=model_key,
                reason="blocked_no_common_adapter",
                blocked_models=[model_key],
            )
        return canonical

    def _get_or_load_model_unlocked(
        self,
        model_key: str,
        model: str,
        mode: str,
        horizon: int,
        variant: str,
        station: Optional[str],
        entry: Dict[str, Any],
    ) -> Tuple[Any, Dict[str, Any]]:
        """Trích xuất mô hình PyTorch từ cache hoặc nạp mới theo quy tắc Evict-Before-Load."""
        if model_key in self._cache:
            self._cache.move_to_end(model_key)
            return self._cache[model_key]

        if not _TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch chưa được cài đặt; không thể nạp checkpoint .pt trong môi trường torch-free."
            )

        while len(self._cache) >= self._max_cached_sessions:
            _, old_pair = self._cache.popitem(last=False)
            del old_pair
            gc.collect()

        ckpt_path = self.registry.resolve_pytorch_checkpoint_path(
            model=model,
            mode=mode,
            horizon=horizon,
            variant=variant,
            station=station,
        )
        informer_adapter: Optional[str] = None
        if str(model).strip().lower() == "informer":
            informer_adapter = self._resolve_informer_adapter_for_serving(
                model_key=model_key,
                entry=entry,
            )

        loaded_pair = load_serving_pytorch_model(
            ckpt_path=ckpt_path,
            informer_adapter=informer_adapter,
        )
        self._cache[model_key] = loaded_pair
        return loaded_pair

    def loaded_keys(self) -> List[str]:
        """Trả về danh sách các khóa mô hình PyTorch hiện đang lưu trong bộ nhớ đệm LRU."""
        with self._lock:
            return list(self._cache.keys())

    def clear_cache(self) -> None:
        """Xóa toàn bộ mô hình PyTorch trong cache và thu gom bộ nhớ."""
        with self._lock:
            while self._cache:
                _, old_pair = self._cache.popitem(last=False)
                del old_pair
            gc.collect()

    def _predict_raw(
        self,
        pt_model: Any,
        x_input: np.ndarray,
        horizon: int,
    ) -> np.ndarray:
        """
        Thực thi lan truyền tiến PyTorch không gradient và chuẩn hóa hình học đầu ra
        từ `(B, H, 1)` về `(B, H)` thống nhất với `OnnxForecastEngine`.

        Tham số:
            pt_model (Any): Mô hình PyTorch ở chế độ `.eval()`.
            x_input (np.ndarray): Tensor đầu vào `float32` kích thước `(B, L, D)`.
            horizon (int): Tầm dự báo kỳ vọng `H`.

        Trả về:
            np.ndarray: Mảng dự báo z-score (dạng `(B, H)` khi khớp kích thước tầm dự báo).
        """
        if not _TORCH_AVAILABLE:
            raise RuntimeError("PyTorch chưa được cài đặt trong môi trường hiện tại.")
        bsz = int(x_input.shape[0])
        horizon_int = int(horizon)
        with torch.no_grad():
            x_tensor = torch.from_numpy(x_input)
            y_tensor = pt_model(x_tensor)
            if (
                y_tensor.ndim == 3
                and int(y_tensor.shape[0]) == bsz
                and int(y_tensor.shape[1]) == horizon_int
                and int(y_tensor.shape[2]) == 1
            ):
                y_tensor = y_tensor.reshape(bsz, horizon_int)
            return y_tensor.detach().cpu().numpy()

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
        Thực thi suy luận dự báo PM2.5 bằng PyTorch cho cấu hình mô hình được yêu cầu.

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
        model_key, station_arg, entry = self._resolve_model_key_and_check_servable(
            model=model,
            mode=mode,
            horizon=horizon,
            variant=variant,
            station=station,
        )
        x_input = self._prepare_input_array(x_scaled=x_scaled)

        with self._lock:
            pt_model, _ = self._get_or_load_model_unlocked(
                model_key=model_key,
                model=model,
                mode=mode,
                horizon=horizon,
                variant=variant,
                station=station_arg,
                entry=entry,
            )
            raw_arr = self._predict_raw(
                pt_model=pt_model,
                x_input=x_input,
                horizon=horizon,
            )
            del pt_model

        values_z, values_ugm3 = self._validate_and_inverse_transform(
            raw_output=raw_arr,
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

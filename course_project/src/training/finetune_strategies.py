"""Mô-đun OOP cài đặt 4 chiến lược Fine-Tuning cho dự báo PM2.5 theo từng trạm (BPM25_T0304).

Bao gồm đầy đủ 4 phương pháp đối chứng (Cách B) và chế độ kết hợp `hybrid`:
1. `head_only`: Đóng băng backbone, chỉ cập nhật lớp đầu ra / adapter trạm với loss đồng nhất.
2. `discriminative_lr`: Mở khóa toàn bộ mạng với 2 tốc độ học (`head_lr` và `head_lr * backbone_lr_ratio`).
3. `gradual_unfreeze`: Mở khóa 2 giai đoạn (Pha 1: chỉ head; Pha 2: mở thêm tầng Encoder/LSTM trên cùng).
4. `lora_l2sp`: Gắn adapter bậc thấp `LoRALinear` vào các lớp chiếu Attention + điều chuẩn `L2SPRegularizer`
   phạt `||θ - θ_pretrain||²` và tự động gộp ngược về `nn.Linear` chuẩn (`merge_and_unload`) trước khi lưu `.pt`
   nhằm bảo toàn 100% tương thích `strict=True` cho `ArtifactResolver`, WP04 (SHAP/IG) và WP05 (ONNX).

Tuân thủ 100% OOP, Docstring & Comment Tiếng Việt theo hiến pháp `AGENTS.md`.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_FINETUNE_STRATEGIES: Tuple[str, ...] = (
    "head_only",
    "discriminative_lr",
    "gradual_unfreeze",
    "lora_l2sp",
    "hybrid",
)

BENCHMARK_FOUR_STRATEGIES: Tuple[str, ...] = (
    "head_only",
    "discriminative_lr",
    "gradual_unfreeze",
    "lora_l2sp",
)


class L2SPRegularizer:
    """Bộ điều chuẩn L2-SP (Starting Point) kéo trọng số bám gần điểm pretrain θ_0 thay vì về 0.

    Giúp ngăn hiện tượng quên thảm họa (Catastrophic Forgetting) khi fine-tune
    mô hình toàn cục trên dữ liệu ít hơn của từng trạm quan trắc riêng lẻ.
    """

    def __init__(self, model: nn.Module, alpha: float = 1e-3) -> None:
        """Khởi tạo bản chụp trọng số pretrain θ_0 cho mọi tham số có `requires_grad=True`.

        Tham số:
            model (nn.Module): Mô hình PyTorch vừa nạp trọng số pretrain.
            alpha (float): Hệ số phạt L2-SP (mặc định 1e-3; <= 0 để tắt).
        """
        self.alpha = float(alpha)
        self.reference_params: Dict[str, torch.Tensor] = {}
        self.refresh(model)

    def refresh(self, model: nn.Module) -> int:
        """Cập nhật bản chụp θ_0 cho mọi tham số đang được phép huấn luyện.

        Tham số:
            model (nn.Module): Mô hình cần chụp trạng thái hiện tại làm gốc tham chiếu.

        Trả về:
            int: Số lượng tensor tham số đã được lưu vào bộ tham chiếu.
        """
        self.reference_params = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad and "lora_" not in name.lower()
        }
        return len(self.reference_params)

    def compute_penalty(self, model: nn.Module) -> torch.Tensor:
        """Tính đại lượng phạt khả vi `alpha * sum(||θ - θ_0||²)` trên đúng thiết bị mô hình.

        Tham số:
            model (nn.Module): Mô hình đang trong bước lan truyền thuận.

        Trả về:
            torch.Tensor: Giá trị scalar khả vi cộng trực tiếp vào hàm mất mát huấn luyện.
        """
        ref_param = next(model.parameters(), None)
        device = ref_param.device if ref_param is not None else torch.device("cpu")
        dtype = ref_param.dtype if ref_param is not None else torch.float32

        if self.alpha <= 0.0 or not self.reference_params:
            return torch.zeros((), device=device, dtype=dtype)

        total: Optional[torch.Tensor] = None
        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self.reference_params:
                continue
            ref = self.reference_params[name].to(device=param.device, dtype=param.dtype)
            diff_sq = (param - ref).pow(2).sum()
            total = diff_sq if total is None else (total + diff_sq)

        if total is None:
            return torch.zeros((), device=device, dtype=dtype)
        return total * self.alpha


class LoRALinear(nn.Module):
    """Lớp Linear bọc Adapter bậc thấp (Low-Rank Adaptation) tương thích gộp trọng số nguyên bản.

    Tính toán `y = W_0 x + b + (alpha / r) * B(A(dropout(x)))` với `B` khởi tạo bằng 0
    để tại epoch 0 đầu ra khớp tuyệt đối 100% mô hình pretrain gốc.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.05,
    ) -> None:
        """Khởi tạo lớp LoRALinear bọc quanh một `nn.Linear` sẵn có.

        Tham số:
            base_layer (nn.Linear): Lớp tuyến tính pretrain gốc sẽ bị đóng băng.
            rank (int): Hạng phân rã thấp `r` (mặc định 4).
            alpha (float): Hệ số tỷ lệ `alpha` (mặc định 8.0).
            dropout (float): Tỷ lệ dropout nhẹ trước nhánh LoRA (mặc định 0.05).
        """
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank phải > 0, nhận được: {rank}.")

        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.rank = int(min(rank, self.in_features, self.out_features))
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)

        self.base_layer = base_layer
        for param in self.base_layer.parameters():
            param.requires_grad = False

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Parameter(
            torch.empty(self.rank, self.in_features, device=device, dtype=dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(self.out_features, self.rank, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lan truyền tiến kết hợp nhánh gốc đóng băng và nhánh phần dư bậc thấp."""
        base_out = self.base_layer(x)
        dropped = self.lora_dropout(x)
        lora_hidden = F.linear(dropped, self.lora_a)
        lora_out = F.linear(lora_hidden, self.lora_b) * self.scaling
        return base_out + lora_out

    def merged_weight(self) -> torch.Tensor:
        """Tính ma trận trọng số đã gộp `W_0 + (alpha / r) * B @ A`."""
        delta_w = (self.lora_b.detach() @ self.lora_a.detach()) * self.scaling
        return (self.base_layer.weight.detach() + delta_w).to(
            dtype=self.base_layer.weight.dtype,
            device=self.base_layer.weight.device,
        )

    def merge_to_linear(self) -> nn.Linear:
        """Gộp LoRA vào một lớp `nn.Linear` chuẩn có cùng hình dạng và thiết bị."""
        has_bias = self.base_layer.bias is not None
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=has_bias,
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self.merged_weight())
            if has_bias and self.base_layer.bias is not None:
                merged.bias.copy_(self.base_layer.bias.detach())
        return merged


class LoRAAdapterManager:
    """Trình quản lý gắn, xuất state_dict hợp nhất và tháo dỡ `LoRALinear` cho cả 4 kiến trúc."""

    _TARGET_RULES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
        # (tiền tố vùng được phép gắn, tên hậu tố lớp Linear đích)
        "patchtst": (("encoder_layers",), ("qkv_proj", "out_proj")),
        "informer": (
            ("encoder_layers",),
            ("query_projection", "key_projection", "value_projection", "out_projection"),
        ),
        "informer_full": (
            ("encoder_layers",),
            ("query_projection", "key_projection", "value_projection", "out_projection"),
        ),
        "lstm": (("",), ("linear_projection", "fc", "output_projection")),
        "dlinear": (("",), ("linear_seasonal", "linear_trend", "projection_pm25")),
    }

    @classmethod
    def _matches_target(cls, full_name: str, model_name: str) -> bool:
        """Kiểm tra một đường dẫn module con có thuộc danh sách gắn LoRA của kiến trúc hay không."""
        key = model_name.strip().lower()
        scope_prefixes, leaf_names = cls._TARGET_RULES.get(
            key, (("encoder_layers",), ("qkv_proj", "out_proj", "query_projection", "value_projection"))
        )
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf not in leaf_names:
            return False
        return any(prefix == "" or prefix in full_name for prefix in scope_prefixes)

    @classmethod
    def inject(
        cls,
        model: nn.Module,
        model_name: str,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.05,
    ) -> int:
        """Thay thế chọn lọc các lớp `nn.Linear` mục tiêu bằng `LoRALinear`.

        Tham số:
            model (nn.Module): Mô hình PyTorch cần gắn LoRA.
            model_name (str): Tên kiến trúc (`patchtst`, `informer`, `lstm`, `dlinear`).
            rank (int): Hạng bậc thấp `r`.
            alpha (float): Hệ số tỷ lệ `alpha`.
            dropout (float): Tỷ lệ dropout nhánh LoRA.

        Trả về:
            int: Tổng số lớp `nn.Linear` đã được gắn adapter LoRA.
        """
        targets: List[Tuple[nn.Module, str, nn.Linear]] = []
        for full_name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not cls._matches_target(full_name, model_name):
                continue
            parent_path, _, attr_name = full_name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            if isinstance(parent, LoRALinear):
                continue
            targets.append((parent, attr_name, module))

        for parent, attr_name, linear_mod in targets:
            setattr(
                parent,
                attr_name,
                LoRALinear(
                    base_layer=linear_mod,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                ),
            )
        return len(targets)

    @classmethod
    def export_merged_state_dict(cls, model: nn.Module) -> Dict[str, torch.Tensor]:
        """Xuất `state_dict` đã gộp sẵn LoRA về khóa `nn.Linear` chuẩn mà không làm biến đổi mô hình đang train.

        Tham số:
            model (nn.Module): Mô hình hiện tại (có thể đang chứa `LoRALinear`).

        Trả về:
            Dict[str, torch.Tensor]: Từ điển trọng số tương thích 100% `strict=True` với kiến trúc gốc.
        """
        lora_modules: Dict[str, LoRALinear] = {
            name: mod
            for name, mod in model.named_modules()
            if isinstance(mod, LoRALinear)
        }
        if not lora_modules:
            return {k: v.detach().clone() for k, v in model.state_dict().items()}

        merged_sd: Dict[str, torch.Tensor] = {}
        raw_sd = model.state_dict()
        for key, tensor in raw_sd.items():
            matched_prefix: Optional[str] = None
            for prefix in lora_modules:
                if key.startswith(f"{prefix}."):
                    matched_prefix = prefix
                    break

            if matched_prefix is None:
                merged_sd[key] = tensor.detach().clone()
                continue

            sub_key = key[len(matched_prefix) + 1 :]
            lora_mod = lora_modules[matched_prefix]
            if sub_key == "base_layer.weight":
                merged_sd[f"{matched_prefix}.weight"] = lora_mod.merged_weight().clone()
            elif sub_key == "base_layer.bias":
                merged_sd[f"{matched_prefix}.bias"] = tensor.detach().clone()
            # Bỏ qua lora_a / lora_b vì đã gộp thẳng vào .weight chuẩn

        return merged_sd

    @classmethod
    def merge_and_unload(cls, model: nn.Module) -> int:
        """Gộp toàn bộ `LoRALinear` trở lại `nn.Linear` gốc ngay trên mô hình.

        Tham số:
            model (nn.Module): Mô hình đang chứa `LoRALinear`.

        Trả về:
            int: Số lớp `LoRALinear` đã được gộp và tháo dỡ thành công.
        """
        targets: List[Tuple[nn.Module, str, LoRALinear]] = []
        for full_name, module in model.named_modules():
            if not isinstance(module, LoRALinear):
                continue
            parent_path, _, attr_name = full_name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            targets.append((parent, attr_name, module))

        for parent, attr_name, lora_mod in targets:
            setattr(parent, attr_name, lora_mod.merge_to_linear())
        return len(targets)


class FineTuneStrategyConfigurator:
    """Bộ điều phối chọn lớp trainable theo từng chiến lược Fine-tuning (Strategy Pattern)."""

    _DEFAULT_HEAD_KEYWORDS: Dict[str, Tuple[str, ...]] = {
        "lstm": (
            "linear_projection",
            "fc",
            "head",
            "output_projection",
            "affine_weight",
            "affine_bias",
            "res_scale",
            "station_bias",
        ),
        "dlinear": (
            "linear_seasonal",
            "linear_trend",
            "projection_pm25",
            "res_scale",
            "station_bias",
        ),
        "informer": (
            "projection.0",
            "projection.3",
            "decoder_layers",
            "decoder_norm",
            "horizon_queries",
            "affine_weight",
            "affine_bias",
            "head",
            "res_scale",
            "station_bias",
        ),
        "informer_full": (
            "projection.0",
            "projection.3",
            "decoder_layers",
            "decoder_norm",
            "horizon_queries",
            "affine_weight",
            "affine_bias",
            "head",
            "res_scale",
            "station_bias",
        ),
        "patchtst": (
            "head_linear",
            "head_mlp",
            "head_dropout",
            "temporal_head",
            "exo_fusion",
            "channel_mixer",
            "revin",
            "res_scale",
            "station_bias",
        ),
    }

    @classmethod
    def get_head_keywords(
        cls, model_name: str, custom_keywords: Optional[Sequence[str]] = None
    ) -> Tuple[str, ...]:
        """Lấy tập từ khóa khớp chính xác lớp đầu ra của kiến trúc."""
        if custom_keywords is not None:
            return tuple(custom_keywords)
        return cls._DEFAULT_HEAD_KEYWORDS.get(
            model_name.strip().lower(),
            ("head", "fc", "projection.0", "projection.3", "res_scale", "station_bias"),
        )

    @classmethod
    def configure_head_only(
        cls,
        model: nn.Module,
        model_name: str,
        head_keywords: Optional[Sequence[str]] = None,
    ) -> int:
        """Chiến lược 1 (`head_only`): Đóng băng toàn bộ backbone, chỉ mở khóa đầu dự báo."""
        for param in model.parameters():
            param.requires_grad = False

        keywords = cls.get_head_keywords(model_name, head_keywords)
        unfrozen = 0
        for name, param in model.named_parameters():
            if any(kw in name.lower() for kw in keywords):
                param.requires_grad = True
                unfrozen += 1

        if unfrozen == 0:
            for param in model.parameters():
                param.requires_grad = True

        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    @classmethod
    def configure_discriminative_lr(cls, model: nn.Module) -> int:
        """Chiến lược 2 (`discriminative_lr`): Mở khóa toàn bộ mạng để dùng 2 tốc độ học."""
        for param in model.parameters():
            param.requires_grad = True
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    @classmethod
    def configure_gradual_unfreeze_stage2(
        cls,
        model: nn.Module,
        model_name: str,
        head_keywords: Optional[Sequence[str]] = None,
        top_layers: int = 1,
    ) -> int:
        """Chiến lược 3 (`gradual_unfreeze` - Pha 2): Giữ head và chỉ mở `top_layers` tầng trên cùng."""
        cls.configure_head_only(model, model_name=model_name, head_keywords=head_keywords)
        top_layers = max(1, int(top_layers))
        m_key = model_name.strip().lower()

        # Tìm các chỉ số encoder_layers.{idx} (PatchTST, Informer)
        enc_indices = sorted(
            {
                int(match.group(1))
                for name, _ in model.named_parameters()
                for match in [re.search(r"encoder_layers\.(\d+)\.", name)]
                if match is not None
            }
        )
        if enc_indices:
            selected_indices = set(enc_indices[-top_layers:])
            for name, param in model.named_parameters():
                match = re.search(r"encoder_layers\.(\d+)\.", name)
                if (match is not None and int(match.group(1)) in selected_indices) or (
                    "encoder_norm" in name.lower()
                ):
                    param.requires_grad = True
            return sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Với LSTM: chỉ mở tầng recurrent trên cùng (_l{last})
        if m_key == "lstm":
            lstm_layers = sorted(
                {
                    int(match.group(1))
                    for name, _ in model.named_parameters()
                    for match in [re.search(r"_l(\d+)$", name)]
                    if match is not None
                }
            )
            if lstm_layers:
                selected_l = set(lstm_layers[-top_layers:])
                for name, param in model.named_parameters():
                    match = re.search(r"_l(\d+)$", name)
                    if match is not None and int(match.group(1)) in selected_l:
                        param.requires_grad = True
            return sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Với DLinear (kiến trúc tuyến tính nông): mở toàn bộ các tầng phân rã
        if m_key == "dlinear":
            for param in model.parameters():
                param.requires_grad = True

        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    @classmethod
    def configure_lora_l2sp(
        cls,
        model: nn.Module,
        model_name: str,
        head_keywords: Optional[Sequence[str]] = None,
        rank: int = 4,
        alpha: float = 8.0,
        lora_dropout: float = 0.05,
    ) -> Tuple[int, int]:
        """Chiến lược 4 (`lora_l2sp`): Đóng băng backbone, mở khóa head và gắn LoRA vào Attention."""
        cls.configure_head_only(model, model_name=model_name, head_keywords=head_keywords)
        injected = LoRAAdapterManager.inject(
            model=model,
            model_name=model_name,
            rank=rank,
            alpha=alpha,
            dropout=lora_dropout,
        )
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return trainable, injected

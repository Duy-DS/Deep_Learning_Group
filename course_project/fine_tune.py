"""
T0304 — Fine-Tuning mô hình Pre-trained cho từng trạm quan trắc PM2.5 Bắc Kinh:
- Tích hợp đọc cả checkpoint của WP03 (`outputs/checkpoints/global/`) lẫn
  checkpoint Baseline của WP02 (`train_baseline.py` -> `checkpoints/`).
- Sửa dứt điểm lỗi khớp tên lớp đầu ra (`linear_projection` của LSTM, `projection_pm25`/
  `linear_*` của DLinear, `decoder_layers`/`horizon_queries`/`projection` của Informer,
  `head_linear`/`head_mlp`/`exo_fusion`/`revin` của PatchTST).
- Hỗ trợ Discriminative Learning Rate (`backbone_lr_ratio`) khi mở khóa backbone và
  Decoupled AdamW Weight Decay.
- Chọn checkpoint và Early Stopping cân bằng mùa (`balanced_dev`: 50% `train_dev` Đông-Xuân
  + 50% `dev` Hè) để khắc phục tình trạng fine-tune trên Hè làm giảm chất lượng trên Đông.
- Đánh giá chuẩn hóa thông qua `MetricsCalculator` từ `utils_metrics.py` kèm chẩn đoán đỉnh.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data_pipeline.dataset import make_sliding_windows
from src.data_pipeline.preprocess import TARGET_COL
from src.training.finetune_strategies import (
    BENCHMARK_FOUR_STRATEGIES,
    VALID_FINETUNE_STRATEGIES,
    FineTuneStrategyConfigurator,
    L2SPRegularizer,
    LoRAAdapterManager,
)
from training_loop import (
    ALL_SPLITS,
    ALL_SUPPORTED_MODELS,
    DEFAULT_MODELS,
    apply_yaml_config,
    build_criterion,
    build_model,
    compute_loader_target_variance,
    compute_selection_score,
    evaluate,
    load_and_prepare_wp01_splits,
    load_model_configs,
    set_seed,
    train_one_epoch,
)
from utils_metrics import MetricsCalculator


def load_and_scale_with_wp01(
    data_dir: str | Path,
    mode: str,
    scaler_path: Path,
) -> Tuple[Dict[str, pd.DataFrame], StandardScaler, List[str]]:
    """Nạp 4 tập từ WP01 và đảm bảo không chuẩn hóa 2 lần."""
    return load_and_prepare_wp01_splits(
        data_dir=data_dir,
        mode=mode,
        scaler_save_path=scaler_path,
    )


def build_single_station_loaders(
    scaled_splits: Dict[str, pd.DataFrame],
    station: str,
    feature_cols: List[str],
    lookback: int = 96,
    horizon: int = 24,
    stride: int = 2,
    batch_size: int = 256,
    use_pin_memory: bool = False,
    seed: int = 42,
) -> Dict[str, DataLoader]:
    """Tạo đầy đủ 4 DataLoader (train, train_dev, dev, test) cho riêng 1 trạm từ dữ liệu WP01."""
    # TensorDataset nằm sẵn trong RAM -> num_workers=0 tránh tạo 12x4x4 tiến trình fork gây OOM RAM
    num_workers = 0
    loaders: Dict[str, DataLoader] = {}

    for split_name in ALL_SPLITS:
        st_df = scaled_splits[split_name]
        st_df = st_df[st_df["station"] == station].reset_index(drop=True)
        current_stride = stride if split_name == "train" else 1

        X, y = make_sliding_windows(
            st_df,
            feature_cols=feature_cols,
            target_col=TARGET_COL,
            lookback=lookback,
            horizon=horizon,
            stride=current_stride,
        )
        if len(X) == 0:
            raise ValueError(
                f"Trạm '{station}' không đủ dữ liệu tạo cửa sổ cho tập '{split_name}' (L={lookback}, H={horizon})."
            )
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        dl_generator = (
            torch.Generator().manual_seed(seed) if split_name == "train" else None
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            drop_last=False,
            pin_memory=use_pin_memory,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
            generator=dl_generator,
        )
    return loaders


def resolve_station_ids(
    scaled_splits: Dict[str, pd.DataFrame],
    expected_count: Optional[int] = None,
) -> List[str]:
    """Đọc động và kiểm tra danh sách trạm từ các split dữ liệu WP01.

    Tham số:
        scaled_splits (Dict[str, pd.DataFrame]): Các split đã nạp từ WP01.
        expected_count (Optional[int]): Số trạm khai báo trong cấu hình; nếu có,
            số lượng trạm thực tế phải khớp chính xác.

    Trả về:
        List[str]: Danh sách trạm duy nhất, sắp xếp ổn định theo tên.

    Ngoại lệ:
        ValueError: Nếu thiếu cột `station`, train rỗng, split lệch danh sách trạm,
            hoặc số trạm thực tế không khớp cấu hình.
    """
    missing_splits = [name for name in ALL_SPLITS if name not in scaled_splits]
    if missing_splits:
        raise ValueError(f"Thiếu split dữ liệu để kiểm tra station: {missing_splits}.")

    stations_by_split: Dict[str, List[str]] = {}
    for split_name in ALL_SPLITS:
        frame = scaled_splits[split_name]
        if "station" not in frame.columns:
            raise ValueError(f"Split '{split_name}' thiếu cột 'station'.")
        stations_by_split[split_name] = sorted(
            frame["station"].dropna().astype(str).unique().tolist()
        )

    station_ids = stations_by_split["train"]
    if not station_ids:
        raise ValueError("Tập train không có station hợp lệ để fine-tune.")

    inconsistent_splits = {
        split_name: split_stations
        for split_name, split_stations in stations_by_split.items()
        if split_stations != station_ids
    }
    if inconsistent_splits:
        raise ValueError(
            "Danh sách station phải nhất quán giữa các split; "
            f"train={station_ids}, split_lệch={inconsistent_splits}."
        )

    if expected_count is not None and len(station_ids) != expected_count:
        raise ValueError(
            "Số station trong dữ liệu không khớp cấu hình: "
            f"num_stations={expected_count}, thực tế={len(station_ids)}, "
            f"station_ids={station_ids}."
        )
    return station_ids


def _get_head_keywords(model_name: str) -> Tuple[str, ...]:
    """Trả về tập từ khóa khớp chính xác các lớp đầu ra / adapter thích nghi theo trạm."""
    return {
        "lstm": (
            "linear_projection",
            "fc",
            "head",
            "output_projection",
            "weight_ih_l1",
            "weight_hh_l1",
            "bias_ih_l1",
            "bias_hh_l1",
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
            # Dùng "projection.0" / "projection.3" thay cho "projection" (quá rộng)
            # để tránh vô tình mở khóa query_projection / key_projection / value_projection
            # / out_projection bên trong các lớp Attention — gây catastrophic forgetting.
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
    }.get(
        model_name.strip().lower(),
        ("head", "fc", "projection", "linear", "revin", "res_scale", "station_bias"),
    )


def configure_trainable_layers(
    model: nn.Module,
    model_name: str,
    freeze_backbone: bool = True,
    use_wrappers: bool = True,
) -> int:
    """
    Cấu hình các lớp được phép cập nhật khi Fine-tuning:
    - Khớp chính xác tên lớp thực tế của cả 4 kiến trúc (`LSTM`, `DLinear`, `Informer`, `PatchTST`).
    - Trả về tổng số tham số scalar có `requires_grad=True`.
    """
    del use_wrappers
    for param in model.parameters():
        param.requires_grad = True

    if not freeze_backbone:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    for param in model.parameters():
        param.requires_grad = False

    head_keywords = _get_head_keywords(model_name)
    unfrozen_tensors = 0
    for param_name, param in model.named_parameters():
        if any(key in param_name.lower() for key in head_keywords):
            param.requires_grad = True
            unfrozen_tensors += 1

    if unfrozen_tensors == 0:
        for param in model.parameters():
            param.requires_grad = True

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_finetune_param_groups(
    model: nn.Module,
    model_name: str,
    lr: float,
    weight_decay: float,
    freeze_backbone: bool = True,
    backbone_lr_ratio: float = 0.1,
) -> List[Dict[str, Any]]:
    """
    Tạo nhóm tham số AdamW cho Fine-tuning với Decoupled Weight Decay và
    Discriminative LR (head học tốc độ `lr`, backbone học `lr * backbone_lr_ratio` khi mở khóa).
    """
    head_keywords = _get_head_keywords(model_name)
    no_decay_tokens = (
        "bias",
        "norm",
        "revin",
        "affine_weight",
        "affine_bias",
        "pos_embedding",
        "horizon_queries",
        "res_scale",
        "station_bias",
    )
    head_decay: List[nn.Parameter] = []
    head_no_decay: List[nn.Parameter] = []
    bb_decay: List[nn.Parameter] = []
    bb_no_decay: List[nn.Parameter] = []

    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower = param_name.lower()
        is_no_decay = param.ndim < 2 or any(tok in lower for tok in no_decay_tokens)
        is_head = freeze_backbone or any(key in lower for key in head_keywords)
        if is_head:
            (head_no_decay if is_no_decay else head_decay).append(param)
        else:
            (bb_no_decay if is_no_decay else bb_decay).append(param)

    groups: List[Dict[str, Any]] = []
    if head_decay:
        groups.append({"params": head_decay, "lr": lr, "weight_decay": weight_decay})
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": lr, "weight_decay": 0.0})
    bb_lr = lr * max(0.01, float(backbone_lr_ratio))
    if bb_decay:
        groups.append({"params": bb_decay, "lr": bb_lr, "weight_decay": weight_decay})
    if bb_no_decay:
        groups.append({"params": bb_no_decay, "lr": bb_lr, "weight_decay": 0.0})
    return groups


def extract_state_dict(
    ckpt_path: Path, device: torch.device
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object], bool, bool]:
    """
    Trích xuất an toàn `(model_state_dict, metadata, use_wrappers, use_residual_anchor)`.
    Tự động nhận diện cả checkpoint mới v2 (`use_residual_anchor=False`), checkpoint WP03 cũ
    (có `res_scale`) lẫn checkpoint WP02 Baseline (`use_wrappers=False`).
    """
    raw_obj = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(raw_obj, dict) and "model_state_dict" in raw_obj:
        meta = {k: v for k, v in raw_obj.items() if k != "model_state_dict"}
        state_dict = raw_obj["model_state_dict"]
        use_wrappers = bool(meta.get("use_wrappers", True))
        if "use_residual_anchor" in meta:
            use_residual_anchor = bool(meta["use_residual_anchor"])
        else:
            use_residual_anchor = any(
                k in {"res_scale", "station_bias"} for k in state_dict.keys()
            )
        return state_dict, meta, use_wrappers, use_residual_anchor

    # WP02 BaselineTrainer lưu trực tiếp model.state_dict()
    state_dict = raw_obj
    has_wrapper_keys = any(
        k.startswith(("model.", "backbone.", "res_scale", "station_bias"))
        for k in state_dict.keys()
    )
    has_res_anchor = any(k in {"res_scale", "station_bias"} for k in state_dict.keys())
    return state_dict, {}, has_wrapper_keys, has_res_anchor


def resolve_pretrained_checkpoint(
    model_name: str,
    mode: str,
    horizon: int,
    seed: int,
    ckpt_source: Literal["wp03", "wp02"],
    global_ckpt_dir: Path,
    wp02_ckpt_dir: Path,
) -> Path:
    """Tìm đường dẫn checkpoint nguồn từ WP03 (ưu tiên gắn _seed{seed}) hoặc WP02 Baseline."""
    if ckpt_source == "wp03":
        seed_ckpt = (
            global_ckpt_dir / f"{model_name}_{mode}_H{horizon}_seed{seed}_pretrained.pt"
        )
        if seed_ckpt.exists():
            return seed_ckpt
        legacy_ckpt = global_ckpt_dir / f"{model_name}_{mode}_H{horizon}_pretrained.pt"
        return legacy_ckpt if legacy_ckpt.exists() else seed_ckpt

    candidates = [
        wp02_ckpt_dir / f"{model_name.lower()}_h{horizon}_seed{seed}_best.pth",
        Path("checkpoints") / f"{model_name.lower()}_h{horizon}_seed{seed}_best.pth",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def _train_one_epoch_finetune(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    max_grad_norm: float = 1.0,
    max_batches: Optional[int] = None,
    l2sp_regularizer: Optional[L2SPRegularizer] = None,
) -> float:
    """Huấn luyện 1 epoch fine-tuning, hỗ trợ cộng thêm phạt L2-SP kéo trọng số về điểm pretrain."""
    if l2sp_regularizer is None or l2sp_regularizer.alpha <= 0.0:
        return train_one_epoch(
            model=model,
            dataloader=dataloader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            scheduler=scheduler,
            max_grad_norm=max_grad_norm,
            max_batches=max_batches,
        )

    model.train()
    use_amp = device.type == "cuda"
    total_loss = 0.0
    total_samples = 0

    for batch_idx, (batch_x, batch_y) in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            preds = model(batch_x)
            if preds.ndim == 3 and preds.size(-1) == 1 and batch_y.ndim == 2:
                preds_loss = preds.squeeze(-1)
            else:
                preds_loss = preds
            base_loss = criterion(preds_loss, batch_y)
            l2sp_pen = l2sp_regularizer.compute_penalty(model)
            loss = base_loss + l2sp_pen

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_grad_norm
        )
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        bsz = batch_x.size(0)
        total_loss += float(loss.detach().item()) * bsz
        total_samples += bsz

    return total_loss / max(1, total_samples)


def finetune_single_station(
    model_name: str,
    station: str,
    station_loaders: Dict[str, DataLoader],
    pretrained_ckpt: str | Path,
    in_features: int,
    feature_cols: Optional[List[str]] = None,
    lookback: int = 96,
    horizon: int = 24,
    mode: str = "multivariate",
    epochs: int = 15,
    lr: float = 1.5e-4,
    backbone_lr_ratio: float = 0.05,
    weight_decay: float = 1e-3,
    patience: int = 5,
    loss_fn: str = "mse",
    huber_delta: float = 2.5,
    peak_threshold_z: float = 0.84,
    peak_alpha: float = 0.15,
    diff_weight: float = 0.05,
    peak_max_weight: float = 3.0,
    val_selection_mode: str = "balanced_dev",
    freeze_backbone: bool = True,
    strategy: Optional[str] = None,
    stage1_epochs: int = 4,
    unfreeze_top_layers: int = 1,
    l2sp_alpha: float = 1e-3,
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    lora_dropout: float = 0.05,
    model_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    target_mean: Optional[float] = None,
    target_scale: Optional[float] = None,
    spike_threshold_ugm3: float = 150.0,
    station_ckpt_dir: str | Path = "outputs/checkpoints/stations",
    log_dir: str | Path = "outputs/logs",
    seed: int = 42,
    device: Optional[torch.device] = None,
    metrics_calc: Optional[MetricsCalculator] = None,
    limit_train_batches: Optional[int] = None,
    limit_val_batches: Optional[int] = None,
    ckpt_path_override: Optional[str | Path] = None,
    log_suffix: str = "",
) -> Dict[str, object]:
    """
    Nạp trọng số nền (từ WP03 hoặc WP02), đo Zero-shot trên cả 4 tập,
    Fine-tune trên 1 trạm theo một trong 4 chiến lược (`head_only`, `discriminative_lr`,
    `gradual_unfreeze`, `lora_l2sp`, hoặc `hybrid`) với chọn checkpoint cân bằng mùa
    và tự động gộp LoRA về `nn.Linear` chuẩn trước khi lưu `.pt`.
    """
    set_seed(seed)
    calc = metrics_calc or MetricsCalculator()

    resolved_strategy = (
        str(strategy).strip().lower()
        if strategy is not None
        else ("head_only" if freeze_backbone else "discriminative_lr")
    )
    if resolved_strategy not in VALID_FINETUNE_STRATEGIES:
        raise ValueError(
            f"Chiến lược fine-tune không hợp lệ: '{resolved_strategy}'. "
            f"Hợp lệ: {VALID_FINETUNE_STRATEGIES}"
        )
    effective_freeze = resolved_strategy == "head_only"

    pretrained_ckpt = Path(pretrained_ckpt)
    if not pretrained_ckpt.exists():
        raise FileNotFoundError(
            f"Không tìm thấy trọng số Pre-trained tại: {pretrained_ckpt}. "
            "Hãy chạy training_loop.py (WP03) hoặc train_baseline.py (WP02) trước."
        )

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict, ckpt_meta, use_wrappers, use_residual_anchor = extract_state_dict(
        pretrained_ckpt, device
    )
    source_tag = "wp03" if use_wrappers else "wp02"

    out_dir = Path(station_ckpt_dir) / station
    out_dir.mkdir(parents=True, exist_ok=True)
    ft_ckpt_path = (
        Path(ckpt_path_override)
        if ckpt_path_override is not None
        else (
            out_dir / f"{model_name}_{source_tag}_{mode}_H{horizon}_seed{seed}_finetuned.pt"
        )
    )
    ft_ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    ft_log_dir = Path(log_dir)
    ft_log_dir.mkdir(parents=True, exist_ok=True)
    suffix_part = f"_{log_suffix}" if log_suffix else ""
    ft_log_csv = (
        ft_log_dir
        / f"finetune_{model_name}_{source_tag}_{station}_{mode}_H{horizon}_seed{seed}{suffix_part}.csv"
    )

    ckpt_in_features = int(ckpt_meta.get("in_features", in_features))
    ckpt_dropout = float(ckpt_meta.get("dropout", 0.20))
    if ckpt_in_features != in_features:
        raise ValueError(
            f"Lệch số đặc trưng đầu vào giữa dữ liệu hiện tại ({in_features}) và "
            f"Checkpoint {pretrained_ckpt.name} ({ckpt_in_features})."
        )
    if feature_cols is not None and "feature_cols" in ckpt_meta:
        ckpt_cols = list(ckpt_meta["feature_cols"])
        if ckpt_cols != list(feature_cols):
            raise ValueError(
                f"Lệch thứ tự cột đặc trưng giữa dữ liệu hiện tại và Checkpoint {pretrained_ckpt.name}."
            )

    ckpt_model_kwargs = (
        dict(ckpt_meta["model_kwargs"])
        if isinstance(ckpt_meta.get("model_kwargs"), dict)
        else (dict(model_configs.get(model_name.lower(), {})) if model_configs else {})
    )
    # Tự động nhận diện checkpoint cũ/mới có bọc RevINModelWrapper (tiền tố backbone.) hay PatchTST RevIN nội tại
    has_revin_wrapper = any(
        k.startswith(("backbone.", "model.backbone.")) for k in state_dict.keys()
    )
    if "use_revin_wrapper" in ckpt_meta:
        ckpt_model_kwargs["use_revin_wrapper"] = bool(ckpt_meta["use_revin_wrapper"])
    elif has_revin_wrapper:
        ckpt_model_kwargs["use_revin_wrapper"] = True
    else:
        ckpt_model_kwargs.setdefault("use_revin_wrapper", False)

    if model_name.strip().lower() == "patchtst":
        has_internal_revin = any(
            k.startswith(("revin.", "model.revin.")) for k in state_dict.keys()
        )
        ckpt_model_kwargs["use_revin"] = has_internal_revin

    model = build_model(
        model_name=model_name,
        lookback=lookback,
        horizon=horizon,
        in_features=in_features,
        device=device,
        dropout=ckpt_dropout,
        use_wrappers=use_wrappers,
        use_residual_anchor=use_residual_anchor,
        use_revin_wrapper=bool(ckpt_model_kwargs["use_revin_wrapper"]),
        model_kwargs=ckpt_model_kwargs,
    )
    model.load_state_dict(state_dict)

    train_criterion = build_criterion(
        loss_fn=loss_fn,
        huber_delta=huber_delta,
        peak_threshold_z=peak_threshold_z,
        peak_alpha=peak_alpha,
        diff_weight=diff_weight,
        peak_max_weight=peak_max_weight,
    )
    eval_criterion = nn.MSELoss()

    var_train_dev = compute_loader_target_variance(station_loaders["train_dev"])
    var_dev = compute_loader_target_variance(station_loaders["dev"])

    # Đo Zero-shot (Trước fine-tune) trên đầy đủ cả 4 tập
    before_train = evaluate(
        model,
        station_loaders["train"],
        eval_criterion,
        device,
        calc,
        max_batches=limit_val_batches,
    )
    before_train_dev = evaluate(
        model,
        station_loaders["train_dev"],
        eval_criterion,
        device,
        calc,
        max_batches=limit_val_batches,
    )
    before_dev = evaluate(
        model,
        station_loaders["dev"],
        eval_criterion,
        device,
        calc,
        max_batches=limit_val_batches,
    )
    before_test = evaluate(
        model,
        station_loaders["test"],
        eval_criterion,
        device,
        calc,
        target_mean=target_mean,
        target_scale=target_scale,
        spike_threshold_ugm3=spike_threshold_ugm3,
        max_batches=limit_val_batches,
    )

    before_val_score = compute_selection_score(
        train_dev_mse=before_train_dev["mse"],
        dev_mse=before_dev["mse"],
        var_train_dev=var_train_dev,
        var_dev=var_dev,
        mode=val_selection_mode,
    )
    best_val_score = before_val_score
    best_dev_loss = before_dev["loss"]
    best_epoch = 0

    def _save_station_ckpt(
        epoch_idx: int, dev_loss_val: float, val_score_val: float
    ) -> None:
        # Luôn gộp LoRA về nn.Linear chuẩn trước khi lưu để bảo đảm strict=True cho WP04/WP05
        clean_state_dict = LoRAAdapterManager.export_merged_state_dict(model)
        payload: Dict[str, object] = {
            "ckpt_source": source_tag,
            "use_wrappers": use_wrappers,
            "use_residual_anchor": use_residual_anchor,
            "use_revin_wrapper": bool(ckpt_model_kwargs.get("use_revin_wrapper", False)),
            "val_selection_mode": val_selection_mode,
            "loss_fn": loss_fn,
            "finetune_strategy": resolved_strategy,
            "model_name": model_name,
            "model_kwargs": ckpt_model_kwargs,
            "station": station,
            "mode": mode,
            "lookback": lookback,
            "horizon": horizon,
            "in_features": in_features,
            "dropout": ckpt_dropout,
            "seed": seed,
            "best_epoch": epoch_idx,
            "best_dev_loss": dev_loss_val,
            "best_val_score": val_score_val,
            "model_state_dict": clean_state_dict,
        }
        if feature_cols is not None:
            payload["feature_cols"] = list(feature_cols)
        elif "feature_cols" in ckpt_meta:
            payload["feature_cols"] = list(ckpt_meta["feature_cols"])
        torch.save(payload, ft_ckpt_path)

    _save_station_ckpt(
        epoch_idx=0, dev_loss_val=best_dev_loss, val_score_val=best_val_score
    )

    head_keywords = _get_head_keywords(model_name)
    l2sp_regularizer: Optional[L2SPRegularizer] = None
    lora_injected_layers = 0
    is_two_stage = resolved_strategy in {"gradual_unfreeze", "hybrid"}
    effective_stage1_epochs = (
        max(1, min(int(stage1_epochs), max(1, epochs - 1)))
        if is_two_stage and epochs > 1
        else 0
    )

    if resolved_strategy == "head_only":
        unfrozen_param_count = configure_trainable_layers(
            model,
            model_name=model_name,
            freeze_backbone=True,
            use_wrappers=use_wrappers,
        )
        param_groups = build_finetune_param_groups(
            model=model,
            model_name=model_name,
            lr=lr,
            weight_decay=weight_decay,
            freeze_backbone=True,
            backbone_lr_ratio=backbone_lr_ratio,
        )
    elif resolved_strategy == "discriminative_lr":
        unfrozen_param_count = configure_trainable_layers(
            model,
            model_name=model_name,
            freeze_backbone=False,
            use_wrappers=use_wrappers,
        )
        param_groups = build_finetune_param_groups(
            model=model,
            model_name=model_name,
            lr=lr,
            weight_decay=weight_decay,
            freeze_backbone=False,
            backbone_lr_ratio=backbone_lr_ratio,
        )
    elif resolved_strategy == "gradual_unfreeze":
        # Pha 1: chỉ mở head để kéo bias/scale về đúng trạm trước khi mở tầng encoder cuối
        unfrozen_param_count = FineTuneStrategyConfigurator.configure_head_only(
            model=model,
            model_name=model_name,
            head_keywords=head_keywords,
        )
        param_groups = build_finetune_param_groups(
            model=model,
            model_name=model_name,
            lr=lr,
            weight_decay=weight_decay,
            freeze_backbone=True,
            backbone_lr_ratio=backbone_lr_ratio,
        )
    elif resolved_strategy == "lora_l2sp":
        # Đóng băng backbone, mở head + gắn LoRA vào Attention và bật phạt L2-SP về theta_0
        unfrozen_param_count, lora_injected_layers = (
            FineTuneStrategyConfigurator.configure_lora_l2sp(
                model=model,
                model_name=model_name,
                head_keywords=head_keywords,
                rank=lora_rank,
                alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )
        )
        l2sp_regularizer = L2SPRegularizer(model=model, alpha=l2sp_alpha)
        param_groups = build_finetune_param_groups(
            model=model,
            model_name=model_name,
            lr=lr,
            weight_decay=0.0,  # Tắt L2 về 0 vì đã có L2-SP kéo về theta_pretrain
            freeze_backbone=False,
            backbone_lr_ratio=1.0,  # LoRA và head đều học chung tốc độ tối ưu
        )
    else:  # hybrid: Pha 1 head + L2-SP, Pha 2 LoRA + mở tầng trên cùng + Discriminative LR + L2-SP
        unfrozen_param_count = FineTuneStrategyConfigurator.configure_head_only(
            model=model,
            model_name=model_name,
            head_keywords=head_keywords,
        )
        l2sp_regularizer = L2SPRegularizer(model=model, alpha=l2sp_alpha)
        param_groups = build_finetune_param_groups(
            model=model,
            model_name=model_name,
            lr=lr,
            weight_decay=0.0,
            freeze_backbone=True,
            backbone_lr_ratio=backbone_lr_ratio,
        )

    optimizer = torch.optim.AdamW(param_groups)
    warmup_steps = max(1, len(station_loaders["train"]))
    warmup_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = (
        torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: min(1.0, float(step + 1) / float(warmup_steps)),
        )
    )
    plateau_scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
    )
    cosine_scheduler: Optional[torch.optim.lr_scheduler.CosineAnnealingLR] = None
    grad_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    history_rows = [
        {
            "epoch": 0,
            "stage": 0,
            "strategy": resolved_strategy,
            "train_loss": None,
            "train_mse": round(before_train["mse"], 6),
            "train_rmse": round(before_train["rmse"], 6),
            "train_dev_mse": round(before_train_dev["mse"], 6),
            "train_dev_rmse": round(before_train_dev["rmse"], 6),
            "dev_mse": round(before_dev["mse"], 6),
            "dev_rmse": round(before_dev["rmse"], 6),
            "val_score": round(best_val_score, 6),
            "lr": lr,
        }
    ]

    epochs_no_improve = 0
    stage2_activated = False
    for epoch in range(1, epochs + 1):
        # Kích hoạt Pha 2 cho gradual_unfreeze / hybrid ngay sau stage1_epochs
        if is_two_stage and not stage2_activated and epoch == effective_stage1_epochs + 1:
            stage2_activated = True
            stage2_lr = lr * 0.5
            if resolved_strategy == "gradual_unfreeze":
                unfrozen_param_count = (
                    FineTuneStrategyConfigurator.configure_gradual_unfreeze_stage2(
                        model=model,
                        model_name=model_name,
                        head_keywords=head_keywords,
                        top_layers=unfreeze_top_layers,
                    )
                )
                stage2_groups = build_finetune_param_groups(
                    model=model,
                    model_name=model_name,
                    lr=stage2_lr,
                    weight_decay=weight_decay,
                    freeze_backbone=False,
                    backbone_lr_ratio=backbone_lr_ratio,
                )
            else:  # hybrid stage 2: mở tầng trên cùng + gắn LoRA + làm mới L2-SP
                FineTuneStrategyConfigurator.configure_gradual_unfreeze_stage2(
                    model=model,
                    model_name=model_name,
                    head_keywords=head_keywords,
                    top_layers=unfreeze_top_layers,
                )
                lora_injected_layers = LoRAAdapterManager.inject(
                    model=model,
                    model_name=model_name,
                    rank=lora_rank,
                    alpha=lora_alpha,
                    dropout=lora_dropout,
                )
                unfrozen_param_count = sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                )
                l2sp_regularizer = L2SPRegularizer(model=model, alpha=l2sp_alpha)
                stage2_groups = build_finetune_param_groups(
                    model=model,
                    model_name=model_name,
                    lr=stage2_lr,
                    weight_decay=0.0,
                    freeze_backbone=False,
                    backbone_lr_ratio=backbone_lr_ratio,
                )

            optimizer = torch.optim.AdamW(stage2_groups)
            warmup_scheduler = None
            plateau_scheduler = None
            rem_epochs = max(1, epochs - effective_stage1_epochs)
            cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=rem_epochs, eta_min=stage2_lr * 0.05
            )
            epochs_no_improve = 0

        step_sched = warmup_scheduler if (epoch == 1 and warmup_scheduler is not None) else None
        train_loss = _train_one_epoch_finetune(
            model=model,
            dataloader=station_loaders["train"],
            criterion=train_criterion,
            optimizer=optimizer,
            device=device,
            scaler=grad_scaler,
            scheduler=step_sched,
            max_batches=limit_train_batches,
            l2sp_regularizer=l2sp_regularizer,
        )
        current_lr = optimizer.param_groups[0]["lr"]
        train_dev_metrics = evaluate(
            model,
            station_loaders["train_dev"],
            eval_criterion,
            device,
            calc,
            max_batches=limit_val_batches,
        )
        dev_metrics = evaluate(
            model,
            station_loaders["dev"],
            eval_criterion,
            device,
            calc,
            max_batches=limit_val_batches,
        )
        val_score = compute_selection_score(
            train_dev_mse=train_dev_metrics["mse"],
            dev_mse=dev_metrics["mse"],
            var_train_dev=var_train_dev,
            var_dev=var_dev,
            mode=val_selection_mode,
        )
        if cosine_scheduler is not None:
            cosine_scheduler.step()
        elif epoch > 1 and plateau_scheduler is not None:
            plateau_scheduler.step(val_score)

        history_rows.append(
            {
                "epoch": epoch,
                "stage": 2 if stage2_activated else 1,
                "strategy": resolved_strategy,
                "train_loss": round(train_loss, 6),
                "train_mse": None,
                "train_rmse": None,
                "train_dev_mse": round(train_dev_metrics["mse"], 6),
                "train_dev_rmse": round(train_dev_metrics["rmse"], 6),
                "dev_mse": round(dev_metrics["mse"], 6),
                "dev_rmse": round(dev_metrics["rmse"], 6),
                "val_score": round(val_score, 6),
                "lr": current_lr,
            }
        )

        if val_score < best_val_score:
            best_val_score = val_score
            best_dev_loss = dev_metrics["loss"]
            best_epoch = epoch
            epochs_no_improve = 0
            _save_station_ckpt(
                epoch_idx=best_epoch,
                dev_loss_val=best_dev_loss,
                val_score_val=best_val_score,
            )
        else:
            epochs_no_improve += 1
            # Nếu ở Pha 1 của chiến lược 2 pha mà sớm hết patience, chuyển sang Pha 2 thay vì dừng hẳn
            if is_two_stage and not stage2_activated and epochs_no_improve >= patience:
                effective_stage1_epochs = epoch
                epochs_no_improve = 0
            elif epochs_no_improve >= patience:
                break

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
    else:
        peak_vram_mb = 0.0
    finetune_time_sec = time.perf_counter() - t_start

    pd.DataFrame(history_rows).to_csv(ft_log_csv, index=False)

    # Tháo dỡ LoRA về nn.Linear chuẩn trước khi nạp lại best_state_dict (strict=True)
    LoRAAdapterManager.merge_and_unload(model)
    best_state_dict, _, _, _ = extract_state_dict(ft_ckpt_path, device)
    model.load_state_dict(best_state_dict, strict=True)

    after_train = evaluate(
        model,
        station_loaders["train"],
        eval_criterion,
        device,
        calc,
        max_batches=limit_val_batches,
    )
    after_train_dev = evaluate(
        model,
        station_loaders["train_dev"],
        eval_criterion,
        device,
        calc,
        max_batches=limit_val_batches,
    )
    after_dev = evaluate(
        model,
        station_loaders["dev"],
        eval_criterion,
        device,
        calc,
        max_batches=limit_val_batches,
    )
    after_test = evaluate(
        model,
        station_loaders["test"],
        eval_criterion,
        device,
        calc,
        target_mean=target_mean,
        target_scale=target_scale,
        spike_threshold_ugm3=spike_threshold_ugm3,
        max_batches=limit_val_batches,
    )

    mse_gain_pct = (
        ((before_test["mse"] - after_test["mse"]) / before_test["mse"]) * 100.0
        if before_test["mse"] > 0
        else 0.0
    )
    rmse_gain_pct = (
        ((before_test["rmse"] - after_test["rmse"]) / before_test["rmse"]) * 100.0
        if before_test["rmse"] > 0
        else 0.0
    )
    mae_gain_pct = (
        ((before_test["mae"] - after_test["mae"]) / before_test["mae"]) * 100.0
        if before_test["mae"] > 0
        else 0.0
    )

    print(
        f"  [{source_tag.upper()} | {model_name:<13} | {station:<14} | {resolved_strategy:<17}] "
        f"Val: {before_val_score:.4f}->{best_val_score:.4f} | "
        f"Test MSE: {before_test['mse']:.4f}->{after_test['mse']:.4f} ({mse_gain_pct:+.2f}%) | "
        f"MAE: {before_test['mae']:.4f}->{after_test['mae']:.4f} ({mae_gain_pct:+.2f}%) "
        f"[unfrozen={unfrozen_param_count:,}, best_ep={best_epoch}, {finetune_time_sec:.2f}s]"
    )

    del model, optimizer, warmup_scheduler, plateau_scheduler, cosine_scheduler, grad_scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rec: Dict[str, object] = {
        "ckpt_source": source_tag,
        "model": model_name,
        "station": station,
        "mode": mode,
        "horizon": horizon,
        "strategy": resolved_strategy,
        "freeze_backbone": effective_freeze,
        "unfrozen_params": unfrozen_param_count,
        "lora_layers": lora_injected_layers,
        "best_epoch": best_epoch,
        "before_val_score": round(before_val_score, 6),
        "best_val_score": round(best_val_score, 6),
        "finetune_time_sec": round(finetune_time_sec, 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "before_train_mse": round(before_train["mse"], 6),
        "after_train_mse": round(after_train["mse"], 6),
        "before_train_rmse": round(before_train["rmse"], 6),
        "after_train_rmse": round(after_train["rmse"], 6),
        "before_train_dev_mse": round(before_train_dev["mse"], 6),
        "after_train_dev_mse": round(after_train_dev["mse"], 6),
        "before_train_dev_rmse": round(before_train_dev["rmse"], 6),
        "after_train_dev_rmse": round(after_train_dev["rmse"], 6),
        "before_dev_mse": round(before_dev["mse"], 6),
        "after_dev_mse": round(after_dev["mse"], 6),
        "before_dev_rmse": round(before_dev["rmse"], 6),
        "after_dev_rmse": round(after_dev["rmse"], 6),
        "before_mse": round(before_test["mse"], 6),
        "after_mse": round(after_test["mse"], 6),
        "mse_improvement_pct": round(mse_gain_pct, 3),
        "before_rmse": round(before_test["rmse"], 6),
        "after_rmse": round(after_test["rmse"], 6),
        "rmse_improvement_pct": round(rmse_gain_pct, 3),
        "before_mae": round(before_test["mae"], 6),
        "after_mae": round(after_test["mae"], 6),
        "mae_improvement_pct": round(mae_gain_pct, 3),
        "before_range_ratio": round(before_test["range_ratio"], 4),
        "after_range_ratio": round(after_test["range_ratio"], 4),
        "improved": bool(after_test["mse"] < before_test["mse"]),
        "checkpoint": str(ft_ckpt_path),
    }
    if "peak_capture_ratio" in after_test and not math.isnan(
        after_test["peak_capture_ratio"]
    ):
        rec["before_peak_capture_ratio"] = round(before_test["peak_capture_ratio"], 4)
        rec["after_peak_capture_ratio"] = round(after_test["peak_capture_ratio"], 4)
    return rec


def benchmark_finetune_strategies_single_station(
    model_name: str,
    station: str,
    station_loaders: Dict[str, DataLoader],
    pretrained_ckpt: str | Path,
    in_features: int,
    feature_cols: Optional[List[str]] = None,
    lookback: int = 96,
    horizon: int = 24,
    mode: str = "multivariate",
    strategies: Sequence[str] = BENCHMARK_FOUR_STRATEGIES,
    epochs: int = 15,
    stage1_epochs: int = 4,
    unfreeze_top_layers: int = 1,
    lr: float = 1.5e-4,
    backbone_lr_ratio: float = 0.05,
    weight_decay: float = 1e-3,
    patience: int = 5,
    loss_fn: str = "mse",
    huber_delta: float = 2.5,
    peak_threshold_z: float = 0.84,
    peak_alpha: float = 0.15,
    diff_weight: float = 0.05,
    peak_max_weight: float = 3.0,
    l2sp_alpha: float = 1e-3,
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    lora_dropout: float = 0.05,
    val_selection_mode: str = "balanced_dev",
    model_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    target_mean: Optional[float] = None,
    target_scale: Optional[float] = None,
    spike_threshold_ugm3: float = 150.0,
    station_ckpt_dir: str | Path = "outputs/checkpoints/stations",
    log_dir: str | Path = "outputs/logs",
    seed: int = 42,
    device: Optional[torch.device] = None,
    metrics_calc: Optional[MetricsCalculator] = None,
    limit_train_batches: Optional[int] = None,
    limit_val_batches: Optional[int] = None,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Chạy đối chứng toàn bộ 4 chiến lược fine-tune (Cách B) cho 1 trạm và chọn bản thắng theo `balanced_dev`.

    Tuyệt đối KHÔNG dùng tập `test` để chọn chiến lược (chống data leakage); chỉ chọn
    theo `best_val_score` nhỏ nhất, sao chép checkpoint chiến thắng sang tệp chuẩn của trạm
    và dọn các tệp checkpoint tạm của các chiến lược thua cuộc.
    """
    if not strategies:
        raise ValueError("Danh sách chiến lược benchmark không được rỗng.")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(station_ckpt_dir) / station
    out_dir.mkdir(parents=True, exist_ok=True)

    strategy_records: List[Dict[str, object]] = []
    temp_ckpts: List[Path] = []
    for strat in strategies:
        strat_clean = str(strat).strip().lower()
        temp_ckpt = (
            out_dir
            / f"{model_name}_{mode}_H{horizon}_seed{seed}_strat_{strat_clean}.pt"
        )
        temp_ckpts.append(temp_ckpt)
        rec = finetune_single_station(
            model_name=model_name,
            station=station,
            station_loaders=station_loaders,
            pretrained_ckpt=pretrained_ckpt,
            in_features=in_features,
            feature_cols=feature_cols,
            lookback=lookback,
            horizon=horizon,
            mode=mode,
            epochs=epochs,
            lr=lr,
            backbone_lr_ratio=backbone_lr_ratio,
            weight_decay=weight_decay,
            patience=patience,
            loss_fn=loss_fn,
            huber_delta=huber_delta,
            peak_threshold_z=peak_threshold_z,
            peak_alpha=peak_alpha,
            diff_weight=diff_weight,
            peak_max_weight=peak_max_weight,
            val_selection_mode=val_selection_mode,
            freeze_backbone=(strat_clean == "head_only"),
            strategy=strat_clean,
            stage1_epochs=stage1_epochs,
            unfreeze_top_layers=unfreeze_top_layers,
            l2sp_alpha=l2sp_alpha,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            model_configs=model_configs,
            target_mean=target_mean,
            target_scale=target_scale,
            spike_threshold_ugm3=spike_threshold_ugm3,
            station_ckpt_dir=station_ckpt_dir,
            log_dir=log_dir,
            seed=seed,
            device=device,
            metrics_calc=metrics_calc,
            limit_train_batches=limit_train_batches,
            limit_val_batches=limit_val_batches,
            ckpt_path_override=temp_ckpt,
            log_suffix=strat_clean,
        )
        strategy_records.append(rec)

    # Chọn chiến lược thắng cuộc NGHIÊM NGẶT theo best_val_score (balanced_dev)
    winner_idx = min(
        range(len(strategy_records)),
        key=lambda i: (
            float(strategy_records[i]["best_val_score"]),
            int(strategy_records[i]["unfrozen_params"]),
            i,
        ),
    )
    winner_rec = dict(strategy_records[winner_idx])
    source_tag = str(winner_rec["ckpt_source"])
    canonical_ckpt = (
        out_dir / f"{model_name}_{source_tag}_{mode}_H{horizon}_seed{seed}_finetuned.pt"
    )
    shutil.copy2(Path(str(winner_rec["checkpoint"])), canonical_ckpt)
    winner_rec["checkpoint"] = str(canonical_ckpt)
    winner_rec["selected_as_winner"] = True

    for idx, rec in enumerate(strategy_records):
        rec["selected_as_winner"] = idx == winner_idx
        if idx == winner_idx:
            rec["checkpoint"] = str(canonical_ckpt)

    # Dọn các checkpoint tạm của 4 ứng viên sau khi đã lưu bản thắng cuộc vào đường dẫn chuẩn
    for tmp_p in temp_ckpts:
        if tmp_p.exists() and tmp_p.resolve() != canonical_ckpt.resolve():
            tmp_p.unlink(missing_ok=True)

    print(
        f"  --> [CHỌN CHIẾN LƯỢC | {model_name:<10} | {station:<14}] "
        f"Thắng theo {val_selection_mode}: '{winner_rec['strategy']}' "
        f"(val={winner_rec['best_val_score']:.4f}, Test MSE={winner_rec['after_mse']:.4f}, "
        f"gain={winner_rec['mse_improvement_pct']:+.2f}%)"
    )
    return winner_rec, strategy_records


def run_fine_tuning_pipeline(
    data_dir: str | Path = "data/preprocess",
    models: Sequence[str] = DEFAULT_MODELS,
    stations: Optional[Sequence[str]] = None,
    mode: Literal["multivariate", "univariate"] = "multivariate",
    lookback: int = 96,
    horizon: int = 24,
    stride: int = 2,
    batch_size: int = 64,
    epochs: int = 15,
    lr: float = 1.5e-4,
    backbone_lr_ratio: float = 0.05,
    weight_decay: float = 1e-3,
    patience: int = 5,
    loss_fn: str = "mse",
    huber_delta: float = 2.5,
    peak_threshold_z: float = 0.84,
    peak_alpha: float = 0.15,
    diff_weight: float = 0.05,
    peak_max_weight: float = 3.0,
    spike_threshold_ugm3: float = 150.0,
    val_selection_mode: str = "balanced_dev",
    freeze_backbone: bool = True,
    strategy: Optional[str] = None,
    benchmark_strategies: bool = False,
    strategies: Sequence[str] = BENCHMARK_FOUR_STRATEGIES,
    stage1_epochs: int = 4,
    unfreeze_top_layers: int = 1,
    l2sp_alpha: float = 1e-3,
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    lora_dropout: float = 0.05,
    model_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ckpt_source: Literal["wp03", "wp02"] = "wp03",
    wp02_ckpt_dir: str | Path = "outputs/checkpoints/wp02_baseline",
    output_root: str | Path = "outputs",
    seed: int = 42,
    num_stations: Optional[int] = None,
    limit_train_batches: Optional[int] = None,
    limit_val_batches: Optional[int] = None,
    mlruns_dir: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Fine-tune theo station IDs đọc động (hỗ trợ cả đơn chiến lược lẫn benchmark 4 chiến lược Cách B).

    `num_stations=None` bỏ kiểm tra số lượng kỳ vọng, nhưng vẫn kiểm tra station
    IDs có mặt và nhất quán giữa các split.
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_pin_memory = device.type == "cuda"
    metrics_calc = MetricsCalculator()

    output_root = Path(output_root)
    global_ckpt_dir = output_root / "checkpoints" / "global"
    station_ckpt_dir = output_root / "checkpoints" / "stations"
    log_dir = output_root / "logs"
    report_dir = output_root / "reports"
    station_ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    scaler_path = global_ckpt_dir / f"scaler_12stations_{mode}.joblib"
    scaled_splits, scaler, feature_cols = load_and_scale_with_wp01(
        data_dir=data_dir, mode=mode, scaler_path=scaler_path
    )
    target_mean = (
        float(scaler.mean_[0])
        if hasattr(scaler, "mean_") and len(scaler.mean_) > 0
        else None
    )
    target_scale = (
        float(scaler.scale_[0])
        if hasattr(scaler, "scale_") and len(scaler.scale_) > 0
        else None
    )
    in_features = len(feature_cols)

    all_stations = resolve_station_ids(scaled_splits, expected_count=num_stations)
    target_stations = list(stations) if stations is not None else all_stations
    unknown_stations = sorted(set(target_stations) - set(all_stations))
    if unknown_stations:
        raise ValueError(
            f"Station được yêu cầu không có trong dữ liệu train: {unknown_stations}."
        )

    per_station_loaders: Dict[str, Dict[str, DataLoader]] = {
        st: build_single_station_loaders(
            scaled_splits=scaled_splits,
            station=st,
            feature_cols=feature_cols,
            lookback=lookback,
            horizon=horizon,
            stride=stride,
            batch_size=batch_size,
            use_pin_memory=use_pin_memory,
            seed=seed,
        )
        for st in target_stations
    }

    resolved_single_strategy = (
        str(strategy).strip().lower()
        if strategy is not None
        else ("head_only" if freeze_backbone else "discriminative_lr")
    )
    all_station_records: List[Dict[str, object]] = []
    all_benchmark_records: List[Dict[str, object]] = []
    model_summary_records: List[Dict[str, object]] = []

    for model_name in models:
        pretrained_ckpt = resolve_pretrained_checkpoint(
            model_name=model_name,
            mode=mode,
            horizon=horizon,
            seed=seed,
            ckpt_source=ckpt_source,
            global_ckpt_dir=global_ckpt_dir,
            wp02_ckpt_dir=Path(wp02_ckpt_dir),
        )
        mode_banner = (
            f"BENCHMARK 4 CHIẾN LƯỢC ({', '.join(strategies)})"
            if benchmark_strategies
            else f"Strategy={resolved_single_strategy}"
        )
        print("\n" + "=" * 96)
        print(
            f"[FINE-TUNE TỪNG TRẠM] Source={ckpt_source.upper()} | Model={model_name.upper()} | "
            f"{mode_banner} | Mode={mode} (D={in_features}) | H={horizon} | "
            f"Loss={loss_fn} | ValSel={val_selection_mode} | Số trạm={len(target_stations)}"
        )
        print("=" * 96)

        model_records: List[Dict[str, object]] = []
        for st in target_stations:
            if benchmark_strategies:
                rec, strat_recs = benchmark_finetune_strategies_single_station(
                    model_name=model_name,
                    station=st,
                    station_loaders=per_station_loaders[st],
                    pretrained_ckpt=pretrained_ckpt,
                    in_features=in_features,
                    feature_cols=feature_cols,
                    lookback=lookback,
                    horizon=horizon,
                    mode=mode,
                    strategies=strategies,
                    epochs=epochs,
                    stage1_epochs=stage1_epochs,
                    unfreeze_top_layers=unfreeze_top_layers,
                    lr=lr,
                    backbone_lr_ratio=backbone_lr_ratio,
                    weight_decay=weight_decay,
                    patience=patience,
                    loss_fn=loss_fn,
                    huber_delta=huber_delta,
                    peak_threshold_z=peak_threshold_z,
                    peak_alpha=peak_alpha,
                    diff_weight=diff_weight,
                    peak_max_weight=peak_max_weight,
                    l2sp_alpha=l2sp_alpha,
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    val_selection_mode=val_selection_mode,
                    model_configs=model_configs,
                    target_mean=target_mean,
                    target_scale=target_scale,
                    spike_threshold_ugm3=spike_threshold_ugm3,
                    station_ckpt_dir=station_ckpt_dir,
                    log_dir=log_dir,
                    seed=seed,
                    device=device,
                    metrics_calc=metrics_calc,
                    limit_train_batches=limit_train_batches,
                    limit_val_batches=limit_val_batches,
                )
                all_benchmark_records.extend(strat_recs)
            else:
                rec = finetune_single_station(
                    model_name=model_name,
                    station=st,
                    station_loaders=per_station_loaders[st],
                    pretrained_ckpt=pretrained_ckpt,
                    in_features=in_features,
                    feature_cols=feature_cols,
                    lookback=lookback,
                    horizon=horizon,
                    mode=mode,
                    epochs=epochs,
                    lr=lr,
                    backbone_lr_ratio=backbone_lr_ratio,
                    weight_decay=weight_decay,
                    patience=patience,
                    loss_fn=loss_fn,
                    huber_delta=huber_delta,
                    peak_threshold_z=peak_threshold_z,
                    peak_alpha=peak_alpha,
                    diff_weight=diff_weight,
                    peak_max_weight=peak_max_weight,
                    spike_threshold_ugm3=spike_threshold_ugm3,
                    val_selection_mode=val_selection_mode,
                    freeze_backbone=freeze_backbone,
                    strategy=resolved_single_strategy,
                    stage1_epochs=stage1_epochs,
                    unfreeze_top_layers=unfreeze_top_layers,
                    l2sp_alpha=l2sp_alpha,
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    model_configs=model_configs,
                    target_mean=target_mean,
                    target_scale=target_scale,
                    station_ckpt_dir=station_ckpt_dir,
                    log_dir=log_dir,
                    seed=seed,
                    device=device,
                    metrics_calc=metrics_calc,
                    limit_train_batches=limit_train_batches,
                    limit_val_batches=limit_val_batches,
                )
            model_records.append(rec)
            all_station_records.append(rec)

            try:
                from src.utils.exp_backup import MLflowRunLogger

                MLflowRunLogger(
                    tracking_uri=str(mlruns_dir) if mlruns_dir is not None else None
                ).log_run(
                    run_name=f"finetune_{model_name}_{st}_{mode}_H{horizon}_seed{seed}",
                    params={
                        "stage": "finetune",
                        "model": model_name,
                        "station": st,
                        "mode": mode,
                        "lookback": lookback,
                        "horizon": horizon,
                        "seed": seed,
                        "lr": lr,
                        "epochs": epochs,
                        "loss_fn": loss_fn,
                        "strategy": str(rec.get("strategy", resolved_single_strategy)),
                        "benchmark_strategies": benchmark_strategies,
                        "freeze_backbone": bool(rec.get("freeze_backbone", freeze_backbone)),
                    },
                    metrics={
                        "before_test_mse": float(rec.get("before_mse", float("nan"))),
                        "after_test_mse": float(rec.get("after_mse", float("nan"))),
                        "after_test_mae": float(rec.get("after_mae", float("nan"))),
                        "best_val_score": float(rec.get("best_val_score", float("nan"))),
                        "improved": float(1.0 if rec.get("improved") else 0.0),
                    },
                    tags={
                        "mlflow.source.name": "fine_tune.py",
                        "model": model_name,
                        "station": st,
                        "horizon": str(horizon),
                        "seed": str(seed),
                        "strategy": str(rec.get("strategy", resolved_single_strategy)),
                    },
                )
            except Exception:
                pass

        df_m = pd.DataFrame(model_records)
        win_count = int(df_m["improved"].to_numpy().sum())
        dominant_strategy = (
            str(df_m["strategy"].value_counts().index[0])
            if "strategy" in df_m.columns and not df_m.empty
            else resolved_single_strategy
        )
        model_summary_records.append(
            {
                "ckpt_source": ckpt_source,
                "model": model_name,
                "mode": mode,
                "num_stations": len(target_stations),
                "horizon": horizon,
                "strategy_mode": "benchmark_best_val" if benchmark_strategies else resolved_single_strategy,
                "dominant_strategy": dominant_strategy,
                "freeze_backbone": freeze_backbone,
                "mean_before_train_mse": round(
                    float(df_m["before_train_mse"].to_numpy().mean()), 6
                ),
                "mean_after_train_mse": round(
                    float(df_m["after_train_mse"].to_numpy().mean()), 6
                ),
                "mean_before_train_rmse": round(
                    float(df_m["before_train_rmse"].to_numpy().mean()), 6
                ),
                "mean_after_train_rmse": round(
                    float(df_m["after_train_rmse"].to_numpy().mean()), 6
                ),
                "mean_before_train_dev_mse": round(
                    float(df_m["before_train_dev_mse"].to_numpy().mean()), 6
                ),
                "mean_after_train_dev_mse": round(
                    float(df_m["after_train_dev_mse"].to_numpy().mean()), 6
                ),
                "mean_before_train_dev_rmse": round(
                    float(df_m["before_train_dev_rmse"].to_numpy().mean()), 6
                ),
                "mean_after_train_dev_rmse": round(
                    float(df_m["after_train_dev_rmse"].to_numpy().mean()), 6
                ),
                "mean_before_dev_mse": round(
                    float(df_m["before_dev_mse"].to_numpy().mean()), 6
                ),
                "mean_after_dev_mse": round(
                    float(df_m["after_dev_mse"].to_numpy().mean()), 6
                ),
                "mean_before_dev_rmse": round(
                    float(df_m["before_dev_rmse"].to_numpy().mean()), 6
                ),
                "mean_after_dev_rmse": round(
                    float(df_m["after_dev_rmse"].to_numpy().mean()), 6
                ),
                "mean_before_mse": round(
                    float(df_m["before_mse"].to_numpy().mean()), 6
                ),
                "mean_after_mse": round(float(df_m["after_mse"].to_numpy().mean()), 6),
                "avg_mse_gain_pct": round(
                    float(df_m["mse_improvement_pct"].to_numpy().mean()), 3
                ),
                "mean_before_rmse": round(
                    float(df_m["before_rmse"].to_numpy().mean()), 6
                ),
                "mean_after_rmse": round(
                    float(df_m["after_rmse"].to_numpy().mean()), 6
                ),
                "avg_rmse_gain_pct": round(
                    float(df_m["rmse_improvement_pct"].to_numpy().mean()), 3
                ),
                "mean_before_mae": round(
                    float(df_m["before_mae"].to_numpy().mean()), 6
                ),
                "mean_after_mae": round(float(df_m["after_mae"].to_numpy().mean()), 6),
                "avg_mae_gain_pct": round(
                    float(df_m["mae_improvement_pct"].to_numpy().mean()), 3
                ),
                "mean_finetune_time_sec": round(
                    float(df_m["finetune_time_sec"].to_numpy().mean()), 3
                ),
                "total_finetune_time_sec": round(
                    float(df_m["finetune_time_sec"].to_numpy().sum()), 3
                ),
                "peak_vram_max_mb": round(
                    float(df_m["peak_vram_mb"].to_numpy().max()), 2
                ),
                "stations_improved": f"{win_count}/{len(target_stations)}",
            }
        )
        gc.collect()

    suffix = f"_{ckpt_source}" if ckpt_source == "wp02" else ""
    detail_csv = (
        report_dir / f"before_vs_after_by_station{suffix}_{mode}_H{horizon}.csv"
    )
    summary_csv = report_dir / f"before_vs_after_by_model{suffix}_{mode}_H{horizon}.csv"
    summary_json = report_dir / f"before_vs_after_full{suffix}_{mode}_H{horizon}.json"

    pd.DataFrame(all_station_records).to_csv(
        detail_csv, index=False, encoding="utf-8-sig"
    )
    summary_df = pd.DataFrame(model_summary_records)
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    benchmark_detail_csv: Optional[Path] = None
    benchmark_summary_csv: Optional[Path] = None
    benchmark_summary_rows: List[Dict[str, object]] = []
    if benchmark_strategies and all_benchmark_records:
        benchmark_detail_csv = (
            report_dir
            / f"finetune_strategy_benchmark_by_station{suffix}_{mode}_H{horizon}.csv"
        )
        benchmark_summary_csv = (
            report_dir
            / f"finetune_strategy_benchmark_summary{suffix}_{mode}_H{horizon}.csv"
        )
        bench_df = pd.DataFrame(all_benchmark_records)
        bench_df.to_csv(benchmark_detail_csv, index=False, encoding="utf-8-sig")

        for (m_name, strat_name), grp in bench_df.groupby(
            ["model", "strategy"], sort=False
        ):
            n_st = len(grp)
            wins_val = int(grp["selected_as_winner"].to_numpy().sum())
            improved_cnt = int(grp["improved"].to_numpy().sum())
            benchmark_summary_rows.append(
                {
                    "model": m_name,
                    "strategy": strat_name,
                    "mode": mode,
                    "horizon": horizon,
                    "num_stations": n_st,
                    "wins_by_val_score": f"{wins_val}/{n_st}",
                    "mean_best_val_score": round(
                        float(grp["best_val_score"].to_numpy().mean()), 6
                    ),
                    "mean_before_mse": round(
                        float(grp["before_mse"].to_numpy().mean()), 6
                    ),
                    "mean_after_mse": round(
                        float(grp["after_mse"].to_numpy().mean()), 6
                    ),
                    "avg_mse_gain_pct": round(
                        float(grp["mse_improvement_pct"].to_numpy().mean()), 3
                    ),
                    "mean_after_mae": round(
                        float(grp["after_mae"].to_numpy().mean()), 6
                    ),
                    "stations_improved": f"{improved_cnt}/{n_st}",
                    "mean_time_sec": round(
                        float(grp["finetune_time_sec"].to_numpy().mean()), 3
                    ),
                }
            )
        bench_sum_df = pd.DataFrame(benchmark_summary_rows)
        bench_sum_df.to_csv(benchmark_summary_csv, index=False, encoding="utf-8-sig")
        print("\n" + "=" * 96)
        print(
            f"BẢNG ĐỐI CHỨNG 4 CHIẾN LƯỢC FINE-TUNING (CÁCH B — MODE={mode}, H={horizon})"
        )
        print("=" * 96)
        print(bench_sum_df.to_string(index=False))
        print(f"[SAVED] Benchmark chi tiết: {benchmark_detail_csv}")
        print(f"[SAVED] Benchmark tổng hợp: {benchmark_summary_csv}")

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "ckpt_source": ckpt_source,
                    "mode": mode,
                    "in_features": in_features,
                    "lookback": lookback,
                    "horizon": horizon,
                    "stride": stride,
                    "batch_size": batch_size,
                    "epochs": epochs,
                    "stage1_epochs": stage1_epochs,
                    "unfreeze_top_layers": unfreeze_top_layers,
                    "lr": lr,
                    "backbone_lr_ratio": backbone_lr_ratio,
                    "weight_decay": weight_decay,
                    "l2sp_alpha": l2sp_alpha,
                    "lora_rank": lora_rank,
                    "lora_alpha": lora_alpha,
                    "loss_fn": loss_fn,
                    "val_selection_mode": val_selection_mode,
                    "strategy": resolved_single_strategy,
                    "benchmark_strategies": benchmark_strategies,
                    "strategies": list(strategies),
                    "freeze_backbone": freeze_backbone,
                    "seed": seed,
                },
                "model_summary": model_summary_records,
                "station_details": all_station_records,
                "benchmark_summary": benchmark_summary_rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 96)
    print(
        f"TỔNG HỢP TRƯỚC VS. SAU FINE-TUNING (SOURCE={ckpt_source.upper()}, MODE={mode}, H={horizon})"
    )
    print("=" * 96)
    print(summary_df.to_string(index=False))
    print(
        f"\n[SAVED] Chi tiết từng trạm ({len(all_station_records)} dòng): {detail_csv}"
    )
    print(
        f"[SAVED] Tổng hợp theo mô hình ({len(model_summary_records)} dòng): {summary_csv}"
    )

    result: Dict[str, object] = {
        "model_summary": model_summary_records,
        "station_details": all_station_records,
        "detail_csv": str(detail_csv),
        "summary_csv": str(summary_csv),
    }
    if benchmark_detail_csv is not None and benchmark_summary_csv is not None:
        result["benchmark_detail_csv"] = str(benchmark_detail_csv)
        result["benchmark_summary_csv"] = str(benchmark_summary_csv)
        result["benchmark_summary"] = benchmark_summary_rows
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="T0304: Fine-tuning mô hình theo từng trạm (hỗ trợ benchmark 4 chiến lược Cách B)."
    )
    parser.add_argument("--data-dir", type=str, default="data/preprocess")
    parser.add_argument("--num-stations", type=int, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=ALL_SUPPORTED_MODELS,
    )
    parser.add_argument(
        "--stations",
        nargs="*",
        default=None,
        help="Danh sách trạm (trống = cả 12 trạm)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="multivariate",
        choices=["multivariate", "univariate"],
    )
    parser.add_argument("--lookback", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=24, choices=[24, 48, 96, 192])
    parser.add_argument(
        "--stride", "--train-stride", dest="stride", type=int, default=2
    )
    parser.add_argument("--train-dev-stride", type=int, default=None)
    parser.add_argument("--dev-stride", type=int, default=None)
    parser.add_argument("--test-stride", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--stage1-epochs", type=int, default=4)
    parser.add_argument("--unfreeze-top-layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--backbone-lr-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--l2sp-alpha", type=float, default=1e-3)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--loss-fn", type=str, default="mse")
    parser.add_argument("--loss-type", type=str, default=None)
    parser.add_argument("--huber-delta", type=float, default=2.5)
    parser.add_argument("--spike-threshold-ugm3", type=float, default=150.0)
    parser.add_argument("--peak-threshold-z", type=float, default=0.84)
    parser.add_argument("--peak-alpha", type=float, default=0.15)
    parser.add_argument("--peak-slope-weight", type=float, default=None)
    parser.add_argument("--diff-weight", type=float, default=0.05)
    parser.add_argument("--peak-max-weight", type=float, default=3.0)
    parser.add_argument(
        "--val-selection-mode",
        type=str,
        default="balanced_dev",
        choices=["balanced_dev", "dev", "train_dev"],
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        choices=list(VALID_FINETUNE_STRATEGIES),
        help="Chọn 1 chiến lược fine-tuning cụ thể.",
    )
    parser.add_argument(
        "--benchmark-strategies",
        action="store_true",
        help="Chế độ Cách B: chạy đối chứng cả 4 chiến lược và chọn bản tốt nhất theo balanced_dev.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=list(BENCHMARK_FOUR_STRATEGIES),
        choices=list(VALID_FINETUNE_STRATEGIES),
        help="Danh sách chiến lược chạy khi bật --benchmark-strategies.",
    )
    parser.add_argument(
        "--unfreeze-backbone",
        action="store_true",
        help="Mở khóa toàn bộ backbone với Discriminative LR (tương đương --strategy discriminative_lr).",
    )
    parser.add_argument(
        "--ckpt-source",
        type=str,
        default="wp03",
        choices=["wp03", "wp02"],
        help="Chọn nguồn trọng số khởi tạo: 'wp03' (Global Pretrained) hoặc 'wp02' (BaselineTrainer).",
    )
    parser.add_argument(
        "--wp02-ckpt-dir",
        type=str,
        default="outputs/checkpoints/wp02_baseline",
        help="Thư mục chứa checkpoint của WP02 BaselineTrainer.",
    )
    parser.add_argument(
        "--output-dir",
        "--output-root",
        dest="output_dir",
        type=str,
        default="outputs",
    )
    parser.add_argument("--global-ckpt-dir", type=str, default=None)
    parser.add_argument("--station-ckpt-dir", type=str, default=None)
    parser.add_argument("--log-dir", type=str, default=None)
    parser.add_argument("--report-dir", type=str, default=None)
    parser.add_argument("--target-col", type=str, default="pm2.5")
    parser.add_argument("--num-continuous-features", type=int, default=11)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train-batches", type=int, default=None)
    parser.add_argument("--limit-val-batches", type=int, default=None)
    parser.add_argument("--mlruns-dir", type=str, default=None)
    # Nạp data.num_stations từ YAML; nếu không có thì dùng contract hiện hành là 12.
    apply_yaml_config(parser, ["paths", "data", "finetune"])
    pre_args, _ = parser.parse_known_args()
    if pre_args.loss_type:
        parser.set_defaults(loss_fn=pre_args.loss_type)
    if pre_args.peak_slope_weight is not None:
        parser.set_defaults(diff_weight=pre_args.peak_slope_weight)
    if parser.get_default("num_stations") is None:
        parser.set_defaults(num_stations=12)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model_configs = load_model_configs(args.config)
    chosen_strategy = args.strategy
    if args.unfreeze_backbone and chosen_strategy in {None, "head_only"}:
        chosen_strategy = "discriminative_lr"
    run_fine_tuning_pipeline(
        data_dir=args.data_dir,
        models=args.models,
        stations=args.stations,
        num_stations=args.num_stations,
        mode=args.mode,
        lookback=args.lookback,
        horizon=args.horizon,
        stride=args.stride,
        batch_size=args.batch_size,
        epochs=args.epochs,
        stage1_epochs=args.stage1_epochs,
        unfreeze_top_layers=args.unfreeze_top_layers,
        lr=args.lr,
        backbone_lr_ratio=args.backbone_lr_ratio,
        weight_decay=args.weight_decay,
        l2sp_alpha=args.l2sp_alpha,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        patience=args.patience,
        loss_fn=args.loss_fn,
        huber_delta=args.huber_delta,
        peak_threshold_z=args.peak_threshold_z,
        peak_alpha=args.peak_alpha,
        diff_weight=args.diff_weight,
        peak_max_weight=args.peak_max_weight,
        spike_threshold_ugm3=args.spike_threshold_ugm3,
        val_selection_mode=args.val_selection_mode,
        freeze_backbone=(not args.unfreeze_backbone),
        strategy=chosen_strategy,
        benchmark_strategies=bool(args.benchmark_strategies),
        strategies=args.strategies,
        model_configs=model_configs,
        ckpt_source=args.ckpt_source,  # type: ignore[arg-type]
        wp02_ckpt_dir=args.wp02_ckpt_dir,
        output_root=args.output_dir,
        seed=args.seed,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        mlruns_dir=args.mlruns_dir,
    )

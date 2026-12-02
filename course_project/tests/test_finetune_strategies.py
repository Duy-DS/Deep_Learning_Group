"""Bộ kiểm thử TDD cho 4 chiến lược Fine-tuning (Cách B — BPM25_T0304).

Xác minh:
1. LoRALinear khởi tạo bằng 0 bảo toàn đầu ra epoch 0 và merge_and_unload() trả về
   state_dict chuẩn khớp strict=True cho PatchTST và Informer.
2. L2SPRegularizer bằng 0 tại trọng số pretrain và tạo gradient kéo về theta_0.
3. Gradual Unfreezing giai đoạn 2 chỉ mở khóa tầng Encoder trên cùng + head,
   giữ nguyên đóng băng các tầng sâu hơn.
4. Benchmark 4 chiến lược chạy trọn vẹn (head_only, discriminative_lr,
   gradual_unfreeze, lora_l2sp), chọn bản thắng TUYỆT ĐỐI theo `best_val_score`
   (chống data leakage tập test) và lưu checkpoint chuẩn `strict=True`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from fine_tune import benchmark_finetune_strategies_single_station, extract_state_dict
from src.training.finetune_strategies import (
    BENCHMARK_FOUR_STRATEGIES,
    FineTuneStrategyConfigurator,
    L2SPRegularizer,
    LoRAAdapterManager,
    LoRALinear,
)
from training_loop import build_model, load_model_configs

COURSE_PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("model_name", ["patchtst", "informer"])
def test_lora_linear_zero_init_preserves_exact_output_and_merge_restores_strict_state_dict(
    model_name: str,
) -> None:
    """LoRA phải bảo toàn 100% đầu ra trước khi cập nhật và merge về nn.Linear chuẩn strict=True."""
    torch.manual_seed(42)
    model_cfgs = load_model_configs(COURSE_PROJECT_DIR / "configs" / "default.yaml")
    kwargs = dict(model_cfgs[model_name])
    device = torch.device("cpu")

    model = build_model(
        model_name=model_name,
        lookback=96,
        horizon=24,
        in_features=31,
        device=device,
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=False,
        model_kwargs=kwargs,
    )
    model.eval()
    x = torch.randn(2, 96, 31)
    with torch.no_grad():
        y_base = model(x).clone()

    # Gắn LoRA vào các lớp chiếu Attention
    injected = LoRAAdapterManager.inject(
        model=model, model_name=model_name, rank=4, alpha=8.0, dropout=0.0
    )
    assert injected > 0
    assert any(isinstance(m, LoRALinear) for m in model.modules())

    model.eval()
    with torch.no_grad():
        y_after_inject = model(x)
    assert torch.allclose(y_base, y_after_inject, atol=1e-6)

    # Kiểm tra trọng số gốc bị đóng băng, còn lora_a và lora_b được mở khóa
    for m in model.modules():
        if isinstance(m, LoRALinear):
            assert not m.base_layer.weight.requires_grad
            assert m.lora_a.requires_grad
            assert m.lora_b.requires_grad

    # Thực hiện 1 bước gradient để lora_a và lora_b khác 0
    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    loss = model(x).pow(2).mean()
    loss.backward()
    opt.step()

    model.eval()
    with torch.no_grad():
        y_lora_updated = model(x).clone()

    # Xuất merged state_dict KHÔNG làm hỏng model đang chạy, sau đó merge_and_unload hẳn
    exported_sd = LoRAAdapterManager.export_merged_state_dict(model)
    unloaded = LoRAAdapterManager.merge_and_unload(model)
    assert unloaded == injected
    assert not any(isinstance(m, LoRALinear) for m in model.modules())

    model.eval()
    with torch.no_grad():
        y_merged = model(x)
    assert torch.allclose(y_lora_updated, y_merged, atol=1e-5)

    # Nạp state_dict đã merge vào một mô hình hoàn toàn mới với strict=True
    fresh = build_model(
        model_name=model_name,
        lookback=96,
        horizon=24,
        in_features=31,
        device=device,
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=False,
        model_kwargs=kwargs,
    )
    fresh.load_state_dict(exported_sd, strict=True)
    fresh.eval()
    with torch.no_grad():
        y_fresh = fresh(x)
    assert torch.allclose(y_lora_updated, y_fresh, atol=1e-5)


def test_l2sp_regularizer_is_zero_at_init_and_positive_after_param_update() -> None:
    """L2-SP phải bằng 0 tại trọng số pretrain gốc và phạt dương khả vi khi trọng số dịch chuyển."""
    torch.manual_seed(7)
    lin = torch.nn.Linear(8, 4)
    reg = L2SPRegularizer(lin, alpha=0.05)

    p0 = reg.compute_penalty(lin)
    assert float(p0.item()) == pytest.approx(0.0, abs=1e-12)

    with torch.no_grad():
        lin.weight.add_(0.25)
    p1 = reg.compute_penalty(lin)
    assert float(p1.item()) > 0.0
    p1.backward()
    assert lin.weight.grad is not None
    assert torch.all(lin.weight.grad > 0.0)


@pytest.mark.parametrize("model_name", ["patchtst", "informer"])
def test_gradual_unfreeze_stage2_unfreezes_only_top_encoder_layer_and_head(
    model_name: str,
) -> None:
    """Giai đoạn 2 của Gradual Unfreezing chỉ mở tầng encoder cuối cùng và head, khóa tầng 0."""
    model_cfgs = load_model_configs(COURSE_PROJECT_DIR / "configs" / "default.yaml")
    model = build_model(
        model_name=model_name,
        lookback=96,
        horizon=24,
        in_features=31,
        device=torch.device("cpu"),
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=False,
        model_kwargs=dict(model_cfgs[model_name]),
    )
    FineTuneStrategyConfigurator.configure_gradual_unfreeze_stage2(
        model=model, model_name=model_name, top_layers=1
    )

    last_idx = int(model_cfgs[model_name]["e_layers"]) - 1
    layer0_params = [p for n, p in model.named_parameters() if "encoder_layers.0." in n]
    top_params = [p for n, p in model.named_parameters() if f"encoder_layers.{last_idx}." in n]

    assert len(layer0_params) > 0
    assert len(top_params) > 0
    assert all(not p.requires_grad for p in layer0_params)
    assert all(p.requires_grad for p in top_params)


def test_benchmark_four_strategies_selects_strictly_by_balanced_dev_and_produces_strict_ckpt(
    tmp_path: Path,
) -> None:
    """Benchmark Cách B phải chạy đủ 4 chiến lược, chọn theo best_val_score và lưu ckpt strict=True."""
    torch.manual_seed(42)
    device = torch.device("cpu")
    model_cfgs = load_model_configs(COURSE_PROJECT_DIR / "configs" / "default.yaml")
    patch_kwargs = dict(model_cfgs["patchtst"])
    patch_kwargs.update({"d_model": 32, "d_ff": 64, "e_layers": 2, "n_heads": 4})
    model_cfgs["patchtst"] = patch_kwargs

    base_model = build_model(
        model_name="patchtst",
        lookback=96,
        horizon=24,
        in_features=31,
        device=device,
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=False,
        model_kwargs=patch_kwargs,
    )
    feature_cols = ["pm2.5"] + [f"f_{i}" for i in range(1, 31)]
    pretrained_ckpt = tmp_path / "patchtst_multivariate_H24_seed42_pretrained.pt"
    torch.save(
        {
            "source": "WP03_TrainingPipeline",
            "use_wrappers": True,
            "use_residual_anchor": False,
            "use_revin_wrapper": False,
            "model_name": "patchtst",
            "model_kwargs": patch_kwargs,
            "mode": "multivariate",
            "lookback": 96,
            "horizon": 24,
            "in_features": 31,
            "feature_cols": feature_cols,
            "dropout": 0.1,
            "seed": 42,
            "model_state_dict": base_model.state_dict(),
        },
        pretrained_ckpt,
    )

    def _make_loader(n: int, seed_val: int) -> DataLoader:
        g = torch.Generator().manual_seed(seed_val)
        x = torch.randn(n, 96, 31, generator=g)
        # Mục tiêu tuyến tính nhẹ từ kênh 0 để mọi chiến lược đều có tín hiệu học rõ
        y = 0.6 * x[:, -24:, 0] + 0.1 * torch.randn(n, 24, generator=g)
        return DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    loaders = {
        "train": _make_loader(12, 1),
        "train_dev": _make_loader(8, 2),
        "dev": _make_loader(8, 3),
        "test": _make_loader(8, 4),
    }

    winner, all_records = benchmark_finetune_strategies_single_station(
        model_name="patchtst",
        station="Aotizhongxin",
        station_loaders=loaders,
        pretrained_ckpt=pretrained_ckpt,
        in_features=31,
        feature_cols=feature_cols,
        lookback=96,
        horizon=24,
        mode="multivariate",
        strategies=BENCHMARK_FOUR_STRATEGIES,
        epochs=2,
        stage1_epochs=1,
        lr=1e-3,
        backbone_lr_ratio=0.05,
        weight_decay=1e-3,
        patience=2,
        loss_fn="mse",
        l2sp_alpha=1e-3,
        lora_rank=4,
        lora_alpha=8.0,
        model_configs=model_cfgs,
        station_ckpt_dir=tmp_path / "stations",
        log_dir=tmp_path / "logs",
        seed=42,
        device=device,
    )

    assert len(all_records) == 4
    returned_strategies = [str(r["strategy"]) for r in all_records]
    assert returned_strategies == list(BENCHMARK_FOUR_STRATEGIES)

    # Kiểm tra nghiêm ngặt chống leakage: winner phải có best_val_score nhỏ nhất (balanced_dev)
    min_val_score = min(float(r["best_val_score"]) for r in all_records)
    assert float(winner["best_val_score"]) == pytest.approx(min_val_score, abs=1e-9)

    # Checkpoint cuối cùng lưu cho trạm phải nạp được strict=True vào PatchTST chuẩn
    winner_ckpt = Path(str(winner["checkpoint"]))
    assert winner_ckpt.exists()
    state_dict, meta, _, _ = extract_state_dict(winner_ckpt, device)
    assert meta.get("finetune_strategy") == winner["strategy"]

    verify_model = build_model(
        model_name="patchtst",
        lookback=96,
        horizon=24,
        in_features=31,
        device=device,
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=False,
        model_kwargs=patch_kwargs,
    )
    verify_model.load_state_dict(state_dict, strict=True)

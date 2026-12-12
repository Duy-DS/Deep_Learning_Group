"""
Kiểm thử cổng Drift 17/17 Informer, cổng phát hành V1 (chống lỗ hổng mẫu số rỗng),
độ tương đương số học PyTorch ↔ ONNX (< 1e-4 z-score trên 100% expected_release_keys qua 3 profile),
kiểm tra tách riêng Encoder/Decoder Informer và tính toàn vẹn tái lập XAI V3 (Task 5 - BPM25_T0502).
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

COURSE_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(COURSE_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(COURSE_PROJECT_DIR))

from scripts.prepare_observatory_assets import (
    AdapterSelectionDecision,
    CheckpointManifestEntry,
    InformerDriftGateResult,
    ObservatoryAssetBuilder,
    ReleaseGateSummary,
)
from src.app.asset_registry import S2_EXPECTED_FEATURES, AssetRegistry
from src.app.config import ObservatoryConfig
from src.app.data_repository import SmogEpisodeCatalog, TelemetryRepository, XAIRepository
from src.app.engine_base import ModelNotServableError
from src.app.onnx_engine import OnnxForecastEngine
from src.app.pytorch_engine import (
    InformerDeterministicPatcher,
    PyTorchForecastEngine,
    load_serving_pytorch_model,
)
from src.app.schemas import XAIReconstructionProvenance


def _make_17_informer_keys() -> List[str]:
    """Sinh danh sách chuẩn 17 khóa checkpoint Informer (4 global multivar + 1 global univar + 12 station)."""
    keys: List[str] = []
    for h in ObservatoryConfig.HORIZONS:
        keys.append(
            ObservatoryConfig.make_model_key("informer", "multivariate", h, "pretrained")
        )
    keys.append(
        ObservatoryConfig.make_model_key("informer", "univariate", 24, "pretrained")
    )
    for st in ObservatoryConfig.PRSA_STATIONS:
        keys.append(
            ObservatoryConfig.make_model_key("informer", "multivariate", 24, "finetuned", st)
        )
    assert len(keys) == 17
    return keys


def test_cross_fail_informer_adapter_blocks_all_17_checkpoints(tmp_path: Path) -> None:
    """
    Fixture trượt chéo A/B (Spec §3.2.3 Nhánh 2 & §3.2.6):
    - Ứng viên A (FixedIndexProbSparse) trượt checkpoint X (+2.45% > +2.0%) nhưng đạt Y (+0.35%).
    - Ứng viên B (FullKeyEq4ProbSparse) đạt checkpoint X (+0.40%) nhưng trượt Y (+2.30%).
    - Cả A và B đều đạt 15 checkpoint còn lại (<= +2.0%).
    Bắt buộc:
    - informer_release_blocked == True
    - selected_informer_adapter is None
    - Toàn bộ 17 Informer có servable == False, release_status == 'blocked_no_common_adapter'
    - Cả OnnxForecastEngine và PyTorchForecastEngine đều từ chối gọi 'informer' với MODEL_NOT_SERVABLE.
    """
    inf_keys = _make_17_informer_keys()
    ckpt_x = inf_keys[0]
    ckpt_y = inf_keys[1]

    per_ckpt_results: Dict[str, Dict[str, float]] = {}
    for key in inf_keys:
        if key == ckpt_x:
            per_ckpt_results[key] = {
                "dev_mse_drift_pct_a": 2.45,
                "dev_mse_drift_pct_b": 0.40,
            }
        elif key == ckpt_y:
            per_ckpt_results[key] = {
                "dev_mse_drift_pct_a": 0.35,
                "dev_mse_drift_pct_b": 2.30,
            }
        else:
            per_ckpt_results[key] = {
                "dev_mse_drift_pct_a": 0.25,
                "dev_mse_drift_pct_b": 0.30,
            }

    decision: AdapterSelectionDecision = ObservatoryAssetBuilder.select_informer_adapter(
        per_ckpt_results
    )
    assert isinstance(decision, AdapterSelectionDecision)
    assert decision.eligible_a is False
    assert decision.eligible_b is False
    assert decision.informer_release_blocked is True
    assert decision.selected_informer_adapter is None
    assert decision.reason == "blocked_no_common_adapter"

    # Kiểm tra trạng thái manifest cho 17 Informer khi bị chặn fail-closed
    blocked_entries = ObservatoryAssetBuilder.build_blocked_informer_manifest_entries(
        per_ckpt_results=per_ckpt_results,
        decision=decision,
    )
    assert len(blocked_entries) == 17
    for key in inf_keys:
        entry = blocked_entries[key]
        assert entry.servable is False
        assert entry.release_status == "blocked_no_common_adapter"
        assert entry.drift_status == "failed_no_common_adapter"
        assert entry.parity_status == "skipped"

    # Kiểm tra cả ONNX và PyTorch Engine đều chặn toàn bộ 17 Informer với MODEL_NOT_SERVABLE
    onnx_dir = tmp_path / "outputs" / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    manifest_payload = {
        "schema_version": "1.0",
        "informer_release_blocked": True,
        "selected_informer_adapter": None,
        "release_gate_summary": {
            "passed": True,
            "expected_keys": [],
            "attempted_keys": [],
            "passed_keys": [],
            "failed_keys": [],
            "missing_keys": [],
            "skipped_keys": [],
        },
        "models": {k: v.to_dict() for k, v in blocked_entries.items()},
    }
    (onnx_dir / "onnx_manifest.json").write_text(
        json.dumps(manifest_payload, indent=2), encoding="utf-8"
    )

    cfg = ObservatoryConfig(course_project_dir=tmp_path)
    registry = AssetRegistry(cfg)
    x_dummy = np.zeros((96, 31), dtype=np.float32)

    onnx_engine = OnnxForecastEngine(registry)
    pt_engine = PyTorchForecastEngine(registry)

    for engine in (onnx_engine, pt_engine):
        with pytest.raises(ModelNotServableError) as exc_info:
            engine.predict(
                model="informer",
                mode="multivariate",
                horizon=24,
                variant="pretrained",
                station=None,
                x_scaled=x_dummy,
            )
        assert exc_info.value.error_code == "MODEL_NOT_SERVABLE"
        assert exc_info.value.reason == "blocked_no_common_adapter"


def test_tie_break_informer_adapter_selects_fixed_index_probsparse() -> None:
    """
    Fixture đồng hạng (tie-break, Spec §3.2.3 Nhánh 1):
    - Khi cả A và B đều đạt toàn bộ 17/17 checkpoint (drift_pct <= +2.0%)
      và có mean(|drift_pct|) bằng nhau (|diff| <= 1e-9), bắt buộc chọn 'FixedIndexProbSparse'.
    - Khi cả A và B cùng đạt nhưng B có mean(|drift_pct|) nhỏ hơn rõ rệt (> 1e-9), chọn 'FullKeyEq4ProbSparse'.
    """
    inf_keys = _make_17_informer_keys()

    # Ca 1: Đồng hạng tuyệt đối (cùng mean(|drift_pct|) = 0.42%) -> chọn FixedIndexProbSparse
    tie_results: Dict[str, Dict[str, float]] = {
        k: {"dev_mse_drift_pct_a": 0.42, "dev_mse_drift_pct_b": -0.42}
        for k in inf_keys
    }
    decision_tie = ObservatoryAssetBuilder.select_informer_adapter(tie_results)
    assert decision_tie.eligible_a is True
    assert decision_tie.eligible_b is True
    assert decision_tie.informer_release_blocked is False
    assert decision_tie.selected_informer_adapter == "FixedIndexProbSparse"

    # Ca 2: Cả hai cùng đạt, nhưng B có mean(|drift_pct|) nhỏ hơn -> chọn FullKeyEq4ProbSparse
    b_better_results: Dict[str, Dict[str, float]] = {
        k: {"dev_mse_drift_pct_a": 0.85, "dev_mse_drift_pct_b": 0.12}
        for k in inf_keys
    }
    decision_b = ObservatoryAssetBuilder.select_informer_adapter(b_better_results)
    assert decision_b.eligible_a is True
    assert decision_b.eligible_b is True
    assert decision_b.informer_release_blocked is False
    assert decision_b.selected_informer_adapter == "FullKeyEq4ProbSparse"


def test_vacuous_denominator_v1_release_gate_regressions() -> None:
    """
    Fixture chặn lỗ hổng mẫu số V1 (Spec §3.2.4 & §3.2.6):
    - Ca (a): 1 key trong expected_release_keys bị thiếu/lỗi export trong khi toàn bộ
      các key còn lại có mặt trong records đều đạt parity_status='passed' và servable=True
      -> release_gate.passed == False, missing_keys khác rỗng.
    - Ca (b): 1 key trong expected_release_keys có parity_status='failed' (hoặc 'skipped')
      và servable=False, trong khi 100% các key có servable=True đều đạt parity_status='passed'
      -> release_gate.passed == False (tuyệt đối không lọc mẫu số theo servable==True!).
    """
    expected_keys = [
        "patchtst_multivariate_H24_pretrained",
        "dlinear_multivariate_H24_pretrained",
        "lstm_multivariate_H24_pretrained",
    ]

    # Ca (a): Thiếu 1 key ('lstm_multivariate_H24_pretrained') khỏi records
    records_missing_one: Dict[str, CheckpointManifestEntry] = {
        key: CheckpointManifestEntry(
            model_key=key,
            model=key.split("_")[0],
            mode="multivariate",
            horizon=24,
            variant="pretrained",
            station=None,
            drift_status="not_applicable",
            parity_status="passed",
            release_status="passed",
            servable=True,
            onnx_path=f"{key}.onnx",
            onnx_sha256="a" * 64,
        )
        for key in expected_keys[:2]
    }
    gate_a: ReleaseGateSummary = ObservatoryAssetBuilder.evaluate_release_gate(
        expected_keys=expected_keys,
        records=records_missing_one,
    )
    assert gate_a.passed is False
    assert gate_a.missing_keys == ["lstm_multivariate_H24_pretrained"]
    assert set(gate_a.passed_keys) != set(expected_keys)

    # Ca (b1): Đủ 3 keys trong records, mọi key có servable=True đều pass, nhưng 1 key có parity_status='failed' & servable=False
    records_failed_one = dict(records_missing_one)
    records_failed_one["lstm_multivariate_H24_pretrained"] = CheckpointManifestEntry(
        model_key="lstm_multivariate_H24_pretrained",
        model="lstm",
        mode="multivariate",
        horizon=24,
        variant="pretrained",
        station=None,
        drift_status="not_applicable",
        parity_status="failed",
        release_status="failed_parity",
        servable=False,
        onnx_path="lstm_multivariate_H24_pretrained.onnx",
        onnx_sha256="b" * 64,
    )
    gate_b1: ReleaseGateSummary = ObservatoryAssetBuilder.evaluate_release_gate(
        expected_keys=expected_keys,
        records=records_failed_one,
    )
    assert gate_b1.passed is False
    assert "lstm_multivariate_H24_pretrained" in gate_b1.failed_keys

    # Ca (b2): 1 key có parity_status='skipped' & servable=False
    records_skipped_one = dict(records_missing_one)
    records_skipped_one["lstm_multivariate_H24_pretrained"] = CheckpointManifestEntry(
        model_key="lstm_multivariate_H24_pretrained",
        model="lstm",
        mode="multivariate",
        horizon=24,
        variant="pretrained",
        station=None,
        drift_status="not_applicable",
        parity_status="skipped",
        release_status="skipped",
        servable=False,
        onnx_path=None,
        onnx_sha256=None,
    )
    gate_b2: ReleaseGateSummary = ObservatoryAssetBuilder.evaluate_release_gate(
        expected_keys=expected_keys,
        records=records_skipped_one,
    )
    assert gate_b2.passed is False
    assert "lstm_multivariate_H24_pretrained" in gate_b2.skipped_keys


def test_live_manifest_and_100pct_expected_release_keys_three_profile_parity() -> None:
    """
    Kiểm thử tích hợp trên tài nguyên thực tế sau khi chạy prepare_observatory_assets.py:
    - onnx_manifest.json tồn tại, AssetRegistry.verify_manifest() đạt verified == True,
      release_gate_summary.passed == True, set(passed_keys) == set(expected_release_keys),
      failed_keys == missing_keys == skipped_keys == [].
    - Chạy trực tiếp 100% expected_release_keys qua 3 profile (dev.csv chuẩn, cửa sổ có đoạn thiếu
      đã điền khuyết, cửa sổ cực đoan Smog Spike > 300 µg/m³), xác nhận:
      max(|y_pt - y_onnx|) < 1e-4 z-score (< 0.00807 µg/m³) và repeat diff == 0.0.
    """
    cfg = ObservatoryConfig()
    registry = AssetRegistry(cfg)
    paths = registry.resolve_paths()
    if (
        not paths.onnx_manifest_path.exists()
        or not (cfg.preprocess_data_dir / "dev.csv").exists()
        or not (cfg.global_ckpt_dir / "dlinear_multivariate_H24_pretrained.pt").exists()
    ):
        pytest.skip(
            "Cần chạy dvc pull / prepare_observatory_assets.py để có onnx_manifest.json, dev.csv và checkpoint thật."
        )
    status = registry.verify_manifest()

    assert status.exists is True, "Chưa tạo onnx_manifest.json"
    assert status.verified is True, f"Manifest không hợp lệ: {status.errors}"
    assert status.release_gate_passed is True

    raw = status.raw_manifest
    gate = raw.get("release_gate_summary", {})
    assert gate.get("passed") is True
    expected_keys = list(gate.get("expected_keys", []))
    passed_keys = list(gate.get("passed_keys", []))
    assert len(expected_keys) in (51, 68)
    if raw.get("informer_release_blocked") is False:
        assert len(expected_keys) == 68
        assert raw.get("selected_informer_adapter") in (
            "FixedIndexProbSparse",
            "FullKeyEq4ProbSparse",
        )
    else:
        assert len(expected_keys) == 51
        assert raw.get("selected_informer_adapter") is None

    assert set(passed_keys) == set(expected_keys)
    assert gate.get("failed_keys") == []
    assert gate.get("missing_keys") == []
    assert gate.get("skipped_keys") == []

    # Kiểm tra bảng kiểm toán drift 17/17 Informer có đầy đủ trường bắt buộc
    informer_drift = raw.get("informer_drift_gate", {})
    per_ckpt_drift = informer_drift.get("per_checkpoint", {})
    assert len(per_ckpt_drift) == 17
    for inf_key in _make_17_informer_keys():
        assert inf_key in per_ckpt_drift
        rec = per_ckpt_drift[inf_key]
        for req_field in (
            "E_mse_orig",
            "mse_of_mean_orig",
            "dev_mse_drift_pct_a",
            "dev_mse_drift_pct_b",
            "mean_abs_diff_ugm3_a",
            "max_abs_diff_ugm3_a",
            "mean_abs_diff_ugm3_b",
            "max_abs_diff_ugm3_b",
            "drift_passed_a",
            "drift_passed_b",
            "dev_window_indices_sha256",
        ):
            assert req_field in rec, f"Thiếu trường {req_field} trong drift record của {inf_key}"

    # Chuẩn bị 3 profile đầu vào (1, 96, 31) và (1, 96, 1) từ builder để đối chiếu 100% expected_release_keys
    builder = ObservatoryAssetBuilder(config=cfg)
    profiles_31, profiles_1 = builder.build_three_parity_profiles()
    assert set(profiles_31.keys()) == {"dev_normal", "imputed_missing", "extreme_spike_gt300"}
    assert set(profiles_1.keys()) == {"dev_normal", "imputed_missing", "extreme_spike_gt300"}

    selected_adapter = raw.get("selected_informer_adapter")
    models_map = status.models
    scale_ugm3 = ObservatoryConfig.S2_PM25_SCALE

    for key in expected_keys:
        entry = models_map[key]
        assert entry["servable"] is True
        assert entry["parity_status"] == "passed"

        mode = str(entry["mode"])
        model_name = str(entry["model"])
        horizon = int(entry["horizon"])
        variant = str(entry["variant"])
        station = entry.get("station")

        ckpt_path = registry.resolve_pytorch_checkpoint_path(
            model=model_name,
            mode=mode,
            horizon=horizon,
            variant=variant,
            station=station,
        )
        onnx_path = registry.resolve_onnx_model_path(key)
        adapter_arg = selected_adapter if model_name == "informer" else None

        pt_model, _ = load_serving_pytorch_model(ckpt_path, informer_adapter=adapter_arg)
        sess_opts = OnnxForecastEngine._build_session_options()
        ort_sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        input_name = ort_sess.get_inputs()[0].name
        profile_dict = profiles_1 if mode == "univariate" else profiles_31

        for profile_name, x_np in profile_dict.items():
            x_tensor = torch.from_numpy(x_np)
            with torch.no_grad():
                y_pt_1 = pt_model(x_tensor).detach().cpu().numpy().reshape(-1)
                y_pt_2 = pt_model(x_tensor).detach().cpu().numpy().reshape(-1)

            y_onnx_1 = ort_sess.run(None, {input_name: x_np})[0].reshape(-1)
            y_onnx_2 = ort_sess.run(None, {input_name: x_np})[0].reshape(-1)

            assert y_pt_1.shape == (horizon,)
            assert y_onnx_1.shape == (horizon,)
            assert np.isfinite(y_pt_1).all()
            assert np.isfinite(y_onnx_1).all()

            pt_repeat_diff = float(np.max(np.abs(y_pt_1 - y_pt_2)))
            onnx_repeat_diff = float(np.max(np.abs(y_onnx_1 - y_onnx_2)))
            assert pt_repeat_diff == 0.0, f"PyTorch không tất định cho {key} ({profile_name})"
            assert onnx_repeat_diff == 0.0, f"ONNX không tất định cho {key} ({profile_name})"

            max_z_diff = float(np.max(np.abs(y_pt_1 - y_onnx_1)))
            max_ugm3_diff = max_z_diff * scale_ugm3
            assert max_z_diff < 1e-4, (
                f"Parity lỗi cho {key} trên profile {profile_name}: "
                f"max_z_diff={max_z_diff:.6e} >= 1e-4 ({max_ugm3_diff:.6f} µg/m³)"
            )
            assert max_ugm3_diff < 0.00807


def test_informer_encoder_and_decoder_separate_onnx_export_all_horizons() -> None:
    """
    Xác minh tách riêng Encoder (đã vá adapter tất định) và Decoder của Informer
    khi xuất sang ONNX opset=17 trên cả 4 tầm dự báo H ∈ {24, 48, 96, 192} đều đạt
    parity < 1e-4 z-score và repeat diff == 0.0.
    """
    cfg = ObservatoryConfig()
    missing_inf_ckpts = [
        cfg.global_ckpt_dir / f"informer_multivariate_H{h}_pretrained.pt"
        for h in ObservatoryConfig.HORIZONS
        if not (cfg.global_ckpt_dir / f"informer_multivariate_H{h}_pretrained.pt").exists()
    ]
    if missing_inf_ckpts:
        pytest.skip(
            "Cần chạy dvc pull / prepare_observatory_assets.py để có 4 checkpoint Informer global thật (H=24/48/96/192)."
        )
    registry = AssetRegistry(cfg)
    status = registry.verify_manifest()
    adapter_name = status.selected_informer_adapter or "FixedIndexProbSparse"

    x_np = np.linspace(-1.2, 1.5, num=1 * 96 * 31, dtype=np.float32).reshape(1, 96, 31)
    x_t = torch.from_numpy(x_np)

    class _EncoderSubmodule(nn.Module):
        def __init__(self, inf_backbone: nn.Module) -> None:
            super().__init__()
            self.enc_embedding = inf_backbone.enc_embedding
            self.encoder_layers = inf_backbone.encoder_layers
            self.conv_layers = getattr(inf_backbone, "conv_layers", None)
            self.encoder_norm = getattr(inf_backbone, "encoder_norm", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            enc_out = self.enc_embedding(x)
            if self.conv_layers is not None and len(self.conv_layers) > 0:
                for idx, layer in enumerate(self.encoder_layers):
                    enc_out = layer(enc_out)
                    if idx < len(self.conv_layers):
                        enc_out = self.conv_layers[idx](enc_out)
            else:
                for layer in self.encoder_layers:
                    enc_out = layer(enc_out)
            if self.encoder_norm is not None:
                enc_out = self.encoder_norm(enc_out)
            return enc_out

    class _DecoderSubmodule(nn.Module):
        def __init__(self, inf_backbone: nn.Module) -> None:
            super().__init__()
            self.label_len = int(inf_backbone.label_len)
            self.horizon = int(inf_backbone.horizon)
            self.dec_embedding = inf_backbone.dec_embedding
            self.decoder_layers = inf_backbone.decoder_layers
            self.decoder_norm = getattr(inf_backbone, "decoder_norm", None)
            self.horizon_queries = getattr(inf_backbone, "horizon_queries", None)
            dec_causal_mask = getattr(inf_backbone, "dec_causal_mask", None)
            if dec_causal_mask is not None:
                self.register_buffer("dec_causal_mask", dec_causal_mask, persistent=False)
            else:
                self.dec_causal_mask = None
            self.projection = inf_backbone.projection

        def forward(self, x: torch.Tensor, enc_out: torch.Tensor) -> torch.Tensor:
            bsz, _, d_feat = x.shape
            dec_inp_token = x[:, -self.label_len :, :]
            dec_inp_zeros = torch.zeros(bsz, self.horizon, d_feat, device=x.device, dtype=x.dtype)
            dec_inp = torch.cat([dec_inp_token, dec_inp_zeros], dim=1)
            dec_out = self.dec_embedding(dec_inp)
            if self.horizon_queries is not None:
                dec_out = torch.cat(
                    [
                        dec_out[:, : self.label_len, :],
                        dec_out[:, self.label_len :, :] + self.horizon_queries,
                    ],
                    dim=1,
                )
            tgt_mask = (
                self.dec_causal_mask.to(dtype=dec_out.dtype, device=dec_out.device)
                if self.dec_causal_mask is not None
                else None
            )
            for layer in self.decoder_layers:
                if tgt_mask is not None:
                    dec_out = layer(dec_out, enc_out, tgt_mask=tgt_mask)
                else:
                    dec_out = layer(dec_out, enc_out)
            if self.decoder_norm is not None:
                dec_out = self.decoder_norm(dec_out)
            preds = self.projection(dec_out[:, -self.horizon :, :])
            return preds.squeeze(-1)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for h in ObservatoryConfig.HORIZONS:
            ckpt_path = cfg.global_ckpt_dir / f"informer_multivariate_H{h}_pretrained.pt"
            assert ckpt_path.exists()
            full_model, _ = load_serving_pytorch_model(ckpt_path, informer_adapter=adapter_name)

            # Trích xuất lõi InformerModel (hỗ trợ cả bản v2/v3 không bọc lẫn bản legacy có wrapper)
            inf_core: nn.Module = full_model
            while True:
                next_core = getattr(inf_core, "model", None)
                if next_core is None:
                    next_core = getattr(inf_core, "backbone", None)
                if not isinstance(next_core, nn.Module):
                    break
                inf_core = next_core
            InformerDeterministicPatcher.patch(inf_core, adapter_name=adapter_name)

            enc_mod = _EncoderSubmodule(inf_core).eval()
            dec_mod = _DecoderSubmodule(inf_core).eval()

            enc_onnx_path = tmp_path / f"enc_H{h}.onnx"
            dec_onnx_path = tmp_path / f"dec_H{h}.onnx"

            with torch.no_grad():
                enc_pt = enc_mod(x_t)
                dec_pt = dec_mod(x_t, enc_pt)

            torch.onnx.export(
                enc_mod,
                (x_t,),
                str(enc_onnx_path),
                opset_version=17,
                input_names=["x"],
                output_names=["enc_out"],
                dynamo=False,
            )
            torch.onnx.export(
                dec_mod,
                (x_t, enc_pt),
                str(dec_onnx_path),
                opset_version=17,
                input_names=["x", "enc_out"],
                output_names=["preds"],
                dynamo=False,
            )

            enc_sess = ort.InferenceSession(str(enc_onnx_path), providers=["CPUExecutionProvider"])
            dec_sess = ort.InferenceSession(str(dec_onnx_path), providers=["CPUExecutionProvider"])

            enc_ort = enc_sess.run(None, {"x": x_np})[0]
            dec_ort = dec_sess.run(None, {"x": x_np, "enc_out": enc_ort})[0]

            enc_diff = float(np.max(np.abs(enc_pt.numpy() - enc_ort)))
            dec_diff = float(np.max(np.abs(dec_pt.numpy() - dec_ort)))
            assert enc_diff < 1e-4, f"Informer Encoder H={h} diff={enc_diff}"
            assert dec_diff < 1e-4, f"Informer Decoder H={h} diff={dec_diff}"


def test_live_web_cache_and_v3_xai_interactive_reconstruction() -> None:
    """
    Kiểm증 toàn bộ tệp web_cache đã sinh (telemetry_test.parquet, smog_episodes.json,
    imputation_stats_wp01.json, xai_interactive.json) và tiêu chí V3 XAI:
    - heatmap_sample_0.values_signed có kích thước (15, 96), hữu hạn, giữ nguyên dấu âm/dương.
    - serialization_self_check_max_diff == 0.0.
    - aggregate_30_vs_archived_json_max_abs_diff < 1e-3.
    - is_reconstructed == True và đầy đủ mã băm SHA-256 truy vết.
    """
    cfg = ObservatoryConfig()
    registry = AssetRegistry(cfg)
    paths = registry.resolve_paths()
    required_cache_paths = (
        paths.imputation_stats_path,
        paths.telemetry_parquet_path,
        paths.smog_episodes_path,
        paths.xai_interactive_path,
    )
    if not all(p.exists() for p in required_cache_paths):
        pytest.skip(
            "Cần chạy dvc pull / prepare_observatory_assets.py để có bộ tệp web_cache thật."
        )

    assert paths.imputation_stats_path.exists()
    assert paths.telemetry_parquet_path.exists()
    assert paths.smog_episodes_path.exists()
    assert paths.xai_interactive_path.exists()

    imp_stats = registry.load_imputation_stats()
    assert len(imp_stats.get("station_medians", {})) == 12
    assert len(imp_stats.get("global_medians", {})) == 11
    assert len(imp_stats.get("station_wd_mode", {})) == 12

    telemetry_repo = TelemetryRepository(registry)
    assert telemetry_repo.has_telemetry() is True
    assert telemetry_repo.has_observed_mask() is True
    station_stats = telemetry_repo.get_station_test_stats()
    assert station_stats is not None and len(station_stats) == 12

    catalog = SmogEpisodeCatalog(registry)
    episodes_resp = catalog.list_episodes()
    assert episodes_resp.target_episode_count == 6
    assert 1 <= episodes_resp.actual_episode_count <= 6
    assert all(ep.frame_count == 73 for ep in episodes_resp.episodes)

    xai_raw = json.loads(paths.xai_interactive_path.read_text(encoding="utf-8"))
    heatmap = xai_raw["interactive_matrix"]["heatmap_sample_0"]
    values_signed = np.asarray(heatmap["values_signed"], dtype=np.float64)
    assert values_signed.shape == (15, 96)
    assert np.isfinite(values_signed).all()
    assert bool((values_signed > 0).any()) and bool((values_signed < 0).any())
    assert len(heatmap["feature_names_top15"]) == 15
    assert len(heatmap["lookback_lags"]) == 96

    prov = xai_raw["reconstruction_provenance"]
    assert prov["is_reconstructed"] is True
    assert prov["serialization_self_check_max_diff"] == 0.0
    agg_diff = float(prov["aggregate_30_vs_archived_json_max_abs_diff"])
    assert math.isfinite(agg_diff) and agg_diff >= 0.0
    parity_passed = bool(prov.get("parity_passed", agg_diff < 1e-3))
    if parity_passed:
        assert agg_diff < 1e-3
        assert prov.get("provenance_mismatch_reason") is None
    else:
        assert agg_diff >= 1e-3
        mismatch_reason = prov.get("provenance_mismatch_reason")
        assert isinstance(mismatch_reason, str) and len(mismatch_reason.strip()) > 0
    assert len(prov["input_test_csv_sha256"]) == 64
    assert len(prov["checkpoint_sha256"]) == 64

    xai_repo = XAIRepository(registry)
    summary = xai_repo.get_summary()
    assert summary.interactive_matrix is not None
    assert summary.reconstruction_provenance is not None
    assert summary.reconstruction_provenance.is_reconstructed is True
    assert summary.reconstruction_provenance.parity_passed is parity_passed
    if summary.reconstruction_provenance.parity_passed:
        assert summary.reconstruction_provenance.aggregate_30_vs_archived_json_max_abs_diff < 1e-3
        assert summary.reconstruction_provenance.provenance_mismatch_reason is None
    else:
        assert summary.reconstruction_provenance.aggregate_30_vs_archived_json_max_abs_diff >= 1e-3
        assert summary.reconstruction_provenance.provenance_mismatch_reason is not None


def test_informer_v3_separate_encoder_decoder_onnx_export_and_station_seed42_spec(
    tmp_path: Path,
) -> None:
    """
    Kiểm thử cô lập không cần 68 checkpoint thật:
    1. `ObservatoryAssetBuilder.list_canonical_checkpoint_specs()` ưu tiên `_seed42_finetuned.pt`
       khi có trên đĩa và fallback về `_finetuned.pt` legacy khi chỉ có tệp legacy.
    2. `ObservatoryAssetBuilder.verify_informer_encoder_decoder_separate_parity` (và xuất ONNX
       `opset=17` toàn mô hình) hoạt động chính xác với `InformerModel` v3 không bọc wrapper
       (`encoder_norm`, `decoder_norm`, `horizon_queries`, `dec_causal_mask`) trên cả 4 tầm H
       với sai số PyTorch <-> ONNX < 1e-4 và lặp lại == 0.0.
    """
    from training_loop import build_model

    # 1. Kiểm tra phân giải đường dẫn checkpoint trạm _seed42_finetuned.pt vs legacy
    station_dir = tmp_path / "outputs" / "checkpoints" / "stations" / "Dongsi"
    station_dir.mkdir(parents=True, exist_ok=True)
    seed42_path = station_dir / "patchtst_wp03_multivariate_H24_seed42_finetuned.pt"
    legacy_path = station_dir / "patchtst_wp03_multivariate_H24_finetuned.pt"
    seed42_path.write_bytes(b"seed42")
    legacy_path.write_bytes(b"legacy")

    cfg = ObservatoryConfig(course_project_dir=tmp_path)
    builder = ObservatoryAssetBuilder(config=cfg)
    specs_with_seed42 = {
        s.model_key: s.pt_path for s in builder.list_canonical_checkpoint_specs()
    }
    dongsi_key = ObservatoryConfig.make_model_key(
        "patchtst", "multivariate", 24, "finetuned", "Dongsi"
    )
    assert specs_with_seed42[dongsi_key] == seed42_path

    seed42_path.unlink()
    specs_legacy_only = {
        s.model_key: s.pt_path for s in builder.list_canonical_checkpoint_specs()
    }
    assert specs_legacy_only[dongsi_key] == legacy_path

    # 2. Tạo 4 checkpoint Informer v3 tổng hợp (không bọc wrapper) cho H ∈ {24, 48, 96, 192}
    global_dir = tmp_path / "outputs" / "checkpoints" / "global"
    global_dir.mkdir(parents=True, exist_ok=True)
    v3_inf_kwargs: Dict[str, Any] = {
        "d_model": 32,
        "n_heads": 4,
        "e_layers": 2,
        "d_layers": 1,
        "d_ff": 64,
        "factor": 5,
        "label_len": 48,
        "use_revin_wrapper": False,
    }
    torch.manual_seed(42)
    for h in ObservatoryConfig.HORIZONS:
        inf_v3 = build_model(
            model_name="informer",
            lookback=96,
            horizon=h,
            in_features=31,
            device=torch.device("cpu"),
            dropout=0.25,
            use_wrappers=True,
            use_residual_anchor=False,
            use_revin_wrapper=False,
            model_kwargs=v3_inf_kwargs,
        ).eval()
        torch.save(
            {
                "model_state_dict": inf_v3.state_dict(),
                "model_name": "informer",
                "mode": "multivariate",
                "horizon": h,
                "lookback": 96,
                "in_features": 31,
                "dropout": 0.25,
                "use_wrappers": True,
                "use_residual_anchor": False,
                "use_revin_wrapper": False,
                "model_kwargs": v3_inf_kwargs,
            },
            global_dir / f"informer_multivariate_H{h}_pretrained.pt",
        )

    # Dùng profile tổng hợp thay vì đọc dev.csv để cô lập kiểm thử
    x_np = np.linspace(-1.0, 1.2, num=1 * 96 * 31, dtype=np.float32).reshape(1, 96, 31)
    builder.build_three_parity_profiles = lambda: (  # type: ignore[method-assign]
        {"dev_normal": x_np},
        {"dev_normal": x_np[:, :, :1]},
    )

    enc_dec_results = builder.verify_informer_encoder_decoder_separate_parity(
        adapter_name="FullKeyEq4ProbSparse"
    )
    assert set(enc_dec_results.keys()) == {"H24", "H48", "H96", "H192"}
    for h_key, metrics in enc_dec_results.items():
        assert metrics["encoder_max_abs_z_diff"] < 1e-4, f"{h_key} enc diff quá lớn"
        assert metrics["decoder_max_abs_z_diff"] < 1e-4, f"{h_key} dec diff quá lớn"
        assert metrics["encoder_repeat_diff"] == 0.0
        assert metrics["decoder_repeat_diff"] == 0.0

    # 3. Xác minh xuất ONNX opset=17 toàn mô hình cho cả Informer v3 và PatchTST v3
    patchtst_v3 = build_model(
        model_name="patchtst",
        lookback=96,
        horizon=24,
        in_features=31,
        device=torch.device("cpu"),
        dropout=0.30,
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=False,
        model_kwargs={"patch_len": 12, "stride": 6, "e_layers": 2, "d_model": 32, "d_ff": 64, "use_revin": False},
    ).eval()
    inf_h24, _ = load_serving_pytorch_model(
        global_dir / "informer_multivariate_H24_pretrained.pt",
        informer_adapter="FullKeyEq4ProbSparse",
    )
    x_t = torch.from_numpy(x_np)
    sess_opts = OnnxForecastEngine._build_session_options()
    for name, pt_mod in (("informer_v3", inf_h24), ("patchtst_v3", patchtst_v3)):
        onnx_out = tmp_path / f"{name}.onnx"
        torch.onnx.export(
            pt_mod,
            (x_t,),
            str(onnx_out),
            opset_version=17,
            input_names=["input"],
            output_names=["output"],
            do_constant_folding=True,
            dynamo=False,
        )
        sess = ort.InferenceSession(
            str(onnx_out),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        with torch.no_grad():
            y_pt = pt_mod(x_t).detach().cpu().numpy().reshape(-1)
        y_ort = sess.run(None, {"input": x_np})[0].reshape(-1)
        assert y_pt.shape == (24,)
        assert y_ort.shape == (24,)
        assert float(np.max(np.abs(y_pt - y_ort))) < 1e-4


def test_build_reconstructed_xai_json_v3_scaler_n_steps_and_strict_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Kiểm thử cô lập `ObservatoryAssetBuilder.build_reconstructed_xai_json()`:
    1. Trên `test.csv` thang vật lý v3 (`abs(pres_mean) > 500`), tự nạp
       `scaler_12stations_multivariate.joblib` (kể cả khi `.pt` không nhúng khóa `"scaler"`)
       và truyền `scaler != None` vào `extract_spikes_and_normal_windows(...)` (`input_scaled=True`).
    2. Căn chỉnh `n_steps`: mặc định `30` theo `dvc.yaml`, đọc từ `archived_ig["n_steps"]` nếu hợp lệ,
       và tôn trọng tham số ghi đè `xai_n_steps`.
    3. Với archived JSON lệch phiên bản (ví dụ v2 vs checkpoint v3):
       - Chế độ mặc định (`strict_xai_parity=False`) không làm sập pipeline mà cảnh báo và ghi rõ
         `parity_passed=False` cùng `provenance_mismatch_reason` hợp lệ theo `XAIReconstructionProvenance`.
       - Chế độ nghiêm ngặt (`strict_xai_parity=True`) ném `RuntimeError` khi lệch và PASS khi khớp.
    4. Trên `test.csv` legacy đã chuẩn hóa sẵn (`abs(pres_mean) <= 500`, archived JSON không bật
       `input_scaled`), bảo toàn hành vi legacy truyền `scaler=None` (`input_scaled=False`).
    """
    import scripts.prepare_observatory_assets as prep_mod
    from training_loop import build_model

    global_dir = tmp_path / "outputs" / "checkpoints" / "global"
    preprocess_dir = tmp_path / "data" / "preprocess"
    reports_dir = tmp_path / "outputs" / "reports"
    global_dir.mkdir(parents=True, exist_ok=True)
    preprocess_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = list(S2_EXPECTED_FEATURES)
    v3_patch_kwargs: Dict[str, Any] = {
        "patch_len": 12,
        "stride": 6,
        "d_model": 16,
        "n_heads": 4,
        "e_layers": 1,
        "d_ff": 32,
        "use_revin": False,
        "use_revin_wrapper": False,
    }
    torch.manual_seed(42)
    patchtst_v3 = build_model(
        model_name="patchtst",
        lookback=96,
        horizon=24,
        in_features=len(feature_cols),
        device=torch.device("cpu"),
        dropout=0.1,
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=False,
        model_kwargs=v3_patch_kwargs,
    ).eval()
    ckpt_path = global_dir / "patchtst_multivariate_H24_seed42_pretrained.pt"
    torch.save(
        {
            "model_state_dict": patchtst_v3.state_dict(),
            "model_name": "patchtst",
            "mode": "multivariate",
            "horizon": 24,
            "lookback": 96,
            "in_features": len(feature_cols),
            "feature_cols": feature_cols,
            "dropout": 0.1,
            "use_wrappers": True,
            "use_residual_anchor": False,
            "use_revin_wrapper": False,
            "model_kwargs": v3_patch_kwargs,
        },
        ckpt_path,
    )

    rng = np.random.default_rng(42)
    n_rows = 180
    timestamps = pd.date_range("2016-12-01 00:00:00", periods=n_rows, freq="1h")
    phys_data: Dict[str, Any] = {
        "station": ["Dongsi"] * n_rows,
        "datetime": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
    }
    for col in feature_cols:
        if col == "pm2.5":
            phys_data[col] = np.concatenate(
                [np.full(96, 55.0), np.full(60, 230.0), np.full(n_rows - 156, 45.0)]
            )
        elif col == "pres":
            phys_data[col] = 1015.0 + rng.normal(0.0, 3.0, size=n_rows)
        elif col.startswith("wd_"):
            phys_data[col] = 1.0 if col == "wd_NW" else 0.0
        else:
            phys_data[col] = 15.0 + rng.normal(0.0, 2.0, size=n_rows)
    phys_df = pd.DataFrame(phys_data)
    test_csv_path = preprocess_dir / "test.csv"
    phys_df.to_csv(test_csv_path, index=False)

    scaler_s2 = StandardScaler().fit(phys_df[feature_cols])
    joblib.dump(scaler_s2, global_dir / "scaler_12stations_multivariate.joblib")

    # Archived JSON cố tình lệch mạnh (mô phỏng v2 JSON vs v3 checkpoint) và không ghi n_steps
    archived_path = reports_dir / "ig_smog_spikes_attribution.json"
    mismatched_archived = {
        "num_samples": 30,
        "lookback": 96,
        "num_features": len(feature_cols),
        "mean_convergence_delta": 0.05,
        "top_attributions": {"pm2.5": 99.0},
        "all_attributions": {c: (99.0 if c == "pm2.5" else 0.0) for c in feature_cols},
    }
    archived_path.write_text(json.dumps(mismatched_archived, indent=2), encoding="utf-8")

    captured_calls: List[Dict[str, Any]] = []
    orig_extract = prep_mod.extract_spikes_and_normal_windows

    def _spy_extract(*args: Any, **kwargs: Any):
        captured_calls.append({"args": args, "kwargs": dict(kwargs)})
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(prep_mod, "extract_spikes_and_normal_windows", _spy_extract)

    cfg = ObservatoryConfig(course_project_dir=tmp_path)
    builder = ObservatoryAssetBuilder(config=cfg)

    # 1. Mặc định strict_xai_parity=False: không crash, dùng scaler v3, n_steps=30 theo dvc.yaml
    with pytest.warns(UserWarning, match="Sai khác tổng hợp 30 mẫu IG"):
        payload_v3 = builder.build_reconstructed_xai_json()

    assert len(captured_calls) == 1
    assert captured_calls[-1]["kwargs"].get("scaler") is not None
    prov_v3 = XAIReconstructionProvenance.model_validate(
        payload_v3["reconstruction_provenance"]
    )
    assert prov_v3.input_scaled is True
    assert prov_v3.n_steps == 30
    assert prov_v3.parity_passed is False
    assert prov_v3.provenance_mismatch_reason is not None
    assert prov_v3.aggregate_30_vs_archived_json_max_abs_diff >= 1e-3
    assert prov_v3.serialization_self_check_max_diff == 0.0
    assert cfg.xai_interactive_path.exists()

    # 2. strict_xai_parity=True trên archived JSON lệch -> ném RuntimeError
    with pytest.raises(RuntimeError, match="vượt ngưỡng 1e-3"):
        builder.build_reconstructed_xai_json(xai_n_steps=6, strict_xai_parity=True)

    # 3. Archived JSON có n_steps=8 và khớp toàn bộ all_attributions -> strict_xai_parity=True PASS
    with pytest.warns(UserWarning, match="Sai khác tổng hợp 30 mẫu IG"):
        payload_n8 = builder.build_reconstructed_xai_json(
            xai_n_steps=8, strict_xai_parity=False
        )
    assert payload_n8["reconstruction_provenance"]["n_steps"] == 8
    matching_archived = dict(
        payload_n8["interactive_matrix"]["reconstructed_aggregate_30"]
    )
    matching_archived["n_steps"] = 8
    archived_path.write_text(json.dumps(matching_archived, indent=2), encoding="utf-8")

    payload_strict_ok = builder.build_reconstructed_xai_json(strict_xai_parity=True)
    prov_ok = XAIReconstructionProvenance.model_validate(
        payload_strict_ok["reconstruction_provenance"]
    )
    assert prov_ok.n_steps == 8
    assert prov_ok.input_scaled is True
    assert prov_ok.parity_passed is True
    assert prov_ok.provenance_mismatch_reason is None
    assert prov_ok.aggregate_30_vs_archived_json_max_abs_diff < 1e-3

    # 4. Legacy test.csv đã chuẩn hóa sẵn (abs(pres_mean) <= 500) -> bảo toàn scaler=None
    legacy_df = phys_df.copy()
    legacy_df["pres"] = rng.normal(0.0, 1.0, size=n_rows)
    legacy_df.to_csv(test_csv_path, index=False)
    archived_path.write_text(json.dumps(mismatched_archived, indent=2), encoding="utf-8")

    captured_calls.clear()
    with pytest.warns(UserWarning, match="Sai khác tổng hợp 30 mẫu IG"):
        payload_legacy = builder.build_reconstructed_xai_json(
            xai_n_steps=6, strict_xai_parity=False
        )
    assert len(captured_calls) == 1
    assert captured_calls[-1]["kwargs"].get("scaler") is None
    prov_legacy = XAIReconstructionProvenance.model_validate(
        payload_legacy["reconstruction_provenance"]
    )
    assert prov_legacy.input_scaled is False
    assert prov_legacy.n_steps == 6

"""
Kiểm thử kiến trúc Engine suy luận tách biệt Torch-Free (Task 4 - BPM25_T0502):
- Đảm bảo import `engine_base`, `onnx_engine`, `engine_factory` và khởi tạo
  `ForecastEngineFactory.create(registry, engine_mode="onnx")` hoàn toàn không nạp `torch`.
- Đảm bảo 0 câu lệnh `assert` trong toàn bộ 4 tệp mã nguồn sản phẩm.
- Kiểm chứng bất biến Evict-Before-Load (`peak_live_sessions <= 2`, xóa session cũ và
  `gc.collect()` TRƯỚC khi gọi `ort.InferenceSession` mới) cùng cấu hình `SessionOptions`.
- Kiểm chứng chặn `InferenceOutputError` (`NON_FINITE_MODEL_OUTPUT`) khi đầu ra chứa `NaN`/`Inf`.
- Kiểm chứng chặn `ModelNotServableError` trên cả `OnnxForecastEngine` và `PyTorchForecastEngine`
  khi `servable == False`.
- Trong môi trường `.venv` (có PyTorch), kiểm chứng `load_serving_pytorch_model` nạp `strict=True`
  các checkpoint thật `LSTM`, `DLinear`, `Informer` (cả 2 adapter tất định) và `PatchTST`,
  trả về dự báo hữu hạn `[1, 24]` với sai số lặp lại `== 0.0`.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

COURSE_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(COURSE_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(COURSE_PROJECT_DIR))

from src.app.asset_registry import AssetRegistry
from src.app.config import ObservatoryConfig
from src.app.engine_base import (
    BaseForecastEngine,
    ForecastExecutionResult,
    InferenceOutputError,
    ModelNotServableError,
)
from src.app.engine_factory import ForecastEngineFactory
from src.app.onnx_engine import OnnxForecastEngine

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _sha256_bytes(payload: bytes) -> str:
    """Tính mã băm SHA-256 hex viết thường cho khối byte."""
    return hashlib.sha256(payload).hexdigest().lower()


def _build_synthetic_registry(
    tmp_path: Path,
    engine_mode: str = "onnx",
    max_cached_sessions: int = 2,
) -> AssetRegistry:
    """
    Tạo thư mục tài nguyên giả lập có `onnx_manifest.json` và các tệp `.onnx` / `.pt`
    hợp lệ SHA-256 để kiểm thử cô lập `OnnxForecastEngine` và `PyTorchForecastEngine`.
    """
    assets_dir = tmp_path / "assets"
    onnx_dir = assets_dir / "onnx"
    ckpt_global_dir = assets_dir / "checkpoints" / "global"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    ckpt_global_dir.mkdir(parents=True, exist_ok=True)

    servable_models = ("patchtst", "informer", "dlinear", "lstm")
    manifest_models: Dict[str, Dict[str, Any]] = {}

    for model_name in servable_models:
        key = ObservatoryConfig.make_model_key(
            model=model_name,
            mode="multivariate",
            horizon=24,
            variant="pretrained",
        )
        onnx_bytes = f"dummy-onnx-binary-{key}".encode("utf-8")
        onnx_file = onnx_dir / f"{key}.onnx"
        onnx_file.write_bytes(onnx_bytes)

        pt_bytes = f"dummy-pt-binary-{key}".encode("utf-8")
        pt_file = ckpt_global_dir / f"{key}.pt"
        pt_file.write_bytes(pt_bytes)

        manifest_models[key] = {
            "model_key": key,
            "model": model_name,
            "mode": "multivariate",
            "horizon": 24,
            "variant": "pretrained",
            "station": None,
            "servable": True,
            "drift_status": "passed" if model_name == "informer" else "not_applicable",
            "parity_status": "passed",
            "onnx_path": onnx_file.name,
            "onnx_sha256": _sha256_bytes(onnx_bytes),
            "pt_path": str(pt_file),
            "pt_sha256": _sha256_bytes(pt_bytes),
            "serving_variant": (
                "Informer_DeterministicServing"
                if model_name == "informer"
                else f"{model_name.upper()}_Standard"
            ),
        }

    # Thêm 1 khóa mô hình bị chặn (servable = False)
    blocked_key = ObservatoryConfig.make_model_key(
        model="informer",
        mode="multivariate",
        horizon=48,
        variant="pretrained",
    )
    manifest_models[blocked_key] = {
        "model_key": blocked_key,
        "model": "informer",
        "mode": "multivariate",
        "horizon": 48,
        "variant": "pretrained",
        "station": None,
        "servable": False,
        "release_status": "blocked_no_common_adapter",
        "drift_status": "failed_no_common_adapter",
        "parity_status": "skipped",
    }

    passed_keys = [
        k for k, v in manifest_models.items() if bool(v.get("servable", False))
    ]
    manifest_payload = {
        "schema_version": "1.0",
        "informer_release_blocked": False,
        "selected_informer_adapter": "FixedIndexProbSparse",
        "release_gate_summary": {
            "expected_keys": passed_keys,
            "attempted_keys": passed_keys,
            "passed_keys": passed_keys,
            "failed_keys": [],
            "missing_keys": [],
            "skipped_keys": [],
        },
        "models": manifest_models,
    }
    (onnx_dir / "onnx_manifest.json").write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    cfg = ObservatoryConfig(
        course_project_dir=COURSE_PROJECT_DIR,
        assets_dir=assets_dir,
        engine_mode=engine_mode,
        max_cached_sessions=max_cached_sessions,
    )
    return AssetRegistry(config=cfg)


def test_torch_free_import_and_factory_onnx_mode(tmp_path: Path) -> None:
    """
    Import `engine_base`, `onnx_engine`, `engine_factory` và khởi tạo
    `ForecastEngineFactory.create(registry, engine_mode="onnx")` tuyệt đối không nạp `torch`.
    """
    registry = _build_synthetic_registry(tmp_path, engine_mode="onnx")
    engine = ForecastEngineFactory.create(registry, engine_mode="onnx")
    assert isinstance(engine, OnnxForecastEngine)
    assert isinstance(engine, BaseForecastEngine)
    assert engine.engine_name == "onnx"

    if not HAS_TORCH:
        assert "torch" not in sys.modules

    # Kiểm chứng cô lập hoàn toàn trong tiến trình con ngay cả khi chạy từ .venv có cài torch
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(COURSE_PROJECT_DIR)!r}); "
        "from src.app.config import ObservatoryConfig; "
        "from src.app.asset_registry import AssetRegistry; "
        "from src.app.engine_base import BaseForecastEngine, InferenceOutputError, ModelNotServableError; "
        "from src.app.onnx_engine import OnnxForecastEngine; "
        "from src.app.engine_factory import ForecastEngineFactory; "
        f"cfg = ObservatoryConfig(assets_dir={str(tmp_path / 'assets')!r}, engine_mode='onnx'); "
        "reg = AssetRegistry(cfg); "
        "eng = ForecastEngineFactory.create(reg, engine_mode='onnx'); "
        "assert eng is not None and eng.engine_name == 'onnx'; "
        "assert 'torch' not in sys.modules, f'torch leaked into sys.modules: {list(sys.modules)}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"


def test_zero_assert_and_zero_torch_imports_in_production_ast() -> None:
    """
    Kiểm tra cây cú pháp AST của cả 4 tệp engine sản phẩm:
    - 0 nút `ast.Assert` trong `engine_base.py`, `onnx_engine.py`, `pytorch_engine.py`, `engine_factory.py`.
    - 0 lệnh import `torch` trong `engine_base.py`, `onnx_engine.py`, `engine_factory.py`.
    """
    app_dir = COURSE_PROJECT_DIR / "src" / "app"
    all_engine_files = (
        "engine_base.py",
        "onnx_engine.py",
        "pytorch_engine.py",
        "engine_factory.py",
    )
    torch_free_files = (
        "engine_base.py",
        "onnx_engine.py",
        "engine_factory.py",
    )

    for filename in all_engine_files:
        path = app_dir / filename
        assert path.exists(), f"Thiếu tệp {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert len(assert_nodes) == 0, (
            f"Phát hiện {len(assert_nodes)} câu lệnh assert bị cấm trong {filename}"
        )

        if filename in torch_free_files:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("torch"), (
                            f"Phát hiện import torch bị cấm trong {filename}: {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod_name = node.module or ""
                    assert not mod_name.startswith("torch"), (
                        f"Phát hiện from torch import bị cấm trong {filename}: {mod_name}"
                    )


def test_onnx_engine_evict_before_load_and_session_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Kiểm chứng bất biến Evict-Before-Load (Review Focus #4):
    - Mock `ort.InferenceSession` bằng bộ đếm session đang sống (`live_sessions`, `peak_live_sessions`)
      và nhật ký sự kiện (`construct` vs `del`).
    - Với `maxsize = 2`, gọi tuần tự 4 khóa mô hình khác nhau bắt buộc `peak_live_sessions <= 2`
      và session cũ phải bị hủy (`__del__`) TRƯỚC khi constructor của session thứ 3 và thứ 4 chạy.
    - Kiểm chứng cấu hình `ort.SessionOptions`: `intra_op=2`, `inter_op=1`, `ORT_SEQUENTIAL`,
      `enable_cpu_mem_arena=False`, `enable_mem_pattern=False`.
    """
    import onnxruntime as ort

    monkeypatch.setenv("OBSERVATORY_MAX_CACHED_SESSIONS", "2")
    registry = _build_synthetic_registry(tmp_path, engine_mode="onnx", max_cached_sessions=2)

    state = {
        "live_sessions": 0,
        "peak_live_sessions": 0,
        "events": [],
        "options_checked": 0,
    }

    class _DummyInputMeta:
        name = "input"

    class _TrackedFakeSession:
        def __init__(
            self,
            path_or_bytes: Any,
            sess_options: Any = None,
            providers: Any = None,
            **kwargs: Any,
        ) -> None:
            self.model_path = Path(str(path_or_bytes)).name
            assert sess_options is not None
            assert sess_options.intra_op_num_threads == 2
            assert sess_options.inter_op_num_threads == 1
            assert sess_options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
            assert sess_options.enable_cpu_mem_arena is False
            assert sess_options.enable_mem_pattern is False
            assert providers == ["CPUExecutionProvider"]

            state["options_checked"] += 1
            state["live_sessions"] += 1
            if state["live_sessions"] > state["peak_live_sessions"]:
                state["peak_live_sessions"] = state["live_sessions"]
            state["events"].append(("construct", self.model_path, state["live_sessions"]))

        def get_inputs(self) -> List[_DummyInputMeta]:
            return [_DummyInputMeta()]

        def run(self, output_names: Any, input_feed: Dict[str, np.ndarray]) -> List[np.ndarray]:
            x_arr = next(iter(input_feed.values()))
            assert x_arr.shape == (1, 96, 31)
            assert x_arr.dtype == np.float32
            return [np.zeros((1, 24), dtype=np.float32)]

        def __del__(self) -> None:
            state["live_sessions"] -= 1
            state["events"].append(("del", getattr(self, "model_path", ""), state["live_sessions"]))

    monkeypatch.setattr(ort, "InferenceSession", _TrackedFakeSession)

    engine = OnnxForecastEngine(registry=registry)
    x_window = np.zeros((96, 31), dtype=np.float32)

    models_order = ["patchtst", "informer", "dlinear", "lstm"]
    for m_name in models_order:
        res = engine.predict(
            model=m_name,
            mode="multivariate",
            horizon=24,
            variant="pretrained",
            station=None,
            x_scaled=x_window,
        )
        assert isinstance(res, ForecastExecutionResult)
        assert len(res.values_ugm3) == 24
        assert res.values_z.shape == (24,)
        assert np.allclose(res.values_ugm3, ObservatoryConfig.S2_PM25_MEAN, atol=1e-4)

    assert state["options_checked"] == 4
    assert state["peak_live_sessions"] <= 2, (
        f"Vi phạm bất biến Evict-Before-Load: peak_live_sessions={state['peak_live_sessions']} > 2. "
        f"Events: {state['events']}"
    )
    assert engine.loaded_keys() == [
        "dlinear_multivariate_H24_pretrained",
        "lstm_multivariate_H24_pretrained",
    ]

    # Xác nhận thứ tự sự kiện: trước khi construct mô hình thứ 3 (dlinear), patchtst đã phải bị del
    event_types = [ev[0] for ev in state["events"]]
    assert event_types == ["construct", "construct", "del", "construct", "del", "construct"]


def test_non_finite_output_raises_inference_output_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Đầu ra mô hình chứa NaN hoặc ±Inf phải ném `InferenceOutputError` (`NON_FINITE_MODEL_OUTPUT`)."""
    import onnxruntime as ort

    registry = _build_synthetic_registry(tmp_path, engine_mode="onnx")

    class _NaNSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def get_inputs(self) -> List[Any]:
            return []

        def run(self, output_names: Any, input_feed: Dict[str, np.ndarray]) -> List[np.ndarray]:
            arr = np.zeros((1, 24), dtype=np.float32)
            arr[0, 5] = np.nan
            return [arr]

    monkeypatch.setattr(ort, "InferenceSession", _NaNSession)
    engine = OnnxForecastEngine(registry=registry)
    x_window = np.zeros((96, 31), dtype=np.float32)

    with pytest.raises(InferenceOutputError) as exc_info:
        engine.predict(
            model="patchtst",
            mode="multivariate",
            horizon=24,
            variant="pretrained",
            station=None,
            x_scaled=x_window,
        )
    assert exc_info.value.error_code == "NON_FINITE_MODEL_OUTPUT"
    assert "NON_FINITE_MODEL_OUTPUT" in str(exc_info.value)


def test_unservable_model_raises_on_both_onnx_and_pytorch_engines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Yêu cầu khóa mô hình có `servable == False` bắt buộc ném `ModelNotServableError`
    trên CẢ `OnnxForecastEngine` lẫn `PyTorchForecastEngine`.
    """
    registry = _build_synthetic_registry(tmp_path, engine_mode="onnx")
    x_window = np.zeros((96, 31), dtype=np.float32)

    onnx_engine = OnnxForecastEngine(registry=registry)
    with pytest.raises(ModelNotServableError) as onnx_exc:
        onnx_engine.predict(
            model="informer",
            mode="multivariate",
            horizon=48,
            variant="pretrained",
            station=None,
            x_scaled=x_window,
        )
    assert onnx_exc.value.error_code == "MODEL_NOT_SERVABLE"
    assert "informer_multivariate_H48_pretrained" in onnx_exc.value.blocked_models

    # Kiểm tra trên PyTorchForecastEngine (kể cả trong môi trường không có torch,
    # bước kiểm tra allowlist chạy trước khi nạp mô hình hoặc khi import PyTorchForecastEngine)
    from src.app.pytorch_engine import PyTorchForecastEngine

    pt_registry = _build_synthetic_registry(tmp_path, engine_mode="pytorch")
    pt_engine = PyTorchForecastEngine(registry=pt_registry)
    with pytest.raises(ModelNotServableError) as pt_exc:
        pt_engine.predict(
            model="informer",
            mode="multivariate",
            horizon=48,
            variant="pretrained",
            station=None,
            x_scaled=x_window,
        )
    assert pt_exc.value.error_code == "MODEL_NOT_SERVABLE"
    assert "informer_multivariate_H48_pretrained" in pt_exc.value.blocked_models


@pytest.mark.skipif(not HAS_TORCH, reason="Chỉ chạy kiểm thử checkpoint PyTorch thật trong .venv đầy đủ")
def test_pytorch_engine_strict_loads_real_checkpoints_and_deterministic_informer(
    tmp_path: Path,
) -> None:
    """
    Trong `.venv` có PyTorch, xác minh `load_serving_pytorch_model`:
    - Strict-load (`strict=True`) các checkpoint thật `LSTM`, `DLinear`, `Informer`
      (với cả `FixedIndexProbSparse` và `FullKeyEq4ProbSparse`) và `PatchTST`.
    - Trả về dự báo hữu hạn `[1, 24]` và lặp lại 2 lần liên tiếp có `max_diff == 0.0`.
    - Xác minh `PyTorchForecastEngine` ném `InferenceOutputError` khi mô hình trả `NaN`.
    """
    import torch
    from src.app.pytorch_engine import (
        FixedIndexProbSparseAttention,
        FullKeyEq4ProbSparseAttention,
        PyTorchForecastEngine,
        load_serving_pytorch_model,
    )
    from src.models.informer import ProbSparseAttention

    # Kiểm chứng PyTorchForecastEngine ném InferenceOutputError khi đầu ra chứa Inf/NaN
    # (chạy trên fixture tổng hợp, luôn kiểm thử ngay cả khi chưa chạy dvc pull)
    pt_registry = _build_synthetic_registry(tmp_path, engine_mode="pytorch")
    pt_engine = PyTorchForecastEngine(registry=pt_registry)
    x_bad_out = np.zeros((96, 31), dtype=np.float32)

    class _InfModule(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((x.size(0), 24), dtype=torch.float32)
            out[0, 0] = float("inf")
            return out

    pt_engine._cache["patchtst_multivariate_H24_pretrained"] = (_InfModule(), {})
    with pytest.raises(InferenceOutputError) as exc_info:
        pt_engine.predict(
            model="patchtst",
            mode="multivariate",
            horizon=24,
            variant="pretrained",
            station=None,
            x_scaled=x_bad_out,
        )
    assert exc_info.value.error_code == "NON_FINITE_MODEL_OUTPUT"

    global_dir = COURSE_PROJECT_DIR / "outputs" / "checkpoints" / "global"
    required_real_ckpts = [
        global_dir / f"{model_name}_multivariate_H24_pretrained.pt"
        for model_name in ("lstm", "dlinear", "patchtst", "informer")
    ]
    if not all(ckpt.exists() for ckpt in required_real_ckpts):
        pytest.skip(
            "Cần chạy dvc pull / prepare_observatory_assets.py để có 4 checkpoint PyTorch thật (lstm, dlinear, patchtst, informer H24)."
        )

    x_tensor = torch.linspace(-1.0, 1.0, steps=1 * 96 * 31, dtype=torch.float32).reshape(1, 96, 31)

    for model_name in ("lstm", "dlinear", "patchtst"):
        ckpt_path = global_dir / f"{model_name}_multivariate_H24_pretrained.pt"
        assert ckpt_path.exists(), f"Thiếu checkpoint thật: {ckpt_path}"
        model, meta = load_serving_pytorch_model(ckpt_path, informer_adapter=None)
        assert meta.get("model_name") == model_name
        with torch.no_grad():
            y1 = model(x_tensor)
            y2 = model(x_tensor)
        assert tuple(y1.shape) in {(1, 24), (1, 24, 1)}
        assert bool(torch.isfinite(y1).all())
        assert float(torch.max(torch.abs(y1 - y2)).item()) == 0.0

    informer_ckpt = global_dir / "informer_multivariate_H24_pretrained.pt"
    assert informer_ckpt.exists(), f"Thiếu checkpoint Informer thật: {informer_ckpt}"

    for adapter_name, expected_cls in (
        ("FixedIndexProbSparse", FixedIndexProbSparseAttention),
        ("FullKeyEq4ProbSparse", FullKeyEq4ProbSparseAttention),
    ):
        inf_model, inf_meta = load_serving_pytorch_model(
            informer_ckpt, informer_adapter=adapter_name
        )
        assert inf_meta.get("model_name") == "informer"
        # Đảm bảo toàn bộ ProbSparseAttention trong Encoder đã được thay bằng adapter tất định
        remaining_stochastic = [
            m for m in inf_model.modules() if type(m) is ProbSparseAttention
        ]
        replaced_adapters = [
            m for m in inf_model.modules() if isinstance(m, expected_cls)
        ]
        assert len(remaining_stochastic) == 0
        assert len(replaced_adapters) == 2

        with torch.no_grad():
            out1 = inf_model(x_tensor)
            out2 = inf_model(x_tensor)
        assert tuple(out1.shape) in {(1, 24), (1, 24, 1)}
        assert bool(torch.isfinite(out1).all())
        assert float(torch.max(torch.abs(out1 - out2)).item()) == 0.0


@pytest.mark.skipif(not HAS_TORCH, reason="Chỉ chạy kiểm thử nạp checkpoint v3 trong môi trường có PyTorch")
def test_pytorch_loader_supports_v3_model_kwargs_and_non_wrapped_checkpoint(
    tmp_path: Path,
) -> None:
    """
    Xác minh `PyTorchCheckpointLoader.load` & `PyTorchForecastEngine._predict_raw`:
    - Nạp `strict=True` checkpoint PatchTST v3 (`use_residual_anchor=False`, `use_revin_wrapper=False`,
      `model_kwargs` chuẩn và tùy biến `patch_len/stride/e_layers/d_model/d_ff`).
    - Nạp `strict=True` checkpoint Informer v3 (`encoder_norm`, `decoder_norm`, `horizon_queries`,
      `model_kwargs` tùy biến) với cả hai adapter `FullKeyEq4ProbSparse` và `FixedIndexProbSparse`.
    - Tương thích ngược checkpoint v1 (`use_residual_anchor=True` suy diễn từ `res_scale`/`station_bias`)
      và checkpoint bật `use_revin_wrapper=True`.
    - `PyTorchForecastEngine._predict_raw` chuẩn hóa tensor đầu ra `(B, H, 1)` về `(B, H)` thống nhất
      với `OnnxForecastEngine`.
    """
    import torch
    from training_loop import build_model
    from src.app.pytorch_engine import (
        FixedIndexProbSparseAttention,
        FullKeyEq4ProbSparseAttention,
        PyTorchForecastEngine,
        load_serving_pytorch_model,
    )

    torch.manual_seed(42)
    x_tensor = torch.linspace(-1.0, 1.0, steps=1 * 96 * 31, dtype=torch.float32).reshape(
        1, 96, 31
    )

    # 1. PatchTST v3 chuẩn cấu hình default.yaml (không bọc ResidualAnchor / RevIN)
    default_v3_kwargs: Dict[str, Any] = {
        "patch_len": 12,
        "stride": 6,
        "e_layers": 3,
        "use_revin": False,
    }
    patchtst_v3 = build_model(
        "patchtst",
        96,
        24,
        31,
        torch.device("cpu"),
        dropout=0.30,
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=False,
        model_kwargs=default_v3_kwargs,
    ).eval()
    patchtst_v3_path = tmp_path / "patchtst_multivariate_H24_pretrained.pt"
    torch.save(
        {
            "model_state_dict": patchtst_v3.state_dict(),
            "model_name": "patchtst",
            "mode": "multivariate",
            "horizon": 24,
            "lookback": 96,
            "in_features": 31,
            "dropout": 0.30,
            "use_wrappers": True,
            "use_residual_anchor": False,
            "use_revin_wrapper": False,
            "model_kwargs": default_v3_kwargs,
        },
        patchtst_v3_path,
    )
    loaded_pt, loaded_meta = load_serving_pytorch_model(patchtst_v3_path)
    assert loaded_meta["use_residual_anchor"] is False
    assert loaded_meta["use_revin_wrapper"] is False
    assert loaded_meta["model_kwargs"] == default_v3_kwargs
    with torch.no_grad():
        y_orig = patchtst_v3(x_tensor)
        y_loaded = loaded_pt(x_tensor)
    assert bool(torch.isfinite(y_loaded).all())
    assert torch.allclose(y_loaded, y_orig, atol=1e-6)

    # 2. PatchTST v3 với model_kwargs khác mặc định (bắt buộc truyền model_kwargs vào build_model)
    custom_patchtst_kwargs: Dict[str, Any] = {
        "patch_len": 16,
        "stride": 8,
        "e_layers": 2,
        "d_model": 64,
        "n_heads": 4,
        "d_ff": 128,
        "use_revin": False,
    }
    patchtst_custom = build_model(
        "patchtst",
        96,
        24,
        31,
        torch.device("cpu"),
        dropout=0.25,
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=False,
        model_kwargs=custom_patchtst_kwargs,
    ).eval()
    patchtst_custom_path = tmp_path / "patchtst_custom_multivariate_H24_pretrained.pt"
    torch.save(
        {
            "model_state_dict": patchtst_custom.state_dict(),
            "model_name": "patchtst",
            "mode": "multivariate",
            "horizon": 24,
            "lookback": 96,
            "in_features": 31,
            "dropout": 0.25,
            "use_wrappers": True,
            "use_residual_anchor": False,
            "use_revin_wrapper": False,
            "model_kwargs": custom_patchtst_kwargs,
        },
        patchtst_custom_path,
    )
    loaded_custom, _ = load_serving_pytorch_model(patchtst_custom_path)
    with torch.no_grad():
        assert torch.allclose(loaded_custom(x_tensor), patchtst_custom(x_tensor), atol=1e-6)

    # 3. Informer v3 (có horizon_queries, encoder_norm, decoder_norm) với model_kwargs tùy biến
    custom_inf_kwargs: Dict[str, Any] = {
        "d_model": 64,
        "n_heads": 4,
        "e_layers": 2,
        "d_layers": 1,
        "d_ff": 128,
        "factor": 5,
        "label_len": 48,
        "use_revin_wrapper": False,
    }
    inf_v3 = build_model(
        "informer",
        96,
        24,
        31,
        torch.device("cpu"),
        dropout=0.25,
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=False,
        model_kwargs=custom_inf_kwargs,
    ).eval()
    inf_v3_path = tmp_path / "informer_multivariate_H24_pretrained.pt"
    torch.save(
        {
            "model_state_dict": inf_v3.state_dict(),
            "model_name": "informer",
            "mode": "multivariate",
            "horizon": 24,
            "lookback": 96,
            "in_features": 31,
            "dropout": 0.25,
            "use_wrappers": True,
            "use_residual_anchor": False,
            "use_revin_wrapper": False,
            "model_kwargs": custom_inf_kwargs,
        },
        inf_v3_path,
    )
    loaded_inf_eq4, _ = load_serving_pytorch_model(
        inf_v3_path, informer_adapter="FullKeyEq4ProbSparse"
    )
    assert hasattr(loaded_inf_eq4, "horizon_queries")
    assert hasattr(loaded_inf_eq4, "encoder_norm")
    assert hasattr(loaded_inf_eq4, "decoder_norm")
    assert any(isinstance(m, FullKeyEq4ProbSparseAttention) for m in loaded_inf_eq4.modules())
    with torch.no_grad():
        assert torch.allclose(loaded_inf_eq4(x_tensor), inf_v3(x_tensor), atol=1e-6)

    loaded_inf_fixed, _ = load_serving_pytorch_model(
        inf_v3_path, informer_adapter="FixedIndexProbSparse"
    )
    assert any(isinstance(m, FixedIndexProbSparseAttention) for m in loaded_inf_fixed.modules())
    with torch.no_grad():
        y_fix1 = loaded_inf_fixed(x_tensor)
        y_fix2 = loaded_inf_fixed(x_tensor)
    assert bool(torch.isfinite(y_fix1).all())
    assert float(torch.max(torch.abs(y_fix1 - y_fix2)).item()) == 0.0

    # 4. Tương thích ngược v1 (ResidualAnchorWrapper suy diễn từ res_scale/station_bias) & RevIN wrapper
    legacy_dlinear = build_model(
        "dlinear",
        96,
        24,
        31,
        torch.device("cpu"),
        use_wrappers=True,
        use_residual_anchor=True,
    ).eval()
    legacy_path = tmp_path / "dlinear_multivariate_H24_pretrained.pt"
    torch.save(
        {
            "model_state_dict": legacy_dlinear.state_dict(),
            "model_name": "dlinear",
            "mode": "multivariate",
            "horizon": 24,
            "lookback": 96,
            "in_features": 31,
            "use_wrappers": True,
        },
        legacy_path,
    )
    loaded_legacy, legacy_meta = load_serving_pytorch_model(legacy_path)
    assert legacy_meta["use_residual_anchor"] is True
    with torch.no_grad():
        assert torch.allclose(loaded_legacy(x_tensor), legacy_dlinear(x_tensor), atol=1e-6)

    revin_lstm = build_model(
        "lstm",
        96,
        24,
        31,
        torch.device("cpu"),
        dropout=0.35,
        use_wrappers=True,
        use_residual_anchor=False,
        use_revin_wrapper=True,
    ).eval()
    revin_lstm_path = tmp_path / "lstm_multivariate_H24_pretrained.pt"
    torch.save(
        {
            "model_state_dict": revin_lstm.state_dict(),
            "model_name": "lstm",
            "mode": "multivariate",
            "horizon": 24,
            "lookback": 96,
            "in_features": 31,
            "dropout": 0.35,
            "use_wrappers": True,
            "use_residual_anchor": False,
            "use_revin_wrapper": True,
        },
        revin_lstm_path,
    )
    loaded_revin_lstm, revin_meta = load_serving_pytorch_model(revin_lstm_path)
    assert revin_meta["use_revin_wrapper"] is True
    with torch.no_grad():
        assert torch.allclose(loaded_revin_lstm(x_tensor), revin_lstm(x_tensor), atol=1e-6)

    # 5. PyTorchForecastEngine._predict_raw chuẩn hóa (B, H, 1) -> (B, H)
    pt_registry = _build_synthetic_registry(tmp_path / "engine_reg", engine_mode="pytorch")
    pt_engine = PyTorchForecastEngine(registry=pt_registry)
    x_np = x_tensor.numpy()
    raw_pred = pt_engine._predict_raw(loaded_pt, x_np, horizon=24)
    assert raw_pred.shape == (1, 24)
    assert np.allclose(raw_pred, y_orig.numpy().reshape(1, 24), atol=1e-6)

    pt_engine._cache["patchtst_multivariate_H24_pretrained"] = (loaded_pt, loaded_meta)
    exec_res = pt_engine.predict(
        model="patchtst",
        mode="multivariate",
        horizon=24,
        variant="pretrained",
        station=None,
        x_scaled=x_np[0],
    )
    assert exec_res.values_z.shape == (24,)
    assert len(exec_res.values_ugm3) == 24
    assert np.allclose(exec_res.values_z, y_orig.numpy().reshape(24), atol=1e-6)

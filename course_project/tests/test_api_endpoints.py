"""
Kiểm thử tích hợp cho tầng FastAPI REST API (`src/app/api.py`) và cổng điều phối đồng thời
giới hạn bộ nhớ (`src/app/concurrency.py` — cổng xác minh `V4`, `V6`, Review Focus #1, #3, #5).

Bao gồm:
1. Kiểm định AST: 0 câu lệnh `assert`, 0 `import torch`, 100% lớp có docstring tiếng Việt
   trong `src/app/concurrency.py` và `src/app/api.py`.
2. Happy path cho toàn bộ 12 REST endpoints trên tài nguyên thực tế:
   - `GET /api/health`
   - `GET /api/stations`
   - `GET /api/episodes`
   - `GET /api/map/frame`
   - `GET /api/map/episode/{episode_id}`
   - `POST /api/forecast/station` (kể cả mốc biên `test_end` -> `observed_gt_count=0`,
     `mae=None`, `kpi_unavailable_reason="no_observed_ground_truth_in_window"`, Review Focus #3)
   - `POST /api/csv/audit`
   - `POST /api/forecast/csv` (Multivariate D=31 & Univariate Fallback D=1, H=24)
   - `POST /api/forecast/csv/sample`
   - `GET /api/xai/summary`
   - `GET /api/xai/figures/{filename}` (200 cho ảnh trong whitelist & 404 chống Path Traversal, Review Focus #5)
   - `GET /api/arena/metrics`
3. Kiểm tra trần tải lên (Review Focus #1):
   - `Content-Length > 5 MiB` -> `413` ngay trước khi gọi `receive()`.
   - Upload chunked KHÔNG có header `Content-Length` vượt `5 MiB` -> bị cắt giữa dòng với `413` và nhả slot sạch.
   - CSV vượt `50,000` dòng, `40` cột hoặc ô dài quá `64` ký tự -> `422`.
4. Cấp 0 (Tier 0 zero-mount) & Cấp 2 thiếu nguồn mặt nạ (`V4(b)`, `V4(d)`):
   - Zero-mount trả `200` trên `/api/health`, `/api/stations` (`test_stats: null`),
     `/api/csv/audit` (`runtime_inference_available: false`), `/api/xai/summary`
     (`interactive_matrix: null`), `/api/arena/metrics`, và `503` trên `/api/forecast/*`, `/api/episodes`, `/api/map/*`.
   - Cấp 2 PyTorch thiếu cả `telemetry_test.parquet` lẫn `data/raw/` (chỉ có `.pt`, manifest,
     3 scaler, `data/preprocess/test.csv`) -> `POST /api/forecast/station` trả `200` với
     `observed_mask_available: false`, mọi `ground_truth[i].is_observed: null`,
     `observed_gt_count: null`, `mae: null`, `rmse: null`,
     `kpi_unavailable_reason: "observed_mask_source_unavailable"`.
5. Allowlist chặn mô hình (`MODEL_NOT_SERVABLE`):
   - Khi `"informer"` bị đánh dấu `servable: false`, gọi trực tiếp trả `503` (`MODEL_NOT_SERVABLE`)
     ở cả chế độ ONNX và PyTorch.
6. Cổng `V6` — Kiểm thử Barrier Đồng bộ Dương tính & Tự kiểm chứng Đột biến (Mutation Self-Check):
   - (a) Timeout/disconnect khi đang đọc body -> xóa buffer, nhả slot sạch, request tiếp theo chạy thành công.
   - (b) Tràn hàng đợi (`> 4` request đang chờ) & hết hạn `wait_timeout` -> `429`
     (`X-Overload-Source: app-compute-gate`, `Retry-After: 2`).
   - (c) Timeout `504` và `http.disconnect` ở pha native với nhật ký sự kiện đơn điệu:
     giữ A tại cleanup barrier, `await asyncio.wait_for(B_admission_waiting.wait(), timeout=2.0)`,
     xác nhận `B_receive_called == False`, `B_worker_submitted == False`, `peak_active_work == 1`,
     `A_cleanup_done < B_first_receive`, `A_cleanup_done < B_worker_submitted`;
     với disconnect xác nhận `cancel_event.is_set() == True` trước `compute_timeout` và không gửi `504`.
   - (d) Mutation self-check: cố ý bật cờ giả lập lỗi nhả slot sớm ở timeout handler trước
     `A_cleanup_done` (có timeout hữu hạn và `finally` mở barrier để không bao giờ treo) ->
     xác nhận hàm kiểm chứng barrier bắt lỗi thất bại ngay lập tức.
7. Torch-free smoke test: import `src.app.api`, gọi `GET /api/health`, xác nhận `"torch" not in sys.modules`
   khi chạy trong môi trường `.venv-runtime`.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import io
import json
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

COURSE_PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(COURSE_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(COURSE_PROJECT_DIR))

from src.app.api import ObservatoryAppFactory, app
from src.app.asset_registry import AssetRegistry
from src.app.config import ObservatoryConfig
from src.app.concurrency import (
    BoundedComputeGate,
    ComputeAdmissionMiddleware,
    SingleWorkerComputeExecutor,
)


def _build_valid_csv_bytes(
    hours: int = 110,
    station: str = "Dongsi",
    start_iso: str = "2016-10-01 00:00:00",
    include_exogenous: bool = True,
) -> Tuple[bytes, str]:
    """Tạo chuỗi byte CSV hợp lệ chuẩn PRSA (đa biến hoặc đơn biến) và mốc origin_iso."""
    timestamps = pd.date_range(start=pd.Timestamp(start_iso), periods=hours, freq="1h")
    rows: List[Dict[str, Any]] = []
    for idx, ts in enumerate(timestamps):
        row: Dict[str, Any] = {
            "year": int(ts.year),
            "month": int(ts.month),
            "day": int(ts.day),
            "hour": int(ts.hour),
            "station": station,
            "PM2.5": float(40.0 + (idx % 35)),
        }
        if include_exogenous:
            row.update(
                {
                    "PM10": float(75.0 + (idx % 30)),
                    "SO2": float(11.0 + (idx % 9)),
                    "NO2": float(38.0 + (idx % 18)),
                    "CO": float(850.0 + (idx % 120)),
                    "O3": float(48.0 + (idx % 20)),
                    "TEMP": float(13.0 + (idx % 7)),
                    "PRES": float(1013.0 + (idx % 6)),
                    "DEWP": float(2.5 + (idx % 5)),
                    "RAIN": 0.0,
                    "WSPM": float(1.8 + (idx % 4) * 0.4),
                    "wd": ObservatoryConfig.WIND_DIRECTIONS[idx % 16],
                }
            )
        rows.append(row)
    df = pd.DataFrame(rows)
    origin_iso = timestamps[-1].strftime("%Y-%m-%dT%H:%M:%S+08:00")
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8"), origin_iso


@pytest.fixture(scope="module")
def default_client() -> TestClient:
    """Khởi tạo TestClient dùng cấu hình và tài nguyên thực tế trong course_project/."""
    fastapi_app = ObservatoryAppFactory.create_app(
        ObservatoryConfig(engine_mode="onnx")
    )
    return TestClient(fastapi_app)


def test_ast_zero_assert_and_zero_torch_in_api_and_concurrency() -> None:
    """
    Kiểm định AST trên `src/app/concurrency.py` và `src/app/api.py`:
    - Tuyệt đối không có câu lệnh `assert`.
    - Tuyệt đối không có `import torch` hoặc `from torch import ...`.
    - Mọi lớp (`ClassDef`) đều có docstring tiếng Việt.
    """
    target_files = [
        COURSE_PROJECT_DIR / "src" / "app" / "concurrency.py",
        COURSE_PROJECT_DIR / "src" / "app" / "api.py",
    ]
    for file_path in target_files:
        assert file_path.exists(), f"Thiếu tệp bắt buộc: {file_path}"
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))

        assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert len(assert_nodes) == 0, f"Phát hiện câu lệnh assert trong {file_path.name}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), (
                        f"Cấm import torch trong {file_path.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                assert not mod_name.startswith("torch"), (
                    f"Cấm import từ torch trong {file_path.name}"
                )

        class_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
        assert len(class_nodes) > 0, f"{file_path.name} phải được thiết kế theo OOP"
        for cls_node in class_nodes:
            doc = ast.get_docstring(cls_node)
            assert doc and len(doc.strip()) > 10, (
                f"Lớp {cls_node.name} trong {file_path.name} thiếu docstring tiếng Việt"
            )


def test_torch_free_smoke_import_and_health() -> None:
    """
    Kiểm tra khói (smoke test) cho môi trường `.venv-runtime` không có PyTorch:
    khi chạy trong môi trường không cài `torch` (hoặc chưa nạp `torch`), việc tạo app và gọi
    `GET /api/health` tuyệt đối không nạp `torch` vào `sys.modules`.
    """
    torch_was_loaded = "torch" in sys.modules
    fresh_app = ObservatoryAppFactory.create_app(ObservatoryConfig(engine_mode="onnx"))
    with TestClient(fresh_app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["status"] == "ok"
        assert payload["engine"] == "onnx"
    if not torch_was_loaded:
        assert "torch" not in sys.modules


def test_all_12_endpoints_happy_path_and_boundary_test_end(
    default_client: TestClient,
) -> None:
    """
    Kiểm tra happy path cho toàn bộ 12 REST endpoints trên tài nguyên thực tế,
    bao gồm kiểm tra biên `t₀ = test_end` (`2017-02-28T23:00:00+08:00`) cho Review Focus #3
    và chặn Path Traversal trên `/api/xai/figures/{filename}` cho Review Focus #5.
    """
    # Kiểm tra tài nguyên Tier 1 thực tế đã được tải từ DVC và chuẩn bị qua prepare_observatory_assets.py chưa
    live_paths = AssetRegistry(ObservatoryConfig(engine_mode="onnx")).resolve_paths()
    required_tier1_paths = (
        live_paths.onnx_manifest_path,
        live_paths.telemetry_parquet_path,
        live_paths.smog_episodes_path,
        live_paths.xai_interactive_path,
        live_paths.s1_scaler_path,
        live_paths.s2_scaler_path,
        live_paths.s2_uni_scaler_path,
    )
    if (
        not all(p.exists() for p in required_tier1_paths)
        or live_paths.sample_csv_path is None
        or not live_paths.sample_csv_path.exists()
    ):
        pytest.skip(
            "Cần chạy dvc pull / prepare_observatory_assets.py để có đầy đủ artifact Tier 1 cho 12 endpoints."
        )

    # 1. GET /api/health
    r_health = default_client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["status"] == "ok"
    assert health["engine"] == "onnx"
    assert health["manifest_verified"] is True
    assert health["servable_models_count"] >= 51
    assert health["available_models_count"] == health["servable_models_count"]
    assert isinstance(health["rss_mib"], (int, float)) and health["rss_mib"] > 0
    caps = health["capabilities"]
    for flag in (
        "map_replay",
        "live_inference",
        "observed_gt_kpi",
        "xai_archived_summary",
        "xai_interactive_matrix",
        "arena_metrics",
        "csv_audit",
        "csv_sample_available",
    ):
        assert caps[flag] is True, f"Cờ {flag} phải bằng True khi đủ tài nguyên"

    # 2. GET /api/stations
    r_stations = default_client.get("/api/stations")
    assert r_stations.status_code == 200
    stations = r_stations.json()
    assert isinstance(stations, list) and len(stations) == 12
    dongsi_item = next(s for s in stations if s["station_id"] == "Dongsi")
    assert 39.4 <= dongsi_item["lat"] <= 41.1
    assert 115.4 <= dongsi_item["lon"] <= 117.5
    assert dongsi_item["test_stats"] is not None
    assert dongsi_item["test_stats"]["total_hours"] > 4000

    # 3. GET /api/episodes
    r_episodes = default_client.get("/api/episodes")
    assert r_episodes.status_code == 200
    ep_payload = r_episodes.json()
    assert ep_payload["target_episode_count"] == 6
    assert 1 <= ep_payload["actual_episode_count"] <= 6
    first_ep = ep_payload["episodes"][0]
    assert first_ep["frame_count"] == 73
    assert first_ep["observed_station_count_at_peak"] >= 9

    # 4. GET /api/map/frame?timestamp=ISO
    r_frame = default_client.get(
        "/api/map/frame", params={"timestamp": first_ep["peak_iso"]}
    )
    assert r_frame.status_code == 200
    frame_data = r_frame.json()
    assert frame_data["observed_station_count"] >= 9
    assert len(frame_data["stations"]) == 12
    assert frame_data["regional_mean_pm25"] is not None

    # 5. GET /api/map/episode/{episode_id}
    r_ep_frames = default_client.get(f"/api/map/episode/{first_ep['episode_id']}")
    assert r_ep_frames.status_code == 200
    ep_frames_data = r_ep_frames.json()
    assert ep_frames_data["episode"]["episode_id"] == first_ep["episode_id"]
    assert len(ep_frames_data["frames"]) == 73

    r_ep_404 = default_client.get("/api/map/episode/ep99_nonexistent")
    assert r_ep_404.status_code == 404

    # 6A. POST /api/forecast/station (mốc chuẩn có Ground Truth quan trắc thật)
    r_fc_station = default_client.post(
        "/api/forecast/station",
        json={
            "station": "Dongsi",
            "origin_iso": "2016-12-15T12:00:00+08:00",
            "horizon": 24,
            "models": ["patchtst", "dlinear"],
            "variant": "pretrained",
            "feature_mode": "multivariate",
        },
    )
    assert r_fc_station.status_code == 200
    fc_station = r_fc_station.json()
    assert fc_station["station"] == "Dongsi"
    assert len(fc_station["history"]) == 96
    assert len(fc_station["forecasts"]) == 2
    assert len(fc_station["forecasts"][0]["points"]) == 24
    assert fc_station["observed_mask_available"] is True
    assert fc_station["observed_gt_count"] > 0
    assert fc_station["mae"] is not None and fc_station["rmse"] is not None
    assert fc_station["kpi_unavailable_reason"] is None

    # 6B. POST /api/forecast/station tại biên phải test_end (Review Focus #3)
    r_fc_end = default_client.post(
        "/api/forecast/station",
        json={
            "station": "Dongsi",
            "origin_iso": "2017-02-28T23:00:00+08:00",
            "horizon": 24,
            "models": ["patchtst"],
            "variant": "pretrained",
            "feature_mode": "multivariate",
        },
    )
    assert r_fc_end.status_code == 200
    fc_end = r_fc_end.json()
    assert len(fc_end["history"]) == 96
    assert fc_end["ground_truth"] == []
    assert fc_end["observed_mask_available"] is True
    assert fc_end["observed_gt_count"] == 0
    assert fc_end["mae"] is None
    assert fc_end["rmse"] is None
    assert fc_end["kpi_unavailable_reason"] == "no_observed_ground_truth_in_window"
    assert fc_end["forecasts"][0]["mae"] is None
    assert fc_end["forecasts"][0]["rmse"] is None

    # 7. POST /api/csv/audit
    csv_multi_bytes, origin_multi = _build_valid_csv_bytes(
        hours=110, station="Dongsi", include_exogenous=True
    )
    r_audit = default_client.post(
        "/api/csv/audit",
        files={"file": ("dongsi_multi.csv", csv_multi_bytes, "text/csv")},
        data={"station": "Dongsi", "origin_iso": origin_multi, "horizon": "24"},
    )
    assert r_audit.status_code == 200
    audit_payload = r_audit.json()
    assert audit_payload["audit_valid"] is True
    assert audit_payload["data_readiness"]["inference_ready"] is True
    assert audit_payload["data_readiness"]["feature_mode"] == "multivariate"
    assert audit_payload["runtime_inference_available"] is True

    # 8A. POST /api/forecast/csv (Multivariate D=31)
    r_fc_csv = default_client.post(
        "/api/forecast/csv",
        files={"file": ("dongsi_multi.csv", csv_multi_bytes, "text/csv")},
        data={
            "station": "Dongsi",
            "origin_iso": origin_multi,
            "horizon": "24",
            "models": "patchtst,dlinear",
            "variant": "pretrained",
        },
    )
    assert r_fc_csv.status_code == 200
    fc_csv = r_fc_csv.json()
    assert fc_csv["feature_mode"] == "multivariate"
    assert fc_csv["effective_horizon"] == 24
    assert len(fc_csv["history"]) == 96
    assert len(fc_csv["forecasts"]) == 2

    # 8B. POST /api/forecast/csv (Univariate Fallback D=1, H=24 khi thiếu biến ngoại sinh)
    csv_uni_bytes, origin_uni = _build_valid_csv_bytes(
        hours=110, station="Dongsi", include_exogenous=False
    )
    r_fc_uni = default_client.post(
        "/api/forecast/csv",
        files={"file": ("dongsi_uni.csv", csv_uni_bytes, "text/csv")},
        data={
            "station": "Dongsi",
            "origin_iso": origin_uni,
            "horizon": "96",
            "models": "patchtst",
            "variant": "pretrained",
        },
    )
    assert r_fc_uni.status_code == 200
    fc_uni = r_fc_uni.json()
    assert fc_uni["feature_mode"] == "univariate_fallback"
    assert fc_uni["requested_horizon"] == 96
    assert fc_uni["effective_horizon"] == 24
    assert len(fc_uni["forecasts"][0]["points"]) == 24

    # 9. POST /api/forecast/csv/sample
    r_sample = default_client.post(
        "/api/forecast/csv/sample",
        json={"horizon": 24, "models": ["patchtst"], "variant": "pretrained"},
    )
    assert r_sample.status_code == 200
    sample_data = r_sample.json()
    assert len(sample_data["history"]) == 96
    assert len(sample_data["forecasts"]) == 1
    assert len(sample_data["forecasts"][0]["points"]) == 24

    # 10. GET /api/xai/summary
    r_xai = default_client.get("/api/xai/summary")
    assert r_xai.status_code == 200
    xai_data = r_xai.json()
    assert (
        xai_data["archived_provenance"]["validation_status"]
        == "archived_wp04_input_mismatch"
    )
    assert len(xai_data["rq3_smog_spikes_table"]) == 4
    h12_row = next(
        row for row in xai_data["rq3_smog_spikes_table"] if row["horizon"] == 12
    )
    assert abs(h12_row["mae_improvement_pct"] - 2.75) < 1e-6
    assert len(xai_data["whitelisted_figures"]) == 10
    assert xai_data["interactive_matrix"] is not None

    # 11. GET /api/xai/figures/{filename} (200 cho ảnh hợp lệ, 404 cho Path Traversal - Review Focus #5)
    r_fig_ok = default_client.get("/api/xai/figures/shap_global_importance.png")
    assert r_fig_ok.status_code == 200
    assert r_fig_ok.headers["content-type"].startswith("image/png")

    for bad_path in (
        "/api/xai/figures/../../configs/default.yaml",
        "/api/xai/figures/%2e%2e%2f%2e%2e%2fconfigs%2fdefault.yaml",
        "/api/xai/figures/..%2f..%2fconfigs%2fdefault.yaml",
        "/api/xai/figures/not_in_whitelist.png",
    ):
        r_fig_bad = default_client.get(bad_path)
        assert r_fig_bad.status_code == 404

    # 12. GET /api/arena/metrics
    r_arena = default_client.get("/api/arena/metrics")
    assert r_arena.status_code == 200
    arena_data = r_arena.json()
    for key in (
        "ablation1_multivar_vs_univar",
        "ablation2_multi_horizon",
        "ablation3_probsparse_vs_full",
        "finetune_by_model",
        "finetune_by_station",
    ):
        assert key in arena_data
    assert (
        arena_data["finetune_by_model"]["series"][0]["supports_error_bars"] is False
    )
    assert (
        arena_data["ablation2_multi_horizon"]["series"][0]["supports_error_bars"]
        is True
    )


def test_upload_caps_content_length_chunked_no_length_and_row_limit(
    default_client: TestClient,
) -> None:
    """
    Kiểm tra các chốt chặn dung lượng và kích thước bảng (Review Focus #1):
    1. `Content-Length > 5 MiB` -> trả ngay `HTTP 413` TRƯỚC khi gọi `receive()`.
    2. Upload chunked KHÔNG có header `Content-Length` nhưng tổng byte vượt `5 MiB` ->
       bị cắt ngay trong lúc stream với `HTTP 413`, xóa buffer và nhả slot sạch.
    3. CSV có `> 50,000` dòng -> trả `HTTP 422` (`CSV_DIMENSION_LIMIT_EXCEEDED`).
    """
    # 1. Content-Length > 5 MiB bị chặn ngay trước khi gọi receive()
    receive_called = False

    async def _run_pre_receive_413() -> None:
        nonlocal receive_called
        fastapi_app = ObservatoryAppFactory.create_app(
            ObservatoryConfig(engine_mode="onnx")
        )
        sent_messages: List[Dict[str, Any]] = []

        async def spy_receive() -> Dict[str, Any]:
            nonlocal receive_called
            receive_called = True
            return {"type": "http.request", "body": b"x", "more_body": False}

        async def capture_send(message: Dict[str, Any]) -> None:
            sent_messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/csv/audit",
            "raw_path": b"/api/csv/audit",
            "query_string": b"",
            "headers": [
                (b"content-type", b"text/csv"),
                (b"content-length", str(5 * 1024 * 1024 + 1024).encode("ascii")),
            ],
        }
        await fastapi_app(scope, spy_receive, capture_send)
        start_msg = next(
            m for m in sent_messages if m["type"] == "http.response.start"
        )
        assert start_msg["status"] == 413
        assert receive_called is False

    asyncio.run(_run_pre_receive_413())

    # 2. Chunked upload KHÔNG có Content-Length vượt 5 MiB -> cắt giữa dòng với 413 và nhả slot sạch
    chunks_delivered = 0

    async def _run_chunked_no_content_length_413() -> None:
        nonlocal chunks_delivered
        fastapi_app = ObservatoryAppFactory.create_app(
            ObservatoryConfig(engine_mode="onnx")
        )
        sent_messages: List[Dict[str, Any]] = []
        chunk_64k = b"a" * (64 * 1024)
        total_chunks = 90  # 90 * 64 KiB = 5.625 MiB (> 5 MiB)

        async def chunked_receive() -> Dict[str, Any]:
            nonlocal chunks_delivered
            chunks_delivered += 1
            return {
                "type": "http.request",
                "body": chunk_64k,
                "more_body": chunks_delivered < total_chunks,
            }

        async def capture_send(message: Dict[str, Any]) -> None:
            sent_messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/csv/audit",
            "raw_path": b"/api/csv/audit",
            "query_string": b"",
            "headers": [
                (b"content-type", b"text/csv"),
                (b"transfer-encoding", b"chunked"),
            ],
        }
        await fastapi_app(scope, chunked_receive, capture_send)
        start_msg = next(
            m for m in sent_messages if m["type"] == "http.response.start"
        )
        assert start_msg["status"] == 413
        # Phải dừng đọc ngay khi vượt 5 MiB (81 chunks * 64 KiB = 5,184 KiB > 5,120 KiB), không đọc hết 90 chunks
        assert chunks_delivered <= 82
        assert fastapi_app.state.compute_gate.active_slots == 0

        # Request hợp lệ ngay sau đó phải thành công bình thường
        csv_ok, origin_ok = _build_valid_csv_bytes(hours=100, station="Dongsi")
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as ac:
            r_next = await ac.post(
                "/api/csv/audit",
                files={"file": ("ok.csv", csv_ok, "text/csv")},
                data={"station": "Dongsi", "origin_iso": origin_ok},
            )
            assert r_next.status_code == 200

    asyncio.run(_run_chunked_no_content_length_413())

    # 3. CSV có > 50,000 dòng -> 422
    header = "datetime,station,PM2.5\n"
    rows_50005 = [header] + [
        f"2015-01-01 00:00:00,Dongsi,35.0\n" for _ in range(50_005)
    ]
    big_rows_bytes = "".join(rows_50005).encode("utf-8")
    assert len(big_rows_bytes) < 5 * 1024 * 1024  # Dưới 5 MiB nhưng vượt 50,000 dòng
    r_rows_422 = default_client.post(
        "/api/csv/audit",
        files={"file": ("too_many_rows.csv", big_rows_bytes, "text/csv")},
    )
    assert r_rows_422.status_code == 422
    assert r_rows_422.json()["error_code"] == "CSV_DIMENSION_LIMIT_EXCEEDED"


def test_tier0_zero_mount_and_tier2_missing_mask_honesty(tmp_path: Path) -> None:
    """
    Kiểm tra Cấp 0 (Zero-Mount, `V4(b)`) và Cấp 2 suy giảm thiếu nguồn mặt nạ (`V4(d)`):
    - Cấp 0: `/api/health` 200, `/api/stations` 200 (`test_stats: null`), `/api/csv/audit` 200
      (`runtime_inference_available: false`), `/api/xai/summary` 200 (`interactive_matrix: null`),
      `/api/arena/metrics` 200, và `503` trên `/api/forecast/*`, `/api/episodes`, `/api/map/*`.
    - Cấp 2 thiếu mask (không có `telemetry_test.parquet` và không có `data/raw/`, chỉ có
      `.pt`, `onnx_manifest.json`, 3 scaler và `data/preprocess/test.csv`):
      `POST /api/forecast/station` trả `200 OK` với `observed_mask_available: false`,
      mọi `ground_truth[i].is_observed: null`, `observed_gt_count: null`, `mae: null`,
      `rmse: null`, `kpi_unavailable_reason: "observed_mask_source_unavailable"`.
    """
    # --- Phần A: Cấp 0 Zero-Mount ---
    tier0_root = tmp_path / "tier0_project"
    tier0_root.mkdir(parents=True, exist_ok=True)
    tier0_cfg = ObservatoryConfig(
        course_project_dir=tier0_root,
        assets_dir=tier0_root / "empty_assets",
        engine_mode="onnx",
    )
    tier0_app = ObservatoryAppFactory.create_app(tier0_cfg)
    with TestClient(tier0_app) as client0:
        h0 = client0.get("/api/health").json()
        assert h0["capabilities"]["map_replay"] is False
        assert h0["capabilities"]["live_inference"] is False
        assert h0["capabilities"]["observed_gt_kpi"] is False
        assert h0["capabilities"]["xai_interactive_matrix"] is False
        assert h0["capabilities"]["csv_audit"] is True
        assert h0["capabilities"]["arena_metrics"] is True
        assert h0["capabilities"]["xai_archived_summary"] is True

        st0 = client0.get("/api/stations")
        assert st0.status_code == 200
        assert all(item["test_stats"] is None for item in st0.json())

        csv_bytes, origin_iso = _build_valid_csv_bytes(hours=105, station="Dongsi")
        aud0 = client0.post(
            "/api/csv/audit",
            files={"file": ("dongsi.csv", csv_bytes, "text/csv")},
            data={"station": "Dongsi", "origin_iso": origin_iso},
        )
        assert aud0.status_code == 200
        assert aud0.json()["runtime_inference_available"] is False
        assert aud0.json()["data_readiness"]["inference_ready"] is True

        xai0 = client0.get("/api/xai/summary")
        assert xai0.status_code == 200
        assert xai0.json()["interactive_matrix"] is None
        assert len(xai0.json()["rq3_smog_spikes_table"]) == 4

        arena0 = client0.get("/api/arena/metrics")
        assert arena0.status_code == 200

        ep0 = client0.get("/api/episodes")
        assert ep0.status_code == 503
        assert ep0.headers.get("x-error-source") == "app-missing-assets"

        fc0 = client0.post(
            "/api/forecast/station",
            json={
                "station": "Dongsi",
                "origin_iso": "2016-12-15T12:00:00+08:00",
                "horizon": 24,
                "models": ["patchtst"],
                "variant": "pretrained",
            },
        )
        assert fc0.status_code == 503

    # --- Phần B: Cấp 2 (PyTorch Fallback thật, 0 tệp .onnx) thiếu cả telemetry_test.parquet lẫn data/raw/ ---
    dlinear_key = "dlinear_multivariate_H24_pretrained"
    real_test_csv = COURSE_PROJECT_DIR / "data" / "preprocess" / "test.csv"
    required_t2_paths = (
        real_test_csv,
        COURSE_PROJECT_DIR / "data" / "preprocess" / "standard_scaler.pkl",
        COURSE_PROJECT_DIR
        / "outputs"
        / "checkpoints"
        / "global"
        / "scaler_12stations_multivariate.joblib",
        COURSE_PROJECT_DIR
        / "outputs"
        / "checkpoints"
        / "global"
        / "scaler_12stations_univariate.joblib",
        COURSE_PROJECT_DIR / "outputs" / "onnx" / "onnx_manifest.json",
        COURSE_PROJECT_DIR
        / "outputs"
        / "checkpoints"
        / "global"
        / f"{dlinear_key}.pt",
    )
    if importlib.util.find_spec("torch") is None or not all(
        p.exists() for p in required_t2_paths
    ):
        pytest.skip(
            "Phần A (Tier 0 zero-mount) đã PASS; cần chạy dvc pull / prepare_observatory_assets.py để có test.csv, scaler, onnx_manifest.json và checkpoint .pt thật cho Phần B."
        )

    tier2_root = tmp_path / "tier2_no_mask"
    (tier2_root / "data" / "preprocess").mkdir(parents=True, exist_ok=True)
    (tier2_root / "outputs" / "onnx").mkdir(parents=True, exist_ok=True)
    (tier2_root / "outputs" / "checkpoints" / "global").mkdir(
        parents=True, exist_ok=True
    )

    # Tạo test.csv nhỏ gọn (140 giờ cho Aotizhongxin) đã chuẩn hóa s1 và không có cột pm25_is_observed
    df_sub = pd.read_csv(real_test_csv, nrows=200)
    df_aoti = df_sub[df_sub["station"] == "Aotizhongxin"].iloc[:140].copy()
    df_aoti.to_csv(tier2_root / "data" / "preprocess" / "test.csv", index=False)

    shutil.copy2(
        COURSE_PROJECT_DIR / "data" / "preprocess" / "standard_scaler.pkl",
        tier2_root / "data" / "preprocess" / "standard_scaler.pkl",
    )
    shutil.copy2(
        COURSE_PROJECT_DIR
        / "outputs"
        / "checkpoints"
        / "global"
        / "scaler_12stations_multivariate.joblib",
        tier2_root
        / "outputs"
        / "checkpoints"
        / "global"
        / "scaler_12stations_multivariate.joblib",
    )
    shutil.copy2(
        COURSE_PROJECT_DIR
        / "outputs"
        / "checkpoints"
        / "global"
        / "scaler_12stations_univariate.joblib",
        tier2_root
        / "outputs"
        / "checkpoints"
        / "global"
        / "scaler_12stations_univariate.joblib",
    )
    raw_manifest_t2 = json.loads(
        (COURSE_PROJECT_DIR / "outputs" / "onnx" / "onnx_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    raw_manifest_t2["models"] = {
        dlinear_key: raw_manifest_t2["models"][dlinear_key]
    }
    raw_manifest_t2["release_gate_summary"] = {
        "expected_keys": [dlinear_key],
        "attempted_keys": [dlinear_key],
        "passed_keys": [dlinear_key],
        "failed_keys": [],
        "missing_keys": [],
        "skipped_keys": [],
    }
    (tier2_root / "outputs" / "onnx" / "onnx_manifest.json").write_text(
        json.dumps(raw_manifest_t2, indent=2), encoding="utf-8"
    )
    # Chỉ gắn checkpoint .pt thật (KHÔNG có bất kỳ tệp .onnx nào) để kiểm chứng đúng nhánh Cấp 2 PyTorch
    shutil.copy2(
        COURSE_PROJECT_DIR / "outputs" / "checkpoints" / "global" / f"{dlinear_key}.pt",
        tier2_root / "outputs" / "checkpoints" / "global" / f"{dlinear_key}.pt",
    )
    assert list((tier2_root / "outputs" / "onnx").glob("*.onnx")) == []

    tier2_cfg = ObservatoryConfig(
        course_project_dir=tier2_root,
        assets_dir=tier2_root / "no_extra_assets",
        engine_mode="pytorch",
    )
    tier2_app = ObservatoryAppFactory.create_app(tier2_cfg)
    with TestClient(tier2_app) as client2:
        h2 = client2.get("/api/health").json()
        assert h2["engine"] == "pytorch"
        assert h2["tier"] == "tier_2_pytorch_fallback"
        assert h2["manifest_verified"] is True
        assert h2["capabilities"]["map_replay"] is False
        assert h2["capabilities"]["observed_gt_kpi"] is False
        assert h2["capabilities"]["live_inference"] is True

        origin_t2 = str(df_aoti["datetime"].iloc[100])
        r_fc2 = client2.post(
            "/api/forecast/station",
            json={
                "station": "Aotizhongxin",
                "origin_iso": origin_t2,
                "horizon": 24,
                "models": ["dlinear"],
                "variant": "pretrained",
                "feature_mode": "multivariate",
            },
        )
        assert r_fc2.status_code == 200
        fc2 = r_fc2.json()
        assert fc2["observed_mask_available"] is False
        assert len(fc2["ground_truth"]) == 24
        assert all(pt["is_observed"] is None for pt in fc2["ground_truth"])
        assert fc2["observed_gt_count"] is None
        assert fc2["mae"] is None
        assert fc2["rmse"] is None
        assert fc2["kpi_unavailable_reason"] == "observed_mask_source_unavailable"
        assert fc2["forecasts"][0]["mae"] is None
        assert fc2["forecasts"][0]["rmse"] is None


def test_blocked_informer_model_returns_503_in_onnx_and_pytorch_modes(
    tmp_path: Path,
) -> None:
    """
    Khi `onnx_manifest.json` đánh dấu `informer` có `servable: false` (`informer_release_blocked: true`),
    yêu cầu trực tiếp `"informer"` phải bị chặn với `HTTP 503` (`MODEL_NOT_SERVABLE`) ở cả chế độ
    `engine_mode="onnx"` và `engine_mode="pytorch"`.
    """
    manifest_file = COURSE_PROJECT_DIR / "outputs" / "onnx" / "onnx_manifest.json"
    live_paths = AssetRegistry(ObservatoryConfig()).resolve_paths()
    if not manifest_file.exists() or not (
        live_paths.telemetry_parquet_path.exists()
        or (live_paths.test_csv_path.exists() and live_paths.s1_scaler_path.exists())
    ):
        pytest.skip(
            "Cần chạy dvc pull / prepare_observatory_assets.py để có onnx_manifest.json và tài nguyên suy luận thật."
        )

    raw_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    raw_manifest["informer_release_blocked"] = True
    raw_manifest["selected_informer_adapter"] = None
    models_dict = raw_manifest.get("models", {})
    for k, v in models_dict.items():
        if str(k).startswith("informer_"):
            v["servable"] = False
            v["release_status"] = "blocked_no_common_adapter"

    custom_assets = tmp_path / "blocked_informer_assets"
    (custom_assets / "onnx").mkdir(parents=True, exist_ok=True)
    for onnx_file in (COURSE_PROJECT_DIR / "outputs" / "onnx").glob("*.onnx"):
        if not onnx_file.name.startswith("informer_"):
            shutil.copy2(onnx_file, custom_assets / "onnx" / onnx_file.name)
    (custom_assets / "onnx" / "onnx_manifest.json").write_text(
        json.dumps(raw_manifest, indent=2), encoding="utf-8"
    )

    modes_to_test = ["onnx"]
    if importlib.util.find_spec("torch") is not None:
        modes_to_test.append("pytorch")

    for mode in modes_to_test:
        cfg = ObservatoryConfig(assets_dir=custom_assets, engine_mode=mode)
        test_app = ObservatoryAppFactory.create_app(cfg)
        with TestClient(test_app) as client:
            resp = client.post(
                "/api/forecast/station",
                json={
                    "station": "Dongsi",
                    "origin_iso": "2016-12-15T12:00:00+08:00",
                    "horizon": 24,
                    "models": ["informer"],
                    "variant": "pretrained",
                },
            )
            assert resp.status_code == 503
            data = resp.json()
            assert data["error_code"] == "MODEL_NOT_SERVABLE"
            assert "informer_multivariate_H24_pretrained" in data["blocked_models"]


def test_v6_body_read_timeout_and_disconnect_release_slot_cleanly() -> None:
    """
    Cổng `V6(a)`:
    - Khi client bị quá hạn `body_read_timeout` hoặc gửi `http.disconnect` trong lúc đang đọc body
      (chưa khởi chạy native worker), middleware phải xóa buffer ứng dụng, nhả slot ngay và
      cho phép request tiếp theo thực thi thành công.
    """

    async def _run_scenario() -> None:
        cfg = ObservatoryConfig(engine_mode="onnx")
        gate = BoundedComputeGate(
            max_waiting=4,
            wait_timeout=1.0,
            body_read_timeout=0.15,
            compute_timeout=5.0,
            max_upload_bytes=5 * 1024 * 1024,
        )
        fastapi_app = ObservatoryAppFactory.create_app(config=cfg, compute_gate=gate)

        # Ca 1: Body read timeout -> HTTP 408 & nhả slot
        sent_timeout: List[Dict[str, Any]] = []

        async def slow_body_receive() -> Dict[str, Any]:
            await asyncio.sleep(0.5)
            return {"type": "http.request", "body": b"late", "more_body": False}

        async def send_timeout_sink(msg: Dict[str, Any]) -> None:
            sent_timeout.append(msg)

        scope_post = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/csv/audit",
            "raw_path": b"/api/csv/audit",
            "query_string": b"",
            "headers": [(b"content-type", b"text/csv")],
        }
        await fastapi_app(scope_post, slow_body_receive, send_timeout_sink)
        start_msg = next(
            m for m in sent_timeout if m["type"] == "http.response.start"
        )
        assert start_msg["status"] == 408
        assert gate.active_slots == 0

        # Ca 2: Client disconnect giữa chừng khi đọc body -> đóng sạch & nhả slot
        chunk_step = 0
        sent_disc: List[Dict[str, Any]] = []

        async def disconnect_body_receive() -> Dict[str, Any]:
            nonlocal chunk_step
            chunk_step += 1
            if chunk_step == 1:
                return {"type": "http.request", "body": b"col1,col2\n", "more_body": True}
            return {"type": "http.disconnect"}

        async def send_disc_sink(msg: Dict[str, Any]) -> None:
            sent_disc.append(msg)

        await fastapi_app(scope_post, disconnect_body_receive, send_disc_sink)
        assert gate.active_slots == 0

        # Request tiếp theo chạy thành công
        csv_ok, origin_ok = _build_valid_csv_bytes(hours=100, station="Dongsi")
        transport = httpx.ASGITransport(app=fastapi_app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as ac:
            r_ok = await ac.post(
                "/api/csv/audit",
                files={"file": ("ok.csv", csv_ok, "text/csv")},
                data={"station": "Dongsi", "origin_iso": origin_ok},
            )
            assert r_ok.status_code == 200

    asyncio.run(_run_scenario())


def test_v6_queue_overflow_and_wait_timeout_return_429() -> None:
    """
    Cổng `V6(b)`:
    - Khi 1 request đang giữ slot và 4 request đang xếp hàng (`max_waiting = 4`),
      request thứ 6 phải bị từ chối ngay lập tức với `HTTP 429` (`X-Overload-Source: app-compute-gate`,
      `Retry-After: 2`).
    - Khi các request trong hàng đợi chờ quá `wait_timeout`, chúng phải nhận `HTTP 429`
      (`error_code == "QUEUE_WAIT_TIMEOUT"`, `X-Overload-Source: app-compute-gate`).
    """

    async def _run_queue_test() -> None:
        cfg = ObservatoryConfig(engine_mode="onnx")
        gate = BoundedComputeGate(
            max_waiting=4,
            wait_timeout=0.25,
            body_read_timeout=2.0,
            compute_timeout=5.0,
        )
        worker_entered = asyncio.Event()
        release_worker = threading.Event()
        loop = asyncio.get_running_loop()

        def blocking_hook(cancel_event: threading.Event) -> None:
            loop.call_soon_threadsafe(worker_entered.set)
            release_worker.wait(timeout=2.0)

        gate.set_test_worker_hook(blocking_hook)
        fastapi_app = ObservatoryAppFactory.create_app(config=cfg, compute_gate=gate)
        transport = httpx.ASGITransport(app=fastapi_app)
        caps, _ = fastapi_app.state.observatory_service.registry.compute_capabilities()

        req_body = {
            "station": "Dongsi",
            "origin_iso": "2016-12-15T12:00:00+08:00",
            "horizon": 24,
            "models": ["dlinear"],
            "variant": "pretrained",
        }
        csv_ok, origin_ok = _build_valid_csv_bytes(hours=100, station="Dongsi")

        async def _send_compute_req(ac: httpx.AsyncClient) -> httpx.Response:
            if caps.live_inference:
                return await ac.post("/api/forecast/station", json=req_body)
            return await ac.post(
                "/api/csv/audit",
                files={"file": ("v6_queue.csv", csv_ok, "text/csv")},
                data={"station": "Dongsi", "origin_iso": origin_ok},
            )

        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as ac:
            try:
                task_holder = asyncio.create_task(_send_compute_req(ac))
                await asyncio.wait_for(worker_entered.wait(), timeout=2.0)

                # Đưa 4 request vào hàng đợi (max_waiting = 4)
                waiting_tasks = [
                    asyncio.create_task(_send_compute_req(ac)) for _ in range(4)
                ]
                deadline = time.monotonic() + 1.5
                while gate.waiting_count < 4 and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                assert gate.waiting_count == 4

                # Request thứ 6 tràn hàng đợi -> trả ngay 429
                r_overflow = await _send_compute_req(ac)
                assert r_overflow.status_code == 429
                assert (
                    r_overflow.headers.get("x-overload-source") == "app-compute-gate"
                )
                assert r_overflow.headers.get("retry-after") == "2"

                # Chờ 4 request trong hàng đợi hết hạn wait_timeout = 0.25s -> nhận 429 QUEUE_WAIT_TIMEOUT
                wait_results = await asyncio.gather(*waiting_tasks)
                for r_wait in wait_results:
                    assert r_wait.status_code == 429
                    assert (
                        r_wait.headers.get("x-overload-source")
                        == "app-compute-gate"
                    )
                    assert r_wait.json()["error_code"] == "QUEUE_WAIT_TIMEOUT"
            finally:
                release_worker.set()
            r_holder = await asyncio.wait_for(task_holder, timeout=3.0)
            assert r_holder.status_code == 200

    asyncio.run(_run_queue_test())


async def _execute_v6_barrier_verification(
    mode: str,
    simulate_early_release_bug: bool = False,
) -> Dict[str, Any]:
    """
    Thực thi quy trình kiểm định Barrier đồng bộ dương tính (Cổng `V6(c)` & `V6(d)`):
    - `mode == "timeout_504"`: Request A hết hạn `compute_timeout`, vào nhánh `504` và bị giữ
      ở `A_cleanup_barrier` trước `A_cleanup_done`.
    - `mode == "disconnect"`: Client A gửi `http.disconnect` trong pha native, `cancel_event.set()`
      được bật ngay trước `compute_timeout`, không gửi `504` cho A, và A bị giữ ở `A_cleanup_barrier`
      trước `A_cleanup_done`.
    - Khởi chạy Request B, chờ `B_admission_waiting` với timeout hữu hạn, kiểm tra hai spy
      (`request_B_receive_called == False`, `request_B_worker_submitted == False`,
      `peak_active_work == 1`), sau đó mở `A_cleanup_barrier` trong `finally:` và kiểm tra
      thứ tự đơn điệu `A_cleanup_done < B_first_receive < B_worker_submitted`.
    """
    loop = asyncio.get_running_loop()
    event_log: List[str] = []
    log_lock = threading.Lock()

    def record_event(name: str) -> None:
        with log_lock:
            event_log.append(name)

    a_worker_started = asyncio.Event()
    a_timeout_or_disc_entered = asyncio.Event()
    a_cleanup_entered = asyncio.Event()
    a_cleanup_barrier = threading.Event()
    b_admission_waiting = asyncio.Event()

    request_b_receive_called = False
    request_b_worker_submitted = False
    captured_a_cancel_event: Optional[threading.Event] = None

    gate = BoundedComputeGate(
        max_waiting=4,
        wait_timeout=3.0,
        body_read_timeout=2.0,
        compute_timeout=0.35 if mode == "timeout_504" else 3.0,
        simulate_early_release_on_timeout=simulate_early_release_bug,
    )

    call_index = 0

    def worker_hook(cancel_event: threading.Event) -> None:
        nonlocal call_index, captured_a_cancel_event
        call_index += 1
        if call_index == 1:
            captured_a_cancel_event = cancel_event
            loop.call_soon_threadsafe(a_worker_started.set)
            # Chờ cho tới khi timeout hoặc disconnect kích hoạt cancel_event
            cancel_event.wait(timeout=2.5)
        else:
            return

    def on_timeout_or_disconnect(req_tag: str, kind: str) -> None:
        if req_tag == "A":
            record_event("A_timeout_or_disconnect_entered")
            loop.call_soon_threadsafe(a_timeout_or_disc_entered.set)

    def on_cleanup_entered(req_tag: str) -> None:
        if req_tag == "A":
            record_event("A_cleanup_entered")
            loop.call_soon_threadsafe(a_cleanup_entered.set)
            a_cleanup_barrier.wait(timeout=2.5)

    def on_cleanup_done(req_tag: str) -> None:
        if req_tag == "A":
            record_event("A_cleanup_done")

    def on_admission_waiting(req_tag: str) -> None:
        if req_tag == "B":
            record_event("B_admission_waiting")
            loop.call_soon_threadsafe(b_admission_waiting.set)

    def on_worker_submitted(req_tag: str) -> None:
        nonlocal request_b_worker_submitted
        if req_tag == "B":
            request_b_worker_submitted = True
            record_event("B_worker_submitted")

    gate.set_test_worker_hook(worker_hook)
    gate.set_lifecycle_callbacks(
        on_timeout_or_disconnect=on_timeout_or_disconnect,
        on_cleanup_entered=on_cleanup_entered,
        on_cleanup_done=on_cleanup_done,
        on_admission_waiting=on_admission_waiting,
        on_worker_submitted=on_worker_submitted,
    )

    cfg = ObservatoryConfig(engine_mode="onnx")
    fastapi_app = ObservatoryAppFactory.create_app(config=cfg, compute_gate=gate)
    caps, _ = fastapi_app.state.observatory_service.registry.compute_capabilities()
    if caps.live_inference:
        # Nạp ấm telemetry_repo và engine trước khi đo barrier để Request B hoàn tất dưới 20ms
        fastapi_app.state.observatory_service.telemetry_repo.has_telemetry()
        fastapi_app.state.observatory_service.get_engine()
        target_path = "/api/forecast/station"
        content_type_header = b"application/json"
        payload_bytes = json.dumps(
            {
                "station": "Dongsi",
                "origin_iso": "2016-12-15T12:00:00+08:00",
                "horizon": 24,
                "models": ["dlinear"],
                "variant": "pretrained",
            }
        ).encode("utf-8")
    else:
        # Clone sạch (Tier 0): dùng endpoint tính toán có gate /api/csv/audit để vẫn kiểm định đủ V6
        csv_ok, origin_ok = _build_valid_csv_bytes(hours=100, station="Dongsi")
        boundary = "----ObsV6BarrierBoundary"
        target_path = "/api/csv/audit"
        content_type_header = f"multipart/form-data; boundary={boundary}".encode("ascii")
        payload_bytes = (
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="station"\r\n\r\n'
                "Dongsi\r\n"
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="origin_iso"\r\n\r\n'
                f"{origin_ok}\r\n"
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="v6_barrier.csv"\r\n'
                "Content-Type: text/csv\r\n\r\n"
            ).encode("utf-8")
            + csv_ok
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )

    # Chuẩn bị ASGI scope, receive và send cho Request A và Request B
    a_body_sent = False
    a_disconnect_trigger = asyncio.Event()
    a_sent_messages: List[Dict[str, Any]] = []

    async def receive_a() -> Dict[str, Any]:
        nonlocal a_body_sent
        if not a_body_sent:
            a_body_sent = True
            return {"type": "http.request", "body": payload_bytes, "more_body": False}
        await a_disconnect_trigger.wait()
        return {"type": "http.disconnect"}

    async def send_a(msg: Dict[str, Any]) -> None:
        a_sent_messages.append(msg)

    b_body_sent = False
    b_sent_messages: List[Dict[str, Any]] = []

    async def receive_b() -> Dict[str, Any]:
        nonlocal b_body_sent, request_b_receive_called
        if not b_body_sent:
            b_body_sent = True
            request_b_receive_called = True
            record_event("B_first_receive")
            return {"type": "http.request", "body": payload_bytes, "more_body": False}
        await asyncio.sleep(10.0)
        return {"type": "http.disconnect"}

    async def send_b(msg: Dict[str, Any]) -> None:
        b_sent_messages.append(msg)

    def make_scope(tag: str) -> Dict[str, Any]:
        return {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": target_path,
            "raw_path": target_path.encode("ascii"),
            "query_string": b"",
            "headers": [
                (b"content-type", content_type_header),
                (b"x-test-request-tag", tag.encode("ascii")),
            ],
        }

    task_a: Optional[asyncio.Task[Any]] = None
    task_b: Optional[asyncio.Task[Any]] = None
    try:
        task_a = asyncio.create_task(
            fastapi_app(make_scope("A"), receive_a, send_a)
        )
        await asyncio.wait_for(a_worker_started.wait(), timeout=2.0)

        if mode == "disconnect":
            a_disconnect_trigger.set()

        await asyncio.wait_for(a_timeout_or_disc_entered.wait(), timeout=2.0)
        await asyncio.wait_for(a_cleanup_entered.wait(), timeout=2.0)

        # Sau khi Request A đã vào nhánh timeout/disconnect và bị giữ ở barrier,
        # đặt compute_timeout đủ rộng cho Request B chạy suy luận ONNX thật
        gate.compute_timeout = 5.0

        # Lúc này Request A đang bị giữ tại A_cleanup_barrier TRƯỚC A_cleanup_done
        task_b = asyncio.create_task(
            fastapi_app(make_scope("B"), receive_b, send_b)
        )

        # Chờ đồng bộ dương tính B_admission_waiting với timeout hữu hạn để ca mutation không treo
        try:
            await asyncio.wait_for(b_admission_waiting.wait(), timeout=0.35)
        except asyncio.TimeoutError as exc:
            raise AssertionError(
                "Request B không dừng ở cổng chờ admission (slot đã bị nhả sớm trước A_cleanup_done)!"
            ) from exc

        # Đọc hai spy sau khi đã xác nhận B đang chờ tại cổng admission
        if request_b_receive_called:
            raise AssertionError(
                "Vi phạm V6: Request B đã gọi receive() trước khi A_cleanup_done!"
            )
        if request_b_worker_submitted:
            raise AssertionError(
                "Vi phạm V6: Request B đã submit lên worker trước khi A_cleanup_done!"
            )
        if gate.peak_active_work != 1:
            raise AssertionError(
                f"Vi phạm V6: peak_active_work={gate.peak_active_work} != 1"
            )

        if mode == "disconnect":
            assert captured_a_cancel_event is not None
            assert captured_a_cancel_event.is_set() is True
            assert not any(
                m.get("type") == "http.response.start" and m.get("status") == 504
                for m in a_sent_messages
            ), "Không được gửi HTTP 504 cho client A đã ngắt kết nối!"
        else:
            assert any(
                m.get("type") == "http.response.start" and m.get("status") == 504
                for m in a_sent_messages
            ), "Ca timeout 504 phải gửi HTTP 504 cho client A!"

        # Mở barrier cho A hoàn tất cleanup và nhả slot cho B
        a_cleanup_barrier.set()
        await asyncio.wait_for(
            asyncio.gather(task_a, task_b), timeout=4.0
        )

        # Kiểm tra thứ tự sự kiện đơn điệu
        expected_order = [
            "A_timeout_or_disconnect_entered",
            "A_cleanup_entered",
            "A_cleanup_done",
            "B_first_receive",
            "B_worker_submitted",
        ]
        for ev in expected_order:
            if ev not in event_log:
                raise AssertionError(f"Thiếu sự kiện {ev} trong nhật ký: {event_log}")

        idx_cleanup_done = event_log.index("A_cleanup_done")
        idx_b_receive = event_log.index("B_first_receive")
        idx_b_submit = event_log.index("B_worker_submitted")
        if not (idx_cleanup_done < idx_b_receive < idx_b_submit):
            raise AssertionError(
                f"Thứ tự sự kiện vi phạm bất biến giữ slot V6: {event_log}"
            )

        b_start = next(
            m for m in b_sent_messages if m["type"] == "http.response.start"
        )
        assert b_start["status"] == 200
        return {"event_log": event_log, "peak_active_work": gate.peak_active_work}
    finally:
        a_cleanup_barrier.set()
        a_disconnect_trigger.set()
        pending = [t for t in (task_a, task_b) if t is not None and not t.done()]
        if pending:
            await asyncio.wait(pending, timeout=2.0)


def test_v6_positive_sync_barrier_native_504_timeout_and_disconnect() -> None:
    """
    Cổng `V6(c)`:
    Kiểm định barrier đồng bộ dương tính cho cả 2 nhánh pha native:
    1. Quá hạn `compute_timeout` (`HTTP 504`).
    2. Client ngắt kết nối `http.disconnect` giữa lúc worker đang chạy.
    Cả hai nhánh đều phải giữ slot cho tới sau `A_cleanup_done`, đảm bảo
    `A_cleanup_done < B_first_receive < B_worker_submitted` và `peak_active_work == 1`.
    """
    res_504 = asyncio.run(_execute_v6_barrier_verification(mode="timeout_504"))
    assert res_504["peak_active_work"] == 1

    res_disc = asyncio.run(_execute_v6_barrier_verification(mode="disconnect"))
    assert res_disc["peak_active_work"] == 1


def test_v6_mutation_self_check_early_slot_release_fails_fast() -> None:
    """
    Cổng `V6(d)` — Tự kiểm chứng âm tính (Mutation Sanity Test):
    Khi cố ý bật `simulate_early_release_on_timeout=True` (nhả slot trong nhánh timeout
    trước `A_cleanup_done`), chính hàm kiểm chứng barrier `_execute_v6_barrier_verification`
    phải phát hiện vi phạm và ném `AssertionError` ngay lập tức (không bao giờ treo).
    """
    t0 = time.monotonic()
    with pytest.raises(AssertionError):
        asyncio.run(
            _execute_v6_barrier_verification(
                mode="timeout_504", simulate_early_release_bug=True
            )
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f"Ca mutation self-check phải thất bại nhanh, tốn {elapsed:.2f}s"


def test_spa_static_mount_and_column_cell_caps(
    tmp_path: Path, default_client: TestClient
) -> None:
    """
    Kiểm tra:
    1. Trần `> 40` cột (`CSV_DIMENSION_LIMIT_EXCEEDED`) và ô chuỗi `> 64` ký tự (`CSV_CELL_LENGTH_EXCEEDED`) -> `HTTP 422`.
    2. Phục vụ SPA tĩnh từ `web/dist/` với fallback về `index.html` cho các đường dẫn ngoài `/api/`,
       trong khi đường dẫn `/api/unknown_route` vẫn trả JSON `404`.
    """
    # 1A. > 40 cột -> 422
    cols_42 = ",".join([f"col_{i}" for i in range(42)])
    vals_42 = ",".join(["1.0" for _ in range(42)])
    csv_42_cols = f"{cols_42}\n{vals_42}\n".encode("utf-8")
    r_cols = default_client.post(
        "/api/csv/audit",
        files={"file": ("many_cols.csv", csv_42_cols, "text/csv")},
    )
    assert r_cols.status_code == 422
    assert r_cols.json()["error_code"] == "CSV_DIMENSION_LIMIT_EXCEEDED"

    # 1B. Ô văn bản > 64 ký tự -> 422
    long_cell = "X" * 70
    csv_long_cell = (
        f"datetime,station,PM2.5\n2016-10-01 00:00:00,{long_cell},35.0\n"
    ).encode("utf-8")
    r_cell = default_client.post(
        "/api/csv/audit",
        files={"file": ("long_cell.csv", csv_long_cell, "text/csv")},
    )
    assert r_cell.status_code == 422
    assert r_cell.json()["error_code"] == "CSV_CELL_LENGTH_EXCEEDED"

    # 2. SPA static mount & fallback
    spa_root = tmp_path / "spa_project"
    dist_dir = spa_root / "web" / "dist"
    (dist_dir / "assets").mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text(
        "<!doctype html><html><body>Observatory SPA</body></html>",
        encoding="utf-8",
    )
    (dist_dir / "assets" / "app.js").write_text(
        "console.log('observatory');", encoding="utf-8"
    )

    spa_cfg = ObservatoryConfig(
        course_project_dir=spa_root,
        assets_dir=spa_root / "empty_assets",
        engine_mode="onnx",
    )
    spa_app = ObservatoryAppFactory.create_app(spa_cfg)
    with TestClient(spa_app) as spa_client:
        r_index = spa_client.get("/")
        assert r_index.status_code == 200
        assert "Observatory SPA" in r_index.text

        r_route = spa_client.get("/xai-lab/deep-dive")
        assert r_route.status_code == 200
        assert "Observatory SPA" in r_route.text

        r_asset = spa_client.get("/assets/app.js")
        assert r_asset.status_code == 200
        assert "observatory" in r_asset.text

        r_api_404 = spa_client.get("/api/nonexistent_endpoint")
        assert r_api_404.status_code == 404


def test_sample_forecast_invalid_json_and_horizon_return_422(
    default_client: TestClient,
) -> None:
    """
    Xác minh M2: POST /api/forecast/csv/sample phải trả HTTP 422 có cấu trúc cho JSON hỏng,
    non-dict JSON, UTF-8 lỗi và horizon không phải số nguyên hợp lệ, đồng thời vẫn hỗ trợ body rỗng.
    """
    caps, _ = AssetRegistry(ObservatoryConfig(engine_mode="onnx")).compute_capabilities()
    if not (caps.live_inference and caps.csv_sample_available):
        pytest.skip(
            "Cần chạy dvc pull / prepare_observatory_assets.py để có mẫu CSV và runtime ONNX thật cho /api/forecast/csv/sample."
        )

    # Body hỏng UTF-8 -> 422
    r_bad_utf8 = default_client.post(
        "/api/forecast/csv/sample",
        content=b"\xff\xfe\xfd",
        headers={"Content-Type": "application/json"},
    )
    assert r_bad_utf8.status_code == 422
    assert r_bad_utf8.json()["error_code"] == "INVALID_SAMPLE_FORECAST_PARAMS"

    # Malformed JSON -> 422
    r_bad_json = default_client.post(
        "/api/forecast/csv/sample",
        content=b'{"horizon": ',
        headers={"Content-Type": "application/json"},
    )
    assert r_bad_json.status_code == 422
    assert r_bad_json.json()["error_code"] == "INVALID_SAMPLE_FORECAST_PARAMS"

    # Non-object JSON -> 422
    r_list_json = default_client.post(
        "/api/forecast/csv/sample",
        content=b"[24]",
        headers={"Content-Type": "application/json"},
    )
    assert r_list_json.status_code == 422
    assert r_list_json.json()["error_code"] == "INVALID_SAMPLE_FORECAST_PARAMS"

    # Invalid / non-int / bool horizon -> 422 INVALID_HORIZON
    for bad_horizon in ("abc", True, 24.5, 12, None):
        r_bad_h = default_client.post(
            "/api/forecast/csv/sample",
            json={"horizon": bad_horizon, "models": ["patchtst"]},
        )
        assert r_bad_h.status_code == 422
        assert r_bad_h.json()["error_code"] == "INVALID_HORIZON"

    # Empty body vẫn chạy mặc định horizon=24
    r_empty = default_client.post("/api/forecast/csv/sample", content=b"")
    assert r_empty.status_code == 200
    assert r_empty.json()["requested_horizon"] == 24


def test_sync_read_routes_dead_helper_removed_and_streaming_caps(
    default_client: TestClient,
) -> None:
    """
    Xác minh I3, M3, M4:
    - 7 endpoint đọc đồng bộ là hàm `def` thường để FastAPI chạy trên threadpool AnyIO.
    - Hàm chết `_reject_xai_figure_traversal_in_raw_path` đã bị gỡ khỏi ObservatoryAppFactory.
    - Kiểm tra trần `csv.reader` bắt ô có xuống dòng/phẩy > 64 ký tự và ô số > 64 ký tự.
    """
    import inspect

    assert not hasattr(
        ObservatoryAppFactory, "_reject_xai_figure_traversal_in_raw_path"
    )

    sync_read_paths = {
        "/api/health",
        "/api/stations",
        "/api/episodes",
        "/api/map/frame",
        "/api/map/episode/{episode_id}",
        "/api/xai/summary",
        "/api/arena/metrics",
    }
    found_paths = set()
    for route in app.routes:
        route_path = getattr(route, "path", None)
        endpoint = getattr(route, "endpoint", None)
        if route_path in sync_read_paths and endpoint is not None:
            found_paths.add(route_path)
            assert inspect.iscoroutinefunction(endpoint) is False, (
                f"{route_path} phải dùng def đồng bộ thay vì async def"
            )
    assert found_paths == sync_read_paths

    # M3: Ô có dấu phẩy + xuống dòng trong ngoặc kép > 64 ký tự -> 422
    long_quoted = '"Dongsi,' + ("A" * 62) + '\nB"'
    csv_quoted = f"datetime,station,PM2.5\n2016-10-01 00:00:00,{long_quoted},35.0\n".encode(
        "utf-8"
    )
    r_quoted = default_client.post(
        "/api/csv/audit",
        files={"file": ("quoted_long.csv", csv_quoted, "text/csv")},
    )
    assert r_quoted.status_code == 422
    assert r_quoted.json()["error_code"] == "CSV_CELL_LENGTH_EXCEEDED"


def test_v6_benchmark_burst_fails_if_all_clients_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Xác minh I4: Pha 5 của V6RuntimeBenchmarkSuite không được phép pass nếu status_200 == 0
    (ví dụ 6x HTTP 429).
    """
    from scripts.benchmark_runtime import (
        BenchmarkConfig,
        BenchmarkFailureError,
        HttpResponseData,
        V6RuntimeBenchmarkSuite,
    )

    suite = V6RuntimeBenchmarkSuite(BenchmarkConfig(base_url="http://127.0.0.1:8501"))
    monkeypatch.setattr(suite, "_capture_sample", lambda label: None)

    def _always_429_post(*args: Any, **kwargs: Any) -> HttpResponseData:
        return HttpResponseData(
            status=429,
            headers={"X-Overload-Source": "app-compute-gate"},
            body=b'{"error_code":"QUEUE_FULL"}',
            latency_ms=5.0,
        )

    def _always_429_get(*args: Any, **kwargs: Any) -> HttpResponseData:
        return HttpResponseData(
            status=429,
            headers={"X-Overload-Source": "app-compute-gate"},
            body=b'{"error_code":"QUEUE_FULL"}',
            latency_ms=5.0,
        )

    monkeypatch.setattr(suite.http, "post_json", _always_429_post)
    monkeypatch.setattr(suite.http, "get", _always_429_get)

    with pytest.raises(BenchmarkFailureError):
        suite._run_phase_5_six_client_burst()


def test_multipart_slice_parser_and_cte_fallback() -> None:
    """
    Xác minh MultipartCsvPayloadParser dùng lát cắt `memoryview` cho multipart chuẩn
    (\\r\\n, \\n, boundary có ngoặc kép) và fallback sạch sang BytesParser khi gặp
    Content-Transfer-Encoding: base64.
    """
    import base64
    from src.app.api import ApiDomainError, MultipartCsvPayloadParser

    csv_sample = b"datetime,station,PM2.5\n2016-10-01 00:00:00,Dongsi,45.0\n"
    boundary = "----ObsBoundary9876"

    # 1. Multipart chuẩn CRLF + quoted boundary + nhiều models
    body_crlf = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="station"\r\n\r\n'
        "Dongsi\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="horizon"\r\n\r\n'
        "48\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="models"\r\n\r\n'
        "patchtst,dlinear\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="test.csv"\r\n'
        "Content-Type: text/csv\r\n\r\n"
    ).encode("utf-8") + csv_sample + f"\r\n--{boundary}--\r\n".encode("utf-8")

    parsed_crlf = MultipartCsvPayloadParser.parse(
        body_bytes=body_crlf,
        content_type=f'multipart/form-data; boundary="{boundary}"',
    )
    assert parsed_crlf.file_bytes == csv_sample
    assert parsed_crlf.filename == "test.csv"
    assert parsed_crlf.station == "Dongsi"
    assert parsed_crlf.horizon == 48
    assert parsed_crlf.models == ["patchtst", "dlinear"]

    # 2. Multipart dùng LF (\n)
    body_lf = body_crlf.replace(b"\r\n", b"\n")
    parsed_lf = MultipartCsvPayloadParser.parse(
        body_bytes=body_lf,
        content_type=f"multipart/form-data; boundary={boundary}",
    )
    assert parsed_lf.file_bytes == csv_sample

    # 3. Fallback Content-Transfer-Encoding: base64 qua BytesParser
    b64_payload = base64.b64encode(csv_sample)
    body_b64 = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="b64.csv"\r\n'
        "Content-Type: text/csv\r\n"
        "Content-Transfer-Encoding: base64\r\n\r\n"
    ).encode("utf-8") + b64_payload + f"\r\n--{boundary}--\r\n".encode("utf-8")
    parsed_b64 = MultipartCsvPayloadParser.parse(
        body_bytes=body_b64,
        content_type=f"multipart/form-data; boundary={boundary}",
    )
    assert parsed_b64.file_bytes == csv_sample
    assert parsed_b64.filename == "b64.csv"

    # 4. Thiếu trường file -> ApiDomainError(422, MISSING_CSV_FILE)
    body_no_file = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="station"\r\n\r\n'
        "Dongsi\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    with pytest.raises(ApiDomainError) as exc_info:
        MultipartCsvPayloadParser.parse(
            body_bytes=body_no_file,
            content_type=f"multipart/form-data; boundary={boundary}",
        )
    assert exc_info.value.status_code == 422
    assert exc_info.value.error_detail.error_code == "MISSING_CSV_FILE"

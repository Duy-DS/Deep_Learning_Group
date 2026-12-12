"""Bộ phân giải và nạp đồng bộ cặp (Checkpoint + Scaler) phục vụ WP04 & WP05.

Đảm bảo mọi consumer (XAI, Streamlit Dashboard, Script đánh giá) luôn nạp
đúng kiến trúc có bọc `RevINModelWrapper` / `ResidualAnchorWrapper` khớp 100%
với trọng số đã lưu và kiểm định số chiều đặc trưng của `StandardScaler`.
Hỗ trợ thứ tự tìm kiếm tự động: Cục bộ (local) → DVC (`dvc pull`) → MLflow Registry.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

import joblib
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.mlops.dvc_setup import resolve_dvc_executable
from src.mlops.sync_experiments import CONTRACT_NAME_MAP
from src.mlops.tracker import DagsHubMLflowTracker
from training_loop import build_model


@dataclass
class ModelBundle:
    """Gói đối tượng đã nạp hoàn chỉnh sẵn sàng suy luận và giải thích XAI."""

    model: nn.Module
    scaler: Optional[StandardScaler]
    feature_cols: List[str]
    metadata: Dict[str, Any]
    checkpoint_path: Path
    scaler_path: Optional[Path]
    source: Literal["local", "dvc", "mlflow"]


class ArtifactResolver:
    """Lớp phân giải đường dẫn và nạp đồng bộ mô hình + scaler từ Local / DVC / MLflow."""

    def __init__(
        self,
        project_root: Path | str = ".",
        output_dir: Path | str = "outputs",
        tracker: Optional[DagsHubMLflowTracker] = None,
        dvc_pull_fn: Optional[Callable[[Path], bool]] = None,
    ) -> None:
        """Khởi tạo bộ phân giải artifact.

        Tham số:
            project_root: Thư mục gốc của `course_project`.
            output_dir: Thư mục chứa `checkpoints/`.
            tracker: Trình kết nối `DagsHubMLflowTracker` (tùy chọn cho fallback MLflow).
            dvc_pull_fn: Hàm kéo tệp từ DVC (có thể truyền vào để kiểm thử độc lập).
        """
        self.project_root = Path(project_root).resolve()
        out_path = Path(output_dir)
        self.output_dir = (
            out_path if out_path.is_absolute() else (self.project_root / out_path)
        ).resolve()
        self.tracker = tracker
        self._dvc_pull_fn = dvc_pull_fn or self._default_dvc_pull

    def _default_dvc_pull(self, target_path: Path) -> bool:
        """Thực thi `dvc pull` cho một tệp đích cụ thể khi máy cục bộ chưa có dữ liệu."""
        try:
            rel_target = target_path.relative_to(self.project_root)
        except ValueError:
            rel_target = target_path
        try:
            subprocess.run(
                [resolve_dvc_executable(), "pull", str(rel_target)],
                cwd=self.project_root,
                capture_output=True,
                text=True,
                check=True,
            )
            return target_path.exists()
        except Exception:
            return False

    def _resolve_checkpoint_path(
        self,
        model_name: str,
        mode: str,
        horizon: int,
        station: Optional[str] = None,
        seed: Optional[int] = None,
        ckpt_source: Literal["wp03", "wp02"] = "wp03",
    ) -> Path:
        """
        Xác định đường dẫn chuẩn tới tệp checkpoint toàn cục hoặc theo từng trạm.

        Với checkpoint theo trạm (`station is not None`):
        - Nếu truyền tường minh `seed`: luôn nhắm tới `{m}_{ckpt_source}_{mode}_H{horizon}_seed{seed}_finetuned.pt`;
          CHỈ cho phép fallback sang tệp legacy `{m}_{ckpt_source}_{mode}_H{horizon}_finetuned.pt` khi
          `int(seed) == 42`, tệp `_seed42_finetuned.pt` chưa có trên đĩa và tệp legacy tồn tại
          (tuyệt đối không âm thầm thay thế trọng số legacy seed-42 khi người gọi yêu cầu seed != 42).
        - Nếu `seed is None`: trả về tệp legacy `{m}_{ckpt_source}_{mode}_H{horizon}_finetuned.pt`
          CHỈ KHI tệp legacy tồn tại trên đĩa và `{m}_{ckpt_source}_{mode}_H{horizon}_seed42_finetuned.pt`
          chưa tồn tại; ngược lại luôn trả về đường dẫn chuẩn v3 `_seed42_finetuned.pt` để `dvc pull`
          trên fresh clone kéo đúng artifact v3.
        """
        m = model_name.strip().lower()
        if station:
            station_dir = self.output_dir / "checkpoints" / "stations" / station
            legacy_path = (
                station_dir / f"{m}_{ckpt_source}_{mode}_H{horizon}_finetuned.pt"
            )
            if seed is not None:
                seed_int = int(seed)
                seeded_path = (
                    station_dir
                    / f"{m}_{ckpt_source}_{mode}_H{horizon}_seed{seed_int}_finetuned.pt"
                )
                if seed_int == 42 and not seeded_path.exists() and legacy_path.exists():
                    return legacy_path
                return seeded_path
            default_seeded_path = (
                station_dir / f"{m}_{ckpt_source}_{mode}_H{horizon}_seed42_finetuned.pt"
            )
            if legacy_path.exists() and not default_seeded_path.exists():
                return legacy_path
            return default_seeded_path
        if ckpt_source == "wp02":
            seed_val = seed if seed is not None else 42
            return (
                self.output_dir
                / "checkpoints"
                / "wp02_baseline"
                / f"{m}_h{horizon}_seed{seed_val}_best.pth"
            )
        if seed is not None:
            return (
                self.output_dir
                / "checkpoints"
                / "global"
                / f"{m}_{mode}_H{horizon}_seed{seed}_pretrained.pt"
            )
        return self.output_dir / "checkpoints" / "global" / f"{m}_{mode}_H{horizon}_pretrained.pt"

    def _resolve_scaler_path(self, mode: str) -> Path:
        """Trả về đường dẫn chuẩn của `StandardScaler` tương ứng chế độ đặc trưng."""
        return self.output_dir / "checkpoints" / "global" / f"scaler_12stations_{mode}.joblib"

    def _pull_bundle_from_mlflow(
        self,
        model_name: str,
        mode: str,
        horizon: int,
        alias: Optional[str] = None,
    ) -> Optional[tuple[Path, Optional[Path]]]:
        """Tải gói `model_bundle` từ MLflow Model Registry trên DagsHub về bộ nhớ đệm cục bộ."""
        if self.tracker is None:
            return None
        client = self.tracker.get_client()
        reg_cfg = self.tracker.config.registry
        canonical = CONTRACT_NAME_MAP.get(model_name.lower(), model_name)
        reg_name = f"{reg_cfg.model_prefix}_{canonical}_{mode}_H{horizon}"

        mv = None
        target_alias = alias or reg_cfg.champion_alias
        try:
            mv = client.get_model_version_by_alias(reg_name, target_alias)
        except Exception:
            versions = client.search_model_versions(f"name='{reg_name}'")
            if versions:
                mv = max(versions, key=lambda v: int(v.version))
        if mv is None:
            return None

        cache_dir = Path(tempfile.mkdtemp(prefix=f"bpm25_mlflow_{model_name}_"))
        downloaded = Path(
            client.download_artifacts(mv.run_id, "model_bundle", dst_path=str(cache_dir))
        )
        manifest_path = downloaded / "bundle_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            ckpt_file = downloaded / manifest["checkpoint_filename"]
            scaler_name = manifest.get("scaler_filename")
            scaler_file = (downloaded / scaler_name) if scaler_name else None
            if ckpt_file.exists():
                return ckpt_file, (scaler_file if (scaler_file and scaler_file.exists()) else None)

        pts = sorted(downloaded.glob("*.pt")) + sorted(downloaded.glob("*.pth"))
        scalers = sorted(downloaded.glob("*.joblib"))
        if not pts:
            return None
        return pts[0], (scalers[0] if scalers else None)

    def _load_and_validate_scaler(
        self,
        scaler_path: Path,
        expected_features: int,
    ) -> StandardScaler:
        """Nạp `StandardScaler` và kiểm định chặt số chiều đặc trưng khớp với checkpoint."""
        scaler: StandardScaler = joblib.load(scaler_path)
        n_in = getattr(scaler, "n_features_in_", None)
        if n_in is not None and int(n_in) != expected_features:
            raise ValueError(
                f"Số đặc trưng của scaler ({n_in}) tại '{scaler_path}' không khớp với "
                f"số đặc trưng đầu vào của checkpoint ({expected_features})."
            )
        return scaler

    def _instantiate_model_from_checkpoint(
        self,
        ckpt_path: Path,
        torch_device: torch.device,
        default_model_name: Optional[str] = None,
        default_mode: Optional[str] = None,
        default_horizon: Optional[int] = None,
    ) -> tuple[nn.Module, Dict[str, Any], str, str, int, int, List[str]]:
        """Khởi tạo kiến trúc khớp metadata (`model_kwargs`, `wrappers`) và nạp `strict=True`."""
        raw_obj = torch.load(ckpt_path, map_location=torch_device, weights_only=True)
        if isinstance(raw_obj, dict) and "model_state_dict" in raw_obj:
            state_dict = raw_obj["model_state_dict"]
            meta = {k: v for k, v in raw_obj.items() if k != "model_state_dict"}
            use_wrappers = bool(meta.get("use_wrappers", True))
        else:
            state_dict = raw_obj
            meta = {}
            use_wrappers = any(
                k.startswith(("model.", "backbone.", "res_scale", "station_bias"))
                for k in state_dict.keys()
            )

        model_name = str(default_model_name or meta.get("model_name", "patchtst")).strip().lower()
        mode = str(default_mode or meta.get("mode", "multivariate")).strip().lower()
        lookback = int(meta.get("lookback", 96))
        ckpt_horizon = int(meta.get("horizon", default_horizon if default_horizon is not None else 24))
        in_features = int(meta.get("in_features", 1 if mode == "univariate" else 31))
        dropout = float(meta.get("dropout", 0.4))
        feature_cols = list(meta.get("feature_cols", []))

        # Tương thích ngược với checkpoint legacy không lưu khóa `use_residual_anchor` trong metadata.
        if "use_residual_anchor" in meta:
            use_residual_anchor = bool(meta["use_residual_anchor"])
        else:
            use_residual_anchor = any(
                k.startswith(("res_scale", "station_bias")) for k in state_dict.keys()
            )
        use_revin_wrapper = meta.get("use_revin_wrapper", None)
        model_kwargs = meta.get("model_kwargs", None)

        model = build_model(
            model_name=model_name,
            lookback=lookback,
            horizon=ckpt_horizon,
            in_features=in_features,
            device=torch_device,
            dropout=dropout,
            use_wrappers=use_wrappers,
            use_residual_anchor=use_residual_anchor,
            use_revin_wrapper=use_revin_wrapper,
            model_kwargs=model_kwargs,
        )
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model, meta, model_name, mode, ckpt_horizon, in_features, feature_cols

    def load_model_bundle(
        self,
        model_name: str,
        mode: Literal["multivariate", "univariate"] = "multivariate",
        horizon: int = 24,
        station: Optional[str] = None,
        seed: Optional[int] = None,
        ckpt_source: Literal["wp03", "wp02"] = "wp03",
        device: str = "cpu",
        require_scaler: bool = True,
        mlflow_alias: Optional[str] = None,
    ) -> ModelBundle:
        """Nạp trọn bộ `(model, scaler, feature_cols, metadata)` với cơ chế fallback tự động.

        Thứ tự ưu tiên tìm kiếm:
        1. Tệp cục bộ trong `outputs/checkpoints/`.
        2. Kéo tự động qua DVC (`dvc pull`).
        3. Tải gói `model_bundle` từ MLflow Model Registry trên DagsHub.

        Trả về:
            ModelBundle: Gói mô hình ở chế độ `.eval()` cùng bộ chuẩn hóa đã kiểm định.

        Ngoại lệ:
            FileNotFoundError: Nếu không tìm thấy checkpoint (hoặc scaler khi `require_scaler=True`).
            ValueError: Nếu số đặc trưng của scaler lệch so với checkpoint.
        """
        ckpt_path = self._resolve_checkpoint_path(
            model_name=model_name,
            mode=mode,
            horizon=horizon,
            station=station,
            seed=seed,
            ckpt_source=ckpt_source,
        )
        scaler_path: Optional[Path] = self._resolve_scaler_path(mode=mode)
        source: Literal["local", "dvc", "mlflow"] = "local"

        if not ckpt_path.exists():
            if self._dvc_pull_fn(ckpt_path) and ckpt_path.exists():
                source = "dvc"
            else:
                pulled = self._pull_bundle_from_mlflow(
                    model_name=model_name,
                    mode=mode,
                    horizon=horizon,
                    alias=mlflow_alias,
                )
                if pulled is not None:
                    ckpt_path, scaler_path = pulled
                    source = "mlflow"

        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint cho mô hình '{model_name}' (mode={mode}, H={horizon}) "
                f"tại '{ckpt_path}' sau khi thử Local, DVC và MLflow."
            )

        if require_scaler and scaler_path is not None and not scaler_path.exists():
            if self._dvc_pull_fn(scaler_path) and scaler_path.exists() and source == "local":
                source = "dvc"

        torch_device = torch.device(device)
        model, meta, _, _, _, in_features, feature_cols = self._instantiate_model_from_checkpoint(
            ckpt_path=ckpt_path,
            torch_device=torch_device,
            default_model_name=model_name,
            default_mode=mode,
            default_horizon=horizon,
        )

        scaler: Optional[StandardScaler] = None
        if scaler_path is not None and scaler_path.exists():
            scaler = self._load_and_validate_scaler(scaler_path, expected_features=in_features)
        elif require_scaler:
            raise FileNotFoundError(
                f"Thiếu bộ chuẩn hóa StandardScaler tại '{scaler_path}' cho mode='{mode}'."
            )

        return ModelBundle(
            model=model,
            scaler=scaler,
            feature_cols=feature_cols,
            metadata=meta,
            checkpoint_path=ckpt_path,
            scaler_path=scaler_path if (scaler_path and scaler_path.exists()) else None,
            source=source,
        )

    def load_from_checkpoint_path(
        self,
        checkpoint_path: Path | str,
        device: str = "cpu",
        require_scaler: bool = False,
    ) -> ModelBundle:
        """Nạp trực tiếp từ một đường dẫn tệp `.pt` bất kỳ kèm tự động dò `StandardScaler` khớp.

        Hỗ trợ đầy đủ cả kiến trúc có `RevINModelWrapper` (`LSTM`, `Informer`) lẫn
        `ResidualAnchorWrapper` (`PatchTST`, `DLinear`), thay thế hàm nạp thủ công ở WP04 XAI.
        """
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.is_absolute():
            rel_candidate = (self.project_root / ckpt_path).resolve()
            if rel_candidate.exists():
                ckpt_path = rel_candidate

        if not ckpt_path.exists():
            if not self._dvc_pull_fn(ckpt_path) or not ckpt_path.exists():
                raise FileNotFoundError(f"Không tìm thấy checkpoint tại: {ckpt_path}")

        torch_device = torch.device(device)
        model, meta, _, mode, _, in_features, feature_cols = self._instantiate_model_from_checkpoint(
            ckpt_path=ckpt_path,
            torch_device=torch_device,
        )

        # Tự động dò tệp scaler đồng hành theo mode (cùng thư mục checkpoint hoặc outputs/checkpoints/global)
        default_scaler = self._resolve_scaler_path(mode=mode)
        scaler_candidates = [
            ckpt_path.parent / f"scaler_12stations_{mode}.joblib",
            ckpt_path.parent.parent / "global" / f"scaler_12stations_{mode}.joblib",
            default_scaler,
        ]
        scaler_path: Optional[Path] = next((p for p in scaler_candidates if p.exists()), None)
        if scaler_path is None and self._dvc_pull_fn(default_scaler) and default_scaler.exists():
            scaler_path = default_scaler
        scaler: Optional[StandardScaler] = None
        if scaler_path is not None:
            scaler = self._load_and_validate_scaler(scaler_path, expected_features=in_features)
        elif require_scaler:
            raise FileNotFoundError(
                f"Không tìm thấy tệp StandardScaler khớp mode='{mode}' cho checkpoint '{ckpt_path}'."
            )

        return ModelBundle(
            model=model,
            scaler=scaler,
            feature_cols=feature_cols,
            metadata=meta,
            checkpoint_path=ckpt_path,
            scaler_path=scaler_path,
            source="local",
        )

    def load_champion_bundle(
        self,
        mode: Literal["multivariate", "univariate"] = "multivariate",
        horizon: int = 24,
        device: str = "cpu",
        require_scaler: bool = True,
    ) -> ModelBundle:
        """Tự động nạp mô hình `champion` (MSE tốt nhất) từ `champion_registry.json` hoặc bảng summary."""
        key = f"{mode}_H{horizon}"
        reg_path = self.output_dir / "reports" / "champion_registry.json"
        chosen_model: Optional[str] = None

        if reg_path.exists():
            data = json.loads(reg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and key in data and "model" in data[key]:
                chosen_model = str(data[key]["model"]).strip().lower()

        if chosen_model is None:
            summary_csv = self.output_dir / "reports" / f"global_pretrain_summary_{mode}_H{horizon}.csv"
            if summary_csv.exists():
                df = pd.read_csv(summary_csv)
                if not df.empty and "mse_mean" in df.columns:
                    best_row = df.loc[df["mse_mean"].astype(float).idxmin()]
                    chosen_model = str(best_row["model"]).strip().lower()

        if chosen_model is None:
            raise FileNotFoundError(
                f"Không tìm thấy thông tin champion cho cấu hình '{key}' trong "
                f"'{reg_path}' hoặc bảng summary."
            )

        return self.load_model_bundle(
            model_name=chosen_model,
            mode=mode,
            horizon=horizon,
            device=device,
            require_scaler=require_scaler,
            mlflow_alias="champion",
        )

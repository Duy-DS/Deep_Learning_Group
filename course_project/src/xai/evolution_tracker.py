"""Mô-đun OOP theo dõi và đối chiếu tiến hóa mô hình qua 3 thế hệ (Toàn → Trí → Vỹ Chốt).

Trích xuất số liệu thực nghiệm và checkpoint lịch sử trực tiếp từ các nhánh Git
(`origin/feat/BPM25_WP03_SOTA_Alb_update`, `origin/fix/BPM25_WP03_sota-peak-capture`,
và nhánh hiện tại `HEAD`) để phục vụ nhật ký giải trình khoa học & XAI trong `notebooks/02_xai_analysis.ipynb`.
"""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch

from src.mlops.artifact_resolver import ArtifactResolver, ModelBundle


@dataclass(frozen=True)
class GenerationSpec:
    """Đặc tả định danh một thế hệ phát triển mô hình trong nhóm."""

    gen_id: str
    order: int
    author: str
    short_label: str
    display_name: str
    git_ref: Optional[str]
    commit_hint: str
    branch_name: str
    timestamp: str


GEN1_TOAN = GenerationSpec(
    gen_id="gen1_toan",
    order=1,
    author="Đinh Thái Toàn",
    short_label="Toan_G1",
    display_name="Đời 1 — Toàn (WP03 SOTA gốc)",
    git_ref="origin/feat/BPM25_WP03_SOTA_Alb_update",
    commit_hint="9cf9b89a",
    branch_name="feat/BPM25_WP03_SOTA_Alb_update",
    timestamp="2026-11-21..26",
)

GEN2_TRI = GenerationSpec(
    gen_id="gen2_tri",
    order=2,
    author="Trí",
    short_label="Tri_G2",
    display_name="Đời 2 — Trí (Peak Capture)",
    git_ref="origin/fix/BPM25_WP03_sota-peak-capture",
    commit_hint="3810e164",
    branch_name="fix/BPM25_WP03_sota-peak-capture",
    timestamp="2026-11-26..28",
)

GEN3_VY = GenerationSpec(
    gen_id="gen3_vy",
    order=3,
    author="Trần Chí Vỹ",
    short_label="Vy_G3",
    display_name="Đời 3 — Vỹ (Chốt cuối)",
    git_ref=None,  # Đọc trực tiếp từ thư mục outputs/ cục bộ của nhánh chốt hiện tại
    commit_hint="51aaebeb",
    branch_name="feat/BPM25_T0304_finetune-4-strategies-benchmark",
    timestamp="2026-12-02..05",
)

GENERATION_SPECS: Tuple[GenerationSpec, ...] = (GEN1_TOAN, GEN2_TRI, GEN3_VY)

# Bản sao lưu tham chiếu đã kiểm chứng từ 3 nhánh Git (dùng khi chạy ở môi trường tách rời không có remote)
_FALLBACK_ABLATION2_ROWS: List[Dict[str, Any]] = [
    # Đời 1 — Toàn (9cf9b89a)
    {"gen_id": "gen1_toan", "horizon": 24, "model": "lstm", "trainable_params": 217649, "mse_mean": 1.000061, "mse_std": 0.010051, "rmse_mean": 1.000022, "mae_mean": 0.624369, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 24, "model": "dlinear", "trainable_params": 4713, "mse_mean": 0.868776, "mse_std": 0.030116, "rmse_mean": 0.931987, "mae_mean": 0.612120, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 24, "model": "informer", "trainable_params": 472090, "mse_mean": 0.922055, "mse_std": 0.022502, "rmse_mean": 0.960190, "mae_mean": 0.628022, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 24, "model": "patchtst", "trainable_params": 85902, "mse_mean": 0.975832, "mse_std": 0.031074, "rmse_mean": 0.987759, "mae_mean": 0.633889, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 48, "model": "lstm", "trainable_params": 220769, "mse_mean": 1.515698, "mse_std": 0.049806, "rmse_mean": 1.231027, "mae_mean": 0.821279, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 48, "model": "dlinear", "trainable_params": 9393, "mse_mean": 1.168031, "mse_std": 0.027638, "rmse_mean": 1.080705, "mae_mean": 0.761455, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 48, "model": "informer", "trainable_params": 472114, "mse_mean": 1.328981, "mse_std": 0.029171, "rmse_mean": 1.152768, "mae_mean": 0.810324, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 48, "model": "patchtst", "trainable_params": 102846, "mse_mean": 1.540984, "mse_std": 0.020509, "rmse_mean": 1.241346, "mae_mean": 0.844771, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 96, "model": "lstm", "trainable_params": 227009, "mse_mean": 1.871432, "mse_std": 0.030215, "rmse_mean": 1.367973, "mae_mean": 0.967005, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 96, "model": "dlinear", "trainable_params": 18753, "mse_mean": 1.373647, "mse_std": 0.037478, "rmse_mean": 1.171954, "mae_mean": 0.862372, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 96, "model": "informer", "trainable_params": 472162, "mse_mean": 1.648650, "mse_std": 0.016738, "rmse_mean": 1.283987, "mae_mean": 0.935697, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 96, "model": "patchtst", "trainable_params": 136734, "mse_mean": 1.918450, "mse_std": 0.025077, "rmse_mean": 1.385061, "mae_mean": 0.994819, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 192, "model": "lstm", "trainable_params": 239489, "mse_mean": 2.185734, "mse_std": 0.052456, "rmse_mean": 1.478352, "mae_mean": 1.060701, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 192, "model": "dlinear", "trainable_params": 37473, "mse_mean": 1.494415, "mse_std": 0.019277, "rmse_mean": 1.222445, "mae_mean": 0.910705, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 192, "model": "informer", "trainable_params": 472258, "mse_mean": 1.804310, "mse_std": 0.021195, "rmse_mean": 1.343230, "mae_mean": 0.993946, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    {"gen_id": "gen1_toan", "horizon": 192, "model": "patchtst", "trainable_params": 204510, "mse_mean": 2.161777, "mse_std": 0.007552, "rmse_mean": 1.470297, "mae_mean": 1.065133, "peak_capture_ratio_mean": None, "spike_mae_ugm3_mean": None},
    # Đời 2 — Trí (3810e164)
    {"gen_id": "gen2_tri", "horizon": 24, "model": "lstm", "trainable_params": 217624, "mse_mean": 1.222648, "mse_std": 0.137239, "rmse_mean": 1.104605, "mae_mean": 0.748664, "peak_capture_ratio_mean": 0.7364, "spike_mae_ugm3_mean": 107.92},
    {"gen_id": "gen2_tri", "horizon": 24, "model": "dlinear", "trainable_params": 4688, "mse_mean": 0.820924, "mse_std": 0.014675, "rmse_mean": 0.906024, "mae_mean": 0.607865, "peak_capture_ratio_mean": 0.6633, "spike_mae_ugm3_mean": 84.32},
    {"gen_id": "gen2_tri", "horizon": 24, "model": "informer", "trainable_params": 483841, "mse_mean": 0.947269, "mse_std": 0.086546, "rmse_mean": 0.972616, "mae_mean": 0.619682, "peak_capture_ratio_mean": 0.6977, "spike_mae_ugm3_mean": 86.52},
    {"gen_id": "gen2_tri", "horizon": 24, "model": "patchtst", "trainable_params": 762171, "mse_mean": 0.847124, "mse_std": 0.050681, "rmse_mean": 0.920117, "mae_mean": 0.586496, "peak_capture_ratio_mean": 0.7401, "spike_mae_ugm3_mean": 83.13},
    {"gen_id": "gen2_tri", "horizon": 48, "model": "lstm", "trainable_params": 220720, "mse_mean": 1.377658, "mse_std": 0.117815, "rmse_mean": 1.173038, "mae_mean": 0.847329, "peak_capture_ratio_mean": 0.6646, "spike_mae_ugm3_mean": 118.75},
    {"gen_id": "gen2_tri", "horizon": 48, "model": "dlinear", "trainable_params": 9344, "mse_mean": 1.110468, "mse_std": 0.000468, "rmse_mean": 1.053787, "mae_mean": 0.755390, "peak_capture_ratio_mean": 0.5946, "spike_mae_ugm3_mean": 107.30},
    {"gen_id": "gen2_tri", "horizon": 48, "model": "informer", "trainable_params": 486913, "mse_mean": 1.440331, "mse_std": 0.252961, "rmse_mean": 1.196884, "mae_mean": 0.816589, "peak_capture_ratio_mean": 0.7054, "spike_mae_ugm3_mean": 108.18},
    {"gen_id": "gen2_tri", "horizon": 48, "model": "patchtst", "trainable_params": 811371, "mse_mean": 1.276247, "mse_std": 0.023507, "rmse_mean": 1.129679, "mae_mean": 0.764741, "peak_capture_ratio_mean": 0.6977, "spike_mae_ugm3_mean": 108.23},
    {"gen_id": "gen2_tri", "horizon": 96, "model": "lstm", "trainable_params": 226912, "mse_mean": 1.460400, "mse_std": 0.056585, "rmse_mean": 1.208317, "mae_mean": 0.912636, "peak_capture_ratio_mean": 0.5914, "spike_mae_ugm3_mean": 130.05},
    {"gen_id": "gen2_tri", "horizon": 96, "model": "dlinear", "trainable_params": 18656, "mse_mean": 1.381296, "mse_std": 0.048601, "rmse_mean": 1.175164, "mae_mean": 0.883877, "peak_capture_ratio_mean": 0.5372, "spike_mae_ugm3_mean": 130.66},
    {"gen_id": "gen2_tri", "horizon": 96, "model": "informer", "trainable_params": 493057, "mse_mean": 1.443160, "mse_std": 0.245367, "rmse_mean": 1.198536, "mae_mean": 0.856812, "peak_capture_ratio_mean": 0.5552, "spike_mae_ugm3_mean": 126.89},
    {"gen_id": "gen2_tri", "horizon": 96, "model": "patchtst", "trainable_params": 1038859, "mse_mean": 1.431977, "mse_std": 0.097019, "rmse_mean": 1.196185, "mae_mean": 0.872544, "peak_capture_ratio_mean": 0.6386, "spike_mae_ugm3_mean": 120.40},
    {"gen_id": "gen2_tri", "horizon": 192, "model": "lstm", "trainable_params": 239296, "mse_mean": 1.544573, "mse_std": 0.000670, "rmse_mean": 1.242808, "mae_mean": 0.937657, "peak_capture_ratio_mean": 0.4712, "spike_mae_ugm3_mean": 147.42},
    {"gen_id": "gen2_tri", "horizon": 192, "model": "dlinear", "trainable_params": 37280, "mse_mean": 1.477078, "mse_std": 0.023303, "rmse_mean": 1.215326, "mae_mean": 0.928116, "peak_capture_ratio_mean": 0.4849, "spike_mae_ugm3_mean": 132.63},
    {"gen_id": "gen2_tri", "horizon": 192, "model": "informer", "trainable_params": 505345, "mse_mean": 1.575506, "mse_std": 0.159898, "rmse_mean": 1.254135, "mae_mean": 0.945924, "peak_capture_ratio_mean": 0.4574, "spike_mae_ugm3_mean": 132.45},
    {"gen_id": "gen2_tri", "horizon": 192, "model": "patchtst", "trainable_params": 1377035, "mse_mean": 1.461114, "mse_std": 0.006120, "rmse_mean": 1.208764, "mae_mean": 0.924285, "peak_capture_ratio_mean": 0.4941, "spike_mae_ugm3_mean": 132.90},
]


class ThreeGenerationEvolutionTracker:
    """Theo dõi toàn bộ quy trình tiến hóa 3 đời mô hình (`Toàn → Trí → Vỹ Chốt`)."""

    def __init__(self, project_root: Path | str = ".") -> None:
        """Khởi tạo tracker với đường dẫn gốc `course_project`.

        Tham số:
            project_root: Thư mục `course_project` (hoặc thư mục cha monorepo).
        """
        resolved = Path(project_root).resolve()
        if (resolved / "course_project").is_dir() and not (resolved / "src").is_dir():
            resolved = resolved / "course_project"
        self.project_root = resolved
        self.repo_root = self._find_git_root(self.project_root)
        self.resolver = ArtifactResolver(
            project_root=self.project_root,
            output_dir=self.project_root / "outputs",
        )

    @staticmethod
    def _find_git_root(start_dir: Path) -> Path:
        """Dò ngược lên để tìm thư mục chứa `.git`."""
        cur = start_dir
        for _ in range(5):
            if (cur / ".git").exists():
                return cur
            if cur.parent == cur:
                break
            cur = cur.parent
        return start_dir.parent

    def _rel_path_from_repo(self, rel_path_in_cp: str) -> str:
        """Quy đổi đường dẫn tương đối trong `course_project` sang đường dẫn tính từ Git root."""
        target = (self.project_root / rel_path_in_cp).resolve()
        try:
            return target.relative_to(self.repo_root).as_posix()
        except ValueError:
            return f"course_project/{rel_path_in_cp.lstrip('/')}"

    def _read_csv_from_git_or_local(
        self, git_ref: Optional[str], rel_path_in_cp: str
    ) -> Optional[pd.DataFrame]:
        """Đọc tệp CSV từ Git ref (nếu có) hoặc đọc trực tiếp từ thư mục cục bộ."""
        if git_ref is None:
            local_path = self.project_root / rel_path_in_cp
            if not local_path.exists():
                return None
            return pd.read_csv(local_path, encoding="utf-8-sig")

        git_obj = f"{git_ref}:{self._rel_path_from_repo(rel_path_in_cp)}"
        try:
            raw_bytes = subprocess.check_output(
                ["git", "show", git_obj],
                cwd=self.repo_root,
                stderr=subprocess.DEVNULL,
            )
            return pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
        except Exception:
            return None

    def get_changelog_df(self) -> pd.DataFrame:
        """Trả về bảng nhật ký giải trình quy trình cải tiến qua 3 thế hệ."""
        rows = [
            {
                "Thế hệ": "1. Toàn (Gốc)",
                "Tác giả": GEN1_TOAN.author,
                "Nhánh / Commit": f"{GEN1_TOAN.branch_name} ({GEN1_TOAN.commit_hint})",
                "Can thiệp Kỹ thuật Cốt lõi": (
                    "Thiết lập pipeline WP03 gốc: RevIN + ResidualAnchorWrapper trên cả LSTM/Informer/PatchTST; "
                    "PatchTST bản nhỏ (~85.9K params); Loss MSE tiêu chuẩn; Fine-tune 12 trạm H=24 (freeze_backbone)."
                ),
                "Kết quả Chính": (
                    "DLinear dẫn đầu H=24 (MSE=0.8688); PatchTST H=24 MSE=0.9758 (H=192 đạt 2.1618); "
                    "Fine-tune H=24 cải thiện tốt trên PatchTST (12/12 trạm, +0.80%) và Informer (9/12 trạm)."
                ),
                "Hạn chế Cần Khắc phục": (
                    "ResidualAnchorWrapper gây xung đột biên với RevIN làm dự báo SOTA bị phẳng/tụt đỉnh "
                    "ở H=48/96/192; PatchTST dung lượng nhỏ chưa khai thác tốt biến ngoại sinh."
                ),
            },
            {
                "Thế hệ": "2. Trí (Peak Capture)",
                "Tác giả": GEN2_TRI.author,
                "Nhánh / Commit": f"{GEN2_TRI.branch_name} ({GEN2_TRI.commit_hint})",
                "Can thiệp Kỹ thuật Cốt lõi": (
                    "Loại bỏ ResidualAnchorWrapper; nâng cấp PatchTST (762K–1.38M params với ExogenousPatchFusion) "
                    "& Informer; thêm PeakShapeLoss (peak_alpha=0.15, slope=0.05) + balanced_dev; stride=4."
                ),
                "Kết quả Chính": (
                    "PatchTST H=24 giảm MSE 0.9758 → 0.8471 (-13.2%) & MAE tốt nhất (0.5865), PeakCap=0.7401; "
                    "H=192 giảm mạnh 2.1618 → 1.4611 (-32.4%); DLinear H=24 đạt 0.8209."
                ),
                "Hạn chế Cần Khắc phục": (
                    "Informer H=48 bất ổn định đa seed (MSE=1.4403 ± 0.253), LSTM H=24 vọt MSE=1.2226; "
                    "Fine-tune H=24 còn cứng nhắc với PeakShapeLoss/stride khiến 0/12–2/12 trạm cải thiện."
                ),
            },
            {
                "Thế hệ": "3. Vỹ (Chốt cuối)",
                "Tác giả": GEN3_VY.author,
                "Nhánh / Commit": f"{GEN3_VY.branch_name} ({GEN3_VY.commit_hint})",
                "Can thiệp Kỹ thuật Cốt lõi": (
                    "Ổn định hóa Informer (lr=1e-4) & LSTM (lr=1.5e-4, dropout=0.35); tối ưu Fine-tune "
                    "(MSELoss + stride=2 + bs=64) & benchmark 4 chiến lược Cách B (head_only, discriminative_lr, "
                    "gradual_unfreeze, lora_l2sp); mở rộng FT đa chân trời H=24/48/96/192; tích hợp DagsHub/DVC/MLflow."
                ),
                "Kết quả Chính": (
                    "DLinear H=24 lập đỉnh MSE=0.8127; PatchTST H=24 MSE=0.8371 (seed2026: 0.7749) & MAE/PeakCap top 1; "
                    "Informer H=48 giảm 1.4403 → 1.1843 (-17.8%, std giảm 6.2x); FT H=48 Informer thắng 12/12 (+5.14%), "
                    "H=192 DLinear thắng 12/12 & Informer 11/12."
                ),
                "Hạn chế Cần Khắc phục": (
                    "Đã khóa 5/5 Champion lên DagsHub Registry & đồng bộ XAI toàn diện cho toàn bộ mô hình."
                ),
            },
        ]
        return pd.DataFrame(rows)

    def get_pretrain_evolution_df(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Tổng hợp bảng Pre-train đa chân trời (`H=24/48/96/192`) của cả 3 thế hệ.

        Trả về:
            Tuple `(long_df, comparison_wide_df)`.
        """
        rel_path = "outputs/ablation/ablation2_multi_horizon_H24_48_96_192.csv"
        frames: List[pd.DataFrame] = []
        for spec in GENERATION_SPECS:
            df = self._read_csv_from_git_or_local(spec.git_ref, rel_path)
            if df is None:
                fb_rows = [r for r in _FALLBACK_ABLATION2_ROWS if r["gen_id"] == spec.gen_id]
                if fb_rows:
                    df = pd.DataFrame(fb_rows)
            if df is None:
                continue
            work = df.copy()
            work["gen_id"] = spec.gen_id
            work["gen_order"] = spec.order
            work["gen_label"] = spec.display_name
            work["author"] = spec.author
            work["model"] = work["model"].astype(str).str.strip().str.lower()
            work["horizon"] = work["horizon"].astype(int)
            for opt_col in ("peak_capture_ratio_mean", "spike_mae_ugm3_mean", "range_ratio_mean"):
                if opt_col not in work.columns:
                    work[opt_col] = float("nan")
            frames.append(work)

        long_df = pd.concat(frames, ignore_index=True)

        # Tạo bảng đối chiếu ngang trực tiếp Toàn → Trí → Vỹ
        wide_rows: List[Dict[str, Any]] = []
        for horizon in (24, 48, 96, 192):
            for model in ("lstm", "dlinear", "informer", "patchtst"):
                sub = long_df[(long_df["horizon"] == horizon) & (long_df["model"] == model)]
                g1 = sub[sub["gen_id"] == "gen1_toan"]
                g2 = sub[sub["gen_id"] == "gen2_tri"]
                g3 = sub[sub["gen_id"] == "gen3_vy"]

                m1 = float(g1["mse_mean"].iloc[0]) if not g1.empty else float("nan")
                m2 = float(g2["mse_mean"].iloc[0]) if not g2.empty else float("nan")
                m3 = float(g3["mse_mean"].iloc[0]) if not g3.empty else float("nan")

                d21 = ((m2 - m1) / m1 * 100.0) if pd.notna(m1) and pd.notna(m2) else float("nan")
                d32 = ((m3 - m2) / m2 * 100.0) if pd.notna(m2) and pd.notna(m3) else float("nan")
                d31 = ((m3 - m1) / m1 * 100.0) if pd.notna(m1) and pd.notna(m3) else float("nan")

                wide_rows.append(
                    {
                        "Horizon": horizon,
                        "Model": model.upper(),
                        "G1_Toan_MSE": round(m1, 4) if pd.notna(m1) else None,
                        "G2_Tri_MSE": round(m2, 4) if pd.notna(m2) else None,
                        "G3_Vy_MSE": round(m3, 4) if pd.notna(m3) else None,
                        "G2_vs_G1_%": round(d21, 2) if pd.notna(d21) else None,
                        "G3_vs_G2_%": round(d32, 2) if pd.notna(d32) else None,
                        "G3_vs_G1_%": round(d31, 2) if pd.notna(d31) else None,
                        "G1_MAE": round(float(g1["mae_mean"].iloc[0]), 4) if not g1.empty else None,
                        "G2_MAE": round(float(g2["mae_mean"].iloc[0]), 4) if not g2.empty else None,
                        "G3_MAE": round(float(g3["mae_mean"].iloc[0]), 4) if not g3.empty else None,
                        "G2_PeakCap": round(float(g2["peak_capture_ratio_mean"].iloc[0]), 4)
                        if not g2.empty and pd.notna(g2["peak_capture_ratio_mean"].iloc[0])
                        else None,
                        "G3_PeakCap": round(float(g3["peak_capture_ratio_mean"].iloc[0]), 4)
                        if not g3.empty and pd.notna(g3["peak_capture_ratio_mean"].iloc[0])
                        else None,
                    }
                )
        wide_df = pd.DataFrame(wide_rows)
        return long_df, wide_df

    def get_ablation1_evolution_df(self) -> pd.DataFrame:
        """Đối chiếu Ablation 1 (Multivariate vs Univariate, H=24) qua 3 thế hệ."""
        rel_path = "outputs/ablation/ablation1_multivariate_vs_univariate_H24.csv"
        rows: List[Dict[str, Any]] = []
        for spec in GENERATION_SPECS:
            df = self._read_csv_from_git_or_local(spec.git_ref, rel_path)
            if df is None:
                continue
            for _, r in df.iterrows():
                rows.append(
                    {
                        "Thế hệ": spec.display_name,
                        "Gen_Order": spec.order,
                        "Model": str(r["model"]).strip().upper(),
                        "Univariate_MSE": str(r["univariate_mse"]),
                        "Multivariate_MSE": str(r["multivariate_mse"]),
                        "MSE_Reduction_%": float(r["mse_reduction_pct"]),
                        "MAE_Reduction_%": float(r["mae_reduction_pct"]),
                    }
                )
        return pd.DataFrame(rows)

    def get_ablation3_evolution_df(self) -> pd.DataFrame:
        """Đối chiếu Ablation 3 (Informer ProbSparse vs Full Attention, H=96 & H=192) qua 3 thế hệ."""
        rel_path = "outputs/ablation/ablation3_informer_probsparse_vs_full.csv"
        rows: List[Dict[str, Any]] = []
        for spec in GENERATION_SPECS:
            df = self._read_csv_from_git_or_local(spec.git_ref, rel_path)
            if df is None:
                continue
            for _, r in df.iterrows():
                rows.append(
                    {
                        "Thế hệ": spec.display_name,
                        "Gen_Order": spec.order,
                        "Horizon": int(r["horizon"]),
                        "ProbSparse_MSE": str(r["probsparse_mse"]),
                        "FullAttn_MSE": str(r["full_attn_mse"]),
                        "RMSE_Reduction_%": float(r["rmse_reduction_pct"]),
                        "Speedup": str(r["speedup_ratio"]),
                        "VRAM_Saved_%": float(r["vram_saved_pct"]),
                    }
                )
        return pd.DataFrame(rows)

    def get_finetune_evolution_dfs(
        self,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Trả về 3 bảng tiến hóa Fine-tuning: H=24 qua 3 đời, H=24..192 của Đời 3, và Cách B 4 chiến lược."""
        ft_h24_frames: List[pd.DataFrame] = []
        for spec in GENERATION_SPECS:
            df = self._read_csv_from_git_or_local(
                spec.git_ref, "outputs/reports/before_vs_after_by_model_multivariate_H24.csv"
            )
            if df is None:
                continue
            for _, r in df.iterrows():
                ft_h24_frames.append(
                    {
                        "Thế hệ": spec.display_name,
                        "Gen_Order": spec.order,
                        "Model": str(r["model"]).strip().upper(),
                        "Strategy": str(r.get("dominant_strategy", "head_only")),
                        "Before_MSE": round(float(r["mean_before_mse"]), 4),
                        "After_MSE": round(float(r["mean_after_mse"]), 4),
                        "Avg_MSE_Gain_%": round(float(r["avg_mse_gain_pct"]), 3),
                        "Avg_MAE_Gain_%": round(float(r["avg_mae_gain_pct"]), 3),
                        "Stations_Improved": str(r["stations_improved"]),
                    }
                )
        ft_h24_df = pd.DataFrame(ft_h24_frames)

        # Đa chân trời của Đời 3 Vỹ
        multi_h_frames: List[pd.DataFrame] = []
        for h in (24, 48, 96, 192):
            df_h = self._read_csv_from_git_or_local(
                None, f"outputs/reports/before_vs_after_by_model_multivariate_H{h}.csv"
            )
            if df_h is None:
                continue
            for _, r in df_h.iterrows():
                multi_h_frames.append(
                    {
                        "Horizon": h,
                        "Model": str(r["model"]).strip().upper(),
                        "Strategy": str(r.get("dominant_strategy", r.get("strategy_mode", "gradual_unfreeze"))),
                        "Before_MSE": round(float(r["mean_before_mse"]), 4),
                        "After_MSE": round(float(r["mean_after_mse"]), 4),
                        "Avg_MSE_Gain_%": round(float(r["avg_mse_gain_pct"]), 3),
                        "Avg_MAE_Gain_%": round(float(r["avg_mae_gain_pct"]), 3),
                        "Stations_Improved": str(r["stations_improved"]),
                    }
                )
        ft_multi_h_df = pd.DataFrame(multi_h_frames)

        # Benchmark 4 chiến lược Cách B (chỉ Đời 3 Vỹ)
        bench_df = self._read_csv_from_git_or_local(
            None, "outputs/reports/finetune_strategy_benchmark_summary_multivariate_H24.csv"
        )
        if bench_df is None:
            bench_df = pd.DataFrame()
        return ft_h24_df, ft_multi_h_df, bench_df

    def load_historical_model_bundle(
        self,
        spec: GenerationSpec,
        model_name: str,
        mode: str = "multivariate",
        horizon: int = 24,
        device: str = "cpu",
    ) -> ModelBundle:
        """Nạp checkpoint lịch sử của Đời 1 hoặc Đời 2 trực tiếp từ Git (không làm bẩn cây thư mục)."""
        if spec.git_ref is None:
            return self.resolver.load_model_bundle(
                model_name=model_name,
                mode=mode,  # type: ignore[arg-type]
                horizon=horizon,
                device=device,
                require_scaler=True,
            )

        rel_ckpt = f"outputs/checkpoints/global/{model_name}_{mode}_H{horizon}_pretrained.pt"
        git_obj = f"{spec.git_ref}:{self._rel_path_from_repo(rel_ckpt)}"
        raw_bytes = subprocess.check_output(
            ["git", "show", git_obj],
            cwd=self.repo_root,
            stderr=subprocess.PIPE,
        )

        scaler_path = self.resolver._resolve_scaler_path(mode)
        torch_device = torch.device(device)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = Path(tmp.name)

            model, meta, _, _, _, in_features, feature_cols = (
                self.resolver._instantiate_model_from_checkpoint(
                    ckpt_path=tmp_path,
                    torch_device=torch_device,
                    default_model_name=model_name,
                    default_mode=mode,
                    default_horizon=horizon,
                )
            )
            scaler = (
                self.resolver._load_and_validate_scaler(scaler_path, expected_features=in_features)
                if scaler_path.exists()
                else None
            )
            return ModelBundle(
                model=model,
                scaler=scaler,
                feature_cols=feature_cols,
                metadata={**meta, "generation": spec.gen_id, "git_ref": spec.git_ref},
                checkpoint_path=Path(git_obj),
                scaler_path=scaler_path if scaler_path.exists() else None,
                source="local",
            )
        finally:
            if tmp_path is not None and tmp_path.exists():
                os.unlink(tmp_path)

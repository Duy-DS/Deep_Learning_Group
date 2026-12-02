"""
Script gộp toàn bộ các tệp CSV trong thư mục `outputs/reports` (bao gồm cả thư mục con)
thành một tệp CSV tổng hợp duy nhất.

Tính năng:
- Tự động quét đệ quy mọi tệp `.csv` trong `outputs/reports`, tự loại trừ tệp đầu ra
  để tránh gộp trùng lặp nếu chạy nhiều lần.
- Tự động bổ sung cột truy xuất nguồn gốc (`source_file`, `source_relpath`) và suy luận
  metadata từ tên tệp (ví dụ `mode`, `horizon`, `report_type`) nếu tệp gốc chưa có.
- Hỗ trợ gộp các tệp CSV có cấu trúc cột khác nhau (`outer join` theo tên cột) hoặc
  lọc theo từ khóa tên tệp (`--pattern`).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def _infer_metadata_from_filename(filename: str) -> Dict[str, Optional[str]]:
    """Trích xuất nhanh loại báo cáo, chế độ và tầm dự báo từ tên tệp CSV."""
    stem = Path(filename).stem.lower()

    mode: Optional[str] = None
    if "univariate" in stem:
        mode = "univariate"
    elif "multivariate" in stem:
        mode = "multivariate"

    horizon_match = re.search(r"(?:^|[_-])h(\d+)(?:$|[_-])", stem)
    horizon: Optional[str] = horizon_match.group(1) if horizon_match else None

    if "before_vs_after" in stem:
        report_type = "finetune_before_vs_after"
    elif "global_pretrain" in stem or "pretrain" in stem:
        report_type = "global_pretrain"
    elif "ablation" in stem:
        report_type = "ablation"
    else:
        report_type = "general_report"

    return {
        "inferred_report_type": report_type,
        "inferred_mode": mode,
        "inferred_horizon": horizon,
    }


def merge_report_csvs(
    reports_dir: Path = Path("outputs/reports"),
    output_path: Path = Path("outputs/reports/merged_all_reports.csv"),
    pattern: str = "*.csv",
    recursive: bool = True,
    add_source_meta: bool = True,
    drop_duplicates: bool = False,
) -> Path:
    """
    Đọc và hợp nhất toàn bộ tệp CSV trong `reports_dir` thành `output_path`.

    Tham số:
        reports_dir (Path): Thư mục chứa các báo cáo CSV cần gộp.
        output_path (Path): Đường dẫn tệp CSV tổng hợp đầu ra.
        pattern (str): Mẫu glob lọc tên tệp (mặc định `'*.csv'`).
        recursive (bool): Quét cả thư mục con nếu True.
        add_source_meta (bool): Thêm cột `source_file`, `source_relpath` và metadata suy luận.
        drop_duplicates (bool): Loại bỏ các dòng trùng lặp hoàn toàn sau khi gộp.

    Trả về:
        Path: Đường dẫn tệp CSV đã xuất.
    """
    base_dir = Path(reports_dir)
    if not base_dir.exists():
        raise FileNotFoundError(f"Thư mục báo cáo không tồn tại: {base_dir}")

    out_resolved = Path(output_path).resolve()
    iterator = base_dir.rglob(pattern) if recursive else base_dir.glob(pattern)
    csv_files: List[Path] = sorted(
        p for p in iterator if p.is_file() and p.resolve() != out_resolved
    )

    if not csv_files:
        raise FileNotFoundError(
            f"Không tìm thấy tệp CSV nào khớp mẫu '{pattern}' trong '{base_dir}'."
        )

    frames: List[pd.DataFrame] = []
    skipped: List[str] = []

    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            skipped.append(f"{csv_path.name} (tệp rỗng)")
            continue
        except Exception as exc:
            skipped.append(f"{csv_path.name} ({exc})")
            continue

        if df.empty:
            skipped.append(f"{csv_path.name} (0 dòng)")
            continue

        if add_source_meta:
            rel_path = csv_path.relative_to(base_dir).as_posix()
            meta = _infer_metadata_from_filename(csv_path.name)

            meta_cols: Dict[str, object] = {
                "source_file": csv_path.name,
                "source_relpath": rel_path,
            }
            for col_name, col_val in meta.items():
                if col_name not in df.columns:
                    meta_cols[col_name] = col_val

            meta_df = pd.DataFrame(
                {k: [v] * len(df) for k, v in meta_cols.items()},
                index=df.index,
            )
            df = pd.concat([meta_df, df], axis=1)

        frames.append(df)
        print(f"[ĐÃ ĐỌC] {csv_path} -> {len(df)} dòng, {len(df.columns)} cột")

    if not frames:
        raise ValueError(f"Tất cả tệp CSV tìm thấy đều rỗng hoặc lỗi: {skipped}")

    merged_df = pd.concat(frames, axis=0, ignore_index=True, sort=False)

    if drop_duplicates:
        before_len = len(merged_df)
        check_cols = [
            c for c in merged_df.columns if c not in {"source_file", "source_relpath"}
        ]
        merged_df = merged_df.drop_duplicates(subset=check_cols).reset_index(drop=True)
        removed = before_len - len(merged_df)
        if removed > 0:
            print(f"[LỌC TRÙNG] Đã loại bỏ {removed} dòng trùng lặp.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print(f"[HOÀN TẤT] Đã gộp {len(frames)}/{len(csv_files)} tệp CSV -> {out_path}")
    print(f"Tổng kích thước bảng: {len(merged_df)} dòng × {len(merged_df.columns)} cột")
    if skipped:
        print(f"Bỏ qua {len(skipped)} tệp: {', '.join(skipped)}")
    print("=" * 72)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kết hợp toàn bộ tệp CSV trong `outputs/reports` thành 1 tệp CSV duy nhất."
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("outputs/reports"),
        help="Thư mục nguồn chứa các tệp CSV (mặc định: outputs/reports).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reports/merged_all_reports.csv"),
        help="Đường dẫn tệp CSV tổng hợp đầu ra (mặc định: outputs/reports/merged_all_reports.csv).",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.csv",
        help="Mẫu lọc tệp CSV (ví dụ: '*H24*.csv' hoặc 'before_vs_after*.csv').",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Chỉ quét ở cấp thư mục gốc của `--reports-dir`, không vào thư mục con.",
    )
    parser.add_argument(
        "--no-source-meta",
        action="store_true",
        help="Không chèn thêm các cột `source_file`, `source_relpath` và metadata suy luận.",
    )
    parser.add_argument(
        "--drop-duplicates",
        action="store_true",
        help="Loại bỏ các dòng trùng lặp hoàn toàn sau khi gộp.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    merge_report_csvs(
        reports_dir=args.reports_dir,
        output_path=args.output,
        pattern=args.pattern,
        recursive=not args.no_recursive,
        add_source_meta=not args.no_source_meta,
        drop_duplicates=args.drop_duplicates,
    )

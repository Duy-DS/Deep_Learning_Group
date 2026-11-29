# Biên bản Sửa lỗi & Khôi phục: `exp_backup.py` xuất `0 MLflow runs`, `RuntimeWarning` & Tái tạo từ Gói Backup `.zip` (`BPM25_T0305_BACKUP_RECOVERY`)

- **Ngày thực hiện:** 2026-11-29
- **Người thực hiện:** Đinh Thái Toàn
- **Nhánh Git:** `fix/BPM25_T0305_wp03-training-audit`
- **Tệp liên quan:** `src/utils/__init__.py`, `src/utils/exp_backup.py`, `scripts/restore_backup.py`, `README.md`

---

## 1. Triệu chứng lỗi & Nguyên nhân gốc rễ (Root Cause)
1. **Xuất `0 MLflow runs` trong `outputs/dl_pm25_bj_backup_261128_1537.zip`:**
   - Khi kiểm tra bên trong gói nén `outputs/dl_pm25_bj_backup_261128_1537.zip` (637 tệp, 849.90 MB giải nén), thư mục `mlruns/` chỉ có `mlruns/.gitkeep` (`0` runs gốc do phiên chạy trước đó không ghi về `mlruns/` tại thư mục hiện hành), trong khi toàn bộ **259 log CSV**, **28 tệp báo cáo**, **6 tệp Ablation** và **283 checkpoint** đều nằm đầy đủ trong `outputs/`.
   - Đồng thời, `MLflowLogExporter` cũ mặc định cứng `Path("mlruns")` mà không tự động dò `MLFLOW_TRACKING_URI` (với tiền tố `file://`, `file:///`, `sqlite:///`) hoặc các thư mục dự phòng phổ biến (local, Colab, Kaggle, thư mục giải nén).
2. **Cảnh báo `RuntimeWarning`:**
   - `src/utils/__init__.py` import sẵn `src.utils.exp_backup` ở top-level, gây cảnh báo `RuntimeWarning: 'src.utils.exp_backup' found in sys.modules after import of package 'src.utils'` khi chạy `python -m src.utils.exp_backup`.

## 2. Giải pháp đã triển khai
1. **Nâng cấp `src/utils/exp_backup.py` & `src/utils/__init__.py`:**
   - Chuyển `src/utils/__init__.py` sang nạp trễ theo PEP 562 (`__getattr__`), loại bỏ hoàn toàn `RuntimeWarning`.
   - Nâng cấp `MLflowLogExporter._resolve_mlruns_dir()` tự động dò `MLFLOW_TRACKING_URI` (chuẩn hóa `file://`, `file:///`, `sqlite:///`), `./mlruns`, `course_project/mlruns`, `/kaggle/working/course_project/mlruns`, `/kaggle/working/mlruns`, `outputs/extracted_backup_*/mlruns`, và hỗ trợ đọc cả file-store lẫn SQLite `mlflow.db`.
2. **Xây dựng `scripts/restore_backup.py` (OOP + Docstring Tiếng Việt):**
   - `BackupInspector`: kiểm tra toàn vẹn ZIP (`testzip()`), thống kê số tệp & dung lượng theo từng nhóm.
   - `BackupExtractor`: giải nén an toàn (chống Zip Slip) vào `outputs/extracted_backup_<tag>/` và hỗ trợ `--merge-to-outputs`.
   - `MLflowRecoveryExporter`: ưu tiên đọc `mlruns/` giải nén; nếu `mlruns/` rỗng, tự động tổng hợp từ `outputs/reports/global_pretrain_runs_*.csv` và `before_vs_after_by_station_*.csv` thành `outputs/mlflow_runs_export.csv` chuẩn cột `Raw_MLflow_Logs`.

## 3. Bằng chứng kiểm thử & Khôi phục thực tế
Lệnh chạy:
- `python -m py_compile src/utils/__init__.py src/utils/exp_backup.py scripts/restore_backup.py` -> Exit code `0`
- `python -m src.utils.exp_backup --help` -> Exit code `0`, không còn `RuntimeWarning`
- `python scripts/restore_backup.py --zip-path outputs/dl_pm25_bj_backup_261128_1537.zip`:

```text
========================================================================
[INSPECT] Gói nén: outputs\dl_pm25_bj_backup_261128_1537.zip
[INSPECT] Tổng số tệp: 637 | Dung lượng giải nén: 849.90 MB
[INSPECT] Phân nhóm: {'mlruns': 1, 'outputs/logs': 259, 'outputs/ablation': 6, 'outputs/reports': 28, 'outputs/checkpoints': 283, 'docs': 59, 'other': 1}
[INSPECT] Có MLflow runs gốc: False | Có CSV báo cáo: True
========================================================================
[EXTRACTED] Đã giải nén an toàn tại: F:\Study Materials\specialized_subject\Deep Learning\Deep_Learning_Group\course_project\outputs\extracted_backup_261128_1537
[RECOVERED] Nguồn: CSV báo cáo (outputs/reports & logs) -> 258 runs đã ghi ra: outputs\mlflow_runs_export.csv
[SUMMARY] Mô hình: ['dlinear', 'informer', 'informer_full', 'lstm', 'patchtst'] | Khung dự báo H: ['192', '24', '48', '96']
[AUTO-DISCOVERY TEST] mlruns_dir= F:\Study Materials\specialized_subject\Deep Learning\Deep_Learning_Group\course_project\mlruns_test runs= 29 cols[:6]= ['Start Time', 'Duration', 'Run ID', 'Name', 'Source Name', 'Status']
```


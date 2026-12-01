# Báo cáo giả lập Kaggle Smoke Test trên CPU local

- **Task ID:** `BPM25_T0602_KAGGLE_SMOKE_LOCAL`
- **Người thực hiện:** Đinh Thái Toàn
- **Nhánh:** `feat/BPM25_T0602_dagshub-kaggle-integration`
- **Ngày/giờ:** 2026-12-01 20:18; bổ sung xác minh đến 20:21
- **Commit/push:** Không commit, không push.
- **Python / môi trường:** Python 3.11.1; PyTorch 2.5.1+cpu; CUDA unavailable; MLflow 2.18.0; SQLAlchemy 2.0.58.

## Phạm vi và điều kiện an toàn

- Đọc và ánh xạ code cells trong `notebooks/kaggle/smoke_test_kaggle.ipynb`; bỏ qua clone/cài đặt gói, không chạy `git clone`, `git pull`, checkout/reset hay `pip install`.
- `data/raw/` là READ-ONLY theo `AGENTS.md`. Trước chạy có đủ 12 `PRSA_Data_*.csv`, mỗi file 35.064 dòng. Thay vì gọi downloader có thể ghi vào raw, ghi nhận nhánh skip hợp lệ sau khi xác minh 12 file. Timestamp raw mới nhất trước/sau là `2026-11-30 15:06:35`; không sửa/tải lại.
- Các thư mục `data/preprocess_test/`, `outputs_test/`, `mlruns_test/`, `backups_test/` đã tồn tại trước lượt chạy. Giữ nguyên; pipeline smoke được phép ghi/cập nhật tại đúng các vị trí này theo cấu hình smoke.
- Kaggle Secrets, DagsHub token và Google Drive credentials không có trong môi trường local. Không cài gói mới; Drive upload được thử ở chế độ backup và bỏ qua khi thiếu dependency/credentials.

## Log chạy thực tế theo bước

| Bước | Thực thi | Thời gian | Kết quả |
|---|---|---:|---|
| Cấu hình/secrets offline | `MLOpsConfig.load_kaggle_secrets()`; cấu hình tracker với thiếu credential và URI tạm SQLite | 5.108 giây | PASS; `kaggle_secrets` không cài, tracker local `sqlite:///`, remote=False. |
| Dữ liệu thô | Kiểm tra 12 CSV hiện hữu thay vì ghi vào READ-ONLY `data/raw/` | 0.000 giây | PASS/skip có chủ đích; raw không đổi. |
| Preprocess | `python -m src.data_pipeline.preprocess --config configs/smoke_test.yaml` | 8.883 giây | Exit 0; log: preprocessing causal đạt, D=31, bốn split + scaler được lưu. |
| Training | `python training_loop.py --config configs/smoke_test.yaml` | 23.205 giây | Exit 0; log xác nhận CPU, multivariate D=31, H=24, `loss=peak_shape`, balanced_dev, seed 42. |
| Fine-tune | `python fine_tune.py --config configs/smoke_test.yaml` | 23.483 giây | Exit 0; fine-tune PatchTST trên 2 trạm, xuất bảng trước/sau. |
| Ablation | `python run_ablation.py --config configs/smoke_test.yaml` | 36.367 giây | Exit 0; log hiển thị `loss=peak_shape`; Ablation 1 được lưu. |
| Export/backup local lượt pipeline | `python -m src.utils.exp_backup --mlruns-dir mlruns_test --output-dir outputs_test --backup-dir backups_test --prefix dl_pm25_bj_SMOKE_TEST --include-checkpoints` | 12.979 giây | Exit 0; export 67 MLflow runs, ZIP `dl_pm25_bj_SMOKE_TEST_261201_2011.zip`. Không bật upload Drive trong lượt runner đầu để tránh prompt/auth tương tác. |
| Safe-probe notebook cuối — lượt ban đầu | Thực thi cell cuối sau runner | 0.095 giây | Cell thoát êm, không upload/push; rà soát sau đó phát hiện `from_yaml_and_env()` mặc định đọc `.env`, trong đó `MLFLOW_TRACKING_URI=file:./mlruns`. Vì vậy probe thực tế dùng local FileStore (read-only), **không chứng minh remote DagsHub**. Đã phát sinh/cập nhật `course_project/mlruns/` (ignored); giữ nguyên, không xóa. |
| Safe-probe notebook cuối — sau gia cố | Yêu cầu token trực tiếp từ `kaggle_secrets.UserSecretsClient`; `env_path=None`; mô phỏng thiếu token và `ConnectionError` | mô phỏng | PASS cả hai nhánh: thiếu Kaggle token skip trước khi nạp config; lỗi mạng được bắt; không tạo/upload run và không push. |
| Export/backup có thử Drive upload | Backup CLI với `--upload-gdrive` | khoảng 12 giây | Exit 0; export 67 runs và đóng gói 1.672 files; `[WARN] Thiếu thư viện Google Drive API ... bỏ qua upload tự động.` Không có request Drive/network. ZIP `dl_pm25_bj_SMOKE_TEST_261201_2015.zip`. |
| Export/backup xác minh URI nguồn | Backup CLI, đặt `MLFLOW_TRACKING_URI` rõ ràng tới `course_project/mlruns_test`, không bật Drive upload | khoảng 12 giây | Exit 0; export 67 runs, ZIP `dl_pm25_bj_SMOKE_TEST_261201_2017.zip`; xác nhận nguồn là `mlruns_test`. |

**Tổng các bước chính trong runner:** 110.120 giây (gồm setup/offline check, preprocess, training, fine-tune, ablation, backup và probe; không tính lượt backup xác minh riêng).

## Sự cố môi trường và cách xử lý

1. **Lượt runner đầu:** các subprocess kế thừa Windows console CP1258 và gặp `UnicodeEncodeError` khi in tiếng Việt ở cuối preprocess/training/fine-tune/ablation/backup. Đây là lỗi encoding console; một phần bước compute/artifact đã chạy nhưng lượt đó không được tính là pass.
2. **Lượt chạy lại:** đặt `PYTHONIOENCODING=utf-8` và `PYTHONUTF8=1` cho runner/subprocess. Năm bước preprocess/training/fine-tune/ablation/backup đều exit 0. Dữ liệu/checkpoint được giữ; không xóa artifacts.
3. **Downloader:** không thực thi CLI vì quy tắc `data/raw/` READ-ONLY. Code downloader có nhánh skip khi đủ 12 file, và trạng thái đầu vào thỏa điều kiện này; việc skip được ghi nhận tường minh.
4. **Drive:** bước xác minh upload bỏ qua với exit 0 do thiếu `googleapiclient`/credentials, phù hợp chế độ local non-interactive; không cài dependency hoặc gọi auth prompt.

## Xác minh artifact

- `data/preprocess_test/`: 5 file, tổng 15.762.381 bytes, không có file 0 byte:
  - `train.csv`: 49.728 rows × 33 columns, 11.170.589 bytes.
  - `train_dev.csv`: 5.808 × 33, 1.305.627 bytes.
  - `dev.csv`: 5.904 × 33, 1.330.640 bytes.
  - `test.csv`: 8.688 × 33, 1.953.686 bytes.
  - `standard_scaler.pkl`: 1.839 bytes.
- `outputs_test/`: 57 file, tổng 79.849.292 bytes, không có file 0 byte; có checkpoint `.pt`, log, summary CSV, báo cáo fine-tune/ablation và `mlflow_runs_export.csv` (24.759 bytes, 67 runs).
- `mlruns_test/`: 1.533 file, tổng 54.374 bytes; 142 file được cập nhật trong lượt chạy này.
- `backups_test/`: ZIP mới `dl_pm25_bj_SMOKE_TEST_261201_2017.zip`, 87.791.353 bytes; `ZipFile.testzip()` trả `None`, 1.672 entries (trong đó 1.533 entries `mlruns/`), SHA-256 `781c8f1ac038f73b62d789e4156950de308130caf3e209d33586568ad2727e8e`.
- CSV export xác minh có 67 runs. ZIP cuối chứa thư mục `mlruns/` được đóng gói từ `mlruns_test/` nhờ tham số `--mlruns-dir mlruns_test`; root `course_project/mlruns/` do lần probe local ban đầu tạo/cập nhật không bị xóa và không được dùng làm nguồn trong lệnh backup xác minh.

## Git hygiene / trạng thái cuối

- `git ls-files '*.pt' '*.pth' '*.csv'`: **0 file**.
- `git diff --check`: exit 0.
- Branch: `feat/BPM25_T0602_dagshub-kaggle-integration`.
- `course_project/mlruns/` là side effect ignored của safe-probe ban đầu do `.env` local override URI; đã giữ nguyên, không xóa. Safe-probe cell notebook được sửa để không đọc `.env` khi quyết định remote eligibility.
- Không stage artifact, không commit/push. `.vscode/` vẫn untracked và được giữ nguyên.

## Bằng chứng log thô

Log stdout/stderr theo từng lệnh và JSON timings được lưu ngoài repository tại `%TEMP%/BPM25_T0602_KAGGLE_SMOKE_LOCAL/`; không thêm log/artifact thử nghiệm vào Git.
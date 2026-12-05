# [BUG-FIX] Dọn notebook, phục hồi backup và xác minh MLOps

## 1. Thông tin tổng quan

- **Mã sự cố:** `BUG_261202_2221`
- **Thời gian xử lý:** `2026-12-02 22:21`
- **Người thực hiện:** Đinh Thái Toàn
- **Gói công việc liên quan:** WP03, WP06
- **Task ID:** `BPM25_T0602`
- **Nhánh Git:** `feat/BPM25_T0602_dagshub-kaggle-integration_v2`
- **Mức độ:** High
- **Tệp liên quan:** bốn notebook Colab/Kaggle, `scripts/restore_backup.py`, `src/utils/exp_backup.py`, `src/xai/ig_explainer.py`, kiểm thử MLOps và cấu hình `.gitignore`.

## 2. Triệu chứng và nguyên nhân

- Các cell notebook còn sót cấu hình Google Drive/Secrets và có những khối `try` chưa kết thúc hoặc shell magic nằm trong nhánh Python, khiến Python AST không parse được.
- Cell backup bị cắt dang dở; một số nội dung Markdown/code cell bị mojibake.
- API backup cũ còn giữ tên/tham số Drive dù chức năng đã bị vô hiệu hóa. Các test tương ứng vẫn kỳ vọng upload Drive.
- Bộ kiểm thử XAI thất bại khi import `seaborn`, là thư viện không có trong môi trường dự án. Phần heatmap chỉ cần chức năng có sẵn trong Matplotlib.

## 3. Thay đổi thực hiện

- Loại bỏ các tham chiếu/khối Google Drive trong bốn notebook; phục hồi nạp Kaggle/Colab Secrets tùy chọn cho DagsHub và backup cục bộ.
- Chuyển lệnh clone/tải dữ liệu cần chạy có điều kiện sang `subprocess.run`, giữ notebook parse được bằng AST sau khi lọc magic `!`/`%`.
- Sửa nội dung tiêu đề/ghi chú trong các cell liên quan; các cell huấn luyện không liên quan được giữ nguyên.
- Gỡ API upload Drive, tham số folder Drive và cờ `--upload-gdrive` khỏi mô-đun backup. Thay các kiểm thử upload Drive bằng kiểm thử ZIP/CSV cục bộ.
- Thay `seaborn.heatmap` bằng `matplotlib.axes.Axes.imshow` cùng colorbar để không phụ thuộc thư viện chưa được khai báo.
- Giữ các thay đổi đã có trước khi tiếp quản; không dùng `git checkout` hoặc `git restore` trên notebook.

## 4. Bằng chứng notebook

Lệnh tương đương đã chạy trên đủ bốn notebook:

```text
json.load() -> duyệt mọi cell -> ast.parse() code cells sau khi lọc dòng !/%
regex (gdrive|ARCHIVE_ON_DRIVE|drive_raw_dir|upload-gdrive), IGNORECASE
```

```text
notebooks=4
AST_ERRORS=[]
FORBIDDEN_REGEX_MATCHES=[]
```

## 5. Bằng chứng phục hồi backup và metrics

Lệnh đã chạy:

```text
python scripts/restore_backup.py --zip-path outputs/dl_pm25_bj_backup_261201_1806.zip
```

```text
[INSPECT] Tổng số tệp: 650 | Dung lượng giải nén: 851.05 MB
[INSPECT] Có MLflow runs gốc: False | Có CSV báo cáo: True
[RECOVERED] 286 runs đã ghi ra outputs/mlflow_runs_export_261202_2206.csv
[VERIFIED] Dòng dữ liệu phục hồi: 286
```

CSV có **31 cột**: `Start Time`, `Duration`, `Run ID`, `Name`, `Source Name`, `Status`, `params.horizon`, `params.in_features`, `params.mode`, `params.model`, `params.seed`, `params.stage`, `params.station`, `metrics.best_val_score`, `metrics.dev_mse`, `metrics.test_mae`, `metrics.test_mse`, `metrics.test_rmse`, `metrics.train_dev_mse`, `metrics.train_mse`, `metrics.pre_test_mse`, `metrics.pre_test_mae`, `metrics.delta_test_mse`, `metrics.spike_mae_ugm3`, `metrics.peak_capture_ratio`, `tags.horizon`, `tags.mlflow.source.name`, `tags.model`, `tags.recovery_source`, `tags.seed`, `params.ablation_comparison`.

| Giai đoạn | Số run |
|---|---:|
| `pretrain` | 66 |
| `finetune` | 192 |
| `ablation` | 28 |
| **Tổng** | **286** |

| Model | Số run |
|---|---:|
| `LSTM` | 69 |
| `DLinear` | 69 |
| `Informer` | 71 |
| `PatchTST` | 69 |
| `informer_full` (biến thể ablation) | 8 |

Bảng pre-train/fine-tune test MSE/MAE theo từng model và horizon được in trực tiếp bởi lệnh restore. Ví dụ, tại H=24: PatchTST MSE `0.807005 → 0.775753`, DLinear `0.830698 → 0.809992`, Informer `0.984206 → 0.846196`, LSTM `1.097941 → 1.177572` (pre-train → fine-tune). Các con số là trung bình các run/station hiện có trong CSV; một số horizon có số seed pre-train khác nhau.

## 6. Bằng chứng kiểm thử

```text
python -m py_compile scripts/restore_backup.py src/utils/exp_backup.py src/mlops/config.py src/mlops/sync_experiments.py src/mlops/tracker.py src/xai/ig_explainer.py tests/test_mlops.py
py_compile PASS

python -m pytest -q tests/test_wp03_sota_fixes.py tests/test_mlops.py tests/test_xai_mlops.py tests/test_restore_backup.py
83 passed, 55 warnings in 56.04s
```

Smoke test độc lập trong thư mục tạm:

```text
PeakShapeLoss=0.06733333; gradient_finite=True
MLflow runs=1; CSV exporter completed; exit=0
```

## 7. Git hygiene và trạng thái bàn giao

- `.gitignore` chặn `outputs/*`, `*.pt`, `*.pth`, `*.csv`, `*.zip`, `mlruns/*` và giữ ngoại lệ `!outputs/.gitkeep`.
- `git ls-files '*.pt' '*.pth' '*.csv' '*.zip'`: **0 tệp**.
- `git diff --check`: sạch.
- Nhánh hiện tại là `feat/BPM25_T0602_dagshub-kaggle-integration_v2`; nhánh chưa có upstream.
- Không commit/push trong phiên này vì nhiều tệp đã có thay đổi chưa commit từ trước khi tiếp quản và chưa thể phân định chắc chắn phạm vi sở hữu. Cần rà/stage theo lựa chọn của chủ dự án trước khi tạo commit; không tự đưa toàn bộ working tree vào commit.
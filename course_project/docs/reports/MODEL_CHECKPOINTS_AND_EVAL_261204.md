# GIẢI THÍCH CƠ CHẾ LƯU TRỮ MODEL / CHECKPOINT & KẾT QUẢ ĐÁNH GIÁ QUỸ ĐẠO `6h / 12h / 24h` + CONFUSION MATRIX

- **Mã đề tài:** `DL-PM25-BJ` (`beijing-pm25-deeplearning`)
- **Nhánh Git:** `feat/BPM25_T0304_finetune-4-strategies-benchmark`
- **Ngày lập:** 2026-12-04 (UTC+7)
- **Phiên bản mô hình:** v3 (Chốt chính thức — `RUN_OWNER=v3`)
- **Kho lưu trữ MLOps (DagsHub):** https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning

---

## 1. Giải thích Vị trí Lưu trữ Model & Checkpoint trên Nhánh Này

Nếu kiểm tra trên GitHub/DagsHub Git sẽ **không thấy tệp `.pt` hay `.joblib` trực tiếp**, vì hệ thống tách riêng **Mã nguồn (Git)** và **Trọng số/Dữ liệu nặng (DVC S3 + MLflow Registry)** theo đúng quy định chống rác repo trong `AGENTS.md`:

| Nơi kiểm tra | Số lượng tệp trọng số | Chi tiết thực tế |
|---|---:|---|
| **Git (GitHub / DagsHub Git)** | **`0` tệp `.pt` / `.pth` / `.joblib`** | Toàn bộ `*.pt`, `*.pth`, `*.csv`, `*.pkl`, `checkpoints/`, `backup/` bị chặn bởi `course_project/.gitignore`. Git chỉ lưu công thức pipeline và mã hash kiểm định trong `dvc.yaml` (`8` stages), `dvc.lock` (`94` tham chiếu `.pt`), và `data/raw.dvc`. |
| **Máy cục bộ (`outputs/checkpoints/`)** | **`280` tệp `.pt` + `2` scaler `.joblib`** | - `outputs/checkpoints/global/`: **`88` tệp `.pt`** (4 mô hình × 4 mốc `H ∈ {24, 48, 96, 192}` đa biến, `H=24` đơn biến, `informer_full` `H={96, 192}`) + **`2` tệp `.joblib`** (`scaler_12stations_multivariate.joblib`, `scaler_12stations_univariate.joblib`).<br>- `outputs/checkpoints/stations/`: **`192` tệp `.pt`** (`12 trạm × 4 mô hình × 4 mốc H`). |
| **DVC S3 Storage trên DagsHub** | **Đồng bộ hoàn chỉnh (`in sync`)** | Đã đẩy lên `s3://dvc` (`endpointurl = https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning.s3`), khớp 100% với `dvc.lock`. |

---

## 2. Hướng dẫn Đồng đội Tải Trọng số & Nạp Mô hình Đúng Chuẩn (3 Bước)

### Bước 1 — Checkout đúng nhánh Git
```bash
git fetch --all --prune
git checkout feat/BPM25_T0304_finetune-4-strategies-benchmark
cd course_project
```

### Bước 2 — Khai báo bí mật DagsHub cục bộ (không bao giờ commit `.env` hay `.dvc/config.local`)
Tạo `.env` từ `.env.example` (hoặc cấu hình remote DVC cục bộ):
```bash
dvc remote modify --local dagshub access_key_id <DAGSHUB_USERNAME>
dvc remote modify --local dagshub secret_access_key <DAGSHUB_USER_TOKEN>
```

### Bước 3 — Kéo toàn bộ 280 checkpoint & scaler về máy
```bash
dvc pull
```
Hoặc để mã nguồn tự động nạp theo thứ tự **Cục bộ → DVC (`dvc pull`) → MLflow Registry** và truyền đầy đủ `model_kwargs` / wrappers (`strict=True`), sử dụng trực tiếp `ArtifactResolver` trong `src/mlops/artifact_resolver.py`:
```python
from src.mlops.artifact_resolver import ArtifactResolver

resolver = ArtifactResolver(project_root=".", output_dir="outputs")
bundle = resolver.load_model_bundle(
    model_name="patchtst", mode="multivariate", horizon=24, require_scaler=True
)
```
*(Ghi chú nâng cấp mới: `ArtifactResolver` đã được bổ sung đọc `model_kwargs`, `use_residual_anchor`, `use_revin_wrapper` từ metadata checkpoint để nạp chính xác cấu hình SOTA như `PatchTST` với `patch_len=12, stride=6, e_layers=3, use_revin=False` cùng fallback tương thích ngược cho checkpoint legacy).*

---

## 3. Đánh giá Quỹ đạo Dự báo `6h / 12h / 24h` & Ma trận Nhầm lẫn (`Confusion Matrix`)

### 3.1. Lệnh tái lập thực nghiệm
```bash
cd course_project
python -m src.evaluation.trajectory_and_confusion --config configs/default.yaml --station Shunyi
```
- Mô-đun thực thi: `src/evaluation/trajectory_and_confusion.py` (`ModelInferenceRunner`, `TrajectoryPlotter`, `ConfusionMatrixEvaluator`).
- Tổng số cửa sổ đánh giá trên `data/preprocess/test.csv`: **`50,700` cửa sổ** (`L=96 → H=24`, 12 trạm Bắc Kinh).
- **Cơ chế tự bảo vệ thang đo:** Khi phát hiện `data/preprocess/test.csv` cục bộ bị chuẩn hóa một phần (cột `pm2.5` giữ nguyên `µg/m³` nhưng 10 cột khí tượng/khí thải `pm10..wspm` đã bị z-score sẵn từ bản WP01 cũ, gây double-scaling nếu nhân với `scaler_12stations_multivariate.joblib`), `ModelInferenceRunner` tự động tái dựng tập Test sạch chưa scale trong bộ nhớ từ `data/raw/PRSA_Data_*.csv` mà **không làm thay đổi `dvc.lock`**.

### 3.2. Danh sách 7 biểu đồ PNG & Báo cáo đầu ra (`outputs/reports/`, thuộc diện `.gitignore`)
- **Quỹ đạo tại trạm `Shunyi` — đỉnh cực đại (`Peak=762.0 µg/m³`):**
  - `outputs/reports/trajectory_6h_all_models.png`
  - `outputs/reports/trajectory_12h_all_models.png`
  - `outputs/reports/trajectory_24h_all_models.png`
- **Quỹ đạo 3 khung `6h / 12h / 24h` trong đợt Heavy Smog đang hoạt động (`Shunyi | t=0: 2017-02-14 21:00:00 | Peak=311.0 µg/m³`):**
  - `outputs/reports/trajectory_active_smog_6h_12h_24h.png`
- **Ma trận nhầm lẫn (`Confusion Matrix`):**
  - `outputs/reports/confusion_matrix_heavy_smog_150.png` — Cảnh báo nhị phân Heavy Smog (`< 150` vs `≥ 150 µg/m³`) tại `H=24`.
  - `outputs/reports/confusion_matrix_aqi_4class.png` — Phân loại 4 mức AQI Bắc Kinh (`<35` / `35–75` / `75–150` / `≥150 µg/m³`) tại `H=24`.
  - `outputs/reports/confusion_matrix_by_horizon_6h_12h_24h.png` — Diễn biến cảnh báo Heavy Smog từ `6h → 12h → 24h` cho cả 4 mô hình.
- **Số liệu đầy đủ:** `outputs/reports/trajectory_and_confusion_summary.csv` và `outputs/reports/trajectory_and_confusion_summary.json`.

### 3.3. Bảng kết quả tổng hợp (`50,700` cửa sổ Test — đơn vị vật lý `µg/m³`)
Nguồn: `outputs/reports/trajectory_and_confusion_summary.csv`

| Mô hình | Khung | MAE (`µg/m³`) | RMSE (`µg/m³`) | Smog Acc (`≥150`) | Smog Precision | Smog Recall | Smog F1 | AQI-4 Acc | AQI-4 Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LSTM** | `6h` | `47.105` | `72.685` | `85.11%` | `70.40%` | `57.84%` | `63.50%` | `53.33%` | `52.69%` |
| **LSTM** | `12h` | `52.624` | `80.463` | `82.68%` | `64.76%` | `49.67%` | `56.22%` | `48.25%` | `47.85%` |
| **LSTM** | `24h` | `60.243` | `89.790` | `79.34%` | `55.39%` | `39.77%` | `46.30%` | `41.17%` | `41.29%` |
| **DLinear** | `6h` | `29.968` | `47.514` | **`91.32%`** | `81.03%` | **`79.99%`** | **`80.51%`** | `65.23%` | `64.63%` |
| **DLinear** | `12h` | `38.440` | `60.068` | `88.44%` | `76.49%` | **`69.87%`** | **`73.03%`** | `57.24%` | `57.36%` |
| **DLinear** | `24h` | `48.687` | `72.783` | `84.85%` | `70.55%` | `55.56%` | `62.16%` | `47.55%` | `48.20%` |
| **Informer** | `6h` | `34.331` | `56.974` | `89.86%` | `81.46%` | `70.83%` | `75.78%` | `65.91%` | `63.97%` |
| **Informer** | `12h` | `41.505` | `68.121` | `87.48%` | `75.34%` | `65.54%` | `70.10%` | `59.59%` | `58.29%` |
| **Informer** | `24h` | `51.835` | `81.988` | `83.35%` | `64.31%` | **`57.60%`** | `60.77%` | `51.12%` | `50.56%` |
| **PatchTST** | `6h` | **`27.992`** | **`46.635`** | `91.25%` | **`85.62%`** | `73.22%` | `78.93%` | **`71.02%`** | **`69.62%`** |
| **PatchTST** | `12h` | **`35.674`** | **`58.279`** | **`88.79%`** | **`81.32%`** | `64.84%` | `72.15%` | **`63.50%`** | **`62.47%`** |
| **PatchTST** | `24h` | **`45.662`** | **`71.016`** | **`85.39%`** | **`72.91%`** | `55.33%` | **`62.91%`** | **`53.64%`** | **`53.66%`** |

### 3.4. Nhận xét nhanh cho báo cáo
- **Cảnh báo ngắn hạn (`6h` & `12h`):** `DLinear` đạt độ nhạy **Recall cao nhất** (`79.99%` @ `6h`, `69.87%` @ `12h`) và **F1 cao nhất** (`80.51%` @ `6h`, `73.03%` @ `12h`).
- **Độ chính xác dự báo liên tục & phân tầng 4 mức AQI:** **`PatchTST` dẫn đầu tuyệt đối** về **MAE/RMSE ở cả 3 khung** (`27.99 / 35.67 / 45.66 µg/m³`), **Precision cảnh báo Heavy Smog cao nhất** (`85.62%` @ `6h`, `72.91%` @ `24h`), **F1 Smog cao nhất tại `24h`** (`62.91%`), và **Accuracy / Macro-F1 AQI 4 mức vượt trội trên toàn bộ `6h / 12h / 24h`** (`71.02%` @ `6h`, `53.64%` @ `24h`).
- **Kiểm chứng tự động:** `pytest -v tests/test_trajectory_and_confusion.py tests/test_xai_mlops.py` → **7/7 PASSED**.

# Hướng dẫn Tải & Nạp Bộ Checkpoint Bản Chốt Phiên Bản v3

- **Mã đề tài:** `DL-PM25-BJ` (`beijing-pm25-deeplearning`)
- **Nhánh Git chốt:** `feat/BPM25_T0304_finetune-4-strategies-benchmark`
- **Kho GitHub:** https://github.com/Duy-DS/Deep_Learning_Group/tree/feat/BPM25_T0304_finetune-4-strategies-benchmark
- **Kho DagsHub MLOps:** https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning
- **DVC S3 Remote (`dagshub`):** `s3://dvc` (`endpointurl = https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning.s3`)

> [!IMPORTANT]
> **Nguồn chuẩn duy nhất (Single Source of Truth):** Nếu thành viên khác trong nhóm, người dùng mới hoặc AI agent nào hỏi về **vị trí lưu trữ, cách tải, hoặc cách nạp checkpoint bản chốt** của dự án, hãy **lấy trực tiếp từ tài liệu này** (`course_project/docs/guides/DOWNLOAD_CHECKPOINTS_V3.md`) theo nhánh Git `feat/BPM25_T0304_finetune-4-strategies-benchmark` và DVC S3 trên DagsHub (`tranchivy2005official/beijing-pm25-deeplearning`).

---

## 1. Tổng quan Vị trí Lưu trữ Checkpoint

Toàn bộ trọng số mô hình `.pt` và bộ chuẩn hóa `.joblib` của nhánh chốt được quản lý qua **DVC (DagsHub S3)** thay vì commit trực tiếp lên Git (`.gitignore` đã chặn `*.pt`, `*.pth`, `checkpoints/`). Trên Git chỉ lưu `dvc.yaml`, `dvc.lock` và `data/raw.dvc`.

| Thành phần | Số lượng | Đường dẫn sau khi `dvc pull` (trong `course_project/`) |
| :--- | :---: | :--- |
| **Global Pre-train** | `88` `.pt` + `2` `.joblib` | `outputs/checkpoints/global/` (4 mô hình × 4 mốc `H ∈ {24, 48, 96, 192}` đa biến + `H=24` đơn biến + `informer_full H={96,192}` + 3 seeds + bản trung tâm; kèm `scaler_12stations_multivariate.joblib` và `scaler_12stations_univariate.joblib`) |
| **Station Fine-tune** | `192` `.pt` | `outputs/checkpoints/stations/<Station>/` (12 trạm × 4 mô hình × 4 mốc `H ∈ {24, 48, 96, 192}`, tên tệp `<model>_wp03_multivariate_H<H>_seed42_finetuned.pt`) |

### Danh sách 5/5 Mô hình Champion Hiện tại (`champion_registry.json` & DagsHub Registry)

| Nhóm bài toán | Mô hình Champion | Test MSE (`mean`) | Tên tệp Checkpoint (`outputs/checkpoints/global/`) |
| :--- | :---: | :---: | :--- |
| `multivariate_H24` | **DLinear** (`v4`) | `0.812747` | `dlinear_multivariate_H24_pretrained.pt` |
| `multivariate_H48` | **DLinear** (`v3`) | `1.111771` | `dlinear_multivariate_H48_pretrained.pt` |
| `multivariate_H96` | **DLinear** (`v3`) | `1.386860` | `dlinear_multivariate_H96_pretrained.pt` |
| `multivariate_H192` | **DLinear** (`v4`) | `1.476717` | `dlinear_multivariate_H192_pretrained.pt` |
| `univariate_H24` | **PatchTST** (`v3`) | `0.840755` | `patchtst_univariate_H24_pretrained.pt` |

*(Ghi chú: Ở bài toán đa biến `H=24`, **PatchTST** đạt MAE thấp nhất `0.58193` và Peak Capture Ratio cao nhất `0.7276` với MSE `0.837056`; checkpoint tương ứng là `patchtst_multivariate_H24_pretrained.pt`.)*

---

## 2. Các Bước Tải Checkpoint Từ DagsHub S3 Về Máy

> **Lưu ý quan trọng:** DVC của dự án được khởi tạo dạng `--subdir` nằm bên trong thư mục **`course_project/`** (không phải thư mục gốc monorepo). Luôn `cd course_project` trước khi chạy mọi lệnh `dvc`.

### Bước 1 — Checkout đúng nhánh & cài DVC S3

**Windows (PowerShell):**
```powershell
git fetch --all --prune
git checkout feat/BPM25_T0304_finetune-4-strategies-benchmark
Set-Location course_project
pip install "dvc[s3]"
```

**Linux / macOS / Google Colab / Kaggle:**
```bash
git fetch --all --prune
git checkout feat/BPM25_T0304_finetune-4-strategies-benchmark
cd course_project
pip install -q "dvc[s3]"
```

### Bước 2 — Khai báo Token DagsHub cục bộ (`--local`)

Tạo Personal Access Token trên DagsHub (`Settings -> Tokens`), sau đó chạy 2 lệnh sau để lưu vào `.dvc/config.local` (tệp này đã nằm trong `.gitignore`, tuyệt đối không bao giờ đẩy lên Git):

```bash
dvc remote modify --local dagshub access_key_id <DAGSHUB_TOKEN>
dvc remote modify --local dagshub secret_access_key <DAGSHUB_TOKEN>
```

*(Cách thay thế nếu đã điền `DAGSHUB_OWNER`, `DAGSHUB_REPO`, `DAGSHUB_TOKEN` trong tệp `course_project/.env` từ `.env.example`):*
```bash
python -c "from pathlib import Path; from src.mlops.config import MLOpsConfig; from src.mlops.dvc_setup import DagsHubDVCConfigurator; cfg = MLOpsConfig.from_yaml_and_env('configs/default.yaml', '.env'); DagsHubDVCConfigurator(cfg, Path('.')).apply()"
```

### Bước 3 — Kéo checkpoint về máy (`dvc pull`)

**Cách A — Tải toàn bộ 280 checkpoint + 2 scaler + dữ liệu:**
```bash
dvc pull
```

**Cách B — Tải nhanh chỉ bộ 4 mô hình đa biến `H=24` kèm scaler (đỡ tốn băng thông/dung lượng):**
```bash
dvc pull \
  outputs/checkpoints/global/scaler_12stations_multivariate.joblib \
  outputs/checkpoints/global/lstm_multivariate_H24_pretrained.pt \
  outputs/checkpoints/global/dlinear_multivariate_H24_pretrained.pt \
  outputs/checkpoints/global/informer_multivariate_H24_pretrained.pt \
  outputs/checkpoints/global/patchtst_multivariate_H24_pretrained.pt
```

**Cách C — Tải toàn bộ checkpoint Fine-tuned 12 trạm:**
```bash
dvc pull outputs/checkpoints/stations
```

Kiểm tra đồng bộ sau khi tải:
```bash
dvc status
```

---

## 3. Cách Nạp Đúng Checkpoint Trong Python (`strict=True`)

Khuyến nghị luôn nạp qua [`ArtifactResolver`](../../src/mlops/artifact_resolver.py) để tự động đọc `model_kwargs`, `use_residual_anchor`, `use_revin_wrapper` từ metadata checkpoint, xác thực số chiều `StandardScaler`, và fallback tự kéo qua `dvc pull` nếu máy cục bộ chưa có sẵn tệp:

```python
from src.mlops.artifact_resolver import ArtifactResolver

resolver = ArtifactResolver(project_root=".", output_dir="outputs")

# 1. Nạp một mô hình cụ thể (ví dụ PatchTST đa biến H=24)
bundle = resolver.load_model_bundle(
    model_name="patchtst",
    mode="multivariate",
    horizon=24,
    require_scaler=True,
)
model = bundle.model          # Đã load_state_dict(..., strict=True) và ở chế độ eval()
scaler = bundle.scaler        # StandardScaler 31 đặc trưng khớp Kaggle
feature_cols = bundle.feature_cols

# 2. Hoặc tự động nạp mô hình Champion theo champion_registry.json
champ_bundle = resolver.load_champion_bundle(
    mode="multivariate",
    horizon=24,
    require_scaler=True,
)
```

### Lưu ý Tránh Lỗi *Double-Scaling* Khi Suy Luận Trên `data/preprocess/`
Bộ `scaler_12stations_multivariate.joblib` của bản chốt được khớp trên dữ liệu **hoàn toàn chưa chuẩn hóa** (thang gốc: `pm2.5` mean `82.19 µg/m³`, `pres` mean `1009.95 hPa`). Nếu máy bạn còn tệp `data/preprocess/{train,test}.csv` cũ mà 10 cột `pm10..wspm` đã bị z-score sẵn (`pres` mean ≈ `0.0`), hãy tái dựng từ `data/raw/` bằng:

```bash
dvc pull data/raw.dvc
python -m src.data_pipeline.preprocess --raw-dir data/raw --out-dir data/preprocess
```
*(Hoặc sử dụng [`CleanDatasetBuilder.resolve_unscaled_dataframe_if_needed`](../../src/xai/error_analysis.py) để tự động tái dựng sạch trong bộ nhớ mà không thay đổi `dvc.lock`.)*

---

## 4. Xử lý Sự cố Thường gặp

| Lỗi gặp phải | Nguyên nhân | Cách khắc phục |
| :--- | :--- | :--- |
| `ERROR: you are not inside of a DVC repository` | Chạy `dvc` ở thư mục cha `Deep_Learning_Group/` | Chạy `cd course_project` trước khi dùng `dvc` |
| `ERROR: unexpected error - 's3' is not supported` | Cài thiếu plugin S3 của DVC | Chạy `pip install "dvc[s3]"` trong đúng virtualenv đang dùng |
| `AccessDenied` / `403 Forbidden` khi `dvc pull` | Thiếu hoặc sai token trong `.dvc/config.local` | Kiểm tra lại token DagsHub và chạy lại `dvc remote modify --local dagshub access_key_id ...` & `secret_access_key ...` |
| `RuntimeError: Error(s) in loading state_dict` | Nạp checkpoint bằng `torch.load` thô bỏ qua `model_kwargs` / wrappers | Dùng `ArtifactResolver.load_model_bundle(...)` thay vì khởi tạo thủ công |

---

## 5. Chính sách Checkpoint Bản Cũ Phiên Bản `v1` & `v2`

- **Hiện trạng lưu trữ:** Toàn bộ metrics, đường cong epoch, báo cáo CSV/JSON và alias Model Registry (`candidate_v1`, `candidate_v2`) của hai phiên bản trước đã được đồng bộ đầy đủ lên DagsHub MLflow (`BPM25_v1_*` và `BPM25_v2_*`). Riêng các tệp trọng số `.pt` gốc vẫn nằm trực tiếp trên 2 nhánh GitHub lịch sử (`feat/BPM25_WP03_SOTA_Alb_update` và `fix/BPM25_WP03_sota-peak-capture`) và được [`ThreeGenerationEvolutionTracker`](../../src/xai/evolution_tracker.py) đọc trực tiếp từ Git, không trộn vào DVC S3 của bản chốt phiên bản `v3` để tránh tốn dung lượng lưu trữ miễn phí và giữ `dvc.lock` luôn đồng nhất.
- **Trường hợp duy nhất mới cần đẩy `.pt` của 2 bản cũ lên DagsHub:**
  1. Khi nhóm dự định **xóa vĩnh viễn** 2 nhánh GitHub cũ (`v1` và `v2`) mà vẫn muốn lưu giữ tệp trọng số lịch sử lâu dài.
  2. Hoặc khi ứng dụng demo / môi trường suy luận tách rời **không có quyền hoặc không clone Git repo** cần tải trực tiếp file `.pt` phiên bản cũ qua MLflow Artifacts.
  - Nếu rơi vào một trong 2 trường hợp trên, chỉ cần bật thêm tùy chọn `log_checkpoint_artifact = True` (`--upload-weights`) khi chạy `ExperimentSyncer` cho `run_owner="v1"` hoặc `"v2"` (lưu ý `PatchTST`/`Informer` phiên bản `v1` dùng mã nguồn kiến trúc cũ trước refactor).


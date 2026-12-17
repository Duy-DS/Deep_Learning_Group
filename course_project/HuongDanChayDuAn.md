# HƯỚNG DẪN TÁI LẬP TOÀN BỘ KẾT QUẢ THỰC NGHIỆM (`DL-PM25-BJ`)

Tài liệu này cung cấp quy trình chuẩn hóa từng bước để **tái lập 100% kết quả thực nghiệm bản chốt `v3`** của đề tài **Dự báo nồng độ bụi mịn $\text{PM}_{2.5}$ tại Bắc Kinh bằng Deep Learning, XAI & MLOps**.

> **Nguyên tắc vàng:** Mọi lệnh `python`, `dvc`, `pytest`, `docker` dưới đây đều được thực thi **từ bên trong thư mục `course_project/`**, sử dụng duy nhất tệp cấu hình chuẩn `configs/default.yaml` với 3 hạt giống cố định `[42, 1024, 2026]`.

---

## 1. Chuẩn bị Môi trường (Bắt buộc)

### 1.1. Clone mã nguồn & Thiết lập biến môi trường
```bash
git clone https://github.com/Duy-DS/Deep_Learning_Group.git
cd Deep_Learning_Group/course_project
```

*Trên Windows PowerShell, đặt biến UTF-8 trước khi chạy để tránh lỗi hiển thị log Tiếng Việt:*
```powershell
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
```

### 1.2. Cài đặt môi trường Python 3.12+ & Frontend Node 20
```bash
# 1. Môi trường đầy đủ (Training, Fine-tune, Ablation, XAI, MLOps DVC/MLflow, ONNX Export, Pytest)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. (Tùy chọn) Môi trường Torch-Free để xác minh & chạy Production Observatory (0% PyTorch)
python -m venv .venv-runtime
.venv-runtime/bin/pip install -r requirements-runtime.txt

# 3. Cài đặt Frontend SPA (React 19 + TypeScript + ECharts 5)
(cd web && npm ci)
```

---

## 2. Lộ trình A — Kiểm thử Toàn tuyến Nhanh trên CPU (`< 5 phút`)

Chạy trước để xác minh môi trường và toàn bộ 6 bước pipeline hoạt động thông suốt mà **không ghi đè** dữ liệu chính thức (mọi đầu ra được cô lập vào `data/preprocess_test/`, `outputs_test/`, `mlruns_test/`, `backups_test/`):

```bash
python scripts/download_data.py --output-dir data/raw
python -m src.data_pipeline.preprocess --config configs/smoke_test.yaml
python training_loop.py --config configs/smoke_test.yaml
python fine_tune.py --config configs/smoke_test.yaml
python run_ablation.py --config configs/smoke_test.yaml
python -m src.utils.exp_backup \
  --mlruns-dir mlruns_test \
  --output-dir outputs_test \
  --backup-dir backups_test \
  --prefix dl_pm25_bj_SMOKE_TEST \
  --include-checkpoints
```
*Thời gian kỳ vọng trên CPU: **~77 giây**, exit code `0`, xuất đầy đủ CSV MLflow và gói `.zip`.*

---

## 3. Lộ trình B — Tái lập Đánh giá, XAI & Web Observatory từ Trọng số `v3` (Không cần GPU)

Lộ trình này dùng để **kiểm chứng lại toàn bộ bảng số liệu, biểu đồ XAI, Ma trận nhầm lẫn, 68 mô hình ONNX và Web Demo** trực tiếp từ bộ 280 trọng số `.pt` bản chốt `v3`.

### Bước 1 — Tải dữ liệu gốc & 280 Checkpoint `v3`
Chọn **1 trong 2 cách**:

* **Cách 1 — Kéo qua DVC từ DagsHub S3 (yêu cầu DagsHub Token):**
  ```bash
  pip install "dvc[s3]"
  dvc remote modify --local dagshub access_key_id <DAGSHUB_TOKEN>
  dvc remote modify --local dagshub secret_access_key <DAGSHUB_TOKEN>
  dvc pull
  dvc status
  ```
* **Cách 2 — Khôi phục từ gói sao lưu `.zip` (không cần Token):**
  ```bash
  python scripts/download_data.py --output-dir data/raw
  python -m src.data_pipeline.preprocess --config configs/default.yaml
  python scripts/restore_backup.py --zip-path <duong_dan_toi_file_backup.zip> --merge-to-outputs
  ```

### Bước 2 — Tái lập kết quả XAI (WP04) & Đánh giá Quỹ đạo `6h / 12h / 24h` + AQI-4
```bash
# 1. SHAP Global Feature Importance (xuất 4 biểu đồ PNG + JSON)
python -m src.xai.shap_explainer --config configs/default.yaml --num-bg 50 --num-eval 50

# 2. Integrated Gradients tại các đỉnh Smog Spikes > 150 µg/m³ (xuất 4 biểu đồ PNG + JSON)
python -m src.xai.ig_explainer --config configs/default.yaml --num-samples 30 --n-steps 30

# 3. Quỹ đạo 6h/12h/24h & Ma trận nhầm lẫn Heavy Smog / AQI-4 trên 50,700 cửa sổ Test
python -m src.evaluation.trajectory_and_confusion --config configs/default.yaml --station Shunyi

# 4. Chạy lại toàn bộ Notebook XAI (Tiến hóa 3 phiên bản, Learning Curves & 18+ biểu đồ)
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_xai_analysis.ipynb
```

### Bước 3 — Căn chỉnh Scaler `s1` (30 cột) & Xuất 68 Mô hình ONNX `opset=17` (WP05)
*(Bước căn chỉnh `s1` đảm bảo không xảy ra Double-Scaling giữa `data/preprocess/*.csv` và `scaler_12stations_multivariate.joblib` bản vật lý `v3`)*:

```bash
# 1. Căn chỉnh thang đo s2-vs-CSV & khởi tạo data/preprocess/standard_scaler.pkl (30 cột)
python - <<'PY'
import sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

cp_dir = Path.cwd()
if str(cp_dir) not in sys.path:
    sys.path.insert(0, str(cp_dir))
from src.app.asset_registry import AssetRegistry, S1_EXPECTED_FEATURES
from src.app.config import ObservatoryConfig

s1_path = cp_dir / "data" / "preprocess" / "standard_scaler.pkl"
s2_path = cp_dir / "outputs" / "checkpoints" / "global" / "scaler_12stations_multivariate.joblib"
train_csv = cp_dir / "data" / "preprocess" / "train.csv"
s2_obj = joblib.load(s2_path)
s2_cols = list(getattr(s2_obj, "feature_names_in_", []))
s2_is_physical = abs(float(s2_obj.mean_[s2_cols.index("pres")])) > 500.0 if "pres" in s2_cols else False
pres_mean = float(pd.read_csv(train_csv, usecols=["pres"], nrows=5000)["pres"].mean())

if s2_is_physical and abs(pres_mean) <= 500.0:
    from src.data_pipeline.preprocess import run_preprocess
    raw_dir = cp_dir / "data" / "raw"
    run_preprocess(raw_dir=raw_dir, out_dir=cp_dir / "data" / "preprocess", config_path=cp_dir / "configs" / "default.yaml")
    if s1_path.exists():
        s1_path.unlink()

if not s1_path.exists():
    scaler = StandardScaler()
    scaler.feature_names_in_ = np.asarray(S1_EXPECTED_FEATURES, dtype=object)
    scaler.n_features_in_ = len(S1_EXPECTED_FEATURES)
    scaler.n_samples_seen_ = 1
    scaler.mean_ = np.zeros(len(S1_EXPECTED_FEATURES), dtype=np.float64)
    scaler.scale_ = np.ones(len(S1_EXPECTED_FEATURES), dtype=np.float64)
    scaler.var_ = np.ones(len(S1_EXPECTED_FEATURES), dtype=np.float64)
    s1_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, s1_path)

bundle = AssetRegistry(ObservatoryConfig(course_project_dir=cp_dir)).load_scalers()
print(f"[OK] Verified scalers: s1={len(bundle.s1_features)}, s2={len(bundle.s2_features)}, s2_uni={len(bundle.s2_uni_features)}")
PY

# 2. Chạy cổng Drift 17 Informer, xuất 68 ONNX opset=17 (V1) & dựng web_cache (V3)
python scripts/prepare_observatory_assets.py --course-project-dir . --strict-xai-parity
```

### Bước 4 — Chạy Bộ Kiểm thử Tự động & Khởi chạy Web Observatory
```bash
# 1. Chạy toàn bộ bộ kiểm thử (kỳ vọng 100% PASS, 0 skipped khi đã có đủ trọng số v3)
python -m pytest tests/ -v

# 2. Build giao diện React 19 + ECharts 5
(cd web && npm run build)

# 3. Khởi chạy FastAPI Observatory Server (Torch-Free ONNX tại http://127.0.0.1:8501)
OBSERVATORY_ENGINE=onnx OBSERVATORY_MAX_CACHED_SESSIONS=2 \
  .venv-runtime/bin/python -m uvicorn src.app.api:app \
  --app-dir . --host 127.0.0.1 --port 8501 --workers 1 --limit-concurrency 16 --timeout-keep-alive 5
```
*(Hoặc đóng gói & chạy bằng Docker: `docker build --build-arg ENGINE=onnx -t beijing-pm25-observatory:onnx .`)*

---

## 4. Lộ trình C — Tái lập Huấn luyện Toàn bộ Từ Đầu (Cần GPU CUDA)

> **Khuyến nghị phần cứng:** GPU NVIDIA T4 / P100 (`>= 12 GB` VRAM). Có thể chạy trực tiếp bằng 2 notebook đám mây đã chuẩn bị sẵn: `notebooks/kaggle/train_and_finetune_kaggle.ipynb` hoặc `notebooks/colab/train_and_finetune_colab.ipynb`.

### Bước 1 — Tải dữ liệu & Tiền xử lý nhân quả (WP01)
```bash
python scripts/download_data.py --output-dir data/raw
python -m src.data_pipeline.preprocess --config configs/default.yaml
```
*Đầu ra:* 4 tệp `data/preprocess/{train,train_dev,dev,test}.csv` (`D=31`, 0 NaN, vượt kiểm toán chống rò rỉ tương lai).

### Bước 2 — Global Pre-training: 4 Mô hình × 4 Chân trời × 3 Seeds (WP02 & WP03)
```bash
for h in 24 48 96 192; do
  python training_loop.py --config configs/default.yaml \
    --mode multivariate \
    --horizon $h \
    --models lstm dlinear informer patchtst \
    --seeds 42 1024 2026
done
```
*Đầu ra:* `outputs/checkpoints/global/*_pretrained.pt`, `outputs/logs/pretrain_*.csv`, `outputs/reports/global_pretrain_{summary,runs,contracts}_*.{csv,json}`.

### Bước 3 — Station-Specific Fine-tuning trên 12 Trạm (T0304)
```bash
# H=24: Benchmark 4 chiến lược Cách B (head_only, discriminative_lr, gradual_unfreeze, lora_l2sp)
python fine_tune.py --config configs/default.yaml \
  --mode multivariate --horizon 24 \
  --models lstm dlinear informer patchtst \
  --seed 42 --benchmark-strategies

# H=48, 96, 192: Tinh chỉnh 2 pha gradual_unfreeze cho 12 trạm
for h in 48 96 192; do
  python fine_tune.py --config configs/default.yaml \
    --mode multivariate --horizon $h \
    --models lstm dlinear informer patchtst \
    --seed 42 --strategy gradual_unfreeze
done
```
*Đầu ra:* 192 trọng số `outputs/checkpoints/stations/<Station>/*_seed42_finetuned.pt`, bảng đối chứng `before_vs_after_*.csv` và `finetune_strategy_benchmark_*.csv`.

### Bước 4 — Nghiên cứu Cắt bỏ (Ablation 1, 2, 3 — T0601)
```bash
bash scripts/ablation.sh
# Tương đương: python run_ablation.py --config configs/default.yaml --ablations all
```
*Lệnh tự động huấn luyện thêm 4 mô hình Đơn biến (`D=1`, `H=24`) cho Ablation 1 và `informer_full` (`O(L²)`, `H=96, 192`) cho Ablation 3, sau đó xuất `outputs/ablation/ablation{1,2,3}_*.csv` và `ablation_report_summary.md`.*

### Bước 5 — Chạy WP04, WP05 & Đồng bộ MLOps (Tùy chọn)
Sau khi hoàn tất Bước 4, thực hiện lại **Bước 2–4 của Lộ trình B** để tái tạo XAI, Ma trận nhầm lẫn và 68 mô hình ONNX. Để đồng bộ lên DagsHub hoặc sao lưu cục bộ:
```bash
# Đóng gói sao lưu toàn bộ log + báo cáo + trọng số thành .zip
python -m src.utils.exp_backup --include-checkpoints

# Đồng bộ lên DagsHub (dùng --scope personal khi test, --scope official khi chốt Champion)
python scripts/sync_dagshub.py --run-owner <ten_ngan> --scope personal
```
*(Hoặc chạy toàn bộ 8 stage tự động bằng 1 lệnh duy nhất: `dvc repro`.)*

---

## 5. Bảng Đối chiếu Kết quả Chuẩn (`v3` Expected Benchmarks)

Sau khi chạy xong, đối chiếu số liệu sinh ra trong `outputs/ablation/` và `outputs/reports/` với bảng chuẩn sau (sai lệch nhỏ ở chữ số thập phân thứ 3–4 có thể phát sinh nếu khác kiến trúc GPU/CUDA):

| Hạng mục kiểm chứng | Tệp kết quả đối chiếu | Giá trị chuẩn `v3` kỳ vọng |
| :--- | :--- | :--- |
| **Pre-train `H=24` (`D=31`, 3 seeds)** | `outputs/reports/global_pretrain_summary_multivariate_H24.csv` | `DLinear`: MSE `0.8127 ± 0.0022` \| `PatchTST`: MAE `0.5819 ± 0.0141`, PeakCap `72.76%` |
| **Pre-train `H=48 / 96 / 192`** | `outputs/ablation/ablation2_multi_horizon_H24_48_96_192.csv` | `DLinear` dẫn đầu MSE: `1.1118` (`H48`), `1.3869` (`H96`), `1.4767` (`H192`) |
| **Ablation 1 (Đa biến vs. Đơn biến)** | `outputs/ablation/ablation1_multivariate_vs_univariate_H24.csv` | `DLinear`: `-3.98%` MSE \| `PatchTST`: `-4.23%` MAE \| `LSTM`: `+30.40%` MSE |
| **Ablation 3 (`ProbSparse` vs. `Full`)** | `outputs/ablation/ablation3_informer_probsparse_vs_full.csv` | `H=96`: `-2.14%` RMSE, `-12.33%` VRAM \| `H=192`: `-0.80%` RMSE, `1.10x`, `-9.52%` VRAM |
| **Fine-tuning 12 trạm (`H=48 / 192`)** | `outputs/reports/before_vs_after_by_model_multivariate_H*.csv` | `Informer H48`: `+5.14%` (`12/12`) \| `Informer H192`: `1.4327` (`11/12`) \| `DLinear H192`: `+2.54%` (`12/12`) |
| **Quỹ đạo & AQI-4 (50,700 cửa sổ)** | `outputs/reports/trajectory_and_confusion_summary.csv` | `PatchTST`: MAE `27.99 / 35.67 / 45.66 µg/m³`, AQI-4 `71.02%` (`6h`) / `53.64%` (`24h`) |
| **XAI Integrated Gradients** | `outputs/reports/ig_smog_spikes_attribution.json` | `mean_convergence_delta ≈ 3.24e-07`, Top 3: `pm2.5`, `pres`, `dewp` |
| **Cổng ONNX `V1` & `V3`** | `outputs/onnx/onnx_manifest.json` | `68/68` models `servable=True`, `FullKeyEq4ProbSparse` `0.0%` drift, `max_abs_z_diff < 1e-4` |

---

## 6. Xử lý Sự cố Thường gặp (Troubleshooting)

* **`ERROR: you are not inside of a DVC repository`:** Luôn `cd course_project` trước khi chạy bất kỳ lệnh `dvc` nào (DVC được khởi tạo dạng `--subdir`).
* **`UnicodeEncodeError` trên Windows:** Thiết lập `$env:PYTHONUTF8="1"; $env:PYTHONIOENCODING="utf-8"` trong PowerShell trước khi chạy script.
* **Dự báo lệch thang đo bất thường (Double-Scaling):** Xảy ra khi `data/preprocess/*.csv` ở thang z-score cũ nhưng `s2` ở thang vật lý `v3`. Chạy lại Bước 3 của Lộ trình B hoặc tái tạo CSV bằng `python -m src.data_pipeline.preprocess --config configs/default.yaml`.
* **Lỗi `RuntimeError` khi `torch.load` checkpoint:** Không gọi `torch.load` thô; luôn nạp thông qua `ArtifactResolver.load_model_bundle(...)` để tự động ánh xạ `model_kwargs` và wrappers.
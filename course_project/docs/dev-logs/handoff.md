# Nhật ký Bàn giao Dự án (`handoff.md`)

- **Thời điểm dừng gần nhất:** 2026-11-29 11:55 (+07:00)
- **Nhánh Git hiện tại:** `feat/BPM25_T0602_dagshub-dvc-mlflow` (commit gần nhất trên GitHub: `60e94cbe`; đang có các thay đổi tối ưu mới từ phiên hôm nay sẵn sàng commit).
- **Kho DagsHub riêng:** https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning
  - **MLflow Experiments:** https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning/experiments
  - **MLflow Model Registry:** https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning/models
  - **DVC S3 Storage:** `https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning.s3` (`s3://dvc`)
- **Trạng thái phiên:** **HOÀN TẤT 100%** kết nối, đẩy dữ liệu/checkpoints qua DVC S3 và đồng bộ toàn bộ Experiments + Model Registry lên DagsHub MLflow.

---

## 1. Đã hoàn thành trong phiên 2026-11-29
- **Kết nối kho DagsHub riêng độc lập (không cần quyền owner GitHub nhóm):**
  - Cấu hình `.dvc/config` (công khai, không chứa bí mật) và `.dvc/config.local` (chứa token, gitignored) qua `scripts/setup_dagshub_dvc.py`.
  - Bổ sung `resolve_dvc_executable()` tự tìm `dvc.exe` trong `.venv\Scripts\` ngay cả khi chưa kích hoạt venv vào `PATH`.
- **Đẩy DVC Storage lên DagsHub S3:**
  - Hoàn tất `dvc push` cho toàn bộ **~596 MB** (12 raw CSV + 4 preprocessed CSV + 90 global checkpoints + 48 station checkpoints + 2 scalers), xác nhận `Cache and remote 'dagshub' are in sync.`.
- **Đồng bộ MLflow Tracking & Model Registry lên DagsHub:**
  - Tối ưu `ExperimentSyncer` dùng `client.log_batch()`, `await_creation_for=0`, bắt an toàn `RESOURCE_ALREADY_EXISTS` và chuyển chế độ mặc định sang gọn (`nested_runs: false`, `log_checkpoint_artifact: false` — giữ đủ metrics 3 seeds, loss curve từng epoch, chi tiết 12 trạm, `bundle_manifest.json` trỏ đúng bản DVC + `scaler.joblib`).
  - Hoàn tất đẩy **3 MLflow Experiments**:
    1. `BPM25_Global_Pretraining`: **22/22 mô hình** (`H24/48/96/192` đa biến + `H24` đơn biến + `informer_full`).
    2. `BPM25_Station_Finetuning`: **4/4 mô hình** (`lstm`, `dlinear`, `informer`, `patchtst` × 12 trạm).
    3. `BPM25_Ablation_And_XAI`: **17 tệp** báo cáo Ablation 1/2/3 + biểu đồ SHAP/IG/RQ3.
  - Xác minh idempotency trên DagsHub thực tế (`pretrain: skipped=22, finetune: skipped=4, ablation_xai: skipped=1`).
- **Kiểm thử tự động:** `pytest -v` trên [tests/test_mlops.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/tests/test_mlops.py) đạt **13/13 passed**.

---

## 2. Quy trình cho phiên tiếp theo

### Bước 1 — Commit & push bản cập nhật mới nhất lên GitHub
Commit các file đã tối ưu trong phiên 2026-11-29 (`.dvc/config`, `dvc.lock`, `configs/default.yaml`, `src/mlops/*`, `scripts/setup_dagshub_dvc.py`, `tests/test_mlops.py`, `outputs/reports/mlops_sync_summary.json`, `docs/`) lên nhánh `feat/BPM25_T0602_dagshub-dvc-mlflow`.

### Bước 2 — Khi bạn cùng nhóm train xong model mới ở nhánh khác
1. Merge nhánh train mới (hoặc chép `outputs/checkpoints/`, `outputs/logs/`, `outputs/reports/`, `outputs/ablation/` mới).
2. Chạy 3 lệnh để cập nhật cả DVC lẫn DagsHub MLflow (chỉ đẩy phần thay đổi):
   ```powershell
   cd d:\HOCTAP\repo\Deep_Learning_Group\course_project
   ..\.venv\Scripts\dvc.exe commit -f
   ..\.venv\Scripts\dvc.exe push
   ..\.venv\Scripts\python.exe -m src.mlops.sync_experiments --config configs/default.yaml
   ```

### Bước 3 — Hạng mục kế tiếp (WP04 fix & WP05/WP06)
- Gắn `ArtifactResolver` vào WP04 XAI (`shap_explainer.py`, `ig_explainer.py`, `02_xai_analysis.ipynb`) để sửa lỗi dữ liệu chưa scale (`lessons.md` mục 5).
- Xây dựng Streamlit Dashboard WP05 ([src/app/main.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/app/main.py)) và `Dockerfile` (`T0503`).

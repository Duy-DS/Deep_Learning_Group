# Mục tiêu Dự án & Phiên làm việc hiện tại (`DL-PM25-BJ`)

- **Cập nhật lần cuối:** 2026-11-29 11:55 (+07:00)
- **Nhánh Git đang làm việc:** `feat/BPM25_T0602_dagshub-dvc-mlflow`
- **Kho DagsHub MLOps riêng:** https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning
- **Trạng thái chung:** Đã **HOÀN TẤT 100%** tích hợp và đẩy thực tế DagsHub + DVC S3 Storage + MLflow Tracking & Model Registry cho toàn bộ `course_project`.

---

## 1. Mục tiêu đã hoàn thành (`BPM25_T0602` — WP06 MLOps)
- [x] Khởi tạo DVC subdir (`course_project/.dvc/`, `dvc.yaml`, `dvc.lock`, `data/raw.dvc`) trỏ tới kho DagsHub riêng `tranchivy2005official/beijing-pm25-deeplearning` (tách biệt hoàn toàn với monorepo GitHub `Duy-DS/Deep_Learning_Group`, không cần quyền owner repo nhóm).
- [x] Đẩy toàn bộ **~596 MB** dữ liệu (12 raw CSV + 4 preprocessed CSV) và **138 checkpoints + 2 scalers** lên DagsHub S3 (`Cache and remote 'dagshub' are in sync.`).
- [x] Đồng bộ toàn bộ **3 MLflow Experiments** lên DagsHub MLflow (`BPM25_Global_Pretraining`: 22/22 mô hình, `BPM25_Station_Finetuning`: 4/4 mô hình, `BPM25_Ablation_And_XAI`: 17 tệp Ablation & XAI) kèm Model Registry và xác minh idempotency (`synced: 0, skipped: 27`).
- [x] Tối ưu tốc độ đồng bộ (`client.log_batch()`, chế độ gọn `nested_runs: false`, `log_checkpoint_artifact: false`) và kiểm thử **13/13 `pytest` pass**.

---

## 2. Mục tiêu tiếp theo (Upcoming Queue)
- [ ] Commit & push bản cập nhật tối ưu + `.dvc/config` + `dvc.lock` mới lên nhánh `feat/BPM25_T0602_dagshub-dvc-mlflow` trên GitHub.
- [ ] Tiếp nhận mô hình mới sau khi đồng đội hoàn tất huấn luyện lại Baseline & SOTA trên nhánh khác → `dvc commit -f && dvc push` → `python -m src.mlops.sync_experiments --config configs/default.yaml` để cập nhật phiên bản mới lên DagsHub trong ~1 phút.
- [ ] Khắc phục lỗi truyền dữ liệu chưa scale trong WP04 XAI ([shap_explainer.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/xai/shap_explainer.py), [ig_explainer.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/xai/ig_explainer.py), [02_xai_analysis.ipynb](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/notebooks/02_xai_analysis.ipynb)) bằng `ArtifactResolver`.
- [ ] Triển khai giao diện Streamlit Dashboard WP05 ([src/app/main.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/app/main.py)) dùng `ArtifactResolver` nạp model + scaler từ DVC/MLflow và đóng gói `Dockerfile` (`T0503`).

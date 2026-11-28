# Mục tiêu Dự án & Phiên làm việc hiện tại (`DL-PM25-BJ`)

- **Cập nhật lần cuối:** 2026-11-28 23:40 (+07:00)
- **Nhánh Git đang làm việc:** `feat/BPM25_T0602_dagshub-dvc-mlflow` (tách từ `feat/BPM25_WP04_xai_integration`)
- **Trạng thái chung:** Đang hoàn thiện hạ tầng MLOps (DagsHub + DVC + MLflow) độc lập, không gây xung đột với nhánh đồng đội đang huấn luyện lại Baseline/SOTA.

---

## 1. Mục tiêu trọng tâm hiện tại (Active Goal — WP06 / `BPM25_T0602`)
1. **Tích hợp DagsHub + DVC (`dvc init --subdir` trong `course_project/`)** kết nối tới một **kho DagsHub riêng** dành riêng cho `course_project` (tách biệt với monorepo `Duy-DS/Deep_Learning_Group`).
2. **Đảm bảo tính tái lập toàn trình (`dvc.yaml` + `dvc.lock`):** Quản lý phiên bản dữ liệu thô (`data/raw.dvc`), dữ liệu tiền xử lý (`data/preprocess/`), toàn bộ 138 checkpoints (`outputs/checkpoints/global/` & `stations/`) và báo cáo kết quả.
3. **Tích hợp MLflow trên DagsHub (`src/mlops/`) theo kiến trúc tách rời (Zero-Conflict):**
   - Đồng bộ tự động toàn bộ kết quả 3 seeds (`mean ± std`), loss curve từng epoch từ `outputs/logs/*.csv`, kết quả Fine-tuning 12 trạm, Ablation Studies và XAI (SHAP/IG).
   - Đăng ký gói `(checkpoint .pt + scaler .joblib + bundle_manifest.json)` lên **MLflow Model Registry trên DagsHub** để đảm bảo không bao giờ lệch thang đo.
   - Chuẩn bị sẵn luồng tiếp nhận siêu gọn cho các mô hình mới sau khi đồng đội hoàn tất huấn luyện lại ở nhánh khác.

---

## 2. Mục tiêu tiếp theo (Upcoming Queue)
- [ ] Điền thông tin kho DagsHub riêng (`DAGSHUB_OWNER`, `DAGSHUB_REPO`, `DAGSHUB_USER_TOKEN`) vào `course_project/.env`, chạy `python scripts/setup_dagshub_dvc.py`, `dvc push` và `python -m src.mlops.sync_experiments` để đẩy dữ liệu/model/experiments lên DagsHub thật.
- [ ] Chờ đồng đội hoàn tất huấn luyện lại các mô hình Baseline & SOTA trên nhánh khác → kéo/nhập checkpoints + logs mới → chạy `dvc commit && dvc push` + `python -m src.mlops.sync_experiments` để cập nhật phiên bản mới trên DagsHub.
- [ ] Khắc phục lỗi truyền dữ liệu chưa scale trong WP04 XAI ([shap_explainer.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/xai/shap_explainer.py), [ig_explainer.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/xai/ig_explainer.py), [02_xai_analysis.ipynb](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/notebooks/02_xai_analysis.ipynb)) bằng cách chuyển sang dùng `ArtifactResolver`.
- [ ] Triển khai giao diện Streamlit Dashboard WP05 ([src/app/main.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/app/main.py)) dùng `ArtifactResolver` nạp model + scaler từ DVC/MLflow và đóng gói `Dockerfile` (`T0503`).

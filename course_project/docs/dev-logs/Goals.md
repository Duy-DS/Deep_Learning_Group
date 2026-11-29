# Mục tiêu Dự án & Phiên làm việc hiện tại (`DL-PM25-BJ`)

- **Cập nhật lần cuối:** 2026-11-29 12:45 (+07:00)
- **Nhánh Git đang làm việc:** `feat/BPM25_T0602_dagshub-dvc-mlflow`
- **Kho DagsHub MLOps riêng:** https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning
- **Trạng thái chung:** Đã **HOÀN TẤT 100%** toàn bộ 4 hạng mục MLOps ưu tiên cao (`ChampionPromoter`, One-Command `sync_dagshub.py`, tích hợp `ArtifactResolver` + chuẩn hóa scaler vào WP04 XAI, và đóng gói Docker `BPM25_T0503`). Nhánh hiện sẵn sàng tiếp nhận bản merge mô hình mới tốt hơn từ đồng đội chỉ bằng 1 lệnh duy nhất.

---

## 1. Mục tiêu đã hoàn thành (`BPM25_T0602` & `BPM25_T0503`)
- [x] Khởi tạo DVC subdir (`course_project/.dvc/`, `dvc.yaml` 8 stages, `dvc.lock`, `data/raw.dvc`) trỏ tới kho DagsHub riêng `tranchivy2005official/beijing-pm25-deeplearning`, đồng bộ 100% **~596 MB** (134 đối tượng S3).
- [x] Đồng bộ & làm sạch hoàn toàn **3 MLflow Experiments** trên DagsHub (`BPM25_Global_Pretraining`: **22/22** runs sạch, `BPM25_Station_Finetuning`: **4/4**, `BPM25_Ablation_And_XAI`: **1/1**) kèm **22 Registered Models**.
- [x] Xây dựng **Champion Promotion Gate** (`src/mlops/promoter.py` + `outputs/reports/champion_registry.json` + stage `promote_champion` trong `dvc.yaml`), đã chạy trực tiếp gắn alias `champion` trên DagsHub cho cả 5 cấu hình (`multivariate H24/48/96/192`, `univariate H24`) và mở rộng `ArtifactResolver.load_champion_bundle()` + `load_from_checkpoint_path()`.
- [x] Xây dựng **One-Command Publisher** (`src/mlops/dagshub_sync.py` + `scripts/sync_dagshub.py`): 1 lệnh tự động `dvc commit -f` → `dvc push` → `ExperimentSyncer` → `ChampionPromoter` → đồng bộ Git mirror lên DagsHub `main` và nhánh hiện tại.
- [x] Sửa triệt để lỗi chưa chuẩn hóa dữ liệu trong WP04 XAI (`src/xai/shap_explainer.py`, `src/xai/ig_explainer.py`): dùng `ArtifactResolver`, hỗ trợ cả 4 kiến trúc có bọc `RevIN`/`ResidualAnchor`, lọc spike trên thang gốc nhưng đẩy tensor Z-score vào mô hình (giảm IG `mean_convergence_delta` từ `25.698` xuống `0.198995`, giảm **129×**), đổi stride SHAP sang `47`/`17` (nguyên tố cùng nhau với 24h) và hỗ trợ cờ `--champion`.
- [x] Đóng gói **Docker Containerization (`BPM25_T0503`)**: `Dockerfile`, `.dockerignore`, `scripts/docker_entrypoint.sh`, bổ sung `streamlit` & `plotly` vào `requirements.txt`.
- [x] Đã chạy lại toàn bộ WP04 XAI trên mô hình Champion `DLinear` (`--champion`, `input_scaled=True`, SHAP `stride=47/17`, IG `n_steps=100`): IG `mean_convergence_delta` giảm từ `25.698` xuống **`3.22e-7`**, `hour_sin` khôi phục lên Top 7 (`0.000780`), và Top 5 SHAP vs IG đồng thuận 100% (`pm2.5`, `pm10`, `dewp`, `pres`, `wspm`).
- [x] Kiểm thử tự động **16/16 `pytest` pass** (không còn cảnh báo `runpy`).

---

## 2. Mục tiêu tiếp theo (Upcoming Queue)
- [ ] Commit & push toàn bộ bộ nâng cấp MLOps + XAI mới + Docker lên nhánh `feat/BPM25_T0602_dagshub-dvc-mlflow` trên GitHub và chạy `python scripts/sync_dagshub.py` để mirror bản mới nhất lên DagsHub (kèm cập nhật snapshot `BPM25_Ablation_And_XAI`).
- [ ] Khi đồng đội hoàn tất huấn luyện lại Baseline/SOTA tốt hơn ở nhánh khác: `git merge <nhánh-train-mới>` → chạy `python scripts/sync_dagshub.py` → chạy lại 2 lệnh XAI `--champion` trên Champion mới (nếu có mô hình vượt `DLinear`).
- [ ] Triển khai giao diện Streamlit Dashboard WP05 ([src/app/main.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/app/main.py)) gọi trực tiếp `ArtifactResolver().load_champion_bundle(...)` và kiểm thử `docker build` / `docker run` trên máy có cài Docker Desktop.

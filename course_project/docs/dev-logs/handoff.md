# Nhật ký Bàn giao Dự án (`handoff.md`)

- **Thời điểm dừng gần nhất:** 2026-11-29 12:45 (+07:00)
- **Nhánh Git hiện tại:** `feat/BPM25_T0602_dagshub-dvc-mlflow` (commit nền trên GitHub: `f7a37bc7`; đang có bộ nâng cấp 4 hạng mục ưu tiên cao sẵn sàng commit & sync).
- **Kho DagsHub riêng:** https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning
  - **MLflow Experiments:** https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning/experiments
  - **MLflow Model Registry:** https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning/models
  - **DVC S3 Storage:** `https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning.s3` (`s3://dvc`)
- **Trạng thái phiên:** **HOÀN TẤT 100%** cả 4 hạng mục MLOps ưu tiên cao (`ChampionPromoter`, `sync_dagshub.py`, tích hợp XAI-`ArtifactResolver` + sửa lỗi scaler, và Docker `BPM25_T0503`) cùng dọn sạch DagsHub MLflow.

---

## 1. Đã hoàn thành trong phiên 2026-11-29 (Đợt nâng cấp ưu tiên cao)
1. **Cổng kiểm duyệt & Thăng hạng mô hình (`ChampionPromoter`):**
   - Tạo [src/mlops/promoter.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/mlops/promoter.py) và bổ sung `load_champion_bundle()` + `load_from_checkpoint_path()` vào [src/mlops/artifact_resolver.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/mlops/artifact_resolver.py).
   - Chạy trực tiếp trên DagsHub tạo [outputs/reports/champion_registry.json](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/outputs/reports/champion_registry.json) và gắn alias `champion` cho cả 5 cấu hình (`multivariate H24/48/96/192`, `univariate H24` — hiện `DLinear` giữ ngôi với `H24 MSE=0.868776`). Xác minh cổng chặn hạ cấp ở lượt chạy 2 (`promoted: false`).
   - Thêm stage `promote_champion` vào [dvc.yaml](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/dvc.yaml) (DAG 8 stages) và khóa `dvc.lock` (`Data and pipelines are up to date.`, `Cache and remote 'dagshub' are in sync.`).
2. **Quy trình đồng bộ 1 lệnh sau khi gộp nhánh (`sync_dagshub.py`):**
   - Tạo [src/mlops/dagshub_sync.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/mlops/dagshub_sync.py) (`DagsHubPipelinePublisher`) và CLI [scripts/sync_dagshub.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/scripts/sync_dagshub.py).
   - Tự động tuần tự: `dvc commit -f` → `dvc push` → `ExperimentSyncer.sync_all()` → `ChampionPromoter.promote_all()` → mirror nhánh Git `course_project/` sạch lên DagsHub `main` & nhánh hiện tại (không bao giờ in hay commit token).
   - Chuyển [src/mlops/__init__.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/mlops/__init__.py) sang lazy `__getattr__` xóa sạch `RuntimeWarning` của `runpy`.
3. **Sửa triệt để lỗi chưa scale & wrapper trong WP04 XAI:**
   - Cập nhật [src/xai/shap_explainer.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/xai/shap_explainer.py) và [src/xai/ig_explainer.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/xai/ig_explainer.py) gọi qua `ArtifactResolver`.
   - Xác minh nạp thành công cả 4 kiến trúc thật (`lstm`, `dlinear`, `informer`, `patchtst`) kèm `scaler_12stations_multivariate.joblib`; đã chạy lại toàn bộ SHAP (`stride=47/17`) và IG (`n_steps=100`) trên Champion hiện tại (`DLinear`): IG `mean_convergence_delta` giảm từ **`25.698`** xuống **`3.22e-7`**, `hour_sin` khôi phục lên Top 7 (`0.000780`), Top 5 SHAP & IG khớp 100% (`pm2.5`, `pm10`, `dewp`, `pres`, `wspm`), và đã khóa lại `dvc.lock`.
4. **Đóng gói Docker (`BPM25_T0503`):**
   - Tạo [Dockerfile](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/Dockerfile), [.dockerignore](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/.dockerignore), [scripts/docker_entrypoint.sh](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/scripts/docker_entrypoint.sh) (tự chạy `setup_dagshub_dvc.py` và kéo scaler + champion checkpoints lúc runtime, không lưu secret trong image), thêm `streamlit` & `plotly` vào [requirements.txt](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/requirements.txt).
   - Lưu ý: Máy cục bộ hiện chưa cài `docker` CLI nên chưa chạy `docker build` tại chỗ.
5. **Làm sạch DagsHub MLflow & Kiểm thử:**
   - Xóa `1` run incomplete + `44` child runs cũ + `3` bản trùng (bảo toàn 100% 22 `run_id` đang gắn với Model Registry) → `BPM25_Global_Pretraining` còn đúng **22/22**, `Station_Finetuning` **4/4**, `Ablation_And_XAI` **1/1**.
   - `pytest -v` ([tests/test_mlops.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/tests/test_mlops.py) + [tests/test_xai_mlops.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/tests/test_xai_mlops.py)): **16/16 passed**.

---

## 2. Quy trình chuẩn khi đồng đội gộp mô hình tốt hơn từ nhánh khác

Không sửa `training_loop.py`, `fine_tune.py`, `src/models/*` trong nhánh này nên khi merge sẽ **0 xung đột** ở phần huấn luyện:

```powershell
# 1. Gộp nhánh train model tốt hơn vào nhánh này
git merge <nhanh-train-model-moi>

# 2. Chạy ĐÚNG 1 LỆNH để khóa DVC, đẩy DagsHub S3, sync MLflow, tự thăng hạng Champion & đồng bộ Git DagsHub
cd d:\HOCTAP\repo\Deep_Learning_Group\course_project
..\.venv\Scripts\python.exe scripts/sync_dagshub.py

# 3. (Tùy chọn) Chạy lại XAI trên mô hình Champion mới nhất
..\.venv\Scripts\python.exe -m src.xai.shap_explainer --champion
..\.venv\Scripts\python.exe -m src.xai.ig_explainer --champion
```

---

## 3. Hạng mục kế tiếp
1. Commit & push các tệp mới của đợt nâng cấp này lên GitHub (`origin/feat/BPM25_T0602_dagshub-dvc-mlflow`) và chạy `python scripts/sync_dagshub.py` để đồng bộ DagsHub Git mirror.
2. Triển khai WP05 Streamlit Dashboard tại [src/app/main.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/app/main.py) dùng `ArtifactResolver().load_champion_bundle(...)` và xác minh `docker build` / `docker run` trên máy có Docker Desktop.

# Bài học Kỹ thuật & Sự cố Đã Khắc phục (`lessons.md`)

Tài liệu tự động tích lũy các lỗi phát sinh trong codebase/quy trình làm việc của Agent và cách khắc phục để tránh lặp lại ở các phiên sau.

---

## 1. Rò rỉ biến môi trường `MLFLOW_TRACKING_PASSWORD` trong cùng tiến trình Python (2026-11-28)
- **Triệu chứng:** Khi chạy `pytest tests/test_mlops.py`, 2 test offline của `ExperimentSyncer` bất ngờ gọi HTTP tới `https://dagshub.com/.../get-by-name` và thất bại với lỗi `401 Unauthorized`.
- **Nguyên nhân gốc rễ:** Test trước đó (`test_tracker_configures_remote_dagshub_uri_and_auth`) gọi `DagsHubMLflowTracker.configure()`, hàm này ghi `os.environ["MLFLOW_TRACKING_PASSWORD"] = "tok_abc_999"`. Sau đó `MLOpsConfig.from_yaml_and_env()` lại dùng `MLFLOW_TRACKING_PASSWORD` làm alias cho `dagshub_token`, khiến các lần khởi tạo `MLOpsConfig` tiếp theo trong cùng tiến trình hiểu nhầm là đang có token DagsHub thật.
- **Cách khắc phục:**
  1. Chỉ cho phép `MLOpsConfig` đọc token từ `DAGSHUB_USER_TOKEN` và `DAGSHUB_TOKEN` (loại bỏ alias `MLFLOW_TRACKING_PASSWORD` khỏi nguồn đọc).
  2. Cách ly biến môi trường bằng `monkeypatch.setenv(...)` trong test để pytest tự khôi phục sau mỗi test case.

## 2. Xung đột Git-tracked files với DVC (`is tracked by scm`) (2026-11-28)
- **Triệu chứng:** Dữ liệu `data/raw/*.csv`, `data/preprocess/*.csv` và 138 checkpoint trong `outputs/checkpoints/` từng bị commit vào Git trước đó, dẫn tới DVC từ chối quản lý (`dvc add` / `dvc.yaml outs`) nếu chưa gỡ khỏi Git index.
- **Cách khắc phục:** Chạy `git rm -r --cached` (chỉ gỡ khỏi Git index, giữ nguyên 100% file trên ổ cứng) cho `course_project/data/raw`, `course_project/data/preprocess`, `course_project/outputs/checkpoints`, cập nhật `.gitignore` chặn tuyệt đối `.pt/.pth/.csv/.env/.dvc/config.local`, sau đó bàn giao cho DVC (`data/raw.dvc` và `dvc.yaml`).

## 3. Tránh lỗi trùng lặp output giữa các stage trong `dvc.yaml` (2026-11-28)
- **Triệu chứng:** `training_loop.py` (H=24) và `run_ablation.py` (H=48/96/192/univariate) cùng ghi tệp vào thư mục `outputs/checkpoints/global/`. Nếu cả 2 stage cùng khai báo `outs: [outputs/checkpoints/global]`, DVC sẽ báo lỗi overlapping outputs.
- **Cách khắc phục:** Khai báo **file-level outputs** tách bạch cho `pretrain_h24` (17 tệp H=24 multivariate + scaler) và `ablation` (73 tệp còn lại), còn `finetune_h24` sở hữu riêng thư mục `outputs/checkpoints/stations`. Các báo cáo Markdown/JSON/PNG nhẹ giữ `cache: false` để GitHub/DagsHub diff và render ảnh trong `docs/reports/` không bị gãy link.

## 4. Các lỗi tồn đọng đã phát hiện khi rà soát codebase cũ (Cần xử lý ở phiên sau)
1. **WP04 XAI truyền dữ liệu chưa scale vào model train trên Z-score:** `data/preprocess/test.csv` lưu giá trị gốc (µg/m³) nhưng `shap_explainer.py`, `ig_explainer.py` và `02_xai_analysis.ipynb` đưa thẳng vào `PatchTST` mà không transform bằng `scaler_12stations_multivariate.joblib` → khiến `mean_convergence_delta` của IG vọt lên `25.698`. Ngoài ra `stride=24/48` trong `shap_explainer.py` làm `hour_sin/cos` có `SHAP = 0.0`, và `load_model_and_checkpoint()` chưa bọc `RevINModelWrapper` cho `LSTM`/`Informer`.
   - *Hướng xử lý đã chuẩn bị:* Dùng `ArtifactResolver.load_model_bundle()` trong `src/mlops/artifact_resolver.py` (tự động nạp đúng wrapper + kiểm định chặt `scaler.n_features_in_ == ckpt.in_features`).
2. **PatchTST RevIN trên 31 đặc trưng:** `PatchTST` áp `RevIN` nội bộ (`eps=1e-5`, không có `clamp(min=0.1)`) lên toàn bộ 31 kênh kể cả `month_sin/cos` gần như hằng số trong 96h và 16 cột `wd_*` thưa → khuếch đại nhiễu và kéo giảm hiệu năng so với bản `D=15` cũ.
3. **Lệch `ddof` độ lệch chuẩn:** `utils_metrics.py` dùng `ddof=0` trong `ExperimentMetricsContract`, còn `training_loop.py` dùng `ddof=1` trong CSV/Markdown summary.
4. **Lệch số cột giữa các file scaler:** `data/preprocess/standard_scaler.pkl` và `models/scaler.pkl` fit 30 cột (bỏ `pm2.5`), trong khi `outputs/checkpoints/global/scaler_12stations_multivariate.joblib` fit đủ 31 cột. Luôn ưu tiên `scaler_12stations_{mode}.joblib` đi kèm checkpoint!

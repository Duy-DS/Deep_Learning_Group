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

## 4. Tích hợp DagsHub DVC + MLflow thực tế trên Windows (2026-11-29)
- **Lỗi `FileNotFoundError` khi gọi `dvc` từ `.venv\Scripts\python.exe` chưa kích hoạt `PATH`:**
  - *Nguyên nhân:* `shutil.which("dvc")` trả về `None` nếu terminal chưa `activate` môi trường ảo.
  - *Cách khắc phục:* Thêm hàm `resolve_dvc_executable()` trong `src/mlops/dvc_setup.py` ưu tiên tìm `dvc.exe` nằm cùng thư mục với `sys.executable` trước khi rơi về `PATH`, áp dụng chung cho `scripts/setup_dagshub_dvc.py`, `ArtifactResolver` và `DagsHubPipelinePublisher`.
- **Lỗi `'ascii' codec can't encode` khi cấu hình DVC endpoint DagsHub:**
  - *Nguyên nhân:* Điền tên hiển thị tiếng Việt có dấu (`Chí Vỹ Trần`) vào `DAGSHUB_OWNER` thay vì username URL trên thanh địa chỉ (`tranchivy2005official`).
  - *Cách khắc phục:* Luôn lấy đúng slug `https://dagshub.com/<DAGSHUB_OWNER>/<DAGSHUB_REPO>`.
- **Hành vi `RESOURCE_ALREADY_EXISTS` & tốc độ trên server MLflow miễn phí của DagsHub:**
  - *Triệu chứng:* (1) `get_registered_model()` trả `RESOURCE_DOES_NOT_EXIST` nhưng ngay sau đó `create_registered_model()` lại trả `RESOURCE_ALREADY_EXISTS`; (2) mỗi MLflow run riêng lẻ tốn ~15–20 giây trên DagsHub free tier nên 140 nested runs + upload lặp 22 file `.pt` 7 MB mất ~35–40 phút.
  - *Cách khắc phục:*
    1. Bọc bắt an toàn `RESOURCE_ALREADY_EXISTS` và đặt `await_creation_for=0` khi gọi `create_model_version()`.
    2. Chuyển mặc định `ExperimentSyncer` sang chế độ gọn (`nested_runs: false`, `log_checkpoint_artifact: false`) kết hợp gộp `params + metrics + tags + epoch curves` bằng `client.log_batch()`: giảm từ **140 runs xuống 27 runs** (chỉ đính kèm `bundle_manifest.json` trỏ đúng bản DVC S3 + `scaler.joblib` 2 KB), rút ngắn thời gian đồng bộ xuống vài phút mà vẫn giữ đủ 100% số liệu 3 seeds, đường cong loss theo epoch và chi tiết 12 trạm.
- **Tab `Files` trên DagsHub trông trống sau `dvc push`:**
  - *Nguyên nhân:* `dvc push` chỉ đẩy blob dữ liệu lên S3 bucket; giao diện web DagsHub chỉ hiển thị cây thư mục DVC khi các tệp con trỏ `.dvc` / `dvc.yaml` / `dvc.lock` được push lên Git repo của DagsHub.
  - *Cách khắc phục:* Đóng gói vào `DagsHubPipelinePublisher` (`scripts/sync_dagshub.py`) dùng `git commit-tree HEAD:course_project` đẩy riêng cây thư mục sạch `course_project/` (không dính thư mục bài tập khác trong monorepo và không dính lịch sử nặng) lên nhánh `main` và nhánh hiện tại trên DagsHub.
- **Cảnh báo `RuntimeWarning` của `runpy` khi gọi `python -m src.mlops.<module>`:**
  - *Nguyên nhân:* `src/mlops/__init__.py` import nóng toàn bộ submodule trước khi `runpy` thực thi module đích.
  - *Cách khắc phục:* Chuyển `src/mlops/__init__.py` sang lazy `__getattr__` exports.

## 5. Sửa lỗi truyền dữ liệu chưa scale & thiếu wrapper trong WP04 XAI (2026-11-29 — ĐÃ KHẮC PHỤC)
- **Triệu chứng cũ:** `data/preprocess/test.csv` lưu thang đo gốc (µg/m³) nhưng `shap_explainer.py` và `ig_explainer.py` đưa thẳng vào mô hình đã train trên Z-score → khiến IG `mean_convergence_delta` vọt lên **`25.698`** (vì điểm mốc `zeros_like` tương ứng chân không `0 hPa, 0°C, 0 µg/m³` thay vì Z=0). Đồng thời `stride=24/48` cố định khung giờ khiến `hour_sin/cos` có `SHAP = 0.0`, và hàm nạp thủ công không bọc `RevINModelWrapper` cho `LSTM`/`Informer`.
- **Cách khắc phục đã kiểm chứng:**
  1. Chuyển `load_model_and_checkpoint()` trong cả 2 file XAI sang gọi `ArtifactResolver.load_from_checkpoint_path()` (hỗ trợ cả 4 kiến trúc có bọc `RevIN`/`ResidualAnchor` + tự động tìm `scaler_12stations_{mode}.joblib`).
  2. Trong `ig_explainer.py`, lưu cột mục tiêu gốc tạm thời `__raw_target_pm25__` để lọc `spikes (> 150 µg/m³)` và `normal (<= 75 µg/m³)` trên thang đo gốc, nhưng đưa tensor `X` đã chuẩn hóa Z-score vào mô hình → `mean_convergence_delta` trên `test.csv` thật giảm **129×** từ `25.698` xuống **`0.198995`**.
  3. Đổi mặc định `bg_stride=47`, `eval_stride=17` (nguyên tố cùng nhau với 24h) trong `shap_explainer.py` và thêm cờ `--champion` cho cả 2 script.
- **Lưu ý Docker trên Windows:** Khi build Docker từ kho Git checkout trên Windows, `scripts/docker_entrypoint.sh` có thể mang ký tự xuống dòng CRLF (`\r\n`) gây lỗi `no such file or directory` trong container Linux → đã xử lý trực tiếp bằng `sed -i 's/\r$//'` trong `Dockerfile`.

---

## 6. Các lỗi tồn đọng thuộc phạm vi WP03 (Để nhánh huấn luyện của đồng đội xử lý, tránh xung đột merge)
1. **PatchTST RevIN trên 31 đặc trưng:** `PatchTST` áp `RevIN` nội bộ (`eps=1e-5`, không có `clamp(min=0.1)`) lên toàn bộ 31 kênh kể cả `month_sin/cos` gần như hằng số trong 96h và 16 cột `wd_*` thưa → khuếch đại nhiễu và kéo giảm hiệu năng so với bản `D=15` cũ.
2. **Lệch `ddof` độ lệch chuẩn:** `utils_metrics.py` dùng `ddof=0` trong `ExperimentMetricsContract`, còn `training_loop.py` dùng `ddof=1` trong CSV/Markdown summary.
3. **Lệch số cột giữa các file scaler cũ:** `data/preprocess/standard_scaler.pkl` và `models/scaler.pkl` fit 30 cột (bỏ `pm2.5`), trong khi `outputs/checkpoints/global/scaler_12stations_multivariate.joblib` fit đủ 31 cột. Luôn dùng `ArtifactResolver` để bắt buộc khớp `scaler.n_features_in_ == ckpt.in_features`.

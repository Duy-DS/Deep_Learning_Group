# Nhật ký Bàn giao Dự án (`handoff.md`)

- **Thời điểm dừng gần nhất:** 2026-11-28 23:46 (+07:00)
- **Nhánh Git hiện tại:** `feat/BPM25_T0602_dagshub-dvc-mlflow` (tách từ `feat/BPM25_WP04_xai_integration`, commit gốc `9605ade8`)
- **Trạng thái phiên:** Đã hoàn tất cài đặt, mã nguồn `src/mlops/`, test TDD (11/11 pass), khởi tạo DVC subdir (`dvc.yaml`, `dvc.lock`, `data/raw.dvc`) và **commit + push lên GitHub** — chờ điền token DagsHub thật vào `.env` để đẩy dữ liệu/model lên DagsHub vào ngày mai.

---

## 1. Đã hoàn thành trong phiên này
- **Chuyển nhánh & môi trường:**
  - Tạo nhánh `feat/BPM25_T0602_dagshub-dvc-mlflow`.
  - Cài đặt `dvc==3.67.1`, `dvc-s3==3.3.0`, `dagshub==0.7.3`, `pytest==9.2.0` vào `.venv` (đi kèm `mlflow==3.18.0`, `python-dotenv==1.2.4` đã có sẵn).
  - Bổ sung đầy đủ thư viện vào [requirements.txt](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/requirements.txt).
- **Cấu hình DVC & Bảo mật trong `course_project/`:**
  - Gỡ khỏi Git index (giữ nguyên file trên ổ cứng) các dữ liệu/checkpoint nặng (`data/raw/`, `data/preprocess/`, `outputs/checkpoints/`) và gia cố [.gitignore](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/.gitignore) (chặn `.env`, `.dvc/config.local`, `mlruns/`, `*.pt`, `*.pth`, `data/raw/*.csv`, `data/preprocess/*.csv`).
  - Khởi tạo DVC thư mục con (`dvc init --subdir` trong `course_project/`) để tách biệt với monorepo gốc `Deep_Learning_Group`.
  - Tạo `data/raw.dvc` (12 file raw CSV, 32.5 MB), dựng [dvc.yaml](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/dvc.yaml) với 7 stages không trùng lặp output (`preprocess → pretrain_h24 → {finetune_h24, ablation, xai_shap, xai_ig} → mlops_sync`), và tạo `dvc.lock` khóa toàn bộ artifacts hiện có.
  - Thêm mục `mlops:` vào [configs/default.yaml](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/configs/default.yaml) và mẫu [.env.example](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/.env.example).
- **Phân hệ OOP `src/mlops/` (100% OOP, Pydantic v2, Docstring Tiếng Việt):**
  - [src/mlops/config.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/mlops/config.py): `MLOpsConfig`, `MLOpsExperimentsConfig`, `MLOpsRegistryConfig`.
  - [src/mlops/dvc_setup.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/mlops/dvc_setup.py) & [scripts/setup_dagshub_dvc.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/scripts/setup_dagshub_dvc.py): tự cấu hình DVC remote (S3/HTTPS) trỏ kho DagsHub riêng, tách token vào `.dvc/config.local`.
  - [src/mlops/tracker.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/mlops/tracker.py): `DagsHubMLflowTracker` (kết nối MLflow DagsHub + tự fallback SQLite cục bộ khi offline).
  - [src/mlops/sync_experiments.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/mlops/sync_experiments.py): `ExperimentSyncer` đồng bộ không xâm lấn (Zero-Conflict) 3 MLflow Experiments (`BPM25_Global_Pretraining`, `BPM25_Station_Finetuning`, `BPM25_Ablation_And_XAI`), dựng lại epoch loss curves từ `outputs/logs/*.csv`, đóng gói `(checkpoint + scaler + manifest)` vào Model Registry, chống đẩy trùng qua `sync_fingerprint`.
  - [src/mlops/artifact_resolver.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/mlops/artifact_resolver.py): `ArtifactResolver` nạp chuẩn `(model, scaler, feature_cols, metadata)` với fallback Local → DVC → MLflow và chặn lỗi lệch số chiều scaler.
  - [tests/test_mlops.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/tests/test_mlops.py): **11/11 test pass**, đồng thời xác minh nạp thành công cả 4 checkpoint thật (`lstm`, `dlinear`, `informer`, `patchtst` tại `H=24`, `D=31`).

---

## 2. Việc cần làm tiếp ngay vào ngày mai (Next Steps)

### Bước A — Kết nối kho DagsHub riêng & đẩy dữ liệu/model hiện tại
```powershell
cd d:\HOCTAP\repo\Deep_Learning_Group\course_project

# 1. Tạo tệp .env từ .env.example và điền DAGSHUB_OWNER, DAGSHUB_REPO, DAGSHUB_USER_TOKEN thật
Copy-Item .env.example .env

# 2. Thiết lập DVC remote trỏ tới kho DagsHub riêng (token lưu cục bộ ở .dvc/config.local)
..\.venv\Scripts\python.exe scripts/setup_dagshub_dvc.py

# 3. Đẩy dữ liệu & 138 checkpoints lên DagsHub DVC Storage
..\.venv\Scripts\dvc.exe push

# 4. Đồng bộ toàn bộ experiments (Pretrain 3 seeds + epoch curves, Fine-tuning 12 trạm, Ablation, XAI) & Model Registry lên DagsHub MLflow
..\.venv\Scripts\python.exe -m src.mlops.sync_experiments --config configs/default.yaml
```

### Bước B — Quy trình khi bạn cùng nhóm train xong model mới ở nhánh khác
1. Merge nhánh train mới của bạn cùng nhóm (hoặc copy bộ `outputs/checkpoints/`, `outputs/logs/`, `outputs/reports/`, `outputs/ablation/` mới sang).
2. Khóa phiên bản DVC mới và đẩy lên DagsHub:
   ```powershell
   ..\.venv\Scripts\dvc.exe commit -f
   ..\.venv\Scripts\dvc.exe push
   ```
3. Đồng bộ ngay các kết quả + model mới lên DagsHub MLflow Model Registry (tự động chỉ đẩy phần thay đổi nhờ `sync_fingerprint`):
   ```powershell
   ..\.venv\Scripts\python.exe -m src.mlops.sync_experiments --config configs/default.yaml
   ```

### Bước C — Các hạng mục mở rộng tiếp theo
- Commit sạch các thay đổi trên nhánh `feat/BPM25_T0602_dagshub-dvc-mlflow` (chú ý kiểm tra `git status` để giữ riêng các thay đổi cũ ở `01_eda.ipynb` / `outputs/eda/` nếu chưa muốn gom chung commit).
- Chuyển WP04 XAI (`shap_explainer.py`, `ig_explainer.py`, `02_xai_analysis.ipynb`) sang nạp model + scaler bằng `ArtifactResolver` để triệt tiêu lỗi dữ liệu chưa scale (xem chi tiết tại [lessons.md](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/docs/dev-logs/lessons.md)).
- Triển khai WP05 Streamlit Dashboard ([src/app/main.py](file:///d:/HOCTAP/repo/Deep_Learning_Group/course_project/src/app/main.py)) và `Dockerfile` (`T0503`).

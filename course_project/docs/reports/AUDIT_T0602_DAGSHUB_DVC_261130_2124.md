# Báo cáo kiểm toán độc lập — BPM25_T0602_AUDIT
- **Đề tài:** `DL-PM25-BJ` (`beijing-pm25-deeplearning`)
- **Task:** `BPM25_T0602_AUDIT`
- **Thời điểm:** 2026-11-30 21:24 (`YYMMDD_HHMM`: `261130_2124`)
- **Người thực hiện:** Đinh Thái Toàn
- **Nhánh kiểm tra:** `feat/BPM25_T0602_dagshub-dvc-mlflow`
- **HEAD kiểm tra:** `1ca9f14`
- **Phạm vi:** read-only audit và kiểm thử không phá hủy. Không merge, commit, push, stash hoặc xóa workspace.

## Kết luận điều hành
**Không khuyến nghị merge ngay vào Kaggle.** Phân hệ DVC/MLflow có cấu trúc và test tốt, nhưng có blockers rõ ràng: thiếu notebook Kaggle/Colab đã yêu cầu, `dagshub.init()`/Kaggle Secrets không được tích hợp, fallback offline chỉ xử lý thiếu token chứ không xử lý lỗi mạng sau khi dùng remote URI; `DVC` raw pointer đang ở vị trí không khớp stage output (`data/raw.dvc` ở project root thay vì stage `data/raw` hợp lệ hoặc pointer `data/raw/.git` bên trong thư mục dữ liệu được DVC quản lý); pipeline stage declaration/lock tái tạo và kiểm chứng; T0602 làm mất PeakShapeLoss/peak diagnostics và các khóa checkpoint/Informer đã có trên nhánh WP03 audit; 139 CSV outputs đang tracked.

## Bằng chứng bước 1 — workspace và phân kỳ
- Trước khi checkout: branch `fix/BPM25_T0305_wp03-training-audit`, HEAD `26b0ca3`; working tree có untracked từ trước, bao gồm `../.vscode/`, `backups_test/`, `data/preprocess_test/`, `mlruns_test/`, `outputs_test/`, cùng các kết quả/backup cũ trong `outputs/`. Không có thay đổi tracked. **Không stash** vì không có thay đổi tracked và không đụng stash cũ; toàn bộ untracked được giữ nguyên.
- `git fetch --all --prune` thành công; checkout local tracking branch `feat/BPM25_T0602_dagshub-dvc-mlflow` từ `origin/feat/BPM25_T0602_dagshub-dvc-mlflow`.
- Log 10 commit cuối được đọc; HEAD nhánh audit hiện tại trong refs là `26b0ca3`, nhánh T0602 là `1ca9f14`.
- `git merge-base` xác nhận hai nhánh **không có merge-base**; `git rev-list --left-right --count audit...T0602` trả `0 1`. Audit HEAD là tổ tiên theo commit graph của T0602; T0602 có 1 commit mới hơn. Điều này không đồng nghĩa code tương đương: commit T0602 đã phục hồi/đổi nhiều files nội dung cũ và loại mất WP03 guardrails của audit HEAD. Cần phân biệt commit graph với code ancestry/cherry-pick.
- Không thực hiện merge thử vì yêu cầu read-only. Do không có merge-base, Git merge thông thường có thể coi hai lịch sử là unrelated; phải đo conflict trong sandbox/temp clone độc lập nếu cần kết quả file-by-file đáng tin cậy. Không suy đoán danh sách conflict từ diff hai tree.

## Bằng chứng bước 2 — DagsHub, DVC, Kaggle
### DagsHub và MLflow
- `src/mlops/config.py` đọc YAML + `.env` + `os.environ`; ưu tiên env process trước `.env`, sau đó YAML. Key được hỗ trợ: `DAGSHUB_OWNER`, `DAGSHUB_REPO`, `DAGSHUB_USER_TOKEN`/`DAGSHUB_TOKEN`, `MLFLOW_TRACKING_URI`, `MLFLOW_OFFLINE_FALLBACK`.
- `DagsHubMLflowTracker.configure()` thiết lập `MLFLOW_TRACKING_USERNAME=owner`, `MLFLOW_TRACKING_PASSWORD=token` và remote URI khi đủ credential; nếu thiếu token và `offline_fallback=true` thì chọn local SQLite `sqlite:///mlruns/mlflow.db`. Dry-run offline với cấu hình thiếu secrets xác nhận URI local và `is_remote=False`; thao tác chỉ tạo thư mục trong `TemporaryDirectory`, không thay đổi repo.
- Không thấy token thật hardcode trong code/config/notebook. `.env` và `.dvc/config.local` được ignore; `.env.example` chỉ có giá trị placeholder.
- **Giới hạn quan trọng:** fallback chỉ chọn local lúc thiếu credential. Nếu credential có mặt nhưng remote mất mạng, `sync_all()` gọi trực tiếp API MLflow; không có bắt `ConnectionError`/timeout rồi chuyển URI local và retry. Vì vậy không thể khẳng định “tự fallback khi offline/network drop”. Không có `dagshub.init(...)` hay adapter `kaggle_secrets.UserSecretsClient`; Kaggle Secrets cần được ánh xạ thủ công vào env trước khi chạy.
- DVC/MLflow sync sau huấn luyện tách khỏi `training_loop.py`/`fine_tune.py`; phải gọi bước đồng bộ tường minh.
- Cảnh báo nghiêm trọng: `scripts/sync_dagshub.py` chạy mặc định `publisher.run()` với DVC commit/push, MLflow sync, champion promotion và mirror Git lên nhánh hiện tại **cùng `main` của DagsHub**. Không chạy lệnh này trên dữ liệu thử nghiệm hoặc trước khi duyệt. `dry_run=True` trong `DagsHubPipelinePublisher.run()` không thực thi `dvc commit/push` hay Git push.

### DVC
- `.dvc/config` trỏ remote `dagshub` đến `s3://dvc`, endpoint `https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning.s3`; phần xác thực được thiết kế để lưu local-only. URL remote phù hợp quy ước S3 của DagsHub theo cấu hình repo.
- Có `data/raw.dvc` với hash `13a1fa98...`, 12 files, 32,508,303 bytes; không có pointer `data/raw/.git` hay directory pointer. `dvc.yaml` tham chiếu `data/raw` như dependency directory. Cần xác minh metadata/pointer này bằng `dvc status` trên checkout/cache thích hợp; `data/raw.dvc` ở project root là file pointer thường dùng cho một file tên `raw` tại project root, không phải tên chuẩn để version directory `data/raw`. Chưa chạy `dvc status/pull` để tránh ghi cache/workspace.
- `.gitignore` bỏ qua CSV ở raw/preprocess, nên pattern bảo vệ có; nhưng `data/raw.dvc` không tự đảm bảo data objects đã được push lên remote. Cần xác minh remote object availability và khớp hash trên máy sạch/Kaggle.
- `dvc.yaml` stage pretrain_h24 khai báo bốn mô hình và H24; stage ablation khai báo artifacts nhiều horizon nhưng DVC dependency/outputs thiếu nhiều output reports/CSV tương ứng để cache graph tái lập đầy đủ. `dvc.lock` ghi params/stage snapshots cũ (ví dụ PatchTST RevIN true, MSE), không nên xem là lock mới nhất nếu config/code HEAD khác; cần `dvc repro`/lock refresh có chủ đích.
- Không thể khẳng định `dvc pull/push` hoạt động trên Kaggle chỉ bằng đọc cấu hình; cần token/secret, remote tồn tại, network và objects đã push. Không thực hiện `dvc pull/push` vì là thao tác network/cache/write.

### Kaggle/Colab
- Không có `notebooks/kaggle/*` hoặc `notebooks/colab/*` trong tree branch đã checkout. Chỉ có `notebooks/01_eda.ipynb`, `notebooks/02_xai_analysis.ipynb`.
- Không có cell download `python scripts/download_data.py --output-dir data/raw`, khởi tạo `/kaggle/working/course_project`, hoặc export CSV/backup zip cho Kaggle trong notebooks. Vì notebook Kaggle không tồn tại nên không thể nghiệm thu các bug-fix đó.
- Không thấy `kaggle_secrets`/`UserSecretsClient` trong source/notebooks.

## Bằng chứng bước 3 — regression guardrails
| Lá chắn | Kết quả audit trên T0602 |
|---|---|
| WP04 | `src/xai/ig_explainer.py` và `src/xai/shap_explainer.py` còn mã nguồn, không rỗng; test XAI tồn tại. So sánh theo names giữa audit và T0602 cho thấy hai path XAI không khác. |
| PeakShapeLoss/metrics | **Regression:** không tìm thấy `PeakShapeLoss`, `loss_type`, `peak_alpha`, `spike_mae_ugm3`, `peak_capture_ratio`, `range_ratio` trong `training_loop.py`, `utils_metrics.py`, `fine_tune.py` trên T0602; default config dùng `MSELoss`. Nên giữ phần peak port từ audit. |
| Informer unfreeze | **Regression:** `configure_trainable_layers()` chứa keyword substring trần `projection` cho Informer cả wrappers và baseline. Điều này có thể khớp projection Q/K/V/O trong attention encoder, trái guardrail `projection.0`/`projection.3` đã kiểm chứng trên audit. |
| Checkpoint seed | **Regression:** resolver WP03 trả tên canonical `{model}_{mode}_H{horizon}_pretrained.pt`, bỏ qua `_seed{seed}`. Cần giữ resolver seed-aware/metadata provenance từ audit. |
| Horizons, features, tensor | Cấu hình chứa `lookback=96`, `all_horizons=[24,48,96,192]`, 12 stations, `include_wind_onehot=true` và comment D=31; test baseline/XAI cũng dùng D=31. Không tìm thấy suite WP03 test cho mọi 4 models × 4 horizons ở tests branch T0602. Contract runtime không được kiểm thử lại toàn bộ trong phiên này. |
| RevIN | Config đặt PatchTST `use_revin=true`, Informer/LSTM wrappers `use_revin_wrapper=true`; khác default/tinh chỉnh audit (RevIN false). Đây là thay đổi cấu hình có tác động kỹ thuật, cần đối chứng rõ và giữ metadata/checkpoint nhất quán. |
| Git hygiene | `git ls-files '*.pt' '*.pth' '*.csv'` đếm **139 CSV**, tổng byte working tree hiện diện khoảng **200,640 bytes**; không thấy `.pt/.pth` tracked trong truy vấn này. Outputs CSV gồm EDA, ablation, fine-tune logs và pretrain summary. Đây vẫn là output/experiment data nên làm bẩn Git; nên lưu trữ phù hợp hoặc DVC/MLflow, không merge trạng thái pollution. `.gitignore` trên T0602 chặn `.pt`, một số CSV raw/preprocess, secret; thiếu rule tổng quát `*.csv`, `*.pkl`, `*.zip`, `.dvc` raw placement needs repair. |
| Conflict markers | Không tìm thấy marker `<<<<<<<`, `=======`, `>>>>>>>` trong các file code/config được rà soát. Kết quả grep Markdown/YAML có các đường kẻ/bảng và không được coi là marker conflict nếu không nằm trong cấu trúc merge marker thực. |
| Leakage | `src/data_pipeline/preprocess.py:scale_splits()` gọi `scaler.fit(splits['train'][feature_cols])`, rồi transform từng split; phù hợp fit-on-train tại đoạn được đọc. Không thực thi preprocessing/tái kiểm toán imputation/split đầu-cuối. |
| OOP/docstring | Các module `src/mlops/` có class OOP, docstring tiếng Việt đáng kể; một số module có hàm module-level, thuật ngữ/comment tiếng Anh và không đạt khẳng định 100% docstring/comment tiếng Việt. |

### Conflict và khuyến nghị giữ code
- `git diff --name-status audit T0602` cho thấy thay đổi đáng kể ở `configs/default.yaml`, `training_loop.py`, `fine_tune.py`, `run_ablation.py`, `utils_metrics.py`, `src/data_pipeline/preprocess.py`, tests, docs và file hygiene/artifacts. Đây là các vùng có nội dung cùng trách nhiệm nhưng lịch sử không có merge-base.
- Không thể đảm bảo tên file chính xác sẽ conflict marker vì chưa chạy merge trong sandbox. **Các file chắc chắn cần review thủ công/ưu tiên đối chiếu:** `configs/default.yaml`, `training_loop.py`, `fine_tune.py`, `run_ablation.py`, `utils_metrics.py`, `src/data_pipeline/preprocess.py`, `tests/*`, `.gitignore`, `requirements.txt`, `dvc.yaml`, `dvc.lock`.
- Giữ T0602 cho phần mới `src/mlops/`, `.dvc/config` công khai, config MLOps, sync/registry và DVC metadata sau khi sửa hygiene. Giữ từ audit cho PeakShapeLoss/metrics, Informer selector hẹp, seed-aware resolver và test guardrails. Giữ WP04 non-empty hiện có; không ghi đè bằng phiên bản rỗng/khác chưa kiểm chứng.

## Bước 4 — kiểm thử không phá hủy
- `python -m py_compile` trên các module `src/mlops/*.py`, `scripts/*.py`, `training_loop.py`, `fine_tune.py`, `run_ablation.py`, `utils_metrics.py`, `src/data_pipeline/*.py`: thành công (`PY_COMPILE_OK`).
- `python -m pytest -q tests/test_mlops.py tests/test_xai_mlops.py`: **57 passed, 1 failed**. Failure duy nhất: `test_resolve_dvc_executable_finds_venv_sibling` giả định executable DVC tồn tại; trong interpreter hiện hành `resolve_dvc_executable()` fallback chuỗi `dvc` không nằm trên PATH. Các test về secret-safe commands, offline fallback, tracker remote config, DVC pull mock và publisher dry-run chạy qua. Không có thao tác push/pull thật.
- Offline dry-run tracker với env credential được tạm gỡ và khôi phục sau kiểm tra: `OFFLINE_TRACKER_OK remote=False uri_scheme=sqlite created_only_temp_mlruns=True`. Chỉ dùng thư mục temporary.
- `python -m src.mlops.sync_experiments --help` và `python scripts/sync_dagshub.py --help`: không hoàn tất trong console không UTF-8 do `UnicodeEncodeError` khi in mô tả tiếng Việt; chạy với `PYTHONIOENCODING=utf-8` thì cả hai trả help thành công. Không kích hoạt tác vụ đồng bộ.
- `git diff --check`: không lỗi whitespace tracked.

## Trả lời 3 câu hỏi
### Câu 1 — Mức độ hoàn thiện T0602
**Chưa đủ chứng cứ để nói ổn định cho Kaggle; chưa khuyến nghị chạy huấn luyện Kaggle từ HEAD này.** Ưu điểm: config/env tách secrets, local fallback khi thiếu token, DVC S3 remote, post-run MLflow sync, tests offline/dry-run và artifacts resolver có khả năng DVC pull. Blockers: không có notebook Kaggle/Colab, không lấy Kaggle Secrets, không fallback khi remote network/auth lỗi sau khi cấu hình credential, raw pointer placement nghi vấn và objects chưa được xác thực trên remote; DVC lock/config lệch snapshot; 139 CSV output tracked; test hiện có 1 failure môi trường DVC executable; và guardrails WP03 (peak/Informer/seed) regress.

### Câu 2 — Rủi ro khi merge và file xung đột
**Nguy cơ xung đột ngữ nghĩa cao; file overlap cần xử lý thủ công** là `configs/default.yaml`, `training_loop.py`, `fine_tune.py`, `run_ablation.py`, `utils_metrics.py`, `src/data_pipeline/preprocess.py`, `tests/*`, `.gitignore`, `requirements.txt`, cùng `dvc.yaml`/`dvc.lock` nếu lấy cả pipeline metadata. Vì nhánh audit là ancestor commit theo graph nhưng không có merge-base, không có cơ sở để tuyên bố danh sách conflict vật lý chính xác mà không thử merge sandbox; không thử merge theo yêu cầu read-only. Ưu tiên code guardrail của audit cho WP03 và module MLOps mới của T0602 có chọn lọc.

### Câu 3 — Chiến lược
**Không merge nguyên nhánh fix vào T0602 để chạy Kaggle ngay.** Ưu tiên tạo nhánh tích hợp chung từ commit audit đã được push, port chọn lọc `src/mlops/`, DVC config/pipeline và tests từ T0602; giữ source WP03 guardrails; thêm Kaggle notebook/secret bootstrap; sửa DVC pointer/lock/CSV hygiene; kiểm chứng `dvc pull` trên workspace sạch, remote MLflow online/offline và toàn tuyến Kaggle dry-run. Chỉ sau đó mới merge tích hợp vào nhánh đích đã được nhóm thống nhất. Nếu mục tiêu là giữ T0602 làm nhánh đích, đưa phần WP03 guardrail sang T0602 bằng patch/cherry-pick có chọn lọc sau khi có kế hoạch xử lý history, không merge nguyên lịch sử một cách mù quáng.

## Workspace, files và giới hạn
- Đã giữ nguyên untracked trước audit: `backups_test/`, `data/preprocess_test/`, `mlruns_test/`, `outputs_test/`, `../.vscode/`; các untracked artifacts khác dưới `outputs/` cũng không bị xóa hay stage.
- Chỉ tạo báo cáo này và dev-log cùng phiên; không chỉnh source/config, không chạy `dvc pull/push`, không chạy publisher sync, không merge/commit/push.
- Bằng chứng chi tiết về nhánh, lệnh, test và khuyến nghị lưu trong report này.

# Báo cáo nghiệm thu đối chiếu WP03 — Peak Capture và Training Audit
- **Mã đề tài:** `DL-PM25-BJ` (`beijing-pm25-deeplearning`)
- **Mã công việc:** `BPM25_T0301`–`BPM25_T0305` (kiểm toán đối chứng WP03)
- **Thời gian nghiệm thu:** 2026-11-29 19:36 (+07:00)
- **Người phụ trách WP03:** Đinh Thái Toàn
- **Người phụ trách WP04/đầu mối downstream:** Nguyễn Tấn Duy
- **Người lập biên bản kiểm toán:** Đinh Thái Toàn (đầu mối WP03; không hàm ý tác giả các commit được đối chiếu)
- **Nhánh hiện tại:** `fix/BPM25_WP03_sota-peak-capture`
- **Trạng thái:** `Ready for Review` — không merge/cherry-pick, không huấn luyện bổ sung.
- **Bằng chứng kiểm thử:** `python -m pytest -q tests/test_wp03_sota_fixes.py` — **55 passed, 32 warnings, 48.50s** trên môi trường hiện tại.

> Phạm vi số liệu gồm kết quả đã lưu trong repository, không chạy lại huấn luyện. Các số liệu tuyệt đối giữa hai nhánh chỉ đối chiếu được khi cùng tập dữ liệu, scaler, split, horizon và giao thức; log/results của nhánh kiểm toán không được track nên không đủ căn cứ lập bảng apples-to-apples giữa nhánh.

---

## Phần 1 — Metadata & Commit Lineage
### 1.1 Tình trạng Workspace và chuyển nhánh
Trước khi chuyển nhánh, workspace ở `fix/BPM25_T0305_wp03-training-audit`, trỏ tới `origin/fix/BPM25_T0305_wp03-training-audit`. Có một hạng mục không được track bên ngoài `course_project`: `../.vscode/`. Không có thay đổi đã track hoặc thay đổi chưa commit trong `course_project`. Hạng mục `.vscode/` được giữ nguyên, không stash và không xóa.

Đã chạy `git fetch --all --prune`, cập nhật remote-tracking branch và checkout thành công `fix/BPM25_WP03_sota-peak-capture`. Không có thao tác merge hay huấn luyện. Khi kiểm tra trạng thái cuối phiên, còn các mục untracked khác: `backups_test/`, `data/preprocess_test/`, `mlruns_test/`, `outputs_test/`, backup ZIP/thư mục giải nén, export CSV và một số ảnh/JSON trong `outputs/reports/`; không xóa hoặc sửa chúng. Vì không có baseline status trước checkout chi tiết để xác định lịch sử các mục này, không gán nguyên nhân tạo ra.

### 1.2 Commit lineage
| Thuộc tính | Nhánh Training Audit | Nhánh Peak Capture |
|---|---|---|
| HEAD | `e49dcb54aa079ebb1330f86224e02c52beee66f2` | `3810e1647800777430fa7c26470f1d233deed606` |
| HEAD rút gọn | `e49dcb5` | `3810e16` |
| Commit cha trực tiếp | `e8556564c3bc6096b63dce2cc528b2988d478dc2` | `3aed7193c427249b775ab190db6d05e4dcb77253` |
| Thông điệp HEAD | `up bang chung thuc nghiem` | `[BPM25_T0305] data(wp03): update trained checkpoints (88 global + 48 station) and full 3-seed Ablation RQ1/RQ2 reports` |
| Quan hệ | `git merge-base` trả exit code 1, không tìm thấy tổ tiên chung; `git rev-list --left-right --count` cho `88 72`. Hai nhánh đã phân kỳ sâu, không thể xem như một patch nhỏ kế tiếp nhau. |

**Lưu ý lineage:** commit audit gốc có mặt trong đồ thị hiện tại, nhưng mã nguồn của HEAD audit khác biệt đáng kể so với peer branch. Không dùng cách gọi “base commit” theo nghĩa trực tiếp cha của peer; hai SHA trên là HEAD độc lập và không có merge-base. Không phát sinh merge-base sau fetch.

### 1.3 Phạm vi file thay đổi
Đối chiếu `git diff fix/BPM25_T0305_wp03-training-audit..fix/BPM25_WP03_sota-peak-capture`, toàn repository hiển thị thay đổi rất lớn, chủ yếu do lịch sử hai nhánh không còn tổ tiên chung (diff báo cả nội dung ngoài WP03, bao gồm BTL01). Với phạm vi kỹ thuật WP03, các thay đổi quan trọng trong peer branch so với audit HEAD:

- **Khác biệt code/contract:** `.gitignore`, `configs/default.yaml`, `training_loop.py`, `fine_tune.py`, `utils_metrics.py`, `src/data_pipeline/preprocess.py`, `src/xai/ig_explainer.py`, `src/xai/shap_explainer.py`; xóa `scripts/download_data.py`, `scripts/restore_backup.py`; loại bỏ hỗ trợ một số giới hạn batch và tích hợp MLflow khỏi pipeline.
- **Peer bổ sung bằng chứng:** `docs/bug-fixes/261126_2325_wp03_sota_underfitting_peak_fix.md`, bộ CSV `outputs/reports/global_pretrain_runs_*` và `global_pretrain_summary_*`, checkpoints `.pt`, logs CSV, kết quả ablation và báo cáo XAI.
- **Audit HEAD:** các file kết quả huấn luyện/checkpoint/log tương ứng không được track; nhiều báo cáo kiểm toán/WP04 trước đó đã bị xóa ở peer HEAD.
- **Rủi ro hygiene:** peer HEAD track **136 file `.pt/.pth`, 167 file `.csv`, 29 file trong `data/raw`/`data/preprocess`, 12 file `__pycache__/*.pyc`**. Đây là vi phạm trực tiếp Git Pollution Red Line; `.gitignore` hiện tại thiếu các rule chặn CSV, dữ liệu, log, artifact, bytecode và các thư mục backup/outputs test.
- **Untracked workspace cần giữ nguyên:** trạng thái cuối phiên còn `../.vscode/`, `backups_test/`, `data/preprocess_test/`, `mlruns_test/`, `outputs_test/`, backup ZIP/thư mục giải nén, export CSV và ảnh/JSON báo cáo. Không đưa các mục này vào thay đổi báo cáo, không xóa/stash, và không thể xác nhận chúng xuất hiện sau test hay đã tồn tại từ trước.

---

## Phần 2 — Phân tích Kỹ thuật Chi tiết (Code & Architecture Review)

| Tiêu chí | `fix/BPM25_T0305_wp03-training-audit` | `fix/BPM25_WP03_sota-peak-capture` | Nhận xét / quyết định |
|---|---|---|---|
| **Peak Capture / Loss** | Nhánh audit có giao thức training/evaluation nhưng không có result artifacts tracked để xác thực loss/metric cuối cùng trong code trên nhánh. | `PeakShapeLoss`: weighted squared error theo `ReLU(y - 0.84)` với `peak_alpha=0.15`, `max_weight=3.0`, cộng temporal first-difference MSE hệ số `0.05`. `MSELoss` vẫn dùng không trọng số để chọn/ghi nhận metric test. Metric spike chuyển đổi bằng target scaler sang µg/m³; ngưỡng `>=150`; có `peak_capture_ratio` và `range_ratio`. | Cải thiện khả năng quan sát đỉnh và có loss nhắm trực tiếp vào đỉnh/dốc. Không thể kết luận “không làm méo mean” chỉ từ code; cần theo dõi MSE/MAE thường, bias/mean dự báo và peak metrics đồng thời. Báo cáo GPU 12 trạm cho thấy các trade-off phụ thuộc horizon/model; loss có thể cải thiện bắt đỉnh nhưng không phải model nào cũng giảm MSE. |
| **RevIN & chuẩn hóa kép** | Hợp đồng scaler/RevIN của nhánh audit không có artifacts để kiểm tra lại thực nghiệm trực tiếp. | WP01 scale đầu vào toàn cục; cấu hình tắt RevIN mặc định trên PatchTST/Informer/LSTM/DLinear (`use_revin=false`, wrapper false). RevIN chọn lọc 11 kênh liên tục vẫn có thể bật tùy chọn; wrapper có inverse scale mean/std. | Peer giảm nguy cơ double normalization theo cấu hình mặc định. Tuy nhiên, không bật RevIN trong checkpoint chuẩn là một lựa chọn thực nghiệm chứ không phải hợp đồng loại bỏ hẳn RevIN. Kiểm tra kỹ checkpoint metadata khi load old/new state. |
| **Checkpoint resolver & seed** | Không có evidence đủ để khẳng định behavior checkpoint ở nhánh audit. | Resolver nhánh WP03 trả checkpoint canonical không gắn seed (`{model}_{mode}_H{horizon}_pretrained.pt`) dù nhận `seed`. `TrainingPipeline` ghi checkpoint canonical bằng cách copy checkpoint seed có `best_val_score` tốt nhất. Với nguồn WP02, tên candidate có seed. `scripts/train.sh` chuyển seed đầu tiên từ `--seeds` sang fine-tuning. | **Seed không được áp dụng tới checkpoint WP03**: lựa chọn global tốt nhất có thể thuộc seed bất kỳ, trong khi fine-tune được đóng dấu seed đã yêu cầu; nhãn seed không khớp provenance. Cần ghi rõ `source_seed` từ metadata/canonical, seed fine-tune độc lập và đường dẫn checkpoint, hoặc resolver theo checkpoint seed cụ thể nếu thiết kế yêu cầu. |
| **Informer unfreeze** | `_get_head_keywords('informer')` ở audit HEAD dùng selector hẹp `projection.0` / `projection.3` cùng decoder/head; không chọn các projection của encoder. | Peer dùng keyword `projection` dạng substring. Các tên `encoder_layers.*.self_attn.query_projection`, `key_projection`, `value_projection`, `out_projection` đều chứa substring này nên bị mở khóa khi `freeze_backbone=True`. `decoder_layers` cũng được mở theo keyword riêng. | **Mở khóa quá rộng:** khác biệt trực tiếp so với audit HEAD, có thể cập nhật Q/K/V/O trong encoder. Sửa selector theo module path/head được duyệt và kiểm tra danh sách trainable names bằng test. |
| **Tensor contract [B,96,D] → [B,H,1]** | Không thể đối chiếu runtime của nhánh audit từ artifacts. | PatchTST, Informer, DLinear, LSTM nhận input 31 biến multivariate / 1 biến univariate; smoke tests parameterize cả 4 horizons `{24,48,96,192}` và kiểm tra shape/gradient. `PatchTST` có exogenous patch fusion và trả `[B,H,1]`. | Hợp đồng tensor được kiểm chứng trong suite. Mặc định cấu hình `D=31` (15 biến cơ sở + 16 one-hot gió); D=15 chỉ xảy ra nếu WP01 data thiếu wind one-hot, tức không phải hợp đồng thực nghiệm chuẩn. |
| **WP04 SHAP/IG, WP05** | Bằng chứng kiểm tra tương thích không còn nằm trong nhánh audit hiện tại để chạy lại. | Test suite có kiểm tra state dict `strict=True` với constructor dùng bởi WP04/WP05 và parity ONNX. Tài liệu bug-fix ghi nhận test IG/SHAP; tuy nhiên tại peer HEAD hai file `src/xai/ig_explainer.py`, `src/xai/shap_explainer.py` đều tồn tại kích thước **0 byte**, diff là xóa toàn bộ mã 592/612 dòng; các báo cáo WP04 liên quan cũng bị xóa. | **Không tương thích WP04 ở trạng thái mã hiện tại:** test suite mô phỏng loader XAI/strict state dict chứ không import/chạy explainer thật. File rỗng sẽ làm hỏng import downstream. Không chấp nhận merge nguyên trạng; phải khôi phục XAI module tương thích và chạy integration tests thực. |
| **Data leakage / 31 vs 30 / split** | Bản audit trước đó có cấu hình/validation nhưng không có data/artifacts tracked hiện hữu để xác nhận mẫu thực tế. | `preprocess.py`: chia theo mốc ngày tuyến tính trước imputation; imputation lấy median/mode từ Train và ffill trong từng split; encode 15 biến nền + 16 hướng gió = D=31. `scale_splits()` gọi `StandardScaler.fit(splits['train'][feature_cols])` rồi chỉ transform các split còn lại. | Cấu trúc quy trình scaler tránh leakage thống kê. Nhưng code hiện chia theo mốc ngày cố định `train` tới 2015-12-31, `train_dev` tới 2016-04-30, `dev` tới 2016-08-31, `test` còn lại, **không đảm bảo tỷ lệ chính xác 60/10/10/20** (và chia 4 đoạn tương ứng Train/Train-dev/Dev/Test). Cần kiểm tra/điều chỉnh protocol với WP01 trước khi chốt. |
| **Horizons & 3 seeds** | Theo phạm vi training audit, có hỗ trợ pipeline nhiều seed; kết quả không được track để so sánh. | Config có `all_horizons: [24,48,96,192]`, seeds `[42,1024,2026]`; bảng runs ghi đủ các seed ở mỗi horizon. H fine-tune được chạy/cấu hình riêng, artifacts thực tế được nêu là H24. | Global pretraining đã có 3 seeds × 4 horizons trên dữ liệu nhánh này; không đồng nghĩa fine-tuning được chứng minh trên toàn bộ horizons. |
| **OOP, docstring, markers, ignore** | Báo cáo audit tuân thủ một số quy định nhưng không thể suy rộng từ báo cáo sang code. | Models chính là class và có docstring tiếng Việt. Tuy nhiên `src/data_pipeline/preprocess.py` và `dataset.py` vẫn dùng hàm cấp module (không đạt 100% OOP theo AGENTS), một số docstring/comment/exception/schema còn tiếng Anh. Không thấy marker merge conflict thực trong file `.py/.yaml/.sh`; grep thô có đường kẻ `====` trong log/Markdown nên không coi là conflict. `.gitignore` vi phạm chính sách nghiêm trọng, hàng loạt artifact/data đã bị track. | Chưa đạt hiến pháp dự án. Ưu tiên dọn Git pollution ở một PR/hành động riêng có phê duyệt, không xóa artifact local hoặc lịch sử ngoài yêu cầu này. |

### 2.1 Đánh giá rủi ro kỹ thuật bổ sung
1. **Weighted loss không trực tiếp đổi mean dự báo tại inference**, nhưng gradient/early stopping làm thay đổi tham số nên phân phối dự báo có thể dịch; bằng chứng cần gồm mean bias, quantile/range và MSE/MAE song peak capture.
2. `target_mean`/`target_scale` lấy từ scaler theo feature 0 và metrics ordinary được tính trong z-score; `spike_mae_ugm3` chuyển đổi về physical scale. `peak_capture_ratio` dùng PM2.5 vật lý. Đây là metric spaces khác nhau, cần chú thích rõ.
3. Preprocessor định nghĩa đúng D=31 nhưng mốc time split không ratio-based. Cần xác minh WP01’s exact split semantics thay vì nhận định qua nhãn Train/Train-dev/Dev.
4. Báo cáo peak-fix cũ trên 3 trạm (`stride=24`, ít epochs) và báo cáo full GPU 12 trạm là hai giao thức khác nhau. Chỉ dùng bảng full GPU 12 trạm làm evidence chính cho nhánh hiện tại; không gộp số liệu thử CPU/3 trạm vào bảng đó.
5. MSE/MAE standard metrics là z-score không đơn vị. Bảng CSV đồng thời có RMSE/MAE µg/m³ và peak metrics µg/m³; không so chéo giữa MSE z², MAE z và các số physical.

---

## Phần 3 — Bảng So sánh Kết quả Thực nghiệm
### 3.1 Khả năng kiểm chứng hai nhánh
| Bằng chứng | Peak Capture branch | Training Audit branch |
|---|---|---|
| Seed-level CSV (MSE/MAE/Dev/peak) | Có: `outputs/reports/global_pretrain_runs_multivariate_H{24,48,96,192}.csv` | Không có tracked CSV; `git ls-tree` chỉ hiện `.gitkeep` trong `outputs/reports`, `outputs/logs`, `outputs/checkpoints` |
| Summary CSV 3 seeds | Có `global_pretrain_summary_multivariate_H*.csv` cho cả 4 H | Không có |
| Checkpoints/log train | Peer track 136 weights và 167 CSV tổng; không ghi log raw `.log` kiểm chứng runtime chi tiết | Không có tracked checkpoint/log |
| Scaler/run protocol định lượng trên cả nhánh | Checkpoint scaler và config/evidence được khai báo; không đối chiếu scaler byte-level với audit branch vì thiếu artifacts bên kia | Thiếu scaler/checkpoints |
| Kết luận apples-to-apples | **Không thể lập bảng so sánh định lượng hai nhánh.** Không điền số giả hoặc dùng báo cáo cũ làm kết quả audit branch. | **Không đủ bằng chứng.** |

Vì nhánh audit không có test MSE/MAE/Dev MSE theo seed tại HEAD, việc đặt hai giá trị cạnh nhau sẽ sai nguyên tắc Evidence-First. Bảng sau là **kết quả quan sát của peer branch**, không phải chênh lệch giữa hai nhánh. Chỉ số mean/std được tính từ ba hàng seed trong CSV (`ddof=1`), đồng nhất cùng split/evaluation implementation của artifact peer.

### 3.2 Kết quả peer branch — multivariate D=31, seeds [42,1024,2026]
| H | Model | Test MSE (z²), mean ± std | Test MAE (z), mean ± std | Dev MSE (z²), mean ± std | Spike MAE (µg/m³, mean) | Peak Capture (mean) |
|---:|---|---:|---:|---:|---:|---:|
| 24 | DLinear | 0.8209 ± 0.0147 | 0.6079 ± 0.0081 | 0.2116 ± 0.0038 | 84.32 | 66.33% |
| 24 | PatchTST | 0.8471 ± 0.0507 | 0.5865 ± 0.0113 | 0.1878 ± 0.0020 | 83.13 | 74.01% |
| 24 | Informer | 0.9473 ± 0.0865 | 0.6197 ± 0.0100 | 0.2031 ± 0.0051 | 86.52 | 69.77% |
| 24 | LSTM | 1.2226 ± 0.1372 | 0.7487 ± 0.0264 | 0.2370 ± 0.0175 | 107.92 | 73.64% |
| 48 | DLinear | 1.1105 ± 0.0005 | 0.7554 ± 0.0030 | 0.2530 ± 0.0036 | 107.30 | 59.46% |
| 48 | PatchTST | 1.2762 ± 0.0235 | 0.7647 ± 0.0047 | 0.2264 ± 0.0001 | 108.23 | 69.77% |
| 48 | Informer | 1.4403 ± 0.2530 | 0.8166 ± 0.0644 | 0.2453 ± 0.0126 | 108.18 | 70.54% |
| 48 | LSTM | 1.3777 ± 0.1178 | 0.8473 ± 0.0304 | 0.2719 ± 0.0049 | 118.75 | 66.46% |
| 96 | DLinear | 1.3813 ± 0.0486 | 0.8839 ± 0.0195 | 0.2976 ± 0.0225 | 130.66 | 53.72% |
| 96 | PatchTST | 1.4320 ± 0.0970 | 0.8725 ± 0.0034 | 0.2558 ± 0.0042 | 120.40 | 63.86% |
| 96 | Informer | 1.4432 ± 0.2454 | 0.8568 ± 0.0496 | 0.2610 ± 0.0105 | 126.89 | 55.52% |
| 96 | LSTM | 1.4604 ± 0.0566 | 0.9126 ± 0.0258 | 0.2794 ± 0.0113 | 130.05 | 59.14% |
| 192 | DLinear | 1.4771 ± 0.0233 | 0.9281 ± 0.0141 | 0.2803 ± 0.0009 | 132.63 | 48.49% |
| 192 | PatchTST | 1.4611 ± 0.0061 | 0.9243 ± 0.0132 | 0.2710 ± 0.0090 | 132.90 | 49.41% |
| 192 | Informer | 1.5755 ± 0.1599 | 0.9459 ± 0.0336 | 0.2649 ± 0.0034 | 132.45 | 45.74% |
| 192 | LSTM | 1.5446 ± 0.0007 | 0.9377 ± 0.0043 | 0.2947 ± 0.0027 | 147.42 | 47.12% |

**Diễn giải và tính đồng nhất thang đo:**
- CSV run-level xác nhận `D=31`, `num_seeds=3` ở mọi hàng trên, cùng horizon-specific file và cột `test_mse`, `test_mae`, `dev_mse`; MSE/MAE/Dev là không gian z-score (MSE đơn vị z²), do target transform trước evaluation. `spike_mae_ugm3` và `peak_capture` được tính sau inverse scaling từ target scaler.
- Có cột `test_rmse_ugm3`/`test_mae_ugm3` để tham chiếu thang vật lý. Không nên hiểu MAE z-score là µg/m³.
- Không có scaler/checkpoint nhánh audit để xác nhận cùng chính xác một scaler. Vì vậy không có apples-to-apples giữa nhánh; ngay cả khi metric names trùng nhau, giao thức/split/hash dữ liệu không thể xác thực đầy đủ.
- Summary được ghi mean/std trong CSV theo thống kê sample `ddof=1` cho Test MSE/MAE; Dev MSE được lưu mean nhưng summary không lưu std Dev. Dev mean ± std ở bảng này được tính lại từ ba seed-level rows để minh bạch.

---

## Phần 4 — Đánh giá Tổng hợp (Verdict)
### Kết luận
- **Peer `fix/BPM25_WP03_sota-peak-capture` tốt hơn về khả năng bắt đỉnh và bằng chứng định lượng hiện hữu:** có loss nhắm peak/slope, metric spike/peak/range, 3 seeds và bốn horizons. Kết quả peer cho thấy PatchTST có peak capture 74.0% tại H24 và 63.9% H96; không suy diễn đây là cải thiện so với training-audit branch do thiếu đối chứng.
- **Training audit branch tốt hơn một số guardrails implementation:** trong diff trực tiếp, Informer head unfreeze được khoanh bằng `projection.0`/`projection.3`, trong khi peer dùng substring rộng `projection`. Audit branch cũng giữ bảo vệ `.gitignore` nhiều hơn; peer làm mất các rule chặn artifact và track dữ liệu/trọng số.
- **Không nhánh nào đủ tiêu chuẩn merge ngay:** peer branch có regressions nghiêm trọng về Informer freeze granularity, XAI files rỗng và repo pollution; trạng thái audit branch không có thực nghiệm tracked để chứng minh hơn về accuracy.

### Chọn lọc để đưa vào nhánh chuẩn sau khi duyệt
1. **Có thể port sau kiểm chứng:** `PeakShapeLoss` cấu hình `0.15/0.05` và cap weight `3.0`; các metric diagnostics trong `evaluate()` (chỉ bổ sung, không thay thế metric chuẩn); multi-seed outputs/summary CSV; balanced seasonal validation nếu split semantics được xác nhận.
2. **Không port nguyên văn:** keyword `projection` cho Informer; checkpoint resolver WP03 không dùng seed provenance; thay đổi `preprocess.py` sang time cutoffs trước khi xác nhận 60/10/10/20; bất kỳ thay đổi `.gitignore` hiện tại.
3. **Chặn merge:** khôi phục SHAP/IG code đầy đủ và tài liệu XAI đã bị xóa; đưa weight/data/CSV/log ra khỏi Git tracking theo chính sách được phê duyệt, giữ artifact bằng backup nội bộ phù hợp; loại `.pyc` đã track.

---

## Phần 5 — Đề xuất Lộ trình Hợp nhất Tiếp theo
1. **Giữ branch làm read-only review cho tới khi được duyệt.** Tạo branch tích hợp riêng từ nhánh chuẩn đã chọn; không cherry-pick toàn bộ commit do hai nhánh phân kỳ và diff bao gồm rất nhiều thay đổi ngoài WP03.
2. **Khôi phục WP04 trước:** phục hồi non-empty `src/xai/ig_explainer.py` và `src/xai/shap_explainer.py` từ nguồn chuẩn; chạy import tests, Integrated Gradients/SHAP smoke test với checkpoint thực; assert đầu ra `[B,96,31]` và `strict=True` cho checkpoint WP03.
3. **Sửa fine-tune Informer freeze:** dùng selector theo module path/chính xác (`projection.0`, `projection.3`, decoder/head adapters được duyệt); thêm test xác nhận `encoder_layers.*.self_attn.*projection` bị frozen khi freeze, trainable count/name list đúng với kỳ vọng. Kiểm tra không fallback mở toàn mô hình khi không keyword match.
4. **Chuẩn hóa provenance checkpoint:** phân biệt `pretrain_seed`, seed fine-tune, canonical-best checkpoint, lưu nguồn seed/hash/config/scaler trong metadata; thêm test resolver đảm bảo seed không bị bỏ qua hoặc được ghi rõ lựa chọn best-of-seeds.
5. **Xác minh WP01 giao thức dữ liệu:** xác định split contract thật là tỷ lệ 60/10/10/20 hay time cutoff đã chốt. Nếu tỷ lệ là yêu cầu, đo row counts theo trạm và ratio, không fit scaler ngoài Train; dùng cùng tập/scaler cho cả nhánh đối chứng. Kiểm tra feature names/order để D=31 cố định, tránh silent D=15.
6. **Đối chứng khoa học có kiểm soát:** sau phê duyệt, chỉ chạy ma trận tối thiểu tương ứng các cấu hình cần so (cùng commit/data/scaler/split/model/hyperparameters/seeds/horizons, cùng test metric), không chạy train hàng loạt trước review. Tách `test` khỏi mọi model selection; báo MSE/MAE chuẩn + spike metrics µg/m³ và bias/mean prediction.
7. **Làm sạch hygiene có kế hoạch và backup:** khôi phục `.gitignore` đúng `AGENTS.md`, lập danh sách tracked files lớn, sao lưu artifacts cần thiết trước khi bỏ khỏi Git index. Không xóa data/checkpoints/stashes cũ một cách im lặng; xử lý riêng với chủ sở hữu repo.
8. **Kiểm định cuối:** chạy suite 55 tests cùng WP04 integration và pipeline leakage test; rà soát conflict markers trong code; xác minh không còn weight/data/output CSV bị track; bổ sung log/report và cập nhật trạng thái PR. Mọi đề xuất thay đổi schema/data contract cần chủ dự án phê duyệt.

### Evidence và phạm vi lệnh
- `git status --short --branch`, `git branch -a`, `git fetch --all --prune`, `git log -n 10 --oneline --graph`, `git rev-parse`, `git merge-base`, `git rev-list`, `git diff --stat/name-status`.
- Đọc trực tiếp: `configs/default.yaml`, `training_loop.py`, `fine_tune.py`, `utils_metrics.py`, `src/models/{patchtst,informer,lstm,dlinear}.py`, `src/data_pipeline/{preprocess,dataset}.py`, `scripts/{train,ablation}.sh`, `.gitignore`, các CSV run/summary và bug-fix report.
- Kiểm thử: `python -m pytest -q tests/test_wp03_sota_fixes.py` → `55 passed, 32 warnings in 48.50s`. Warnings gồm tracer warnings của ONNX export, không làm fail suite.
- Rà soát merge markers code/config không tìm thấy marker thực. Rà soát `.gitignore` qua `git ls-files` cho thấy policy bị vi phạm, không chỉ thiếu rule.
- Báo cáo này không đại diện cho xác nhận SHA/checkpoint/scaler của nhánh Training Audit nếu chưa có artifact tương ứng.

# Đặc Tả Thiết Kế Chi Tiết (`v3.4` — Codex Final Sign-Off): Beijing PM2.5 Atmospheric Observatory — WP05 & WP06

- **Ngày cập nhật:** 2026-11-25
- **Phiên bản:** `v3.4` *(Đóng 2/2 P2 cuối cùng về đồng bộ fixture barrier & phạm vi buffering proxy/Nginx từ [T0501_261125_0859.md](../../reports/T0501_261125_0859.md); 0 P1 còn mở)*
- **Dự án:** `DL-PM25-BJ` (`BPM25`) — Dự báo nồng độ bụi mịn $\text{PM}_{2.5}$ tại Bắc Kinh bằng Deep Learning, XAI & MLOps
- **Phạm vi nhiệm vụ:** WP05 (`T0501`, `T0502`, `T0504`) & WP06 (`T0503` Docker, `T0602`–`T0604` MLOps/Tài liệu & Triển khai Live VPS)
- **Người sở hữu:** Nguyễn Công Trí
- **Nhánh Git hiện tại:** `feat/BPM25_T0501_T0502_T0504_streamlit-dashboard` *(xuất phát từ `group/feat/BPM25_WP04_xai_integration`)*
- **Địa chỉ triển khai mục tiêu:** `https://pm25.joiboi.app` (VPS Azure `20.48.29.172`)

---

## 0. Sổ Quyết Định Đã Chốt & Ngoại lệ Có Phê duyệt (Decision Ledger)

| Hạng mục | Trạng thái | Quyết định đã chốt |
| :--- | :---: | :--- |
| **Hướng trình diễn UI/UX** | ✅ **Đã chốt** | **Phương án A — Beijing Atmospheric Observatory:** Bỏ hoàn toàn Streamlit; xây web độc lập React + TypeScript + Vite + Tailwind + ECharts + bản đồ khí quyển 12 trạm Bắc Kinh + trường hạt gió động `(u, v)` + 4 tab (`Map & Forecast`, `XAI Lab`, `Model Arena`, `CSV Sandbox`). |
| **Kiến trúc VPS & Docker (`T0503`)** | ✅ **Đã chốt** | Dual-Mode: VPS (`837 MiB RAM`) chạy Nginx phục vụ static React + FastAPI `systemd` với **ONNX Runtime** (0% `torch`); repo giữ `Dockerfile` multi-stage hỗ trợ `ENGINE=onnx` (mặc định) và `ENGINE=pytorch` (tùy chọn) với khởi động an toàn 3 cấp. |
| **Phạm vi Tab 2 XAI (`1.1`)** | ✅ **Đã chốt** | **Chỉ hiển thị dữ liệu lưu trữ WP04** (đóng băng tuyệt đối artifact WP04, không ghi đè, không tính XAI mới trên canonical `seed=1024`) kèm nhãn minh bạch provenance và giới hạn kiểm chứng của bản tái lập tương tác. |
| **Phạm vi triển khai VPS (`2.1`)** | ✅ **Đã chốt** | **Triển khai chạy live lên VPS `https://pm25.joiboi.app`** trong đợt này, đi qua cổng DNS `A: pm25 -> 20.48.29.172` trước Certbot, cổng benchmark tải hỗn hợp Linux (`process_peak_rss_mib` & `cgroup_memory_peak_mib <= 240 MiB`), cô lập tuyệt đối với `cpa.joiboi.app` & `monitor.joiboi.app`, kèm lệnh rollback tức thời. |
| **Ngoại lệ so với văn bản `AGENTS.md` cũ** | ✅ **Ghi nhận** | Không sửa tệp `AGENTS.md` và không sửa mã nguồn WP01–WP04. Ghi nhận ngoại lệ đã duyệt: (1) dữ liệu thực tế là **12 trạm PRSA**; (2) config thực tế là `configs/default.yaml`; (3) nâng cấp WP05 sang React + FastAPI, tách `requirements-runtime.txt` và cập nhật `requirements.txt`. |

---

## 1. Mục tiêu, Phi mục tiêu & Anti-Goals

### 1.1. Mục tiêu bắt buộc (Goals)
- **G1 — Trực quan hóa không gian – thời gian Bắc Kinh:** Bản đồ nền tối 12 trạm PRSA chiếu từ WGS84 (`EPSG:4326`) có bảng truy vết tọa độ từng trạm, tô màu theo **thang phân mức nồng độ $\text{PM}_{2.5}$ theo giờ** (`pm25_severity_band`), trường hạt gió nội suy `(u, v)`, và **Replay theo giờ** cho tối đa 6 đợt *Smog Spikes* chọn tất định trong `test.csv`.
- **G2 — Suy luận thật đa mô hình & đối chiếu trực tiếp:** Chọn trạm, mốc `t₀` (`Asia/Shanghai`, `+08:00`), tầm $H \in \{24, 48, 96, 192\}$ (từ `t₀ + 1h` đến `t₀ + H`), chạy tuần tự 1–4 mô hình được allowlist cho phép, bật/tắt **Global Pretrained** vs. **Station Fine-Tuned** (khi $H=24$), vẽ nối mượt 96h lịch sử + dự báo + Ground Truth kèm mặt nạ quan trắc `pm25_is_observed`.
- **G3 — XAI Lưu trữ WP04 (`T0504` — Glass-Box Lab):** Hiển thị trung thực artifact lưu trữ gốc của WP04 (JSON SHAP/IG, 10 PNG gốc trong Lightbox, bảng RQ3 đọc từ `docs/reports/WP04_Summary_261123_2140.md`), kèm biểu đồ heatmap tương tác gắn nhãn tường minh là **bản tái lập từ `run_t0402_pipeline`** và biểu ngữ cảnh báo sai khác chuẩn hóa `s2` / seed `42` vs `1024`.
- **G4 — Model Arena (`RQ1` – `RQ3`):** Trực quan hóa bảng thực nghiệm WP03/T0601 với metadata ở cấp **từng series** (`unit`, `physical_unit`, `scaler_ref`, `target_scale_ugm3`, `n_seeds`, `seeds`, `supports_error_bars`, `model_variant`), chỉ vẽ error bar khi `n_seeds >= 2`.
- **G5 — CSV Sandbox tách biệt Audit & Inference (`T0501`):** Giữ nguyên `PRSAValidator` (`audit_valid`, `POST /api/csv/audit`), bổ sung `InferenceReadinessGate` (`inference_ready`) kiểm tra nghiêm ngặt **chỉ trong phạm vi `<= t₀`**, từ chối mốc lệch giờ (`:30`) / trùng giờ / `±Infinity` / token `wd` lạ / thiếu dữ liệu quá ngưỡng, tiền xử lý `prep_v1_wp01_causal_upload` (`ffill` trước biên 96h, cách ly `±Infinity` trước biên) và fallback Univariate (`D=1, H=24`) khi thiếu cột ngoại sinh.
- **G6 — An toàn RAM trên VPS (`837 MiB`) & Đóng gói Docker (`T0503`):** Kiểm soát admission **trước khi đọc/parse body upload**, giữ slot tính toán **tới khi worker thực sự kết thúc** (`max_active_work == 1` tuyệt đối), evict ONNX session **trước khi nạp mới**, benchmark tải hỗn hợp trên Linux Python 3.12 đạt **cả `process_peak_rss_mib` lẫn `cgroup_memory_peak_mib <= 240 MiB`** (`MemoryMax=256M`), triển khai live `https://pm25.joiboi.app` và đóng gói `Dockerfile` nghiệm thu đủ 3 cấp.

### 1.2. Phi mục tiêu (Non-Goals)
- Không huấn luyện lại mô hình và không sửa mã nguồn thuộc quyền sở hữu WP01–WP04 (`src/data_pipeline/`, `src/models/`, `src/xai/`, `training_loop.py`, `train_baseline.py`, `fine_tune.py`).
- Không ghi đè bất kỳ artifact nào của WP03/WP04 trong `outputs/reports/` hoặc `outputs/ablation/`; không tính XAI mới trên checkpoint canonical `seed=1024` trong đợt này (quyết định `1.1`).
- Không tự ý resample dữ liệu dưới 1 giờ hoặc làm tròn mốc thời gian lệch giờ thành dữ liệu theo giờ.

### 1.3. Anti-Goals
- Không để dữ liệu sau `t₀` làm thay đổi `InferenceReadinessReport` hoặc tensor đầu vào; không để `±Infinity` trước biên bị `ffill` lọt vào cửa sổ 96h; không dùng `assert` làm chốt chặn sản phẩm.
- Không tuyên bố bản tái lập heatmap XAI khớp 1-1 PNG gốc, và không dùng kết quả lưu trữ WP04 (seed 42, chưa qua `s2`) để giải thích dự báo Tab 1 (`seed=1024`) hoặc khẳng định lại RQ3.
- Không âm thầm phát hành checkpoint `Informer` trượt cổng drift hoặc khi hai adapter trượt chéo nhau.
- Không nhả slot compute sớm khi HTTP timeout trong lúc worker thread vẫn đang giữ DataFrame/session; không suy cờ `pm25_is_observed` từ `test.csv` đã điền khuyết; không commit tệp nặng lên Git.

---

## 2. Hiện trạng Mã nguồn, Tài nguyên & Hạ tầng đã Kiểm chứng

### 2.1. Dữ liệu, Scaler & Checkpoint trong `course_project/`
1. **Dữ liệu 12 trạm PRSA:**
   - Thô: 12 tệp `data/raw/PRSA_Data_<Station>_20130301-20170228.csv` (phân vùng train `<= 2015-12-31 23:00:00` để trích thống kê imputation WP01; phân vùng test `2016-09-01 00:00:00 .. 2017-02-28 23:00:00` để trích mặt nạ `pm25_is_observed` và giá trị vật lý).
   - Tiền xử lý WP01 (`data/preprocess/`): `dev.csv`, `train_dev.csv`, `test.csv` (**52.128 dòng**, 33 cột: `station`, `datetime`, `pm2.5` đã điền khuyết `[2.0 .. 835.0 µg/m³]`, 30 cột còn lại đã qua `s1`), và `standard_scaler.pkl`.
2. **Ba Scaler đã xác minh trực tiếp:**
   - **`s1` (`data/preprocess/standard_scaler.pkl`):** 30 cột (trừ `pm2.5`), `wd_*` theo thứ tự la bàn (`wd_N .. wd_NNW`).
   - **`s2` (`outputs/checkpoints/global/scaler_12stations_multivariate.joblib`):** 31 cột, cột 0 = `pm2.5` (`mean = 82.1941994449807`, `scale = 80.6958469228471`), 14 cột cơ sở, 16 cột `wd_*` theo thứ tự bảng chữ cái (`wd_E .. wd_WSW`).
   - **`s2_uni` (`outputs/checkpoints/global/scaler_12stations_univariate.joblib`):** 1 cột `['pm2.5']`, **bằng bit-for-bit với `s2`**: `mean = 82.1941994449807`, `scale = 80.6958469228471` (`exact equal: True`).
3. **Kiểm kê Checkpoint (`outputs/checkpoints/`):**
   - Tổng kho trên đĩa: **136 tệp `.pt`** + **2 tệp `.joblib`** = 138 tệp (~310.6 MiB).
   - **Tập ứng viên phục vụ web (68 tệp canonical, đã strict-load 68/68):**
     - **51 checkpoint non-Informer:** `LSTM`, `DLinear`, `PatchTST` (15 global + 36 station fine-tuned).
     - **17 checkpoint `Informer`:** 4 global multivariate (`H ∈ {24, 48, 96, 192}`) + 1 global univariate (`H = 24`) + 12 station fine-tuned (`H = 24`).

### 2.2. Hạ tầng VPS (`azureuser@20.48.29.172`)
- Ubuntu 24.04.5 LTS (`x86_64`), 2 vCPU, **837 MiB RAM** (~480 MiB khả dụng lúc đo) + **1.0 GiB Swap**, **25 GB disk trống**.
- Đã cài `Python 3.12.3`, `Nginx` (`:80`, `:443`), `Certbot` (snap). Chưa cài Docker, Node.js, uv.
- Dịch vụ đồng trú bất khả xâm phạm: `cpa.joiboi.app` (`127.0.0.1:8317`) và `monitor.joiboi.app` (`127.0.0.1:8090`).
- DNS `pm25.joiboi.app`: hiện trả `NXDOMAIN` (chờ bản ghi `A: pm25 -> 20.48.29.172` trước bước Certbot).

---

## 3. Đặc tả Giải pháp Chi tiết

### 3.1. XAI Lưu trữ WP04 & Trung thực Provenance *(Đã đóng thiết kế tại v3.1)*
1. **Phân tách 2 nhóm tài nguyên trên Tab 2:**
   - **Nhóm A — Artifact lưu trữ gốc WP04 (Git-tracked, đóng băng 100%):** `outputs/reports/shap_global_importance.json`, `outputs/reports/ig_smog_spikes_attribution.json`, 10 ảnh PNG gốc (xem trực tiếp qua Lightbox), và bảng RQ3 1.021 Smog Spikes đọc trực tiếp từ `docs/reports/WP04_Summary_261123_2140.md` (Mục 4).
   - **Nhóm B — Bản tái lập tương tác (`outputs/web_cache/xai_interactive.json`, tùy chọn khi Cấp 1/VPS):** Gắn nhãn tường minh *"Bản tái lập tương tác từ `run_t0402_pipeline` (WP04 không lưu ma trận nguồn cho PNG; đối chiếu ảnh gốc tại Lightbox)"*, ghi đủ hash đầu vào & môi trường (`input_test_csv_sha256`, `checkpoint_sha256`, `python_version`, `torch_version`, `captum_version`, `device`, `seed=42`, `stride=12`, `num_samples=30`, `n_steps=40`, `sample_idx=0`, `sample_station`, `window_start_iso`, `window_end_iso`, `target_first_hour_iso`, `time_origin_definition: "t=0 là giờ dự báo đầu tiên (t₀+1h); trục X t-96h..t-1h"`, `aggregation: "single_sample_signed"`, `feature_names_top15`, `vmax_p98`).
2. **Metadata kiểm toán & Tách cohort bắt buộc:**
   - `archived_provenance`: `{validation_status: "archived_wp04_input_mismatch", warning_banner, wp04_checkpoint_path, wp04_checkpoint_sha256, wp04_seed: 42, serving_canonical_patchtst_h24_seed: 1024, serving_canonical_patchtst_h24_sha256, preprocessing_version: "wp04_legacy_unscaled_pm25", target_horizon_idx: 0, convergence_delta_raw: 25.69814109802246, convergence_delta_note}`.
   - Tách rõ `ig_cohort` (`y[:, 0] > 150`, 30 Spike vs 30 Normal) khỏi `rq3_cohort` (`any(y[0:24] > 150)`, 1.021 mẫu).
3. **Tiêu chí `V3` trung thực:** Chỉ khẳng định (a) toàn vẹn tuần tự hóa JSON của chính lượt tái lập (`max_diff == 0.0`, shape `[15, 96]`, hữu hạn, giữ dấu); (b) kiểm tra đối chiếu mức tổng hợp 30 mẫu với JSON WP04 (`aggregate_max_abs_diff < 1e-3`, không dùng để tuyên bố khớp từng ô PNG gốc).

---

### 3.2. Cổng Drift 17/17 `Informer`, Nhánh Fail-Closed Chặt chẽ & Allowlist Dùng chung (`P1-1` mới)
1. **Ranh giới kiến trúc:** `src/models/informer.py` giữ nguyên 100%; chỉ **Encoder** (`lines 206–209`) chứa 2 `ProbSparseAttention`; **Decoder** (`lines 214–224`) dùng `nn.TransformerDecoderLayer` (`MultiheadAttention` chuẩn). Biến thể phục vụ mang tên **`Informer_DeterministicServing`**, tách biệt khỏi benchmark huấn luyện `wp03_stochastic_probsparse_training` trong Tab 3 Arena.
2. **Đánh giá Drift trên `dev.csv` (TUYỆT ĐỐI KHÔNG dùng `test.csv`) cho đủ 17/17 `Informer`:**
   - **Bộ cửa sổ tất định:** 5 Global (`N_eval = 256` phân tầng đều 12 trạm mỗi horizon `H ∈ {24, 48, 96, 192}`, `sampling_seed = 42`); 12 Station Fine-Tuned (`N_eval = 128` bước đều đúng trạm đó hoặc toàn bộ cửa sổ dev của trạm nếu `< 128`, `sampling_seed = 42`); lưu `dev_window_indices_sha256` vào manifest.
   - **Đối chứng ngẫu nhiên gốc:** `K = 10` lượt độc lập trên `InformerModel.eval()` gốc với `orig_seeds = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]`.
   - **Công thức khóa chặt:**
     - Kỳ vọng MSE một lần gọi gốc (estimand chính): $\text{E\_mse\_orig} = \frac{1}{K}\sum_{k=1}^{K} \text{MSE}(\hat{y}^{(k)}_{\text{orig}}, y_{\text{true}})$.
     - Chẩn đoán phụ (chỉ ghi log, không thay thế estimand chính): `mse_of_mean_orig`, `mean_abs_diff_vs_mc_mean`, `max_abs_diff_vs_mc_mean` (cả `z-score` và `µg/m³`).
     - Độ trôi drift: $\text{dev\_mse\_drift\_pct} = \frac{\text{MSE}(\hat{y}_{\text{adapter}}, y_{\text{true}}) - \text{E\_mse\_orig}}{\text{E\_mse\_orig}} \times 100\%$.
   - **Hai ứng viên Adapter:** `A = FixedIndexProbSparse` (buffer hằng số `index_sample` sinh 1 lần với `seed=42`, shape `(L_Q, U_part)`, giữ đúng `M = max - sum/L_K`, `topk(u, sorted=True)`, `gather`/`scatter`) vs `B = FullKeyEq4ProbSparse` (`Q @ K^T` trên toàn bộ `L_K`, `M = max - mean`, `topk(u, sorted=True)`, `gather`/`scatter`).
3. **Quy tắc Quyết định Toàn cục & Nhánh Fail-Closed Duy nhất khi Trượt Chéo (Không mơ hồ):**
   - Đánh giá đủ cả A và B trên toàn bộ 17 checkpoint. Đặt:
     - `eligible_a = all(drift_pct_a(c) <= +2.0% for c in 1..17)`
     - `eligible_b = all(drift_pct_b(c) <= +2.0% for c in 1..17)`
   - **Nhánh 1 (`eligible_a` hoặc `eligible_b` đúng):**
     - Nếu cả hai đều đạt → chọn ứng viên có `mean_{c=1..17}(|drift_pct(c)|)` nhỏ hơn; đồng hạng (`|diff| <= 1e-9`) → chọn **`FixedIndexProbSparse`**.
     - Gán `informer_release_blocked = False`, `selected_informer_adapter = <A hoặc B>`, tiến hành export ONNX và chạy parity cho đủ 17 Informer bằng duy nhất adapter đã chọn.
   - **Nhánh 2 (Trượt chéo hoặc cả hai đều không đạt đủ 17/17 — ví dụ A fail X pass Y, B pass X fail Y):**
     - **Chính sách mặc định Fail-Closed toàn khối Informer:**
       1. Đặt `informer_release_blocked = True`, `selected_informer_adapter = null`.
       2. **Chặn phát hành TOÀN BỘ 17 checkpoint `Informer`** (tất cả 17 mục đều mang `servable = False`, `release_status = "blocked_no_common_adapter"`, không xuất tệp `.onnx` phục vụ cho bất kỳ checkpoint Informer nào).
       3. Vẫn lưu đầy đủ bảng số đo `drift_pct_a`, `drift_pct_b`, `E_mse_orig` của từng checkpoint trong `onnx_manifest.json` để kiểm toán.
       4. **Dừng trước go-live VPS** để trình báo cáo và xin quyết định rõ từ chủ sở hữu (phát hành bản giảm tính năng chỉ gồm 51 mô hình `LSTM`/`DLinear`/`PatchTST`, hoặc phê duyệt riêng ngoại lệ).
4. **Tách biệt 3 Trường Trạng thái & Tập Bắt buộc Độc lập với Bộ lọc Runtime (`P1` v3.2):**
   - **Khóa tập bắt buộc `expected_release_keys` TRƯỚC khi chạy export/parity từ danh mục inventory chuẩn:**
     - Luôn gồm đủ **51 checkpoint non-Informer** (`LSTM`, `DLinear`, `PatchTST`: 15 global + 36 station fine-tuned).
     - Cộng thêm đủ **17 checkpoint `Informer`** khi `informer_release_blocked == False` (tổng `68` keys; nếu `informer_release_blocked == True` thì `expected_release_keys` gồm đúng `51` keys non-Informer và việc go-live bản 51 vẫn phải dừng xin phê duyệt chủ sở hữu như Nhánh 2 ở trên).
   - **Cổng phát hành `V1` kiểm tra trực tiếp trên `expected_release_keys` (KHÔNG lọc theo `servable`):**
     - Lưu trong `onnx_manifest.json` khối `release_gate_summary`: `{expected_keys, attempted_keys, passed_keys, failed_keys, missing_keys, skipped_keys}`.
     - **`V1` chỉ PASS khi và chỉ khi:** `set(passed_keys) == set(expected_release_keys)` **VÀ** `failed_keys == []` **VÀ** `missing_keys == []` **VÀ** `skipped_keys == []`. Bất kỳ key bắt buộc nào bị thiếu tệp (`missing`), lỗi export, `parity_status == "failed"` hoặc `"skipped"` đều làm **`V1` FAIL ngay lập tức** (chặn phát hành, tuyệt đối không âm thầm giảm số mô hình để cho qua).
   - **Tính `servable` SAU bước kiểm tra drift & parity (chỉ phục vụ bộ lọc runtime, độc lập với `V1`):**
     - `drift_status`: `"passed" | "failed" | "failed_no_common_adapter" | "not_applicable"` *(ghi kèm `drift_passed_a: bool`, `drift_passed_b: bool` cho cả 17 Informer)*.
     - `parity_status`: `"passed" | "failed" | "skipped"`.
     - `servable`: `bool` — chỉ bằng `True` khi `key in expected_release_keys` **VÀ** `drift_status in {"passed", "not_applicable"}` **VÀ** `parity_status == "passed"`.
5. **Allowlist & Adapter Dùng chung cho Cả ONNX (Cấp 1/VPS) và PyTorch (Cấp 2) + Kiểm soát ở API:**
   - Cả `OnnxForecastEngine` lẫn `PyTorchForecastEngine` đều phải nạp đúng danh sách `servable == True` và `selected_informer_adapter` từ `onnx_manifest.json` (tuyệt đối không để Cấp 2 PyTorch lách allowlist chạy checkpoint Informer bị chặn hoặc dùng adapter khác!).
   - Mọi endpoint dự báo (`/api/forecast/station`, `/api/forecast/csv`, `/api/forecast/csv/sample`) đều kiểm tra allowlist cho từng model key được yêu cầu; nếu client gọi trực tiếp model key có `servable == False` (như `"informer"` khi bị chặn) → trả **`HTTP 503`** với `{error_code: "MODEL_NOT_SERVABLE", blocked_models: [...], reason: "..."}`.
6. **Kiểm thử Parity & Unit Tests bắt buộc (`tests/test_inference_parity.py`):**
   - Parity `max(|y_pt - y_onnx|) < 1e-4` z-score (`< 0.00807 µg/m³`) và `max_diff == 0.0` lặp lại trên **100% tập `expected_release_keys`** (đối chiếu đủ số lượng và từng key cụ thể) qua 3 nhóm mẫu (`dev.csv`, mẫu có đoạn thiếu đã điền khuyết, mẫu cực đoan `> 300 µg/m³`), kiểm tra tách riêng Encoder & Decoder `Informer`.
   - **Fixture chặn lỗ hổng mẫu số V1:** (1) cố ý làm thiếu/lỗi export 1 checkpoint trong `expected_release_keys`, và (2) cố ý làm 1 checkpoint có `parity_status == "failed"` hoặc `"skipped"` trong khi các mục còn lại được publish đều pass → cả 2 ca bắt buộc khẳng định **cổng `V1` FAIL** (`missing_keys` / `failed_keys` / `skipped_keys` khác rỗng).
   - **Fixture trượt chéo A/B** (A pass Y / fail X; B pass X / fail Y) → xác nhận `informer_release_blocked == True`, toàn bộ 17 Informer có `servable == False`, và API từ chối gọi trực tiếp `"informer"` bằng `MODEL_NOT_SERVABLE` trên cả ONNX lẫn PyTorch.
   - **Fixture đồng hạng (tie-break)** → xác nhận chọn `FixedIndexProbSparse`.

---

### 3.3. Bất biến Vòng đời Slot Compute, Timeout/Hủy & Benchmark Tải Hỗn hợp (`P1-2` mới)
1. **Bất biến cốt lõi (`max_active_work <= 1` tuyệt đối ở mức tiến trình & OS thread):**
   - **Slot tính toán thuộc về đơn vị công việc đang thực thi (đọc body + parse CSV + tiền xử lý + suy luận tuần tự), KHÔNG thuộc về bộ đếm timeout của HTTP response.**
   - Slot **BẮT BUỘC được giữ nguyên cho tới khi worker thread thực sự kết thúc công việc và dọn sạch DataFrame/session (`del`, `gc.collect()`)** — tuyệt đối không nhả slot sớm khi response hết hạn timeout hoặc client ngắt kết nối!
2. **Kiến trúc thực thi tuần tự không rò rỉ thread (`ComputeAdmissionMiddleware` + `SingleWorkerComputeExecutor`):**
   - **Bước 1 — Admission trước khi đọc body (Pure ASGI Middleware cho `/api/forecast/*` và `/api/csv/audit`):**
     - Kiểm tra header `Content-Length > 5 MiB` → trả ngay **`HTTP 413`** (0 byte đã đọc).
     - Kiểm tra bộ đếm chờ `waiting_count >= max_waiting (4)` → trả ngay **`HTTP 429`** (`X-Overload-Source: app-compute-gate`, `Retry-After: 2`).
     - **Chờ slot có hạn cứng (`wait_timeout = 15s`):** Không gọi `receive()` trong lúc xếp hàng (do đó **không hứa** phát hiện client disconnect tức thì khi đang chờ trong hàng đợi); thay vào đó áp dụng hạn chờ tối đa `15s` (`asyncio.wait_for`). Hết `15s` chưa lấy được slot → giảm `waiting_count` và trả **`HTTP 429`** (`error_code: "QUEUE_WAIT_TIMEOUT"`, `X-Overload-Source: app-compute-gate`).
   - **Bước 2 — Stream đọc body bên trong slot đã giữ (`body_read_timeout = 10s`, trần `5 MiB`):**
     - Đọc từng chunk `64 KiB` với `asyncio.wait_for(receive(), ...)` tính trên tổng thời gian đọc `<= 10s`.
     - Nếu vượt `5 MiB` → xóa `bytearray`, `gc.collect()`, nhả slot, trả `HTTP 413`.
     - Nếu client disconnect (`http.disconnect`) hoặc hết `body_read_timeout` khi chưa khởi chạy native worker → xóa `bytearray`, `gc.collect()`, **nhả slot ngay** (an toàn tuyệt đối vì chưa có worker thread nào chạy), trả `HTTP 408` / đóng kết nối.
   - **Bước 3 — Thực thi native trên `ThreadPoolExecutor(max_workers=1, thread_name_prefix="obs-compute")`:**
     - Toàn bộ công việc đồng bộ (parse CSV, `PRSAValidator`, `InferenceReadinessGate`, tiền xử lý, và vòng lặp suy luận **tuần tự từng mô hình một**) chạy trên **1 worker thread duy nhất** (`max_workers = 1`).
     - Truyền vào một `cancel_event: threading.Event` được kiểm tra giữa các chặng (sau parse CSV, trước preprocessing, và trước mỗi mô hình kế tiếp trong yêu cầu đa mô hình) để dừng sớm hợp tác nếu client đã hủy hoặc timeout.
     - **Khớp `compute_timeout = 30s` & Quan sát `http.disconnect` trong pha native với bất biến giữ slot:**
       - Sau khi đọc xong body và gửi `work_task` lên `ThreadPoolExecutor(max_workers=1)`, middleware đồng thời tạo một tác vụ quan sát **`disconnect_watcher`** lắng nghe `receive()` chờ sự kiện `{"type": "http.disconnect"}` song song với `asyncio.wait_for(asyncio.shield(work_task), timeout=30.0)`:
         1. **Nếu `disconnect_watcher` bắt được `http.disconnect` trước khi hết `30s`:** Gọi ngay `cancel_event.set()`, hủy chờ phản hồi, **KHÔNG gửi `HTTP 504` tới client đã rời**, và giữ nguyên slot cho đến khi `finally` của `work_task` nền hoàn tất cleanup.
         2. **Nếu hết `compute_timeout = 30s` trong khi client vẫn kết nối:** Gọi ngay `cancel_event.set()`, hủy `disconnect_watcher`, gửi **`HTTP 504 Gateway Timeout`** (`error_code: "COMPUTE_TIMEOUT"`) cho client, và **KHÔNG nhả slot trong nhánh timeout của handler!** Slot chỉ được nhả trong `finally` của `work_task` nền **sau khi worker thread đã thực sự trả về, xóa `df`/`tensor` và gọi `gc.collect()`**.
       - Nếu `work_task` hoàn tất bình thường trước `30s`: hủy `disconnect_watcher`, trả phản hồi HTTP và nhả slot sau khi cleanup xong.
     - Cấu hình thống nhất Nginx cho `/api/` tại cả mục này và Mục 4: **`proxy_http_version 1.1;`**, **`proxy_request_buffering off;`** (chuyển tiếp thân request theo luồng tới Uvicorn để giảm đệm kép toàn bộ upload trong Nginx, phù hợp upload chunked; ghi nhận minh bạch đây **không** phải bảo đảm 0 byte được đệm ở tầng TCP kernel hay read flow-control buffer của Uvicorn), `client_max_body_size 5M;`, `client_body_timeout 15s;`, `proxy_connect_timeout 5s;`, `proxy_send_timeout 15s;`, **`proxy_read_timeout 60s;`** (lớn hơn tổng `15s + 10s + 30s = 55s`).
3. **Vòng đời Session ONNX — Evict trước khi Nạp:**
   - Trong `OnnxForecastEngine` (`threading.Lock`, `OBSERVATORY_MAX_CACHED_SESSIONS = 2` trên VPS): khi cache đã đạt `maxsize`, bắt buộc `popitem(last=False)` → `del old_session` → `gc.collect()` **TRƯỚC** khi khởi tạo `ort.InferenceSession(...)` mới. Cấu hình `ort.SessionOptions()`: `intra_op_num_threads=2`, `inter_op_num_threads=1`, `execution_mode=ORT_SEQUENTIAL`, `enable_cpu_mem_arena=False`, `enable_mem_pattern=False`.
4. **Kiểm thử Bất biến Đồng bộ Dương tính & Benchmark Thực tế qua Nginx (`tests/test_api_endpoints.py` & `scripts/benchmark_runtime.py`):**
   - **Phạm vi bất biến tầng ứng dụng (tách bạch với proxy/socket):** Spy ASGI khẳng định bất biến tại lớp ứng dụng rằng trước `A_cleanup_done`, request B chưa gọi `receive()`, chưa cấp phát buffer toàn bộ body/DataFrame của ứng dụng và chưa được submit lên compute executor *(không suy diễn rằng Nginx/Uvicorn/TCP chưa đệm bất kỳ byte nào ngoài ứng dụng)*.
   - **Unit/Integration tests bắt buộc (`tests/test_api_endpoints.py`):**
     - (a) Timeout/disconnect khi đang đọc body → xóa buffer ứng dụng, nhả slot sạch, request tiếp theo chạy bình thường.
     - (b) Quá hạn `wait_timeout` khi đang xếp hàng → trả `HTTP 429` (`QUEUE_WAIT_TIMEOUT`, `X-Overload-Source: app-compute-gate`).
     - (c) **Fixture Barrier đồng bộ dương tính cho timeout `504` & `http.disconnect` pha native:** Ghi nhật ký thứ tự đơn điệu (`A_timeout_or_disconnect_entered`, `A_cleanup_entered`, `A_cleanup_done`, `B_admission_waiting`, `B_first_receive`, `B_worker_submitted`):
       1. Khóa worker stub & nhánh cleanup của request A bằng barrier (`A_cleanup_barrier`); xác nhận A đã đi vào nhánh `HTTP 504` (ca 1) hoặc `http.disconnect` (ca 2) và **đang bị giữ trong pha cleanup trước `A_cleanup_done`**.
       2. Khởi chạy request B và **chờ đồng bộ dương tính `await B_admission_waiting.wait()`** (xác nhận B đã thực sự tới cổng admission và đang bị chặn chờ slot), **sau đó mới đọc hai spy**: bắt buộc `request_B_receive_called == False`, `request_B_worker_submitted == False`, và `peak_active_work == 1`. Riêng ca disconnect: assert `cancel_event.is_set() == True` trước khi hết `compute_timeout` và **không gửi `HTTP 504` tới client A đã rời**.
       3. Mở `A_cleanup_barrier` cho A hoàn tất cleanup và B chạy xong → bắt buộc assert thứ tự nghiêm ngặt **`A_cleanup_done < B_first_receive`** và **`A_cleanup_done < B_worker_submitted`**.
       4. **Tự kiểm chứng âm tính (mutation sanity test):** Có ca test cố ý dùng gate giả lập lỗi nhả slot ở handler trước `A_cleanup_done` và khẳng định chính fixture trên bắt lỗi thất bại ngay lập tức.
   - **Benchmark Linux Python 3.12 (trực tiếp & qua Nginx thật):** Chạy kịch bản đơn lẻ + **tải hỗn hợp qua Nginx thật** (upload chậm/chunked sát trần `~4.8 MiB` đồng thời + đổi model/trạm `H=192` + 6 client tranh hàng đợi); báo cáo tách biệt:
     1. `process_peak_rss_mib` (`VmHWM` của `pm25-observatory`) **`<= 240 MiB`**
     2. `cgroup_memory_peak_mib` (`memory.peak` của `pm25-observatory.service`) **`<= 240 MiB`**
     3. **Mức tiêu thụ RSS worker của Nginx và `MemAvailable` / `SwapUsed` toàn máy chủ** trong suốt ca upload chậm/đồng thời qua Nginx thật (xác nhận chi phí proxy an toàn trong tổng `837 MiB RAM` cùng `cpa`/`monitor`)
     4. Phân tách `HTTP 429` (`X-Overload-Source: app-compute-gate`) khỏi `HTTP 502/503` máy chủ (`0` lỗi server).

---

### 3.4. CSV Readiness (`<= t₀` tuyệt đối), Xử lý `wd` Lạ & Cách ly `±Infinity` Trước Biên (`P2-1` mới)
1. **Phiên bản tiền xử lý:** **`prep_v1_wp01_causal_upload`** *(ghi rõ khác WP01 ở phạm vi lịch sử bị giới hạn trong tệp CSV tải lên; đồng nhất công thức điền khuyết `station_medians.fillna(global_medians)` và hằng số `"NW"` của `src/data_pipeline/preprocess.py:116–127`)*.
2. **Trình tự kiểm tra & tiền xử lý chặt chẽ (KHÔNG dùng `assert` ở đường chạy sản phẩm):**
   - Giữ nguyên `PRSAValidator` (`audit_valid`) và 5 tests cũ.
   - **Bước 1 — Cố định phạm vi nhân quả `<= t₀` TRƯỚC MỌI KIỂM TRA READINESS:**
     - Parse timestamp sang `Asia/Shanghai` (`+08:00`), lọc đúng trạm được chọn và **chỉ giữ các dòng có `timestamp <= t₀`** trước khi thực thi bất kỳ kiểm tra nào của `InferenceReadinessGate` (lệch giờ, trùng giờ, tần suất, `±Infinity`, token `wd`, độ phủ 96h). Mọi thay đổi ở các dòng `> t₀` tuyệt đối không làm đổi `InferenceReadinessReport` lẫn tensor đầu vào.
   - **Bước 2 — Quy tắc chặn duy nhất trên phạm vi `<= t₀`:**
     - **Mốc lệch giờ / sai tần suất (Không resample):** Có dòng `<= t₀` không nằm đúng đầu giờ (`minute != 0` / `second != 0` / `microsecond != 0`), hoặc trùng `(station, timestamp)`, hoặc trung vị bước dương `< 60 phút` → `inference_ready = False` (**`HTTP 422`**, `error_code: "INVALID_HOURLY_CADENCE"`).
     - **Token `wd` lạ (một kết quả duy nhất khớp G5):** Mọi giá trị `wd`/`cbwd` khác rỗng (sau `strip().upper()`) trong phạm vi `<= t₀` không thuộc đúng 16 hướng `WIND_DIRECTIONS` → **từ chối dứt khoát (`inference_ready = False`, `HTTP 422`, `error_code: "INVALID_WIND_TOKEN"`)** — không âm thầm fallback sang Univariate để che dấu dữ liệu bẩn.
     - **Cách ly `±Infinity` trong và trước biên 96h:**
       - Bất kỳ ô `±Infinity` nào nằm **trong lưới `[t₀ - 95h, t₀]`** → từ chối dứt khoát (**`HTTP 422`**, `error_code: "NON_FINITE_IN_WINDOW"`).
       - Với lịch sử **trước biên (`timestamp < t₀ - 95h`)**: **loại bỏ mọi giá trị không hữu hạn (`±Infinity`) khỏi tập ứng viên điền khuyết** (chuyển riêng thành `NaN` trước khi tìm giá trị hữu hạn cuối cùng mang sang biên trái, đồng thời ghi cảnh báo `pre_boundary_non_finite_excluded_count`) để `t₀ - 96h = Inf` tuyệt đối không thể bị `ffill` lọt vào ô thiếu `t₀ - 95h`.
     - **Ngưỡng quan trắc trên lưới 96h CHƯA điền khuyết `[t₀ - 95h, ..., t₀]`:**
       - `pm2.5` tại đúng `t₀` phải quan trắc hữu hạn; `observed_pm25_hours >= 72 / 96`; `max_consecutive_pm25_gap_hours <= 12`.
       - Multivariate (`D=31`, $H \in \{24, 48, 96, 192\}$) khi đủ 11 cột ngoại sinh và mỗi biến liên tục đạt `>= 72/96` giờ quan trắc, khoảng thiếu liên tiếp `<= 12h`. Thiếu cột ngoại sinh (hoặc cột ngoại sinh chỉ thiếu `NaN` hợp lệ vượt ngưỡng trong khi `pm2.5` đạt và không có token `wd` lạ / `Inf`) → **`univariate_fallback` (`D=1`, `effective_horizon = 24`)**.
   - **Bước 3 — Điền khuyết nhân quả trước khi cắt biên 96h & Bảo vệ lỗi có cấu trúc:**
     - Trên lịch sử sạch `<= t₀` (đã loại `±Infinity` trước biên), trích giá trị hữu hạn gần nhất `<= t₀ - 96h` cho từng cột (nếu có) làm điểm mồi biên trái, sau đó reindex lên lưới 96 giờ `[t₀ - 95h, ..., t₀]` và `ffill()` nhân quả.
     - Các ô `NaN` còn sót ở đầu chuỗi điền theo công thức WP01 từ `imputation_stats_wp01.json`: `station_medians[st].fillna(global_medians)` (trạm lạ dùng `global_medians`) và `station_wd_mode.get(st, "NW")` (trạm lạ dùng đúng `"NW"`).
     - Áp dụng `s1 -> s2` (Multivariate) hoặc `s2_uni` (Univariate). Thay toàn bộ `assert` bằng kiểm tra runtime có cấu trúc: `if not np.isfinite(x).all(): raise PreprocessingContractError(...)` (`HTTP 422`) và `if not np.isfinite(y).all(): raise InferenceOutputError(...)` (`HTTP 500`, `error_code: "NON_FINITE_MODEL_OUTPUT"`).
3. **Kiểm thử bắt buộc (`tests/test_inference_readiness.py`):** 4 phản ví dụ Codex (`daily`, `15-min`, `all-NaN`, `all-Inf`), mốc lệch giờ (`:30`), `wd` lạ (`HTTP 422`), `t₀ - 96h = Inf` + `t₀ - 95h` thiếu (chứng minh không nhiễm `Inf`), kế thừa giá trị hữu hạn `t₀ - 96h`, trạm lạ (`global_medians` + `'NW'`), perturbation test với **`t₀` cố định** khẳng định **cả `InferenceReadinessReport` lẫn tensor đầu vào** bất biến khi sửa dữ liệu sau `t₀`, và đường Univariate có missing cells.

---

### 3.5. Ranh giới Torch-Free, Ma trận Endpoint–Asset & Nghiệm thu Docker Cấp 0/1/2 (`P2-2` mới)
1. **Ranh giới Torch-Free:** `engine_base.py`, `onnx_engine.py`, `engine_factory.py` có 0% `import torch`; `pytorch_engine.py` chỉ lazy-import khi `ENGINE=pytorch`. Docker `ENGINE=pytorch` copy đủ closure: `src/`, `configs/`, `training_loop.py`, `train_baseline.py`, `utils_metrics.py`, `docs/reports/WP04_Summary_261123_2140.md`, `outputs/reports/`, `outputs/ablation/`, `web/dist/`.
2. **Phân tách nguồn dữ liệu cho từng Endpoint & Hợp đồng Phản hồi Duy nhất khi Thiếu Mask (`P2-2` v3.2):**
   - Thống nhất dùng **duy nhất 1 tên cờ** xuyên suốt backend, API, UI và kiểm thử: **`observed_mask_available: bool`** (và trường phân biệt nguyên nhân `kpi_unavailable_reason: Optional[Literal["observed_mask_source_unavailable", "no_observed_ground_truth_in_window"]]`).
   - Vì `data/preprocess/test.csv` đã được WP01 điền khuyết sẵn `pm2.5` và **không chứa cột `pm25_is_observed`** (và `s1` không thể khôi phục mặt nạ quan trắc thô), nên trên **Cấp 2 (PyTorch)**:
     - Nguồn chuẩn cho `map_replay` và KPI Ground Truth quan trắc thật là `web_cache/telemetry_test.parquet` + `web_cache/smog_episodes.json` (hoặc bộ đôi `data/preprocess/test.csv` + `data/raw/PRSA_Data_*.csv` để tính `pm25_is_observed` trực tiếp từ `data/raw/`).
     - **Hợp đồng phản hồi khi Cấp 2 thiếu cả `telemetry_test.parquet` lẫn `data/raw/`** (nhưng vẫn đủ `.pt`/manifest/scaler/`test.csv`):
       - `/api/health` báo `capabilities.map_replay = False`, `capabilities.observed_gt_kpi = False`, `capabilities.live_inference = True`.
       - `POST /api/forecast/station` vẫn trả **`HTTP 200 OK`** với dự báo vật lý `µg/m³`, nhưng **bắt buộc** trả:
         - `observed_mask_available: false`
         - Mọi điểm trong `ground_truth` có **`is_observed: null`** *(tuyệt đối KHÔNG điền mảng `false` giả để tránh nhầm với trường hợp đã biết mọi điểm đều bị điền khuyết)*
         - **`observed_gt_count: null`**, **`mae: null`**, **`rmse: null`**
         - **`kpi_unavailable_reason: "observed_mask_source_unavailable"`** *(tách bạch hoàn toàn với trường hợp có mặt nạ nhưng 0 giờ quan trắc thật: `observed_mask_available: true`, `observed_gt_count: 0`, `mae: null`, `rmse: null`, `kpi_unavailable_reason: "no_observed_ground_truth_in_window"`)*.
3. **Bảng ánh xạ Đầy đủ Endpoint ↔ Capability ↔ Nguồn Dữ liệu:**

| Endpoint | Capability | Tài nguyên bắt buộc | Hành vi khi thiếu tài nguyên (Cấp 0 / Mount thiếu) |
| :--- | :--- | :--- | :--- |
| `GET /api/health` | *(luôn mở)* | Không | `200 OK`: trả đủ `CapabilitiesSchema` (`map_replay`, `live_inference`, `observed_gt_kpi`, `xai_archived_summary`, `xai_interactive_matrix`, `arena_metrics`, `csv_audit`, `csv_sample_available`), `missing_assets`, `manifest_verified`. |
| `GET /api/stations` | Metadata tĩnh luôn mở; `test_stats` theo `map_replay` | `configs/stations_wgs84.json` *(đóng trong image)*; `test_stats`: `web_cache/telemetry_test.parquet` | `200 OK` trả 12 trạm với **`test_stats: null`**. |
| `GET /api/episodes`<br>`GET /api/map/frame`<br>`GET /api/map/episode/{id}` | `map_replay` | `web_cache/telemetry_test.parquet` + `web_cache/smog_episodes.json` *(Cấp 2 thay thế: `test.csv` + `data/raw/` + `s1`)* | `HTTP 503` (`X-Error-Source: app-missing-assets`, `missing_assets`). |
| `POST /api/csv/audit` | `csv_audit` *(luôn mở)* | Không cần model/scaler | `200 OK` trả tách biệt **`data_readiness.inference_ready`** và **`runtime_inference_available`**. |
| `POST /api/forecast/station` | `live_inference` (+ nguồn history trạm) | `onnx_manifest.json` (xác thực SHA-256 & allowlist) + mô hình `servable: true` + 3 scaler (`s1`, `s2`, `s2_uni`) + `web_cache/telemetry_test.parquet` *(hoặc Cấp 2: `data/preprocess/test.csv`)* | `HTTP 503` (`INFERENCE_ASSETS_MISSING` hoặc `MODEL_NOT_SERVABLE`); nếu Cấp 2 thiếu nguồn mask thô → `HTTP 200`, `observed_mask_available: false`, `is_observed: null`, `observed_gt_count: null`, `mae: null`, `rmse: null`, `kpi_unavailable_reason: "observed_mask_source_unavailable"`. |
| `POST /api/forecast/csv` | `live_inference` | `onnx_manifest.json` + mô hình `servable: true` + 3 scaler + `imputation_stats_wp01.json` | `HTTP 503` (`INFERENCE_ASSETS_MISSING` / `MODEL_NOT_SERVABLE`). |
| `POST /api/forecast/csv/sample` | `live_inference` + `csv_sample_available` | Như `/api/forecast/csv` + tệp CSV mẫu chỉ đọc (`assets/samples/PRSA_Data_Dongsi_sample.csv` trên VPS hoặc `data/raw/PRSA_Data_*.csv` trên Local/Docker) | `HTTP 503` nếu thiếu tệp mẫu hoặc thiếu asset suy luận. |
| `GET /api/xai/summary`<br>`GET /api/xai/figures/{filename}` | `xai_archived_summary` *(đóng image)* + `xai_interactive_matrix` | Archived *(đóng image)*: `shap_global_importance.json`, `ig_smog_spikes_attribution.json`, 10 PNG whitelist, `docs/reports/WP04_Summary_261123_2140.md`. Interactive: `web_cache/xai_interactive.json`. | `200 OK` trả đầy đủ `archived_summary` + bảng RQ3 + 10 PNG và **`interactive_matrix: null`**. |
| `GET /api/arena/metrics` | `arena_metrics` *(đóng image)* | 5 nguồn CSV trong `outputs/ablation/` và `outputs/reports/` (Mục 3.6) | `200 OK` đầy đủ 5 nhóm. |

---

### 3.6. Metadata Arena Cấp Từng Series *(Đã đóng thiết kế tại v3.1)*
- 5 khóa REST cố định của `GET /api/arena/metrics`:
  1. `ablation1_multivar_vs_univar` ← `outputs/ablation/ablation1_multivariate_vs_univariate_H24.csv` (mỗi dòng tách series `multivariate` dùng `s2` và `univariate` dùng `s2_uni`; cả hai có `scale = 80.6958469228471`; `n_seeds=3`, `supports_error_bars=true`).
  2. `ablation2_multi_horizon` ← `outputs/ablation/ablation2_multi_horizon_H24_48_96_192.csv` + đối chiếu `outputs/reports/global_pretrain_summary_multivariate_H{24,48,96,192}.csv` (`n_seeds=3`, `supports_error_bars=true`).
  3. `ablation3_probsparse_vs_full` ← `outputs/ablation/ablation3_informer_probsparse_vs_full.csv` (tách series `wp03_stochastic_probsparse_training` và `wp03_full_attention_training`; `n_seeds=3`, `supports_error_bars=true`).
  4. `finetune_by_model` ← `outputs/reports/before_vs_after_by_model_multivariate_H24.csv` (`n_seeds=1`, `seeds=[42]`, `supports_error_bars=false`).
  5. `finetune_by_station` ← `outputs/reports/before_vs_after_by_station_multivariate_H24.csv` (`n_seeds=1`, `seeds=[42]`, `supports_error_bars=false`).
- Đơn vị: `mse` = `"z_score²"` → **`"(µg/m³)²"`** (`* scale²`), `rmse`/`mae` = `"z_score"` → **`"µg/m³"`** (`* scale`).

---

### 3.7. Bản đồ, Quy ước Biên Replay & Bảng Truy vết Tọa độ Từng Trạm (`P2-3` mới)
1. **Quy ước Đầy đủ cho Danh mục Đợt Smog Spikes (`smog_episodes.json`):**
   - **Cửa sổ replay chuẩn:** Với mỗi đỉnh `t_peak`, cửa sổ replay là **`[start_iso = t_peak - 48h, end_iso = t_peak + 24h]`** (bao gồm 2 đầu mút = **`73` khung giờ liên tiếp**).
   - **Điều kiện biên & lịch sử tối thiểu trước đỉnh:** Một mốc `t_peak` trong `telemetry_test.parquet` (`test_start = 2016-09-01 00:00 +08:00`, `test_end = 2017-02-28 23:00 +08:00`) chỉ là ứng viên hợp lệ khi đồng thời thỏa:
     1. `observed_station_count(t_peak) >= 9 / 12` (trung bình vùng tính riêng trên trạm có `pm25_is_observed == True`);
     2. **`t_peak >= test_start + 144h`** (đảm bảo ngay cả khung hình đầu tiên `start_iso = t_peak - 48h` vẫn có đủ tối thiểu **`96` giờ lịch sử** trước đó cho dự báo);
     3. **`t_peak <= test_end - 24h`** (đảm bảo `end_iso = t_peak + 24h` nằm trọn trong tập test).
   - **Chọn tham lam, đồng hạng & trường hợp `< 6` đợt hợp lệ:**
     - Sắp xếp ứng viên theo `(-regional_mean_pm25, timestamp_asc)`. Chọn tham lam tối đa `target_episode_count = 6` đỉnh có khoảng cách tối thiểu `>= 168h` (quy tắc lọc tách cửa sổ thời gian không chồng lấn, không chứng minh độc lập khí tượng).
     - **Nếu số đợt hợp lệ tìm được `k < 6`:** chỉ trả đúng `k` đợt thực tế tìm được (tuyệt đối không chèn đợt trùng hoặc giả), ghi rõ `target_episode_count: 6`, `actual_episode_count: k` trong `smog_episodes.json` và `/api/episodes`. Nếu `k == 0`, trả danh sách rỗng `[]` và UI chuyển về bộ chọn ngày/giờ thủ công.
   - **Giờ thiếu 0/12 trạm & `observed_gt_count == 0`:** Giờ có `observed_station_count == 0` trả `regional_mean_pm25: null`, `mean_wind: null` (UI hiển thị *"Thiếu quan trắc"*). Trong `/api/forecast/station`, khi `observed_gt_count == 0`, trả `mae: null`, `rmse: null` (UI hiển thị `"N/A (0 giờ quan trắc thật)"`).
2. **Truy vết Tọa độ Từng Trạm (`configs/stations_wgs84.json`):**
   - Không gắn nhãn "đã xác minh" nếu chỉ dẫn tên tổ chức chung chung. Mỗi mục trong `configs/stations_wgs84.json` bắt buộc có đủ schema truy vết:
     ```json
     {
       "station_id": "Dongsi",
       "lat": 39.929,
       "lon": 116.417,
       "crs": "EPSG:4326",
       "zone": "Trung tâm Nội đô",
       "verification_status": "verified | unverified_approximate",
       "source_name": "...",
       "source_record_id": "...",
       "verified_date": "YYYY-MM-DD | null"
     }
     ```
   - Trước khi đặt `verification_status: "verified"` trong giai đoạn triển khai, bắt buộc tra cứu/đối chiếu bảng tọa độ công bố cụ thể cho từng tên trạm (như bảng trạm PRSA/CNEMC/OpenAQ có mã bản ghi và ngày xác minh rõ ràng) + kiểm thử unit test xác nhận đủ 12 tên trạm khớp `configs/default.yaml` và tọa độ thuộc khung Bắc Kinh `[39.4°N–41.1°N, 115.4°E–117.5°E]`. Trạm nào chưa có bản ghi đối chiếu sơ cấp phải giữ nguyên `verification_status: "unverified_approximate"` và hiển thị ghi chú tương ứng trên bản đồ. Đường nền địa hình (`web/src/data/beijingBasemap.ts`) luôn ghi chú là **đường đồng mức sơ đồ tham khảo (schematic contours)**.
3. **Vật lý Gió & Phân mức PM2.5:** Tách `wd_source_deg` vs `wd_flow_deg = (wd_source_deg + 180) % 360`; nội suy `(u, v)`; thang `pm25_severity_band` khoảng nửa mở `[0, 35)`, `[35, 75)`, `[75, 115)`, `[115, 150)`, `[150, 250)`, `[250, +∞)`.

---

## 4. Triển khai Live VPS (`https://pm25.joiboi.app`) & Quy trình An toàn

- **Thư mục VPS:** `/opt/beijing-pm25-observatory/` (`app/`, `web_dist/`, `assets/{onnx,web_cache,scalers,samples}/`, `.venv/` chỉ cài `requirements-runtime.txt`, 0% `torch`, 0% Node.js).
- **Cô lập tuyệt đối với `cpa.joiboi.app` (`8317`) & `monitor.joiboi.app` (`8090`):**
  - Thêm `/etc/nginx/sites-available/pm25` (`proxy_http_version 1.1`, `proxy_request_buffering off`, `client_max_body_size 5M`, `client_body_timeout 15s`, `proxy_connect_timeout 5s`, `proxy_send_timeout 15s`, `proxy_read_timeout 60s`, phục vụ static `web_dist/`, proxy `/api/` → `127.0.0.1:8501`) và `/etc/systemd/system/pm25-observatory.service` (`MemoryHigh=220M`, `MemoryMax=256M`, `--workers 1 --limit-concurrency 16`, `OBSERVATORY_MAX_CACHED_SESSIONS=2`).
  - Bắt buộc `sudo nginx -t` pass trước `sudo systemctl reload nginx`; xác minh `cpa` và `monitor` bình thường sau reload.
- **Cổng DNS trước SSL:** Xác minh `pm25.joiboi.app` phân giải đúng về `20.48.29.172` trước khi chạy `sudo certbot --nginx -d pm25.joiboi.app`.
- **Rollback tức thời:** `sudo rm -f /etc/nginx/sites-enabled/pm25 && sudo nginx -t && sudo systemctl reload nginx && sudo systemctl disable --now pm25-observatory`.

---

## 5. Cổng Xác minh Định lượng (`V1` – `V7`)

| Cổng | Tiêu chí Pass Định lượng | Task |
| :---: | :--- | :---: |
| **V1 — Drift (17/17 Informer) & Parity trên `expected_release_keys`** | Khóa tập bắt buộc `expected_release_keys` **trước khi export/parity** (51 non-Informer + 17 Informer nếu có adapter chung); đánh giá đủ **17/17 `Informer`** trên `dev.csv` bằng `E_mse_orig` (`K=10`, `orig_seeds=101..110`) với nhánh fail-closed toàn khối khi trượt chéo; lưu `release_gate_summary` (`expected`, `attempted`, `passed`, `failed`, `missing`, `skipped`) độc lập với `servable`; **V1 chỉ PASS khi `set(passed_keys) == set(expected_release_keys)` và không có lỗi/thiếu/skipped** với `max(\|y_pt - y_onnx\|) < 1e-4` z-score (`< 0.00807 µg/m³`) qua 3 nhóm mẫu + kiểm tra riêng Encoder/Decoder + fixture thiếu 1 export, fixture 1 parity fail/skipped, fixture trượt chéo A/B & tie-break + API chặn model key không `servable` trên cả ONNX & PyTorch. | `T0501`, `T0502` |
| **V2 — CSV Readiness & Chống Leakage** | Pass 5 tests `PRSAValidator` cũ + 4 phản ví dụ Codex (`daily`, `15-min`, `all-NaN`, `all-Inf`) + mốc lệch giờ (`:30`) + `wd` lạ (`HTTP 422`) + `t₀-96h = Inf` không lọt vào cửa sổ + kế thừa biên trái `t₀-96h` + trạm lạ (`global_medians` + `'NW'`) + perturbation với `t₀` cố định kiểm chứng bất biến **cả `InferenceReadinessReport` lẫn tensor** + Univariate fallback + 0 `assert` sản phẩm. | `T0501` |
| **V3 — XAI Provenance & Integrity** | Kiểm chứng tuần tự hóa `heatmap_sample_0` khớp `max_diff == 0.0` với lượt tái lập của chính nó; ghi nhận `aggregate_max_abs_diff < 1e-3` với JSON WP04; UI gắn đủ biểu ngữ kiểm toán, nhãn bản tái lập, tách 2 cohort và không tuyên bố khớp bit-exact PNG gốc. | `T0504` |
| **V4 — Torch-Free & Docker Đủ 3 Cấp** | (a) Import `src.app.api` trong venv sạch Python 3.12 không có `torch` (`"torch" not in sys.modules`). (b) **Cấp 0 (zero-mount):** `/api/health` 200, `/api/stations` 200 (`test_stats: null`), `/api/csv/audit` 200 (`runtime_inference_available: false`), `/api/xai/summary` 200 (`interactive_matrix: null`), `/api/arena/metrics` 200, `/api/forecast/*` 503. (c) **Cấp 1 (`ENGINE=onnx`):** mount đủ → `manifest_verified: true` + chạy thật >= 1 dự báo `/api/forecast/station` & `/api/forecast/csv`; mount thiếu/hỏng hash manifest → chặn sạch bằng `503`. (d) **Cấp 2 (`ENGINE=pytorch`):** mount đủ → `engine: "pytorch"` + chạy thật >= 1 dự báo theo cùng allowlist; **ca suy giảm thiếu mask** (giữ đủ `.pt`, `onnx_manifest.json`, 3 scaler và `data/preprocess/test.csv`, **bỏ cả `telemetry_test.parquet` lẫn `data/raw/`**) → gọi `POST /api/forecast/station` trả `HTTP 200`, `observed_mask_available: false`, mọi `ground_truth[i].is_observed: null`, `observed_gt_count: null`, `mae: null`, `rmse: null`, `kpi_unavailable_reason: "observed_mask_source_unavailable"`, `/api/health` báo `map_replay: false`, `observed_gt_kpi: false`, `live_inference: true`. | `T0503` |
| **V5 — Frontend Build & Trình duyệt** | `npm run build` 0 lỗi TS/Vite; kiểm tra trực quan 4 tab trên Desktop & Mobile, xác nhận reduced-motion, hiển thị đúng 2 trạng thái lý do KPI `N/A` riêng biệt (`observed_mask_source_unavailable` vs `no_observed_ground_truth_in_window`), truy vết tọa độ trạm và tương phản chữ. | `T0501`, `T0502`, `T0504` |
| **V6 — Barrier Concurrency, Proxy Buffering & Live VPS** | Unit test đồng bộ dương tính ở cả 3 pha: (1) timeout/disconnect đọc body; (2) quá hạn `wait_timeout` (`429`); (3) giữ A trong cleanup sau `504`/`http.disconnect`, `await B_admission_waiting.wait()` rồi mới đọc spy → assert `request_B_receive_called == False`, `request_B_worker_submitted == False`, `peak_active_work == 1`, `A_cleanup_done < B_first_receive`, `A_cleanup_done < B_worker_submitted` (ca disconnect đặt `cancel_event` trước timeout & không gửi `504`), kèm ca mutation test khẳng định fixture fail nếu nhả slot sớm trước cleanup. Benchmark Linux Python 3.12 gồm cả **ca upload chậm/đồng thời qua Nginx thật** (`proxy_http_version 1.1`, `proxy_request_buffering off`): **cả `process_peak_rss_mib` lẫn `cgroup_memory_peak_mib <= 240 MiB`**, đo kèm **RSS worker Nginx và `MemAvailable`/Swap toàn máy**, `HTTP 429` (`X-Overload-Source: app-compute-gate`) tách bạch `HTTP 502/503` máy chủ (`0` lỗi server); `https://pm25.joiboi.app` chạy ổn định, `cpa`/`monitor` nguyên vẹn. | `T0503`, `WP06` |
| **V7 — Bằng chứng `docs/` & Git sạch** | Đầy đủ `docs/reports/T0501_*.md` – `T0504_*.md`, `docs/dev-logs/`, cập nhật `README.md`, `.gitignore` chặn tuyệt đối `.pt`, `.onnx`, `.parquet`, `dist/`, `node_modules/`. | `T0602`–`T0604` |

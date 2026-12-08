# GHI CHÚ BẢO VỆ ĐỒ ÁN & TỔNG HỢP KẾT QUẢ CHÍNH THỨC (`DL-PM25-BJ`)

- **Ngày cập nhật:** 2026-12-02 19:50 (UTC+7)
- **Phiên bản mô hình:** v3 (Chốt chính thức — `RUN_OWNER=v3`)
- **Nhánh Git chuẩn:** `feat/BPM25_T0304_finetune-4-strategies-benchmark`
- **Kho DagsHub MLOps:** https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning
- **Báo cáo số liệu đầy đủ:** `docs/reports/T0304_T0602_261202_1745.md`

---

## 1. Tổng kết Kết quả Chính thức (Không cần train GPU lại)

Toàn bộ thí nghiệm đã chạy trọn vẹn **3 seeds `[42, 1024, 2026]` × 4 kiến trúc (`LSTM`, `DLinear`, `Informer`, `PatchTST`) × 4 chân trời (`H ∈ {24, 48, 96, 192}`)**, cộng thêm **Univariate `H=24`**, **Informer Full Attention `H={96, 192}`**, **Fine-tuning 12 trạm** (Cách B 4 chiến lược ở `H=24` + `gradual_unfreeze` ở `H=48/96/192`), và **XAI (SHAP + Integrated Gradients)** trên Champion mới.

### 1.1. Bảng kết quả chính ở `H=24` (dự báo 24 giờ tới, đa biến `D=31`)

| Mô hình | Test MSE (z-score) | RMSE thực tế ($\mu\text{g/m}^3$) | MAE thực tế ($\mu\text{g/m}^3$) | Bắt đỉnh (`PeakCap`) | Tham số | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **DLinear** *(Champion MSE)* | **`0.8127 ± 0.0022`** | **`72.75 ± 0.10`** | `48.76 ± 0.04` | `66.9%` | **4,688** | **46 MB** |
| **PatchTST** *(Champion MAE & Đỉnh)* | `0.8371 ± 0.0568` *(seed 2026: `0.7749`)* | `73.80 ± 2.52` | **`46.96 ± 1.14`** | **`72.8%`** | 762,171 | 1,350 MB |
| **Informer (`ProbSparse`)** | `0.9154 ± 0.1035` | `77.13 ± 4.31` | `49.81 ± 1.89` | `68.6%` | 483,841 | 935 MB |
| **LSTM** | `1.2418 ± 0.1647` | `89.79 ± 5.97` | `60.48 ± 3.19` | `70.0%` | 217,624 | 300 MB |

### 1.2. Bảng 5 Champion Chính thức trên DagsHub (`outputs/reports/champion_registry.json`)

| Cấu hình `(mode, H)` | Mô hình vô địch | Registry Version | Test MSE | Test MAE |
|---|---|---|---:|---:|
| `multivariate_H24` | **DLinear** | `BPM25_DLinear_multivariate_H24:v4` | `0.812747` | `0.604222` |
| `multivariate_H48` | **DLinear** | `BPM25_DLinear_multivariate_H48:v3` | `1.111771` | `0.757846` |
| `multivariate_H96` | **DLinear** | `BPM25_DLinear_multivariate_H96:v3` | `1.386860` | `0.883458` |
| `multivariate_H192` | **DLinear** | `BPM25_DLinear_multivariate_H192:v4` | `1.476717` | `0.926587` |
| `univariate_H24` | **PatchTST** | `BPM25_PatchTST_univariate_H24:v3` | `0.840755` | `0.607608` |

> **Ghi chú tài sản MLOps:** 261 tệp trọng số/dữ liệu đã đẩy lên DagsHub S3 (`dvc status -r dagshub` = `in sync`); MLflow tách rõ ngăn phiên bản `BPM25_v3_*` (khóa `champion`) và ngăn chính thức `BPM25_*` (`promoted_by=v3`).

---

## 2. Mức độ Cải thiện so với Các Bản Cũ

### 2.1. So với Champion cũ trên DagsHub (29/11)
Thắng **4/5 cấu hình Champion**:
- `multivariate_H24`: `0.8688 → 0.8127` (**`-6.45%` MSE**).
- `multivariate_H48`: `1.1680 → 1.1118` (**`-4.82%` MSE**).
- `multivariate_H96`: `1.3736 → 1.3869` (`+0.96%`, nằm trong độ lệch chuẩn; `PatchTST` cải thiện MAE xuống `0.8591`).
- `multivariate_H192`: `1.4944 → 1.4767` (**`-1.18%` MSE**; sau Fine-tune `Informer` giảm tiếp còn **`1.4327`**, tức `-4.13%`).
- `univariate_H24`: `DLinear 0.8484` bị **`PatchTST 0.8408`** lật ngôi (**`-0.90%` MSE**).

### 2.2. So với bản Kaggle trước tinh chỉnh LR/Dropout (28/11 — cùng dữ liệu `D=31`)
- **Informer (`lr: 2e-4 → 1e-4`):** giảm mạnh nhất — `H=24` từ `1.1000 ± 0.2205` → **`0.9154 ± 0.1035`** (**`-16.8%` MSE**, std giảm >2×); `H=48` từ `1.4860 ± 0.2439` → **`1.1843 ± 0.0406`** (**`-20.3%` MSE**, std giảm **6×**); `H=96` từ `1.5411` → **`1.4564`** (**`-5.5%` MSE**).
- **Ablation 3 (`ProbSparse` vs `Full Attention`):** `ProbSparse` giờ **thắng ở cả `H=96` (`-2.14%` RMSE, `-12.33%` VRAM) lẫn `H=192` (`-0.80%` RMSE, nhanh `1.10×`, `-9.52%` VRAM)**.
- **LSTM (`lr: 3e-4 → 1.5e-4`, `dropout: 0.30 → 0.35`):** `H=48` giảm `1.4812 → 1.3541` (**`-8.6%`**, std giảm ~5×); `H=96` giảm `1.5548 → 1.4307` (**`-8.0%`**, std giảm ~8×).
- **PatchTST:** cải thiện ở `H=48` (`1.2409 → 1.2235`) và `H=192` (`1.5009 → 1.4902`, `SpikeMAE` giảm `140.3 → 132.6 µg/m³`). Tại `H=24`, trung bình 3 seeds là `0.8371` (cao hơn bản 28/11 `0.7810` do 2 seed đầu dao động), nhưng `seed=2026` chạm **`0.7749`** và **PeakCap tăng mạnh từ `68.1%` → `72.8%`**.

### 2.3. So với Fine-tuning 12 trạm cũ (Cải thiện đột phá nhất)
Nhờ đồng nhất `loss_type="mse"`, `stride=2`, `batch_size=64` và triển khai **Cách B (4 chiến lược: `head_only`, `discriminative_lr`, `gradual_unfreeze`, `lora_l2sp`)**:

| Mô hình | Fine-tune cũ (`H=24`) | Fine-tune mới (`H=24` Cách B & `H=48/96/192` `gradual_unfreeze`) |
|---|---|---|
| **Informer** | `0/12` trạm (`0.0%`) | `H=24`: **`6/12`** (`MAE +1.77%`) \| `H=48`: **`12/12`** (**`+5.14%` MSE**) \| `H=192`: **`11/12`** (**`+3.46%`**, MSE **`1.4327`**) |
| **DLinear** | `2/12` trạm (`+0.08%`) | `H=24`: **`6–7/12`** (`+0.28%`) \| `H=96`: **`10/12`** (`+1.18%`) \| `H=192`: **`12/12`** (`+2.54%`) |
| **PatchTST** | `1/12` trạm (`-0.10%`) | `H=24`: `2/12` \| `H=192`: **`7/12`** (`+0.76%` MSE, **`+3.96%` MAE**) |
| **LSTM** | `0/12` trạm (`0.0%`) | `H=24`: `1–2/12` \| `H=48/96/192`: **`3–4/12`** trạm |

### 2.4. So với XAI (WP04) cũ
- Sai số hội tụ Riemann của **Integrated Gradients** giảm từ **`25.698`** (bản gốc chưa scale) → **`0.199`** (bản 29/11) → **`2.51e-06`** (`0.000003`) trên Champion mới.
- Xuất đủ **8 biểu đồ `.png` + 2 tệp `.json`** trong `outputs/reports/` (và đã lưu trên DagsHub Artifacts run `55f16211372446eea32d29767023b79a`):
  - **SHAP:** `shap_global_importance.png`, `shap_temporal_profile.png`, `shap_domain_groups.png`, `shap_beeswarm_summary.png`, `shap_global_importance.json`.
  - **IG:** `ig_smog_spike_heatmap.png`, `ig_spike_vs_normal_comparison.png`, `ig_temporal_attribution_curve.png`, `ig_wind_directions_breakdown.png`, `ig_smog_spikes_attribution.json`.

---

## 3. 5 Câu hỏi Hiểm của Ban Giám khảo Khó tính & Cách Trả lời Chặt chẽ

### Câu hỏi 1: *"Thiếu mốc sàn Naive / Persistence Baseline — làm sao biết Deep Learning hơn đoán ngây thơ?"*
- **Điểm cần vá ngay (không cần GPU, ~5 giây CPU):** Bổ sung 1 script nhỏ đánh giá **Persistence** ($\hat{y}_{t+1..t+H} = y_t$) và **Seasonal Naive 24h** ($\hat{y}_{t+k} = y_{t+k-24}$) trên đúng tập `test.csv` cho cả 4 mốc `H={24, 48, 96, 192}` để chèn làm hàng đầu tiên trong bảng so sánh.

### Câu hỏi 2: *"Tại sao `Dev MSE (~0.20)` chênh tới 4 lần so với `Test MSE (~0.81)`? Có bị overfit hay chia tập lỗi không?"*
- **Trả lời bằng chứng cứ phân phối theo mùa (Seasonal Distribution Shift):**
  - Chia dữ liệu nhân quả theo thời gian tại Bắc Kinh khiến `dev` rơi vào **mùa hè (05–08/2016)** — trời ít bụi, phương sai chỉ `var_dev = 0.2619`.
  - Tập `test` rơi vào **mùa đông sưởi ấm (09/2016–02/2017)** — nhiều đợt bão bụi cực đoan `> 500 µg/m³`, phương sai cao gấp ~4 lần (tương đồng với `train_dev` mùa đông `var_train_dev = 0.8735`).
  - Chính vì phát hiện này, nhóm đã thiết kế cơ chế chọn checkpoint **`balanced_dev`** (trung bình có trọng số theo phương sai giữa `train_dev` mùa đông và `dev` mùa hè) thay vì chọn mù theo `dev` mùa hè.

### Câu hỏi 3: *"Trong Ablation 1 (RQ1), `LSTM` đa biến tệ hơn đơn biến `30.4%`, `Informer` tệ hơn `6.0%` — vậy kết luận đa biến tốt hơn có sai không?"*
- **Trả lời chuẩn khoa học (tuyệt đối không kết luận cào bằng):**
  - Hiệu quả của 31 biến ngoại sinh **phụ thuộc vào kiến trúc mô hình**.
  - Các kiến trúc chống nhiễu kênh tốt như **`DLinear`** (`-3.98%` MSE) và **`PatchTST`** (`-4.23%` MAE nhờ cơ chế *Channel-Independence*) thực sự trích xuất được tín hiệu khí tượng hữu ích.
  - Ngược lại, các mô hình trộn toàn bộ 31 kênh ngay ở đầu vào (`LSTM`, `Informer`) dễ bị nhiễu chiều bởi 16 biến hướng gió one-hot thưa.

### Câu hỏi 4: *"Vì sao Transformer SOTA (`PatchTST`) nặng gấp 160× tham số mà MSE vẫn thua `DLinear`, và Fine-tune `H=24` chỉ thắng `1–6/12` trạm?"*
- **Trả lời bằng 2 phát hiện thực nghiệm sắc nét:**
  1. **Đánh đổi giữa MSE trung bình và bắt đỉnh cực đoan:** Kết quả khớp với nghiên cứu kinh điển của **Zeng et al. (AAAI 2023)** — `DLinear` phân rã tuyến tính dự báo mượt (`RangeRatio 34.9%`) nên ít bị phạt bình phương sai số trên tập test mùa đông nhiễu mạnh. Trong khi đó, **`PatchTST` thắng toàn diện về MAE (`46.96` vs `48.76 µg/m³`) và bắt đỉnh ô nhiễm (`PeakCap 72.8%` vs `66.9%`) trên cả 4 chân trời** (riêng `seed=2026` đạt `MSE = 0.7749` vượt DLinear).
  2. **Fine-tune phát huy sức mạnh ở chân trời xa:** Tại `H=24`, dữ liệu 1 trạm nhỏ hơn 12 lần tập gộp nên dễ overfit (`head_only` là chiến lược an toàn nhất). Ở chân trời 4–8 ngày (`H=48/96/192`), vi khí hậu và địa hình riêng từng trạm chi phối mạnh nên `gradual_unfreeze` cải thiện **`10–12/12` trạm** — đưa `Informer H=192` xuống **`1.4327`**, tốt nhất toàn bảng `H=192`.

### Câu hỏi 5: *"Vì sao cùng trên Champion `DLinear H=24`, `SHAP` cho Top 1 là `pm2.5` còn `IG` lại cho Top 1 là `pres` (`0.2176`, gấp 10× `pm2.5`)?"*
- **Trả lời bằng đúng bản chất toán học của 2 phương pháp:**
  - **SHAP** đo đóng góp trung bình toàn cục trên 50 mẫu test so với phân phối nền `train` (đủ 4 mùa) → phản ánh quán tính `pm2.5`, chu kỳ mùa `month_sin/cos` và gió lạnh Tây Bắc `wd_NW`, `wspm`.
  - **Integrated Gradients** đo riêng trên **30 đợt đỉnh bụi mùa đông (`PM2.5 > 150`)** tích phân từ baseline `z = 0` (trung bình năm) → trong mùa đông Bắc Kinh, áp suất khí quyển cao nghịch nhiệt (`pres`) lệch dương rất lớn khỏi `0`, khiến tích phân theo đường thẳng trên mô hình tuyến tính làm nổi bật mạnh tín hiệu `pres` (khớp vật lý nghịch nhiệt giữ bụi tại Bắc Kinh).

---

## 4. Checklist Việc Còn Lại Trước Ngày Bảo vệ

- [ ] **1. Bổ sung Baseline sàn `Persistence` & `Seasonal Naive (24h)`** trên `test.csv` (`H=24/48/96/192`, chạy CPU ~5 giây, không cần train lại).
- [ ] **2. Xây dựng / Tích hợp Web Demo Streamlit (`WP05` — `src/app/main.py`):**
  - Kiểm tra nhánh/code cục bộ hiện có của nhóm xem đã triển khai chưa để tránh làm trùng.
  - Cắm trực tiếp `ArtifactResolver` + `champion_registry.json` + 192 checkpoint từng trạm + 8 hình XAI + bảng Ablation/Cách B; kiểm thử chạy thực tế với `streamlit run src/app/main.py` (và Docker).
- [ ] **3. Cập nhật Báo cáo cuối kỳ, Slide & Notebook `02_xai_analysis.ipynb`:**
  - Thay số liệu bằng bảng chuẩn từ `docs/reports/T0304_T0602_261202_1745.md` và chèn 8 hình XAI mới.
  - *(Tùy chọn cộng điểm)* Chạy thêm 1 bản SHAP/IG trên `PatchTST H=24` để đối chứng đồng thuận vật lý giữa 2 kiến trúc khác nhau.
- [ ] **4. Dọn & Merge nhánh Git:**
  - Xem xét khôi phục template sạch cho `notebooks/kaggle/train_and_finetune_kaggle.ipynb` (nếu không muốn giữ bản log cục bộ ~268 KB).
  - Tạo PR hợp nhất `feat/BPM25_T0304_finetune-4-strategies-benchmark` vào nhánh chính sau khi nhóm duyệt.

---

## 5. Nhắc nhanh Quy trình Vận hành DagsHub (Phiên bản `v3` & Hợp nhất)

- **Thử nghiệm / Debug cá nhân (khóa `champion`):**
  ```powershell
  python scripts/sync_dagshub.py --run-owner <ten_ngan> --scope personal
  ```
  → Đẩy vào `BPM25_<ten_ngan>_*`, gắn alias `candidate_<ten_ngan>`, tự chặn ghi đè `champion`.
- **Chốt chính thức vào bảng chung & DVC S3:**
  ```powershell
  python scripts/sync_dagshub.py --run-owner <ten_ngan> --scope official
  ```
  → Đẩy vào `BPM25_*`, cập nhật DVC S3 và xét thăng hạng `champion` (ghi rõ `promoted_by`).

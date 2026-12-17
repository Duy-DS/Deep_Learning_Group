# 🌫️ DỰ BÁO NỒNG ĐỘ BỤI MỊN $\text{PM}_{2.5}$ TẠI BẮC KINH BẰNG DEEP LEARNING, XAI, MLOPS (DVC/DAGSHUB) & PRODUCTION OBSERVATORY

[![Project Code](https://img.shields.io/badge/Project_Code-DL--PM25--BJ-1f6feb?style=for-the-badge)](#)
[![Task Prefix](https://img.shields.io/badge/Task_Prefix-BPM25-238636?style=for-the-badge)](#)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?style=for-the-badge&logo=python)](#)
[![ONNX Runtime](https://img.shields.io/badge/Serving-ONNX_Runtime_(Torch--Free)-005CED?style=for-the-badge&logo=onnx)](#)
[![React 19](https://img.shields.io/badge/Frontend-React_19_%2B_ECharts_5-0ea5e9?style=for-the-badge&logo=react)](#)
[![DVC + DagsHub](https://img.shields.io/badge/MLOps-DVC_S3_%2B_DagsHub_v3-7c3aed?style=for-the-badge)](https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning)
[![Live Demo](https://img.shields.io/badge/Live_Demo-pm25.joiboi.app-10b981?style=for-the-badge)](https://pm25.joiboi.app)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage_3--Tier-2496ed?style=for-the-badge&logo=docker)](#)

> **Mã đề tài:** `DL-PM25-BJ` | **Mã quản lý công việc:** `BPM25` | **Live Production Observatory:** [**https://pm25.joiboi.app**](https://pm25.joiboi.app) | **DagsHub MLOps:** [**tranchivy2005official/beijing-pm25-deeplearning**](https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning) | **MLFLOW:**[**logs**](https://dagshub.com/tranchivy2005official/beijing-pm25-deeplearning.mlflow/) | **DRIVE:**[**Checkpoints**](https://drive.google.com/drive/folders/1AaKHRC-_WUQ5eZSdY9nRcINfQkfcefJL?usp=sharing)
>
> **Phạm vi thực nghiệm chuẩn hóa:** **12 trạm quan trắc chất lượng không khí Bắc Kinh** (UCI PRSA `2013–2017`) • **$D=31$ đặc trưng đa biến** ($11$ biến khí thải/khí tượng + $4$ cyclic $\sin/\cos$ + $16$ one-hot `wd_*`) & **$D=1$ đơn biến** (`pm2.5`) • Chuỗi thời gian dài ($L=96 \rightarrow H \in \{24, 48, 96, 192\}$) • **3 Random Seeds** `[42, 1024, 2026]` • **Fine-tuning 4 chiến lược Cách B (`T0304`)** • **280 checkpoint v3 quản trị qua DagsHub DVC S3** • **68 mô hình ONNX `opset=17`** (`torch-free` runtime) • **XAI Glass-Box** (`SHAP` & `Integrated Gradients`) • Quản trị dự án *Evidence-First*.

> [!TIP]
> **🧠 Bắt đầu nhanh với Bản đồ Tri thức & Kiến trúc Sống động (`Living Knowledge Map`):** Mở ngay [**`docs/KNOWLEDGE_MAP.md`**](./docs/KNOWLEDGE_MAP.md) để khám phá **Sơ đồ Mạng Nơ-ron Kiến trúc có nút bấm điều hướng trực tiếp tới từng file code**, **Lộ trình đọc hiểu hệ thống trong 15 phút**, **Cây giải phẫu mã nguồn 3 cấp đóng/mở (`<details>`)** và **Ma trận 125 kiểm thử tự động**.

---

## 📖 MỤC LỤC
- 🧠 [**Bản đồ Tri thức & Kiến trúc Sống động (`docs/KNOWLEDGE_MAP.md`)**](./docs/KNOWLEDGE_MAP.md) *(Lộ trình 15 phút & Cây giải phẫu toàn bộ mã nguồn)*
1. [Bối cảnh Khoa học & Câu hỏi Nghiên cứu (RQs)](#-1-bối-cảnh-khoa-học--câu-hỏi-nghiên-cứu-rqs)
2. [Kiến trúc Hệ thống Đa tầng (Top-Down Visual Hierarchy)](#-2-kiến-trúc-hệ-thống-đa-tầng-top-down-visual-hierarchy)
   - [Tầng 1 — Tổng quát (Level 1: System Context)](#21-tầng-1--góc-nhìn-tổng-quát-level-1-system-context--end-to-end-overview)
   - [Tầng 2 — Chi tiết (Level 2: Pipeline, DVC/DagsHub, ONNX Serving & Observatory SPA)](#22-tầng-2--góc-nhìn-chi-tiết-level-2-data-model-pipeline-dvcdagshub-onnx-serving--observatory-spa)
   - [Tầng 3 — Trọng tâm (Level 3: SOTA, XAI & Runtime Guardrails)](#23-tầng-3--góc-nhìn-trọng-tâm-level-3-sota-xai--runtime-guardrails)
3. [Cấu trúc Kho lưu trữ (Repository Structure)](#-3-cấu-trúc-kho-lưu-trữ-repository-structure)
4. [Thiết lập Thực nghiệm & Kết quả Đối chứng Chính thức (`v3`, `RQ1`–`RQ3`)](#-4-thiết-lập-thực-nghiệm--kết-quả-đối-chứng-chính-thức-v3-rq1rq3)
5. [MLOps, DVC & DagsHub (v3 Single Source of Truth)](#-5-mlops-dvc--dagshub-v3-single-source-of-truth)
6. [Hướng dẫn Cài đặt, Vận hành 3 Cấp, Docker, CI 2-Job & Live VPS (`https://pm25.joiboi.app`)](#-6-hướng-dẫn-cài-đặt-vận-hành-3-cấp-docker-ci-2-job--live-vps)
7. [Quy chuẩn Kỹ thuật, Git & Hệ thống Bằng chứng (Evidence-Driven)](#-7-quy-chuẩn-kỹ-thuật-git--hệ-thống-bằng-chứng-evidence-driven)
8. [Phân công Nhiệm vụ & Thành viên (Work Packages)](#-8-phân-công-nhiệm-vụ--thành-viên-work-packages)
9. [Tài liệu Tham khảo](#-9-tài-liệu-tham-khảo)

---

## 🔬 1. BỐI CẢNH KHOA HỌC & CÂU HỎI NGHIÊN CỨU (RQs)

Bắc Kinh và vùng đồng bằng Hoa Bắc (North China Plain) thường xuyên đối mặt với các đợt ô nhiễm bụi mịn $\text{PM}_{2.5}$ ($\le 2.5\ \mu\text{m}$) nghiêm trọng, đặc biệt vào mùa đông khi nghịch nhiệt kết hợp điểm sương cao và gió lặng. Nghiên cứu nền tảng của **Zhang et al. (2017)** (*Proc. R. Soc. A 473:20170457*) chỉ ra hơn $70\%$ biến thiên $\text{PM}_{2.5}$ chịu chi phối bởi động lực học khí tượng (điểm sương `DEWP`, hướng gió `WD`, tốc độ gió `WSPM`, áp suất `PRES`, lượng mưa `RAIN`).

> [!NOTE]
> **Minh bạch phạm vi dữ liệu thực tế (`12` trạm UCI PRSA vs. tài liệu tham khảo):** Zhang et al. (2017) được giữ làm nền tảng lý thuyết (khảo sát 36 trạm BMEMC + 15 trạm khí tượng); phạm vi thực nghiệm xuyên suốt WP01–WP06 của kho lưu trữ `course_project` là **12 trạm quan trắc công khai UCI PRSA (`2013-03-01` đến `2017-02-28`, `420,768` bản ghi giờ)**: `Aotizhongxin`, `Changping`, `Dingling`, `Dongsi`, `Guanyuan`, `Gucheng`, `Huairou`, `Nongzhanguan`, `Shunyi`, `Tiantan`, `Wanliu`, `Wanshouxigong`. Mỗi trạm gồm **11 biến khí thải/khí tượng liên tục** (`pm2.5`, `pm10`, `so2`, `no2`, `co`, `o3`, `temp`, `pres`, `dewp`, `rain`, `wspm`) + **4 đặc trưng chu kỳ** (`hour_sin`, `hour_cos`, `month_sin`, `month_cos`) + **16 chiều one-hot hướng gió** (`wd_*`) $\Rightarrow$ **`D = 31` đặc trưng đa biến** (và **`D = 1`** `pm2.5` đơn biến).

Dự án **`DL-PM25-BJ`** kiểm chứng thực nghiệm 3 câu hỏi nghiên cứu cốt lõi (tổng hợp theo chuẩn **v3 Single Source of Truth** trong [`DEFENSE_NOTES_261202.md`](./docs/thesis/DEFENSE_NOTES_261202.md) và [`T0304_T0602_261202_1745.md`](./docs/reports/T0304_T0602_261202_1745.md)):

| Mã RQ | Câu hỏi Nghiên cứu (Research Question) | Kết luận Thực nghiệm Xác thực (Bản chốt `v3` & Đối chứng WP04/WP06) |
| :--- | :--- | :--- |
| **RQ1** | Kiến trúc **PatchTST** có làm giảm đáng kể sai số $\text{MSE}/\text{MAE}$ ở khung dự báo dài hạn ($H = 96, 192$) so với **LSTM Baseline** / **DLinear** không? | **Phân hóa rõ giữa MSE toàn cục và MAE/Bắt đỉnh:** Trên toàn tập Test (3 seeds, `z-score`, bản chốt **v3**), **`DLinear` giữ ngôi Champion MSE ở cả 4 mốc** $H \in \{24, 48, 96, 192\}$ (`0.812747 -> 1.476717`, chỉ `4.7k–37.3k` tham số, `46–66 MB` VRAM). Ngược lại, **`PatchTST` dẫn đầu toàn diện về MAE (`0.58193` / `46.96 µg/m³` @ `H=24`) và bắt đỉnh ô nhiễm (`Peak Capture = 72.76%` @ `H=24`, vượt trội ở cả 4 mốc `H`)**, đồng thời lật ngôi vô địch ở bài toán đơn biến `univariate_H24` (`0.840755`). |
| **RQ2** | Tinh chỉnh trọng số riêng cho từng trạm (**Station-specific Fine-tuning**) có vượt trội hơn một mô hình tiền huấn luyện toàn cục cho cả 12 trạm không? | **Phụ thuộc chiến lược & chân trời dự báo (`T0304` Cách B — 4 chiến lược: `head_only`, `discriminative_lr`, `gradual_unfreeze`, `lora_l2sp`):** Chọn mô hình hoàn toàn trên `balanced_dev` (chống data leakage). Tại `H=24`, `head_only` ổn định nhất (`DLinear` `6/12` trạm, `Informer` `6/12` trạm `+1.77%` MAE). Ở chân trời dài (`H=48/96/192`), `gradual_unfreeze` bứt phá mạnh: **`Informer H=48` cải thiện `12/12` trạm (`+5.14%` MSE)**, **`Informer H=192` cải thiện `11/12` trạm (`+3.46%` $\rightarrow$ MSE `1.4327`, thấp nhất toàn bảng `H=192`)**, **`DLinear H=192` cải thiện `12/12` trạm (`+2.54%`)**, `PatchTST H=192` cải thiện `7/12` trạm (`+3.96%` MAE). |
| **RQ3** | Các biến khí tượng (`DEWP`, `PRES`, `RAIN`) và hướng gió (`WD`) có cải thiện độ chính xác tại các đỉnh ô nhiễm (**Smog Spikes**, $\text{PM}_{2.5} > 150\ \mu\text{g/m}^3$) và được XAI lý giải nhất quán không? | **Được xác nhận theo kiến trúc & phân tầng khung giờ:** Trên toàn tập Test `v3` (`Ablation 1`, `H=24`), các kiến trúc chống nhiễu kênh tốt như **`DLinear`** (`-3.98%` MSE) và **`PatchTST`** (`-4.23%` MAE nhờ *Channel-Independence*) khai thác hiệu quả 31 đặc trưng, trong khi `LSTM`/`Informer` nhạy cảm hơn với 16 cột one-hot hướng gió thưa. Trong **Cohort B WP04** (`1,021` cửa sổ trượt `any(y[0:24]>150)`), `PatchTST` đa biến đạt đỉnh cải thiện tại `H=12h` (`+2.75%` MAE, `+2.83%` RMSE). XAI **SHAP** & **Integrated Gradients** (`v3` Riemann delta = **`2.51e-06`**) xác nhận vai trò của quán tính `pm2.5`, chu kỳ mùa `month_sin/cos`, gió Tây Bắc `wd_NW`/`wspm`, và nghịch nhiệt áp suất cao `pres` + điểm sương `dewp` trong mùa đông Bắc Kinh. |

---

## 🏗️ 2. KIẾN TRÚC HỆ THỐNG ĐA TẦNG (TOP-DOWN VISUAL HIERARCHY)

Hệ thống được mô hình hóa theo tư duy **Levels of Abstraction (C4)** từ **Tổng quát (Context)** $\rightarrow$ **Kiến trúc Pipeline, MLOps DVC/DagsHub, ONNX Serving & SPA (Container)** $\rightarrow$ **Cơ chế Mô hình SOTA, XAI & Bảo toàn RAM Thực thi (Core Focus)**.

---

### 2.1. Tầng 1 — Góc nhìn Tổng quát (Level 1: System Context & End-to-End Overview)

```mermaid
flowchart LR
    subgraph INPUT ["🌍 NGUỒN DỮ LIỆU & ĐẦU VÀO"]
        direction TB
        S1["📡 12 Trạm UCI PRSA Bắc Kinh (2013-2017)<br/>420,768 bản ghi giờ • Quản lý qua data/raw.dvc"]
        S2["🌦️ D=31 Đặc trưng Đa biến & D=1 Đơn biến<br/>11 biến vật lý + 4 Cyclic + 16 One-Hot WD"]
        S3["📄 CSV Tải lên Từ Người Dùng<br/>Cáp kiểm soát <= 5 MiB (UTF-8 BOM / CRLF)"]
    end

    subgraph CORE ["🧠 HỆ THỐNG DEEP LEARNING, XAI, MLOPS & OBSERVATORY"]
        direction TB
        P1["🛡️ WP01: Data Pipeline Chống Leakage<br/>Chia mốc cố định 70.9/8.3/8.4/12.4% • Scaler thuần Train"]
        P2["⚡ WP02 & WP03: Huấn luyện 3 Seeds & Fine-tune Cách B<br/>LSTM, DLinear, Informer, PatchTST • 4 chiến lược T0304"]
        P3["☁️ WP06 MLOps: DagsHub DVC S3 & MLflow Registry<br/>280 .pt + 2 .joblib trên S3 • Personal vs Official Scope"]
        P4["🔍 WP04: XAI Glass-Box & Quỹ đạo 6h/12h/24h<br/>SHAP Global, IG Smog Spikes & Confusion Matrix"]
        P5["🏭 WP05: Export ONNX & Serving 3-Tier<br/>68 ONNX opset=17 (Torch-Free) • FastAPI AdmissionMiddleware"]
        P1 --> P2 --> P3 --> P4 --> P5
    end

    subgraph OUTPUT ["🚀 SẢN PHẨM PRODUCTION & BẰNG CHỨNG"]
        direction TB
        O1["🌐 React 19 + ECharts 5 Observatory SPA<br/>4 Tab: Bản đồ Gió IDW, XAI Lab, Model Arena, CSV Sandbox"]
        O2["🐳 Live Production VPS & Docker 3-Tier + CI 2-Job<br/>https://pm25.joiboi.app (239.07 MiB VmHWM / 220.25 MiB Cgroup / 0 Swap)"]
        O3["📁 Hệ Thống Bằng Chứng (docs/ & outputs/)<br/>Reports, Defense Notes, Ablation CSVs, Dev Logs"]
    end

    INPUT ==> CORE ==> OUTPUT

    classDef inputStyle fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    classDef coreStyle fill:#0f172a,stroke:#818cf8,stroke-width:2px,color:#f8fafc;
    classDef outStyle fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#f8fafc;
    class S1,S2,S3 inputStyle;
    class P1,P2,P3,P4,P5 coreStyle;
    class O1,O2,O3 outStyle;
```

---

### 2.2. Tầng 2 — Góc nhìn Chi tiết (Level 2: Data-Model Pipeline, DVC/DagsHub, ONNX Serving & Observatory SPA)

```mermaid
graph TD
    subgraph WP01 ["📦 WP01: DATA PIPELINE (src/data_pipeline/)"]
        Raw["data/raw/ (data/raw.dvc — 12 PRSA CSV)<br/>read-only, mặt nạ quan trắc thật"] --> Pre["preprocess.py & dataset.py<br/>Mốc lịch sử: 70.91% train / 8.28% train_dev / 8.42% dev / 12.39% test"]
        Pre -->|Fit thuần Train| Scalers["Scaler Đã Khóa:<br/>s1 (WP01 30f), s2 (31f), s2_uni (D=1)<br/>scale_pm25 = 80.6958 µg/m3"]
    end

    subgraph WP02_03_04 ["⚙️ WP02-04 & MLOPS (src/models, src/training, src/mlops, src/xai)"]
        Scalers --> Train["training_loop.py & train_baseline.py<br/>3 Seeds [42, 1024, 2026], L=96, H ∈ {24,48,96,192}"]
        Train --> FT["fine_tune.py + src/training/finetune_strategies.py<br/>4 chiến lược Cách B (head_only, disc_lr, gradual_unfreeze, lora_l2sp)"]
        Train & FT --> DVC["DVC 8-Stage Pipeline (dvc.yaml / dvc.lock)<br/>DagsHub S3 (280 .pt + 2 .joblib) & MLflow Registry (5/5 Champions)"]
        DVC --> EvalXAI["src/xai/ (SHAP, IG) & src/evaluation/trajectory_and_confusion.py<br/>ArtifactResolver strict=True (model_kwargs + wrappers)"]
    end

    subgraph ASSET_BUILD ["🔧 T0502: OFFLINE ASSET GATE (scripts/prepare_observatory_assets.py)"]
        DVC --> DriftGate{"Cổng Drift 17 Informer trên dev.csv<br/>Hỗ trợ checkpoint v2/v3 (model_kwargs + seed42 finetuned)"}
        DriftGate -->|Thắng: FixedIndexProbSparse| V1Export["Xuất 68 ONNX opset=17 + V1 Gate<br/>SHA-256 onnx_manifest.json + V3 xai_interactive.json"]
        Raw & Scalers --> WebCache["outputs/web_cache/<br/>telemetry_test.parquet, smog_episodes.json,<br/>imputation_stats_wp01.json"]
    end

    subgraph WP05_06 ["🖥️ WP05 & WP06: FASTAPI TORCH-FREE + REACT 19 + CI/DEPLOY"]
        V1Export & WebCache & EvalXAI --> Registry["AssetRegistry & Repositories<br/>(data_repository.py, asset_registry.py)"]
        Registry --> Gate["InferenceReadinessGate & CausalPreprocessor<br/>Cắt <= t0 trước mọi kiểm tra (prep_v1_wp01_causal_upload)"]
        Gate --> Engines["ForecastEngineFactory<br/>ONNX LRU maxsize=2 (0% torch) | PyTorch Fallback"]
        Engines --> FastAPI["src/app/api.py (12 REST Endpoints)<br/>+ ComputeAdmissionMiddleware (MaxWait=4, Worker=1)"]
        FastAPI <-->|JSON / Multipart <= 5 MiB| ReactSPA["web/src/ (React 19 + TS + Tailwind v4 + ECharts 5)<br/>4 Tabs: MapForecast, XaiLab, ModelArena, CsvSandbox"]
        FastAPI & ReactSPA --> Prod["Dockerfile (2-Stage/3-Tier) + deploy/ (Nginx, systemd)<br/>CI 2-Job (v4-docker-verify.yml) + Live: https://pm25.joiboi.app"]
    end

    classDef wp1 fill:#1e3a8a,stroke:#60a5fa,stroke-width:2px,color:#fff;
    classDef wp234 fill:#312e81,stroke:#a78bfa,stroke-width:2px,color:#fff;
    classDef asset fill:#4c1d95,stroke:#c084fc,stroke-width:2px,color:#fff;
    classDef wp56 fill:#14532d,stroke:#4ade80,stroke-width:2px,color:#fff;
    class Raw,Pre,Scalers wp1;
    class Train,FT,DVC,EvalXAI wp234;
    class DriftGate,V1Export,WebCache asset;
    class Registry,Gate,Engines,FastAPI,ReactSPA,Prod wp56;
```

---

### 2.3. Tầng 3 — Góc nhìn Trọng tâm (Level 3: SOTA, XAI & Runtime Guardrails)

#### 🎯 Trọng tâm A: Kiến trúc Chuỗi thời gian SOTA & Adapter `FixedIndexProbSparse` cho ONNX `opset=17`
```mermaid
flowchart LR
    subgraph SW ["1️⃣ CỬA SỔ TRƯỢT ĐẦU VÀO"]
        X["Tensor Đầu Vào X<br/>[Batch, L=96, D]<br/>D=31 (Đa biến) hoặc D=1 (Đơn biến)"]
    end

    subgraph ARCH ["2️⃣ CƠ CHẾ XỬ LÝ MÔ HÌNH"]
        direction TB
        subgraph DLIN ["Nhánh A: DLinear (Champion MSE v3)"]
            D_Decomp["Trend-Seasonal Decomposition<br/>Moving Average + Linear Projection (4.7k-37.3k params)"]
        end

        subgraph PATCH ["Nhánh B: PatchTST (Champion MAE & PeakCap v3)"]
            P_Split["Channel-Independence + model_kwargs (v3)"] --> P_Patch["Time-Series Patching (v3: patch_len=12, stride=6)<br/>Symbolic aten::unfold chuẩn hóa chiều âm"] --> P_Enc["Transformer Encoder (v3: d_model=128, 3 layers)"]
        end

        subgraph INF ["Nhánh C: Informer (Deterministic Serving v2/v3)"]
            I_Orig["Training: ProbSparse Attention<br/>O(L log L), factor=5, ngẫu nhiên torch.randint"]
            I_Serv["Serving ONNX: Deterministic ProbSparse Adapter<br/>v3 chọn FullKeyEq4ProbSparse (0.0% drift) / FixedIndexProbSparse -> repeat diff 0.0"]
            I_Orig -.->|"Tương thích cả v2 & v3 (Residual/RevIN wrappers)"| I_Serv
        end
    end

    subgraph OUT ["3️⃣ ĐẦU RA ĐA KHUNG"]
        Y["Dự báo PM2.5 [Batch, H, 1]<br/>Giải chuẩn hóa s2 / s2_uni & clamp >= 0 µg/m3"]
    end

    X --> DLIN & PATCH & INF --> Y

    style SW fill:#0f172a,stroke:#38bdf8,stroke-width:2px,color:#fff
    style DLIN fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#fff
    style PATCH fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#fff
    style INF fill:#3b0764,stroke:#c084fc,stroke-width:2px,color:#fff
    style OUT fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#fff
```

#### 🎯 Trọng tâm B: Giải phẫu Đỉnh Ô nhiễm (*Smog Spikes*) & Kiểm soát Tài nguyên Runtime (`V2`, `V6`)
```mermaid
flowchart LR
    subgraph XAI_FLOW ["🔍 PHÂN TÍCH KHÍ TƯỢNG & ĐỈNH BỤI (WP04 -> TAB 2)"]
        Spike["🚨 Đỉnh Ô nhiễm PM2.5 > 150 µg/m3<br/>Cohort A (30 mẫu IG) & Cohort B (1,021 cửa sổ RQ3)"] --> IG["🧮 SHAP & Integrated Gradients<br/>v3 Champion delta = 3.24e-07 | V3 agg diff = 3.73e-09 | Ma trận [15 x 96]"]
        IG --> Insight["💡 Kết luận Khí tượng:<br/>• Nghịch nhiệt pres cao & dewp tăng mạnh mùa đông<br/>• Gió lạnh Tây/Tây Bắc (wd_NW/WNW/NNW) chi phối khuếch tán"]
    end

    subgraph RUNTIME_FLOW ["🛡️ BẢO TOÀN RAM TRÊN VPS 837 MiB (WP05 -> V6)"]
        Req["Upload CSV / Forecast Request"] --> Gate1["ComputeAdmissionMiddleware (Pure ASGI)<br/>Pre-receive > 5 MiB (413) | MaxWait=4 (429 app-compute-gate)"]
        Gate1 --> Gate2["Streaming 64 KiB + Causal Slice <= t0 (V2)<br/>SingleWorkerComputeExecutor (max_workers=1, timeout=30s -> 504)"]
        Gate2 --> LRU["OnnxForecastEngine (0% PyTorch)<br/>LRU maxsize=2 Evict-Before-Load + gc.collect() + Arena Tuning"]
    end

    style XAI_FLOW fill:#1e1b4b,stroke:#a78bfa,stroke-width:2px,color:#fff
    style RUNTIME_FLOW fill:#0f172a,stroke:#34d399,stroke-width:2px,color:#fff
```

---

## 📂 3. CẤU TRÚC KHO LƯU TRỮ (REPOSITORY STRUCTURE)

Toàn bộ kho `course_project/` được giữ sạch trên Git (`~23.4 MiB`, đã dọn `107` tệp rác / giải phóng `~142 MiB` so với nền `main` trước tích hợp); toàn bộ dữ liệu gốc và trọng số nặng được tách sang **DVC S3 (DagsHub)** theo nguyên tắc **V7 Git Hygiene**. Mã nguồn serving WP05 (`src/app/`) đạt **100% OOP**, **Docstring Tiếng Việt**, **0 câu lệnh `assert`** (kiểm chứng AST), và **0% `torch`** ở nhánh runtime ONNX:

```text
DL-Sgu/
├── .github/workflows/
│   └── v4-docker-verify.yml            # CI 2-Job: Job 1 (Unit+V7+Docker Tier 0) & Job 2 (DVC Pull+Tier 1/2)
└── course_project/
    ├── .dvc/ & dvc.yaml & dvc.lock     # Pipeline DVC 8 stages (--subdir) kết nối DagsHub S3
    ├── data/
    │   ├── raw.dvc                     # Con trỏ DVC cho 12 tệp CSV UCI PRSA gốc (gitignored)
    │   ├── raw/                        # [DVC PULL / READ-ONLY] Dữ liệu gốc 12 trạm PRSA
    │   └── preprocess/                 # [DVC PULL / TÁI TẠO] train/train_dev/dev/test.csv + scaler
    ├── configs/
    │   ├── default.yaml                # Single Source of Truth siêu tham số & đường dẫn (WP01-WP06)
    │   ├── smoke_test.yaml             # Cấu hình Smoke Test E2E nhanh trên CPU
    │   └── stations_wgs84.json         # Tọa độ WGS84 12 trạm PRSA + provenance
    ├── deploy/
    │   ├── nginx-pm25.conf             # Virtual host pm25.joiboi.app (SPA + /api/ HTTP/1.1 streaming)
    │   └── pm25-observatory.service    # Systemd unit (MemoryHigh=220M, MemoryMax=256M, ONNX, Arena tuning)
    ├── docs/                           # [100% GIT TRACKED] Hệ thống bằng chứng Evidence-First
    │   ├── guides/DOWNLOAD_CHECKPOINTS_V3.md       # Single Source of Truth tải/nạp 280 checkpoint v3
    │   ├── thesis/DEFENSE_NOTES_261202.md          # Ghi chú bảo vệ đồ án & 5 câu hỏi phản biện
    │   ├── reports/                                # Báo cáo T0201..T0604, MODEL_CHECKPOINTS_AND_EVAL_261204, v6_benchmark
    │   ├── dev-logs/ • bug-fixes/ • experiences/   # Nhật ký phiên, biên bản sửa lỗi & thực nghiệm
    │   ├── project_charter/ & slide/               # Tài liệu nền & trình chiếu
    │   └── superpowers/                            # Đặc tả kiến trúc Observatory v3.4 & kế hoạch triển khai
    ├── notebooks/
    │   ├── 01_eda.ipynb & 02_xai_analysis.ipynb    # EDA WP01 & Phân tích XAI WP04
    │   ├── colab/ & kaggle/                        # Notebook huấn luyện GPU & smoke test đám mây
    ├── outputs/
    │   ├── ablation/                   # Báo cáo CSV/JSON/MD nhẹ bản v3 chính thức (khớp 100% dvc.lock) cho Tier 0
    │   ├── reports/                    # Báo cáo v3 chính thức (khớp dvc.lock), 10 PNG XAI/RQ3, SHAP/IG v3 & champion_registry.json v3
    │   ├── checkpoints/                # [DVC PULL — GITIGNORED] 280 .pt + 2 .joblib (88 global + 192 station)
    │   ├── onnx/                       # [GITIGNORED] 68 .onnx opset=17 & onnx_manifest.json (SHA-256)
    │   └── web_cache/                  # [GITIGNORED] telemetry_test.parquet, xai_interactive.json, smog_episodes.json
    ├── scripts/
    │   ├── train.sh & ablation.sh                  # Tự động hóa huấn luyện 3 seeds & Ablation 1/2/3
    │   ├── sync_dagshub.py & restore_backup.py     # Đồng bộ MLflow/DVC (personal/official) & khôi phục backup
    │   ├── prepare_observatory_assets.py           # [T0502] Cổng drift Informer v2/v3, xuất 68 ONNX (V1) & cache XAI (V3)
    │   ├── deploy_vps.sh & deploy_checks.py        # [T0503] Deploy idempotent Ubuntu VPS + cổng health/DNS
    │   ├── benchmark_runtime.py                    # [T0503] Bộ đo V6 qua Nginx HTTPS & SSH (/proc, cgroup v2)
    │   └── docker_entrypoint.sh & download_data.py # Entrypoint phụ trợ MLOps & tải dữ liệu PRSA
    ├── src/                            # [CORE] OOP & Docstring Tiếng Việt
    │   ├── data_pipeline/              # preprocess.py & dataset.py (chống data leakage)
    │   ├── models/                     # lstm.py, dlinear.py, informer.py, patchtst.py
    │   ├── training/                   # finetune_strategies.py (T0304: 4 chiến lược Cách B)
    │   ├── evaluation/                 # trajectory_and_confusion.py (Quỹ đạo 6h/12h/24h & Confusion Matrix)
    │   ├── mlops/                      # config.py, tracker.py, dvc_setup.py, sync_experiments.py, promoter.py, artifact_resolver.py, dagshub_sync.py
    │   ├── xai/                        # shap_explainer.py & ig_explainer.py (SHAP Global + Integrated Gradients)
    │   ├── utils/                      # exp_backup.py
    │   └── app/                        # [WP05] FastAPI Production Observatory Backend (12 endpoints, ONNX/PyTorch, ASGI Admission)
    ├── tests/                          # 15 mô-đun kiểm thử tự động (7 MLOps/WP03 + 8 WP05/V1-V7)
    ├── web/                            # [WP05] Frontend SPA: React 19 + TypeScript 5.8 + Tailwind v4 + ECharts 5.6
    ├── Dockerfile & .dockerignore      # [T0503] Multi-stage build (Stage 1 Node 20 -> Stage 2 Python 3.12-slim)
    ├── requirements-runtime.txt        # Phụ thuộc runtime KHÔNG PyTorch (FastAPI, ONNX Runtime, Pandas, Arrow)
    ├── requirements.txt                # Phụ thuộc đầy đủ (kế thừa runtime + PyTorch, ONNX, XAI, DVC[s3], MLflow, Pytest)
    ├── train_baseline.py, training_loop.py, fine_tune.py, run_ablation.py, utils_metrics.py
    ├── .gitignore & .env.example       # Bảo vệ V7 (chặn *.pt, *.onnx, *.parquet, *.pyc, model_v3/, .env, .dvc/config.local)
    └── AGENTS.md                       # Hiến pháp vận hành dự án
```

---

## 🧪 4. THIẾT LẬP THỰC NGHIỆM & KẾT QUẢ ĐỐI CHỨNG CHÍNH THỨC (`v3`, `RQ1`–`RQ3`)

### 4.1. Giao thức Thực nghiệm Chuẩn Hóa & Chuẩn Đơn vị Đo
- **Phân chia tuần tự theo mốc thời gian cố định (`src/data_pipeline/preprocess.py`):** Chia cứng trên **420,768** bản ghi PRSA gốc (`12` trạm × `35,064` giờ, `2013-03-01 00:00:00` – `2017-02-28 23:00:00`) trước mọi bước điền khuyết để ngăn rò rỉ tương lai (*Temporal Data Leakage*):
  - `train` (`<= 2015-12-31 23:00:00`): **`298,368` dòng (`70.91%`)**
  - `train_dev` (`2016-01-01` – `2016-04-30`): **`34,848` dòng (`8.28%`)** — dùng cho cơ chế chọn checkpoint `balanced_dev` (cân bằng mùa đông vs mùa hè).
  - `dev` (`2016-05-01` – `2016-08-31`): **`35,424` dòng (`8.42%`)**
  - `test` (`2016-09-01` – `2017-02-28`): **`52,128` dòng (`12.39%`)**
  - **Tuyệt đối không dùng `shuffle=True`**.
- **Chống Data Leakage & Quy đổi đơn vị:** `StandardScaler` chỉ `.fit()` trên phân vùng `train` (`pm2.5` bất biến: `mean = 82.1942 µg/m³`, `scale = 80.6958 µg/m³`, `scale² = 6511.82 (µg/m³)²`):
  $$\text{RMSE}_{\mu\text{g/m}^3} = \text{RMSE}_z \times 80.6958, \quad \text{MAE}_{\mu\text{g/m}^3} = \text{MAE}_z \times 80.6958, \quad \text{MSE}_{(\mu\text{g/m}^3)^2} = \text{MSE}_z \times 6511.82$$

> [!IMPORTANT]
> **Đồng bộ Nguồn Chuẩn Duy Nhất (`v3` Single Source of Truth — Git Tier 0 = DagsHub DVC S3):**
> Toàn bộ báo cáo nhẹ phục vụ Observatory **Tier 0 Zero-Mount** (`outputs/ablation/` & `outputs/reports/`) trên nhánh `main` đã được đồng bộ **100% lên bản chốt `v3`** khớp trực tiếp `dvc.lock` ([`DOWNLOAD_CHECKPOINTS_V3.md`](./docs/guides/DOWNLOAD_CHECKPOINTS_V3.md) & [`DEFENSE_NOTES_261202.md`](./docs/thesis/DEFENSE_NOTES_261202.md)):
> 1. **Ablation, Pretrain, Fine-tune 4 chiến lược Cách B & Champion Registry (`v3` — khớp MD5 `dvc.lock`):**
>    - **`DLinear` (Champion MSE 4 mốc đa biến):** `H=24` MSE **`0.812747`** (`± 0.002156`), `H=48` **`1.111771`**, `H=96` **`1.386860`**, `H=192` **`1.476717`**.
>    - **`PatchTST` (`multivariate_H24` — Champion MAE & Bắt đỉnh):** MSE **`0.837056`** (`± 0.056758`), MAE **`0.581930`** (`46.96 ± 1.14 µg/m³`), Peak Capture **`0.7276`** (`72.76%`); đồng thời là Champion `univariate_H24` (MSE **`0.840755`**).
>    - Bao gồm đầy đủ `champion_registry.json` v3, `mlops_sync_summary.json`, `finetune_strategy_benchmark_{summary,by_station}_multivariate_H24.csv`.
> 2. **XAI `v3` Scaled (`PatchTST`, `input_scaled=True`) & Lưu trữ WP04 RQ3:**
>    - `outputs/reports/shap_global_importance.json`, `outputs/reports/ig_smog_spikes_attribution.json` (`mean_convergence_delta = 3.24e-07`, `input_scaled = True`) cùng 8 ảnh `shap_*.png` / `ig_*.png` bản `v3` và 2 ảnh đối chứng `rq3_*.png` (đủ danh sách trắng 10 PNG cho Tab 2 XAI Lab).
> 3. **Artifacts nhị phân nặng (ngoài Git — V7 Hygiene):**
>    - `280` checkpoint `.pt` + `2` scaler `.joblib` + dữ liệu `data/` được kéo qua `dvc pull` (hoặc đồng bộ nội bộ ngoài Git như `model_v3/`, đã bị `.gitignore`/V7 chặn tuyệt đối), sau đó khởi tạo không phá hủy `data/preprocess/standard_scaler.pkl` 30 cột (Bước 4 Mục 6.2) và chạy `python scripts/prepare_observatory_assets.py --course-project-dir .` để xuất 68 ONNX **v3** + `web_cache/` cho Tier 1 / VPS `https://pm25.joiboi.app`.

---

### 4.2. Bảng Kết quả Chính thức Phiên bản `v3` (Single Source of Truth — DagsHub DVC S3)

#### A. Toàn cảnh 4 Kiến trúc qua 4 Chân trời $H \in \{24, 48, 96, 192\}$ (`3 seeds`, `z-score`, `multivariate D=31`)
*Nguồn xác thực: [`docs/reports/T0304_T0602_261202_1745.md`](./docs/reports/T0304_T0602_261202_1745.md) & [`docs/guides/DOWNLOAD_CHECKPOINTS_V3.md`](./docs/guides/DOWNLOAD_CHECKPOINTS_V3.md)*

| Horizon | Mô hình | Test MSE (`mean ± std`) | Test RMSE (`mean ± std`) | Test MAE (`mean ± std`) | SpikeMAE ($\mu\text{g/m}^3$) | Peak Capture | Peak VRAM (MB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **24h** | **DLinear** *(Champion MSE)* | **`0.812747 ± 0.002156`** | **`0.901525 ± 0.001196`** | `0.604222 ± 0.000552` | `82.99` | `66.90%` | **46.19** |
| **24h** | **PatchTST** *(Champion MAE/Đỉnh)* | `0.837056 ± 0.056758` | `0.914553 ± 0.031211` | **`0.581930 ± 0.014108`** | **82.99** | **`72.76%`** | `1,350.02` |
| **24h** | **Informer (`ProbSparse`)** | `0.915387 ± 0.103476` | `0.955765 ± 0.053397` | `0.617311 ± 0.023443` | `84.39` | `68.61%` | `935.00` |
| **24h** | **LSTM** | `1.241841 ± 0.164748` | `1.112739 ± 0.074028` | `0.749479 ± 0.039520` | `114.35` | `70.01%` | `300.21` |
| **48h** | **DLinear** *(Champion MSE)* | **`1.111771 ± 0.001685`** | **`1.054406 ± 0.000799`** | `0.757846 ± 0.002454` | `105.87` | `59.76%` | **47.82** |
| **48h** | **Informer (`ProbSparse`)** | `1.184285 ± 0.040641` | `1.088141 ± 0.018734` | `0.762648 ± 0.018238` | **100.57** | `60.92%` | `1,040.25` |
| **48h** | **PatchTST** | `1.223538 ± 0.077885` | `1.105757 ± 0.035455` | **`0.751873 ± 0.017392`** | `111.17` | **`68.38%`** | `1,350.84` |
| **48h** | **LSTM** | `1.354139 ± 0.024014` | `1.163644 ± 0.010317` | `0.851449 ± 0.021476` | `112.54` | `66.41%` | `300.32` |
| **96h** | **DLinear** *(Champion MSE)* | **`1.386860 ± 0.030743`** | **`1.177602 ± 0.013086`** | `0.883458 ± 0.012934` | `131.82` | `53.64%` | **53.94** |
| **96h** | **PatchTST** | `1.396303 ± 0.072915` | `1.181381 ± 0.031045` | **`0.859085 ± 0.008456`** | **124.29** | **`60.96%`** | `1,355.64` |
| **96h** | **LSTM** | `1.430669 ± 0.006417` | `1.196104 ± 0.002683` | `0.910671 ± 0.008397` | `132.01` | `57.87%` | `300.56` |
| **96h** | **Informer (`ProbSparse`)** | `1.456366 ± 0.172276` | `1.205434 ± 0.070291` | `0.877977 ± 0.014036` | `126.81` | `50.44%` | `1,258.87` |
| **192h** | **DLinear** *(Champion MSE)* | **`1.476717 ± 0.022899`** | **`1.215178 ± 0.009411`** | `0.926587 ± 0.012896` | `133.39` | `48.67%` | **66.19** |
| **192h** | **PatchTST** | `1.490181 ± 0.043471` | `1.220644 ± 0.017733` | **`0.924729 ± 0.013286`** | `132.62` | **`51.58%`** | `1,361.27` |
| **192h** | **LSTM** | `1.543226 ± 0.063062` | `1.242096 ± 0.025241` | `0.948760 ± 0.020198` | `137.92` | `48.98%` | `301.03` |
| **192h** | **Informer (`ProbSparse`)** | `1.597042 ± 0.160524` | `1.262702 ± 0.062756` | `0.962651 ± 0.013180` | **131.34** | `46.20%` | `1,692.75` |

- **Ablation 1 (`v3`, Đa biến vs. Đơn biến tại `H=24`):** `DLinear` giảm **`3.98%` MSE** (`0.846460 -> 0.812747`); `PatchTST` giảm **`0.44%` MSE** (`0.840755 -> 0.837056`) và giảm **`4.23%` MAE** (`0.607608 -> 0.581930`).
- **Ablation 3 (`v3`, `ProbSparse` vs. `Full Attention`):** `ProbSparse` thắng cả hai mốc — `H=96`: **`-2.14%` RMSE**, **`-12.33%` VRAM**; `H=192`: **`-0.80%` RMSE**, tăng tốc **`1.10x`**, **`-9.52%` VRAM**.
- **Fine-tuning 4 Chiến lược Cách B (`T0304`, `src/training/finetune_strategies.py`):**
  - `H=24`: `head_only` ổn định nhất (`Informer` `6/12` trạm, `+1.77%` MAE; `DLinear` `6/12` trạm sau chọn lọc `balanced_dev`).
  - `H=48 / 96 / 192` (`gradual_unfreeze`): **`Informer H=48` (`12/12` trạm, `+5.14%` MSE)**, **`DLinear H=96` (`10/12`, `+1.18%`)**, **`DLinear H=192` (`12/12`, `+2.54%`)**, **`Informer H=192` (`11/12`, `+3.46%` $\rightarrow$ MSE `1.4327`, thấp nhất toàn bảng `H=192`)**, `PatchTST H=192` (`7/12`, `+3.96%` MAE).
- **Đánh giá Quỹ đạo `6h / 12h / 24h` & Confusion Matrix (`50,700` cửa sổ Test, [`MODEL_CHECKPOINTS_AND_EVAL_261204.md`](./docs/reports/MODEL_CHECKPOINTS_AND_EVAL_261204.md)):**
  - `PatchTST` dẫn đầu MAE/RMSE trên cả 3 mốc (`27.99 / 35.67 / 45.66 µg/m³`), Precision Heavy Smog (`85.62%` @ 6h, `72.91%` @ 24h) và AQI 4 mức (`71.02%` @ 6h, `53.64%` @ 24h).
  - `DLinear` dẫn đầu Recall (`79.99%` @ 6h, `69.87%` @ 12h) và F1 cảnh báo Heavy Smog ngắn hạn (`80.51%` @ 6h, `73.03%` @ 12h).

---

### 4.3. Gói Báo cáo Tier 0 Đang Commit Trên Git (`outputs/ablation/` & `outputs/reports/` — Đồng bộ `v3` & WP04 RQ3)

Để Tab **Model Arena** (`GET /api/arena/metrics`) và **XAI Lab** (`GET /api/xai/summary`) chạy ngay ở chế độ **Tier 0 Zero-Mount** (không cần `dvc pull`), toàn bộ `39` tệp báo cáo nhẹ bản **`v3`** (`~1.77 MiB`) đã được theo dõi trực tiếp trên Git:
- **5 tệp Ablation `v3` (`outputs/ablation/`):** `ablation1..3`, `ablation_contracts.json`, `ablation_report_summary.md` — **khớp MD5 100%** với `dvc.lock` và khớp toàn bộ bảng **Mục 4.2**.
- **24 tệp CSV/JSON Metrics & MLOps `v3` (`outputs/reports/`):** 15 tệp `global_pretrain_{summary,runs,contracts}_*`, 3 tệp `before_vs_after_*_H24` (`benchmark_best_val`: `DLinear 6/12` `+0.282%` MSE / `+0.811%` MAE, `Informer 6/12` `+1.766%` MAE, `PatchTST 2/12` `+0.115%` MAE, `LSTM 1/12`), 2 tệp `finetune_strategy_benchmark_*_H24.csv`, `champion_registry.json` v3, `mlops_sync_summary.json`, cùng `shap_global_importance.json` & `ig_smog_spikes_attribution.json` (`PatchTST`, `input_scaled = True`, `mean_convergence_delta = 3.24e-07`).
- **10 ảnh PNG danh sách trắng (`outputs/reports/`):** 8 ảnh `shap_*.png` / `ig_*.png` bản **`v3`** + 2 ảnh đối chứng `rq3_*.png` của WP04 (`docs/reports/WP04_Summary_261123_2140.md` Cohort B `1,021` cửa sổ trượt: `PatchTST` đa biến cải thiện đỉnh ở `H=12h` với **`+2.75%` MAE**, **`+2.83%` RMSE**).

---

## ☁️ 5. MLOPS, DVC & DAGSHUB (`v3 SINGLE SOURCE OF TRUTH`)

Toàn bộ dữ liệu thô (`data/raw.dvc`) và **280 trọng số `.pt` + 2 scaler `.joblib`** của bản chốt **v3** được quản lý tập trung qua **DVC (`--subdir` trong `course_project/`) + DagsHub S3 + MLflow Model Registry**, tuyệt đối không commit nhị phân nặng lên Git.

- **Tài liệu chuẩn duy nhất (Single Source of Truth):**
  - 📘 Hướng dẫn tải & nạp checkpoint v3: [`docs/guides/DOWNLOAD_CHECKPOINTS_V3.md`](./docs/guides/DOWNLOAD_CHECKPOINTS_V3.md)
  - 🎓 Ghi chú bảo vệ đồ án & 5 câu hỏi phản biện: [`docs/thesis/DEFENSE_NOTES_261202.md`](./docs/thesis/DEFENSE_NOTES_261202.md)
  - 📊 Đánh giá quỹ đạo `6h / 12h / 24h` & Confusion Matrix: [`docs/reports/MODEL_CHECKPOINTS_AND_EVAL_261204.md`](./docs/reports/MODEL_CHECKPOINTS_AND_EVAL_261204.md)
  - 📈 Báo cáo nghiệm thu v3 (Cách B + DagsHub + XAI Champion): [`docs/reports/T0304_T0602_261202_1745.md`](./docs/reports/T0304_T0602_261202_1745.md)

### 5.1. Kéo Toàn Bộ Dữ Liệu & 280 Checkpoint `v3` Về Máy (`dvc pull`)
*(Luôn `cd course_project` trước khi chạy `dvc` vì DVC khởi tạo ở chế độ `--subdir`)*

```bash
cd course_project
pip install "dvc[s3]"

# 1. Cấu hình Token DagsHub cục bộ (--local -> ghi vào .dvc/config.local, đã .gitignore)
dvc remote modify --local dagshub access_key_id <DAGSHUB_TOKEN>
dvc remote modify --local dagshub secret_access_key <DAGSHUB_TOKEN>

# 2. Kéo toàn bộ dữ liệu PRSA + 88 global checkpoints + 192 station checkpoints + 2 scalers
dvc pull
dvc status
```

### 5.2. Nạp Checkpoint `v3` An Toàn Trong Python (`ArtifactResolver`, `strict=True`)
```python
from src.mlops.artifact_resolver import ArtifactResolver

resolver = ArtifactResolver(project_root=".", output_dir="outputs")
bundle = resolver.load_model_bundle(
    model_name="patchtst",
    mode="multivariate",
    horizon=24,
    require_scaler=True,
)
# Tự động đọc model_kwargs, use_residual_anchor, use_revin_wrapper & hỗ trợ seed42 fine-tuned
model, scaler = bundle.model, bundle.scaler
```

### 5.3. Phân Luồng Đồng Bộ DagsHub MLflow (`personal` vs. `official`)
```bash
# Thử nghiệm cá nhân (khóa thăng hạng champion, đẩy vào BPM25_<owner>_*):
python scripts/sync_dagshub.py --run-owner <ten_ngan> --scope personal

# Chốt bảng chính thức (đẩy vào BPM25_*, cập nhật DVC S3 & xét thăng hạng 5/5 Champion):
python scripts/sync_dagshub.py --run-owner <ten_ngan> --scope official
```

---

## 🚀 6. HƯỚNG DẪN CÀI ĐẶT, VẬN HÀNH 3 CẤP, DOCKER, CI 2-JOB & LIVE VPS

### 6.1. Cài đặt Môi trường Kép Cục bộ (Development vs. Torch-Free Runtime)
Khuyên dùng **hai** môi trường ảo tách biệt trên Python `3.12+` để vừa chạy đầy đủ Training/XAI/MLOps/ONNX Export, vừa xác minh đường chạy sản phẩm không phụ thuộc PyTorch:

```bash
cd course_project

# 1. Môi trường ĐẦY ĐỦ (Training, Fine-tuning, Ablation, XAI, MLOps DVC/MLflow, ONNX Export, Full Tests)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Môi trường TORCH-FREE RUNTIME (Phục vụ Production / Mô phỏng VPS / Kiểm thử 0% torch)
python -m venv .venv-runtime
source .venv-runtime/bin/activate  # Windows: .venv-runtime\Scripts\activate
pip install -r requirements-runtime.txt

# 3. Cài đặt Frontend SPA (Node 20 LTS)
(cd web && npm ci)
```

### 6.2. Pipeline Tiền xử lý, Huấn luyện, Fine-tune Cách B, Ablation & Xuất Tài sản ONNX
*(Thực thi từ bên trong thư mục `course_project/` sau khi kích hoạt `.venv`)*

```bash
# Bước 1: Kéo dữ liệu & 280 checkpoint v3 từ DagsHub S3 (KHÔNG chạy lại preprocess.py đè lên CSV của DVC!)
dvc pull
dvc status

# Bước 2 (Tùy chọn huấn luyện lại): Huấn luyện 3 Seeds, Fine-tuning 4 chiến lược Cách B (T0304) & Ablation
python training_loop.py --config configs/default.yaml --mode multivariate --horizon 24 --seeds 42 1024 2026
python fine_tune.py --config configs/default.yaml --mode multivariate --horizon 24 --benchmark-strategies
bash scripts/ablation.sh

# Bước 3: Đánh giá quỹ đạo 6h/12h/24h & Confusion Matrix
python -m src.evaluation.trajectory_and_confusion --config configs/default.yaml --station Shunyi

# Bước 4 (BẮT BUỘC trước bước xuất ONNX): Căn chỉnh thang đo s2-vs-CSV & khởi tạo scaler s1 30 đặc trưng (`data/preprocess/standard_scaler.pkl`)
# Lưu ý: dvc.yaml không theo dõi standard_scaler.pkl; ngoài ra nếu `dvc pull` kéo CSV z-score cũ trong khi `s2` là bản vật lý v3
# (s2 pres_mean ~ 1009.95 hPa), đoạn mã dưới đây (khớp hệt CI Job 2) sẽ tự tái tạo CSV vật lý v3 từ data/raw/ rồi sinh identity-30
# để tránh Double-Scaling; nếu cả 2 cùng thang thì giữ nguyên CSV của DVC và không ghi đè.
python - <<'PY'
import sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

cp_dir = Path.cwd()
if str(cp_dir) not in sys.path:
    sys.path.insert(0, str(cp_dir))
from src.app.asset_registry import AssetRegistry, S1_EXPECTED_FEATURES
from src.app.config import ObservatoryConfig

s1_path = cp_dir / "data" / "preprocess" / "standard_scaler.pkl"
s2_path = cp_dir / "outputs" / "checkpoints" / "global" / "scaler_12stations_multivariate.joblib"
train_csv = cp_dir / "data" / "preprocess" / "train.csv"
s2_obj = joblib.load(s2_path)
s2_cols = list(getattr(s2_obj, "feature_names_in_", []))
s2_is_physical = abs(float(s2_obj.mean_[s2_cols.index("pres")])) > 500.0 if "pres" in s2_cols else False
pres_mean = float(pd.read_csv(train_csv, usecols=["pres"], nrows=5000)["pres"].mean())
if s2_is_physical and abs(pres_mean) <= 500.0:
    from src.data_pipeline.preprocess import run_preprocess
    raw_dir = cp_dir / "data" / "raw"
    if not list(raw_dir.glob("PRSA_Data_*.csv")):
        raw_dir = sorted({p.parent for p in raw_dir.rglob("PRSA_Data_*.csv")})[0]
    run_preprocess(raw_dir=raw_dir, out_dir=cp_dir / "data" / "preprocess", config_path=cp_dir / "configs" / "default.yaml")
    if s1_path.exists():
        s1_path.unlink()
if not s1_path.exists():
    scaler = StandardScaler()
    if s2_is_physical:
        scaler.feature_names_in_ = np.asarray(S1_EXPECTED_FEATURES, dtype=object)
        scaler.n_features_in_ = len(S1_EXPECTED_FEATURES)
        scaler.n_samples_seen_ = 1
        scaler.mean_ = np.zeros(len(S1_EXPECTED_FEATURES), dtype=np.float64)
        scaler.scale_ = np.ones(len(S1_EXPECTED_FEATURES), dtype=np.float64)
        scaler.var_ = np.ones(len(S1_EXPECTED_FEATURES), dtype=np.float64)
    else:
        from src.data_pipeline.preprocess import causal_impute_splits, encode_features, split_chronological_per_station
        raw_df = pd.concat([pd.read_csv(p) for p in sorted((cp_dir / "data" / "raw").rglob("PRSA_Data_*.csv"))], ignore_index=True)
        raw_df.columns = [c.lower() if c not in {"station", "wd", "cbwd", "datetime"} else c for c in raw_df.columns]
        encoded = encode_features(causal_impute_splits(split_chronological_per_station(raw_df)))
        scaler.fit(encoded["train"][list(S1_EXPECTED_FEATURES)])
    s1_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, s1_path)
bundle = AssetRegistry(ObservatoryConfig(course_project_dir=cp_dir)).load_scalers()
print(f"[OK] Verified scalers: s1={len(bundle.s1_features)}, s2={len(bundle.s2_features)}, s2_uni={len(bundle.s2_uni_features)}")
PY

# Bước 5: Đóng cổng drift 17 Informer (tương thích v2 & v3), xuất 68 ONNX opset=17 (V1) & dựng web_cache (V3)
python scripts/prepare_observatory_assets.py --course-project-dir .
```

### 6.3. Khởi chạy FastAPI + React 19 Observatory Web App (Cục bộ)
*(Thực thi từ thư mục gốc kho lưu trữ `DL-Sgu`)*

```bash
# 1. Build production SPA
(cd course_project/web && npm run build)

# 2. Khởi chạy FastAPI Observatory Server (cổng 8501, 1 worker bảo toàn RAM)
# Linux/macOS (.venv-runtime torch-free hoặc .venv):
OBSERVATORY_ENGINE=onnx OBSERVATORY_MAX_CACHED_SESSIONS=2 \
  course_project/.venv-runtime/bin/python -m uvicorn src.app.api:app \
  --app-dir course_project --host 127.0.0.1 --port 8501 --workers 1 --limit-concurrency 16 --timeout-keep-alive 5

# Windows PowerShell tương đương:
# $env:OBSERVATORY_ENGINE="onnx"; $env:OBSERVATORY_MAX_CACHED_SESSIONS="2"; `
#   course_project\.venv-runtime\Scripts\python.exe -m uvicorn src.app.api:app `
#   --app-dir course_project --host 127.0.0.1 --port 8501 --workers 1 --limit-concurrency 16 --timeout-keep-alive 5

# 3. (Tùy chọn chế độ phát triển Hot-Reload Vite tại http://127.0.0.1:5173 -> proxy /api sang :8501)
(cd course_project/web && npm run dev)
```

Ứng dụng hỗ trợ **3 cấp vận hành (Startup Tiers — `V4`)**:
1. **Cấp 0 (`tier_0_zero_mount`):** Chạy chỉ với mã nguồn + `configs/` + `outputs/reports/` + `outputs/ablation/` (không cần `dvc pull`). Các tab **XAI Archive (`GET /api/xai/summary`, 10 PNG)**, **Model Arena (`GET /api/arena/metrics`)**, và **CSV Structural Audit (`POST /api/csv/audit`)** hoạt động đầy đủ; các endpoint suy luận & phát lại bản đồ tự khóa minh bạch (`HTTP 503`).
2. **Cấp 1 (`tier_1_onnx_runtime`, mặc định Production):** Mount thêm `outputs/onnx/` (`68` tệp + `onnx_manifest.json`), `outputs/web_cache/`, và 3 scaler $\rightarrow$ kích hoạt đủ 4 tab với **0% PyTorch** (`'torch' not in sys.modules`).
3. **Cấp 2 (`tier_2_pytorch_fallback`):** Đặt `OBSERVATORY_ENGINE=pytorch` với checkpoint `.pt` (v2 hoặc v3) + `onnx_manifest.json`. Nếu thiếu `telemetry_test.parquet` & `data/raw/`, hệ thống suy giảm trung thực (`observed_mask_available=false`, `kpi_unavailable_reason="observed_mask_source_unavailable"`).

### 6.4. Đóng gói Docker Multi-Stage (`T0503`) & GitHub Actions CI 2-Job
`Dockerfile` gồm 2 stage (`node:20-alpine` dựng `web/dist/` $\rightarrow$ `python:3.12-slim` chạy `ENGINE=onnx` torch-free hoặc `ENGINE=pytorch` CPU wheel):

```bash
cd course_project

# Build bản Production ONNX Torch-Free (Khuyên dùng)
docker build --build-arg ENGINE=onnx -t beijing-pm25-observatory:onnx .

# (Tùy chọn) Build bản PyTorch Fallback
docker build --build-arg ENGINE=pytorch -t beijing-pm25-observatory:pytorch .

# Chạy Cấp 0 (Zero-mount — Audit CSV, Arena, Archived XAI)
docker run --rm -p 8501:8501 beijing-pm25-observatory:onnx

# Chạy Cấp 1 (Full ONNX + Map Replay + Interactive XAI + Sample CSV chỉ đọc)
# Lưu ý: Thư mục `data/` mount vào phải đã có `data/preprocess/standard_scaler.pkl` (scaler s1 30 đặc trưng,
# khởi tạo không phá hủy ở Bước 4 Mục 6.2) cùng `outputs/onnx/` & `outputs/web_cache/` từ Bước 5.
docker run --rm -p 8501:8501 \
  -e OBSERVATORY_ENGINE=onnx -e OBSERVATORY_MAX_CACHED_SESSIONS=2 \
  -v "$(pwd)/outputs/onnx:/app/outputs/onnx:ro" \
  -v "$(pwd)/outputs/web_cache:/app/outputs/web_cache:ro" \
  -v "$(pwd)/outputs/checkpoints/global:/app/outputs/checkpoints/global:ro" \
  -v "$(pwd)/data:/app/data:ro" \
  beijing-pm25-observatory:onnx
```

Workflow CI 2-Job [`.github/workflows/v4-docker-verify.yml`](../.github/workflows/v4-docker-verify.yml) tự động kiểm chứng toàn diện trên `ubuntu-latest`:
- **Job 1 (`unit-hygiene-and-tier0-docker`) — Luôn chạy trên mọi PR/push (không cần secrets):** Cài full `requirements.txt` (bao gồm `mlflow`, `dvc[s3]`), chạy toàn bộ 15 file test + cổng vệ sinh Git `V7` (`V7_BASE_REV` tự động theo base PR/push), build 2 image Docker (`onnx` & `pytorch`), xác minh `V4(a)` ONNX `100% torch-free` và `V4(b)` Tier 0 zero-mount với dữ liệu tổng hợp 200 dòng PRSA.
- **Job 2 (`tier1-tier2-full-dvc-matrix`) — Tự động kích hoạt khi có `secrets.DAGSHUB_TOKEN` (hoặc `DAGSHUB_USER_TOKEN`):** Cấu hình DVC remote `--local`, chạy `dvc pull`, khởi tạo không phá hủy `standard_scaler.pkl` (không ghi đè CSV của DVC), chạy `prepare_observatory_assets.py` xuất 68 ONNX + `web_cache`, chạy full pytest trên tài sản thật, và kiểm chứng ma trận container `V4(c)–(d)` (Tier 1 ONNX, 2 ca âm tính giả mạo SHA-256 / mount thiếu, và Tier 2 PyTorch full/missing-mask).

### 6.5. Hạ tầng Live VPS & Kết quả Benchmark `V6` (`https://pm25.joiboi.app`)
- **Môi trường:** Ubuntu `24.04` (`20.48.29.172`, `2` vCPU, `837 MiB` RAM, `1023 MiB` Swap), đồng trú an toàn cạnh `https://cpa.joiboi.app` (`:8317`) và `https://monitor.joiboi.app` (`:8090`).
- **Ngăn xếp Production:** `Nginx` (TLS Let's Encrypt ECDSA + `proxy_request_buffering off;` + `client_max_body_size 5M;` + HTTP/1.1) $\rightarrow$ `systemd` (`pm25-observatory.service`, `MemoryHigh=220M`, `MemoryMax=256M`, `MALLOC_ARENA_MAX=2`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) $\rightarrow$ Python `3.12.3` `.venv` không `torch` + `OBSERVATORY_ENGINE=onnx`.
- **Chỉ số đo thực tế mới nhất (`V6`, commit `a9cf9c6`, dữ liệu JSON thô tại [`docs/reports/v6_benchmark_a9cf9c6.json`](./docs/reports/v6_benchmark_a9cf9c6.json)):**
  - `process_peak_rss_mib` (`VmHWM`): **`239.07 MiB`** ($\le 240.0\text{ MiB}$)
  - `cgroup_memory_peak_mib` (`memory.peak`): **`220.25 MiB`** ($\le 240.0\text{ MiB}$) | `memory.swap.peak`: **`0.0 MiB`**
  - Độ trễ khởi động lạnh vs. ấm (`H=24` `patchtst`): `cold_infer = 415.98 ms` | `warm_infer = 311.27 ms`
  - **Nginx RSS** (tổng & theo từng worker PID): tổng **`26.93 -> 27.18 MiB`**; đỉnh từng worker **`9.11 / 9.18 MiB`** (Pha 4b 3 luồng chunked chậm chồng lấn đạt `3×200`, host swap `148.0 -> 152.0 MiB`).
  - **Burst 6 client đồng thời:** `5 × HTTP 200`, `1 × HTTP 429` (`X-Overload-Source: app-compute-gate`), **`0 × HTTP 502/503`** (`overall p95 = 4289.89 ms`, RAM trống nhỏ nhất `429.0 MiB`).

---

## 🛡️ 7. QUY CHUẨN KỸ THUẬT, GIT & HỆ THỐNG BẰNG CHỨNG (`EVIDENCE-DRIVEN`)

Dự án tuân thủ nghiêm ngặt hiến pháp **[`AGENTS.md`](./AGENTS.md)** trên các nguyên tắc cốt lõi:
1. **Evidence-First:** Mọi kết quả thực thi, sửa lỗi, ablation và nghiệm thu đều có biên bản Markdown trong `docs/reports/`, `docs/dev-logs/`, `docs/bug-fixes/`, hoặc `docs/experiences/` được Git theo dõi 100% (xem biên bản tích hợp WP05–main mới nhất tại [`T0501_T0503_T0604_WP05_Main_Integration_261209.md`](./docs/reports/T0501_T0503_T0604_WP05_Main_Integration_261209.md)).
2. **100% OOP & Tiếng Việt + An toàn Serving:** Mọi class/phương thức trong `src/` dùng Tiếng Việt cho docstring/comment; các module `src/app/` đạt **0 `import torch`** ở nhánh runtime ONNX và **0 câu lệnh `assert`** (kiểm tra bằng AST).
3. **Git Branching & Hygiene (`V7`):** Không commit thẳng vào `main`; tuân thủ quy ước nhánh `[chức năng]/BPM25_[Task ID]_[tên công việc]` và commit `[BPM25_<Task_ID>] <type>(<scope>): <description>`; tuyệt đối không đẩy `data/raw/`, `data/preprocess/`, `outputs/checkpoints/`, `outputs/onnx/`, `outputs/web_cache/`, `outputs/extracted_backup_*/`, `*.pyc`, `web/node_modules/`, `web/dist/`, `.venv*`, `.env*` (trừ `.env.example`), hay `.dvc/config.local` lên Git (được bảo vệ tự động bởi `V7GitHygieneVerifier` trong `tests/test_deploy_v6_v7_guards.py`).

---

## 👥 8. PHÂN CÔNG NHIỆM VỤ & THÀNH VIÊN (WORK PACKAGES)

Dự án gồm **26 nhiệm vụ (`T0101` – `T0604`)** được chia thành **6 gói công việc (`WP01` – `WP06`)** cho 5 thành viên nghiên cứu & phát triển:

| Mã WP | Tên Gói Công Việc | Task ID | Phạm vi Module Thực tế | Thành viên Phụ trách |
| :--- | :--- | :---: | :--- | :--- |
| **WP01** | **Data Pipeline & Preprocessing** | `T0101` – `T0106` | `notebooks/01_eda.ipynb`, `src/data_pipeline/{preprocess.py,dataset.py}` | **Nguyễn Thành Đạt** |
| **WP02** | **Baseline Model Development** | `T0201` – `T0204` | `src/models/{lstm.py,dlinear.py}`, `train_baseline.py`, `utils_metrics.py`, `src/mlops/` | **Trần Chí Vỹ** |
| **WP03** | **SOTA Model & Fine-Tuning** | `T0301` – `T0305` | `training_loop.py`, `fine_tune.py`, `src/training/finetune_strategies.py`, `src/models/{informer.py,patchtst.py}`, `scripts/train.sh` | **Đinh Thái Toàn** |
| **WP04** | **XAI Integration & Evaluation** | `T0401` – `T0403` | `src/xai/{shap_explainer.py,ig_explainer.py}`, `src/evaluation/trajectory_and_confusion.py`, `notebooks/02_xai_analysis.ipynb`, `outputs/reports/` | **Nguyễn Tấn Duy** |
| **WP05** | **Observatory Backend & Web UI** | `T0501`, `T0502`, `T0504` | `src/app/` (FastAPI, ONNX/PyTorch engines, Admission Control), `web/src/` (React 19 + ECharts), `scripts/prepare_observatory_assets.py` | **Nguyễn Công Trí** |
| **WP06** | **MLOps, Ablation, CI/Docker & Docs** | `T0503`, `T0601` – `T0604` | `Dockerfile`, `.dockerignore`, `deploy/`, `.github/workflows/v4-docker-verify.yml`, `dvc.yaml`, `scripts/{ablation.sh,deploy_vps.sh,benchmark_runtime.py,sync_dagshub.py}`, `run_ablation.py`, `configs/default.yaml`, `README.md`, `docs/` | **Nguyễn Công Trí** & **Đinh Thái Toàn** |

---

## 📚 9. TÀI LIỆU THAM KHẢO

1. **Zhang, S., Guo, B., Dong, A., He, J., Xu, Z., & Chen, S. X. (2017).** *Cautionary tales on air-quality improvement in Beijing.* Proceedings of the Royal Society A: Mathematical, Physical and Engineering Sciences, 473(2205), 20170457.
2. **Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., & Zhang, W. (2021).** *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting.* Proceedings of the AAAI Conference on Artificial Intelligence (AAAI).
3. **Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023).** *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST).* International Conference on Learning Representations (ICLR).
4. **Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023).** *Are Transformers Effective for Time Series Forecasting? (DLinear).* Proceedings of the AAAI Conference on Artificial Intelligence (AAAI).
5. **Lundberg, S. M., & Lee, S. I. (2017).** *A Unified Approach to Interpreting Model Predictions (SHAP).* Advances in Neural Information Processing Systems (NeurIPS).
6. **Sundararajan, M., Taly, A., & Yan, Q. (2017).** *Axiomatic Attribution for Deep Networks (Integrated Gradients).* International Conference on Machine Learning (ICML).

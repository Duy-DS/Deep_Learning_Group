# 🧠 BẢN ĐỒ TRI THỨC & KIẾN TRÚC SỐNG ĐỘNG (`LIVING KNOWLEDGE MAP`) — `DL-PM25-BJ`

> **Điều hướng nhanh:** [⬅️ Quay lại `README.md`](../README.md) • [📜 Hiến pháp `AGENTS.md`](../AGENTS.md) • [🎓 Ghi chú Bảo vệ `v3` (`DEFENSE_NOTES_261202.md`)](./thesis/DEFENSE_NOTES_261202.md) • [📦 Hướng dẫn Tải Checkpoint DVC (`DOWNLOAD_CHECKPOINTS_V3.md`)](./guides/DOWNLOAD_CHECKPOINTS_V3.md) • [🏛️ Đặc tả Observatory (`2026-11-24-beijing-pm25-observatory-design.md`)](./superpowers/specs/2026-11-24-beijing-pm25-observatory-design.md)

Tài liệu này là **Bản đồ Tri thức Trung tâm (Single Entry-Point Knowledge Graph)** đồng bộ **100% với cây mã nguồn thực tế** của dự án **`beijing-pm25-deeplearning` (`course_project/`)**. Tài liệu được thiết kế theo triết lý **Top-Down Progressive Disclosure** (Tổng quan $\rightarrow$ Lộ trình 15 phút $\rightarrow$ Cây giải phẫu 3 cấp $\rightarrow$ Ma trận kiểm thử), giúp thành viên mới, giảng viên hướng dẫn và hội đồng phản biện tra cứu trực tiếp từ sơ đồ kiến trúc xuống tận công thức toán học, hợp đồng tensor và unit test của từng tệp mã nguồn.

---

## 📑 MỤC LỤC BẢN ĐỒ TRI THỨC

1. [Phần 1 — Mạng lưới Liên kết Kiến trúc Kiểu "Nơ-ron" (Interactive Neural Knowledge Graph)](#-phần-1--mạng-lưới-liên-kết-kiến-trúc-kiểu-nơ-ron-interactive-neural-knowledge-graph)
2. [Phần 2 — Lộ trình Đọc hiểu Hệ thống trong 15 Phút (15-Minute Onboarding Path)](#-phần-2--lộ-trình-đọc-hiểu-hệ-thống-trong-15-phút-15-minute-onboarding-path)
3. [Phần 3 — Cây Tri thức Mở rộng Đa tầng 3 Cấp (Multi-Level Collapsible Tree)](#-phần-3--cây-tri-thức-mở-rộng-đa-tầng-3-cấp-multi-level-collapsible-tree)
4. [Phần 4 — Bảng Ma trận Thống kê Hiện trạng & Độ phủ Kiểm thử (Inventory Matrix)](#-phần-4--bảng-ma-trận-thống-kê-hiện-trạng--độ-phủ-kiểm-thử-inventory-matrix)

---

## 🕸️ PHẦN 1 — MẠNG LƯỚI LIÊN KẾT KIẾN TRÚC KIỂU "NƠ-RON" (INTERACTIVE NEURAL KNOWLEDGE GRAPH)

> [!TIP]
> **Sơ đồ tương tác trực tiếp trên GitHub:** Mọi nút (node) trong sơ đồ Mermaid dưới đây đều được gắn liên kết `click`. Khi xem trên GitHub, bạn có thể **bấm trực tiếp vào bất kỳ khối nào** để nhảy thẳng tới tệp mã nguồn, tệp cấu hình hoặc bộ kiểm thử tương ứng.

```mermaid
flowchart TD
    subgraph GOV ["1. QUẢN TRỊ CẤU HÌNH & HIẾN PHÁP"]
        AGENTS["AGENTS.md — Hiến pháp & Guardrails"]
        CFG_DEF["configs/default.yaml — Single Source of Truth"]
        CFG_SMK["configs/smoke_test.yaml — CPU E2E < 5 min"]
        CFG_WGS["configs/stations_wgs84.json — 12 Trạm WGS84"]
        METRICS["utils_metrics.py — ExperimentMetricsContract"]
    end

    subgraph WP01 ["2. WP01: DATA PIPELINE CHỐNG LEAKAGE"]
        DL_RAW["scripts/download_data.py — Tải & SHA-256 UCI 501"]
        PREP["src/data_pipeline/preprocess.py — Causal Impute & D=31"]
        DSET["src/data_pipeline/dataset.py — Sliding Window L=96"]
    end

    subgraph MODELS ["3. WP02 & WP03: KIẾN TRÚC DEEP LEARNING"]
        M_LSTM["src/models/lstm.py — LSTMModel"]
        M_DLIN["src/models/dlinear.py — DLinearModel Trend-Seasonal"]
        M_INF["src/models/informer.py — Informer ProbSparse & Full"]
        M_PTST["src/models/patchtst.py — PatchTST + ExogenousFusion"]
    end

    subgraph TRAIN ["4. ĐIỀU PHỐI HUẤN LUYỆN, FINE-TUNE & ABLATION"]
        T_BASE["train_baseline.py — BaselineTrainer WP02"]
        T_LOOP["training_loop.py — TrainingPipeline & PeakShapeLoss"]
        FT_STRAT["src/training/finetune_strategies.py — 4 Chiến lược Cách B"]
        FT_MAIN["fine_tune.py — Fine-Tune 12 Trạm"]
        ABLAT["run_ablation.py — Ma trận Ablation RQ1-RQ3"]
    end

    subgraph XAI_EVAL ["5. WP04: ĐÁNH GIÁ QUỸ ĐẠO & XAI GLASS-BOX"]
        TRAJ["src/evaluation/trajectory_and_confusion.py — Quỹ đạo & AQI CM"]
        SHAP_EX["src/xai/shap_explainer.py — SHAPExplainer Global"]
        IG_EX["src/xai/ig_explainer.py — IGExplainer Smog Spikes"]
        ERR_AN["src/xai/error_analysis.py — LogicalFeatureMapper 14 biến"]
        EVO_TR["src/xai/evolution_tracker.py — Tiến hóa v1 -> v2 -> v3"]
    end

    subgraph MLOPS ["6. WP06: MLOPS DAGSHUB, DVC S3 & BACKUP"]
        ML_CFG["src/mlops/config.py — MLOpsConfig"]
        ML_TRK["src/mlops/tracker.py — DagsHubMLflowTracker"]
        ML_RES["src/mlops/artifact_resolver.py — ArtifactResolver"]
        ML_PRM["src/mlops/promoter.py — ChampionPromoter"]
        ML_SYN["src/mlops/sync_experiments.py — ExperimentSyncer"]
        ML_PUB["src/mlops/dagshub_sync.py — DagsHubPipelinePublisher"]
        ML_DVC["src/mlops/dvc_setup.py — DagsHubDVCConfigurator"]
        EXP_BK["src/utils/exp_backup.py — MLflow CSV & ZIP Backup"]
        RES_BK["scripts/restore_backup.py — Backup Recovery"]
    end

    subgraph SERVE ["7. WP05: PRODUCTION SERVING & GUARDRAILS"]
        PREP_AST["scripts/prepare_observatory_assets.py — ONNX opset=17 & Drift Gate"]
        APP_CFG["src/app/config.py — ObservatoryConfig & Wind UV"]
        APP_SCH["src/app/schemas.py — Pydantic REST Contracts"]
        APP_REG["src/app/asset_registry.py — SHA-256 & LightweightScaler"]
        APP_REP["src/app/data_repository.py — Telemetry & SmogEpisodes"]
        APP_PRV["src/app/preprocessing_service.py — InferenceReadinessGate V2"]
        APP_CSV["src/app/csv_validator.py — PRSAValidator Mode A"]
        ENG_FAC["src/app/engine_factory.py — ForecastEngineFactory"]
        ENG_ONX["src/app/onnx_engine.py — OnnxForecastEngine Torch-Free"]
        ENG_PYT["src/app/pytorch_engine.py — PyTorchForecastEngine Tier 2"]
        APP_CON["src/app/concurrency.py — BoundedComputeGate & Middleware"]
        APP_API["src/app/api.py — FastAPI 12 REST Endpoints"]
    end

    subgraph WEB_UI ["8. REACT 19 + ECHARTS 5 OBSERVATORY SPA"]
        W_CLI["web/src/api/client.ts — Typed REST Client"]
        W_APP["web/src/App.tsx — Observatory Shell 4 Tabs"]
        W_MAP["web/src/views/MapForecastView.tsx — Bản đồ Gió IDW & Dự báo"]
        W_XAI["web/src/views/XaiLabView.tsx — XAI Lab SHAP & IG"]
        W_ARN["web/src/views/ModelArenaView.tsx — Đối chứng Mô hình"]
        W_SAN["web/src/views/CsvSandboxView.tsx — CSV Upload Sandbox"]
    end

    subgraph DEPLOY ["9. CONTAINER, DEPLOY & KIỂM THỬ NGHIỆM THU"]
        DOCKER["Dockerfile — Multi-Stage 3-Tier Image"]
        DEP_CHK["scripts/deploy_checks.py — Readiness & DNS Gate"]
        BENCH["scripts/benchmark_runtime.py — Linux VmHWM & Latency V6"]
        TESTS["tests/test_api_endpoints.py — 16 Bộ Pytest (125 Tests)"]
    end

    AGENTS --> CFG_DEF
    CFG_DEF --> PREP
    CFG_SMK --> PREP
    DL_RAW --> PREP --> DSET
    DSET --> T_BASE & T_LOOP
    M_LSTM & M_DLIN --> T_BASE
    M_LSTM & M_DLIN & M_INF & M_PTST --> T_LOOP
    T_LOOP --> METRICS
    T_LOOP --> FT_MAIN
    FT_STRAT --> FT_MAIN
    T_LOOP & FT_MAIN --> ABLAT

    CFG_DEF --> ML_CFG --> ML_TRK
    T_LOOP & FT_MAIN --> EXP_BK --> RES_BK
    T_LOOP & FT_MAIN & ABLAT --> ML_SYN --> ML_PRM --> ML_PUB
    ML_DVC --> ML_PUB
    ML_RES --> TRAJ & SHAP_EX & IG_EX & ERR_AN
    EVO_TR --> ERR_AN

    T_LOOP & FT_MAIN --> PREP_AST
    CFG_WGS --> APP_CFG
    PREP_AST --> APP_REG
    APP_CFG & APP_SCH & APP_REG & APP_REP --> APP_API
    APP_PRV & APP_CSV --> APP_API
    APP_REG --> ENG_FAC --> ENG_ONX & ENG_PYT
    ENG_FAC --> APP_API
    APP_CON --> APP_API
    APP_API --> W_CLI --> W_APP --> W_MAP & W_XAI & W_ARN & W_SAN
    DOCKER & APP_API --> DEP_CHK & BENCH & TESTS

    click AGENTS "../AGENTS.md" "Hiến pháp dự án & quy tắc chống Data Leakage"
    click CFG_DEF "../configs/default.yaml" "Cấu hình trung tâm cho WP01-WP06"
    click CFG_SMK "../configs/smoke_test.yaml" "Cấu hình kiểm thử nhanh E2E CPU < 5 phút"
    click CFG_WGS "../configs/stations_wgs84.json" "Tọa độ địa lý WGS84 của 12 trạm Bắc Kinh"
    click METRICS "../utils_metrics.py" "MetricsCalculator & ExperimentMetricsContract"

    click DL_RAW "../scripts/download_data.py" "Tải và kiểm định SHA-256 dữ liệu UCI PRSA"
    click PREP "../src/data_pipeline/preprocess.py" "Chia tập thời gian, điền khuyết nhân quả & mã hóa D=31"
    click DSET "../src/data_pipeline/dataset.py" "Tạo cửa sổ trượt L=96 theo từng trạm"

    click M_LSTM "../src/models/lstm.py" "Kiến trúc Stacked LSTM Baseline"
    click M_DLIN "../src/models/dlinear.py" "Kiến trúc DLinear phân tách Trend-Seasonal"
    click M_INF "../src/models/informer.py" "Kiến trúc Informer ProbSparse & FullAttention"
    click M_PTST "../src/models/patchtst.py" "Kiến trúc PatchTST + ExogenousPatchFusion"

    click T_BASE "../train_baseline.py" "Huấn luyện WP02 Baseline đa seed"
    click T_LOOP "../training_loop.py" "Pipeline huấn luyện toàn cục WP03 & PeakShapeLoss"
    click FT_STRAT "../src/training/finetune_strategies.py" "4 chiến lược Fine-Tuning: Head-Only, DiscLR, Gradual, LoRA+L2SP"
    click FT_MAIN "../fine_tune.py" "Pipeline Fine-Tuning 12 trạm Bắc Kinh"
    click ABLAT "../run_ablation.py" "Điều phối Ablation 1, 2, 3 & báo cáo Markdown"

    click TRAJ "../src/evaluation/trajectory_and_confusion.py" "Đánh giá quỹ đạo 6h/12h/24h & Ma trận nhầm lẫn AQI"
    click SHAP_EX "../src/xai/shap_explainer.py" "Giải thích toàn cục SHAP"
    click IG_EX "../src/xai/ig_explainer.py" "Giải thích cục bộ Integrated Gradients tại đỉnh mù"
    click ERR_AN "../src/xai/error_analysis.py" "Gộp 31 cột về 14 biến vật lý & phân tích lỗi Smog Spikes"
    click EVO_TR "../src/xai/evolution_tracker.py" "Theo dõi tiến hóa 3 thế hệ mô hình v1 -> v2 -> v3"

    click ML_CFG "../src/mlops/config.py" "Hợp đồng cấu hình MLOps DagsHub/DVC/MLflow"
    click ML_TRK "../src/mlops/tracker.py" "Kết nối MLflow từ xa kèm fallback SQLite cục bộ"
    click ML_RES "../src/mlops/artifact_resolver.py" "Phân giải đồng bộ cặp Checkpoint + Scaler"
    click ML_PRM "../src/mlops/promoter.py" "Cổng kiểm định và thăng hạng mô hình Champion"
    click ML_SYN "../src/mlops/sync_experiments.py" "Đồng bộ hậu kiểm kết quả thực nghiệm lên DagsHub MLflow"
    click ML_PUB "../src/mlops/dagshub_sync.py" "One-command publisher cho DVC + MLflow + Git"
    click ML_DVC "../src/mlops/dvc_setup.py" "Thiết lập DVC S3 remote an toàn"
    click EXP_BK "../src/utils/exp_backup.py" "Xuất CSV Raw_MLflow_Logs & đóng gói ZIP sao lưu"
    click RES_BK "../scripts/restore_backup.py" "Kiểm tra, giải nén và khôi phục CSV từ gói ZIP"

    click PREP_AST "../scripts/prepare_observatory_assets.py" "Xuất 68 mô hình ONNX opset=17 & kiểm định Drift Gate"
    click APP_CFG "../src/app/config.py" "Cấu hình Observatory, phân mức AQI & vật lý gió UV"
    click APP_SCH "../src/app/schemas.py" "Hợp đồng Pydantic v2 cho 12 REST API endpoints"
    click APP_REG "../src/app/asset_registry.py" "Kiểm định SHA-256 manifest & LightweightStandardScaler"
    click APP_REP "../src/app/data_repository.py" "Kho dữ liệu Telemetry tập Test & danh mục Smog Episodes"
    click APP_PRV "../src/app/preprocessing_service.py" "Cổng kiểm định nhân quả V2 cho CSV tải lên"
    click APP_CSV "../src/app/csv_validator.py" "Bộ kiểm tra CSV PRSA cho chế độ khám phá Mode A"
    click ENG_FAC "../src/app/engine_factory.py" "Nhà máy khởi tạo Engine suy luận Torch-Free"
    click ENG_ONX "../src/app/onnx_engine.py" "Engine suy luận ONNX Runtime Cấp 1 (0% PyTorch)"
    click ENG_PYT "../src/app/pytorch_engine.py" "Engine suy luận PyTorch dự phòng Cấp 2"
    click APP_CON "../src/app/concurrency.py" "BoundedComputeGate (max_active=1) & ASGI Middleware"
    click APP_API "../src/app/api.py" "Ứng dụng FastAPI trung tâm phục vụ 12 REST endpoints"

    click W_CLI "../web/src/api/client.ts" "Client gọi REST API có kiểu tĩnh TypeScript"
    click W_APP "../web/src/App.tsx" "Khung giao diện chính 4 Tab của Observatory"
    click W_MAP "../web/src/views/MapForecastView.tsx" "Tab Bản đồ Gió IDW Bắc Kinh & Dự báo đa trạm"
    click W_XAI "../web/src/views/XaiLabView.tsx" "Tab Phòng thí nghiệm XAI (SHAP & IG Heatmap)"
    click W_ARN "../web/src/views/ModelArenaView.tsx" "Tab Đấu trường đối chứng 4 kiến trúc mô hình"
    click W_SAN "../web/src/views/CsvSandboxView.tsx" "Tab Tải lên & Suy luận CSV thực tế"

    click DOCKER "../Dockerfile" "Multi-stage Dockerfile 3 cấp vận hành"
    click DEP_CHK "../scripts/deploy_checks.py" "Cổng kiểm tra /api/health & khớp IP DNS trước phát hành"
    click BENCH "../scripts/benchmark_runtime.py" "Đo kiểm VmHWM, cgroup RAM & độ trễ p95 qua Nginx (V6)"
    click TESTS "../tests/test_api_endpoints.py" "Bộ kiểm thử tự động toàn diện cho API & Concurrency"

    classDef gov fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    classDef data fill:#064e3b,stroke:#34d399,stroke-width:2px,color:#f8fafc;
    classDef model fill:#1e1b4b,stroke:#818cf8,stroke-width:2px,color:#f8fafc;
    classDef train fill:#312e81,stroke:#a78bfa,stroke-width:2px,color:#f8fafc;
    classDef xai fill:#581c87,stroke:#c084fc,stroke-width:2px,color:#f8fafc;
    classDef mlops fill:#78350f,stroke:#fbbf24,stroke-width:2px,color:#f8fafc;
    classDef serve fill:#0f766e,stroke:#2dd4bf,stroke-width:2px,color:#f8fafc;
    classDef web fill:#0369a1,stroke:#38bdf8,stroke-width:2px,color:#f8fafc;
    classDef dep fill:#7f1d1d,stroke:#f87171,stroke-width:2px,color:#f8fafc;

    class AGENTS,CFG_DEF,CFG_SMK,CFG_WGS,METRICS gov;
    class DL_RAW,PREP,DSET data;
    class M_LSTM,M_DLIN,M_INF,M_PTST model;
    class T_BASE,T_LOOP,FT_STRAT,FT_MAIN,ABLAT train;
    class TRAJ,SHAP_EX,IG_EX,ERR_AN,EVO_TR xai;
    class ML_CFG,ML_TRK,ML_RES,ML_PRM,ML_SYN,ML_PUB,ML_DVC,EXP_BK,RES_BK mlops;
    class PREP_AST,APP_CFG,APP_SCH,APP_REG,APP_REP,APP_PRV,APP_CSV,ENG_FAC,ENG_ONX,ENG_PYT,APP_CON,APP_API serve;
    class W_CLI,W_APP,W_MAP,W_XAI,W_ARN,W_SAN web;
    class DOCKER,DEP_CHK,BENCH,TESTS dep;
```

---

## ⏱️ PHẦN 2 — LỘ TRÌNH ĐỌC HIỂU HỆ THỐNG TRONG 15 PHÚT (15-MINUTE ONBOARDING PATH)

Để nắm bắt trọn vẹn kiến trúc mà không bị ngợp trước hơn 60 tệp mã nguồn Python/TypeScript, người đọc mới nên đi theo **5 chặng tuần tự** từ điểm neo cấu hình đến giao diện sản phẩm:

| Khung giờ | Chặng đọc hiểu | Tệp cần mở theo thứ tự | Câu hỏi cốt lõi được giải đáp |
| :---: | :--- | :--- | :--- |
| **Phút 00–02** | **1. Hiến pháp & Cấu hình Trung tâm** | 1. [`AGENTS.md`](../AGENTS.md)<br>2. [`configs/default.yaml`](../configs/default.yaml)<br>3. [`utils_metrics.py`](../utils_metrics.py) | • Ranh giới chống *Temporal Data Leakage* được khóa như thế nào?<br>• `D=31` đặc trưng, 12 trạm UCI PRSA, 3 seeds `[42, 1024, 2026]` và hợp đồng đầu ra `ExperimentMetricsContract` quy định những gì? |
| **Phút 02–05** | **2. Dữ liệu Nhân quả & Cửa sổ Trượt** | 4. [`scripts/download_data.py`](../scripts/download_data.py)<br>5. [`src/data_pipeline/preprocess.py`](../src/data_pipeline/preprocess.py)<br>6. [`src/data_pipeline/dataset.py`](../src/data_pipeline/dataset.py) | • Tại sao phải cắt 4 phân vùng thời gian (`train`, `train_dev`, `dev`, `test`) **trước** khi `ffill()`?<br>• Cửa sổ trượt `[B, 96, 31] -> [B, H]` tách biệt từng trạm ra sao để không nối nhầm chuỗi giữa 2 trạm? |
| **Phút 05–09** | **3. Mô hình SOTA, Hàm Loss Bắt Đỉnh & Fine-Tune** | 7. [`src/models/dlinear.py`](../src/models/dlinear.py) & [`patchtst.py`](../src/models/patchtst.py)<br>8. [`src/models/informer.py`](../src/models/informer.py)<br>9. [`training_loop.py`](../training_loop.py)<br>10. [`src/training/finetune_strategies.py`](../src/training/finetune_strategies.py) & [`fine_tune.py`](../fine_tune.py) | • `PeakShapeLoss` kết hợp trọng số đỉnh và đạo hàm bậc 1 như thế nào?<br>• Tiêu chí chọn mô hình `balanced_dev` (cân bằng Đông – Hè) và 4 chiến lược Fine-tuning (`head_only`, `discriminative_lr`, `gradual_unfreeze`, `lora_l2sp`) vận hành ra sao? |
| **Phút 09–12** | **4. XAI Glass-Box & Quản trị MLOps `v3`** | 11. [`src/xai/shap_explainer.py`](../src/xai/shap_explainer.py) & [`ig_explainer.py`](../src/xai/ig_explainer.py)<br>12. [`src/xai/error_analysis.py`](../src/xai/error_analysis.py)<br>13. [`src/mlops/artifact_resolver.py`](../src/mlops/artifact_resolver.py) & [`promoter.py`](../src/mlops/promoter.py) | • 31 kênh sau mã hóa được gộp về 14 biến vật lý hợp nhất bằng công thức nào?<br>• Cặp `(Checkpoint + Scaler)` được phân giải đồng bộ từ Local / DVC S3 / MLflow và thăng hạng `champion` ra sao? |
| **Phút 12–15** | **5. Production Serving `Torch-Free` & SPA** | 14. [`scripts/prepare_observatory_assets.py`](../scripts/prepare_observatory_assets.py)<br>15. [`src/app/onnx_engine.py`](../src/app/onnx_engine.py) & [`concurrency.py`](../src/app/concurrency.py)<br>16. [`src/app/api.py`](../src/app/api.py) & [`web/src/App.tsx`](../web/src/App.tsx) | • Làm sao hệ thống phục vụ 68 mô hình dự báo trên VPS dưới `240 MiB` RAM mà không cần cài `torch`?<br>• `BoundedComputeGate` (`max_active=1`, `max_waiting=4`) chống tràn RAM và giao tiếp với React 19 SPA như thế nào? |

---

## 🌳 PHẦN 3 — CÂY TRI THỨC MỞ RỘNG ĐA TẦNG 3 CẤP (MULTI-LEVEL COLLAPSIBLE TREE)

> [!NOTE]
> Bấm vào từng dòng tiêu đề **`▶ Cấp 1 (Tầng kiến trúc)`** $\rightarrow$ **`▶ Cấp 2 (Tệp mã nguồn)`** để mở rộng **`Cấp 3 (6 hạng mục giải phẫu cốt lõi)`**: Vai trò, Công thức/Thuật toán, Hợp đồng Đầu vào/Đầu ra, Khóa cấu hình, Lý do thiết kế & Liên kết chéo.

<details open>
<summary><b>🏛️ Tầng 1 — Quản trị Cấu hình, Địa lý Trạm & Hợp đồng Độ đo (<code>configs/</code>, <code>AGENTS.md</code>, <code>utils_metrics.py</code>)</b></summary>

<details>
<summary>📄 <code>configs/default.yaml</code> & <code>configs/smoke_test.yaml</code> — Nguồn Sự Thật Duy Nhất (Single Source of Truth)</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Là trung tâm cấu hình tập trung tuân thủ nguyên tắc *Config Decoupling* của toàn bộ 6 gói công việc (`WP01`–`WP06`). `default.yaml` phục vụ huấn luyện chính thức trên GPU (12 trạm, 3 seeds); `smoke_test.yaml` phục vụ kiểm thử thông suốt End-to-End trên CPU dưới 5 phút (2 trạm, 1 epoch, 2 batch/epoch, cách ly đầu ra vào `outputs_test/` và `mlruns_test/`).
2. **Logic cốt lõi & Quy hoạch Tham số:**
   - Định nghĩa ranh giới cắt thời gian cố định không chồng lấn: `train_end = "2015-12-31 23:00:00"`, `train_dev_end = "2016-04-30 23:00:00"`, `dev_end = "2016-08-31 23:00:00"`.
   - Cấu hình siêu tham số riêng cho từng giai đoạn (`wp02_baseline`, `pretrain`, `finetune`, `ablation`, `xai`, `mlops`) và từ điển kiến trúc chi tiết `models.{patchtst, informer, informer_full, lstm, dlinear}`.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:**
   - **Đầu vào:** Tệp văn bản YAML mã hóa UTF-8.
   - **Đầu ra:** `Dict[str, Any]` được nạp qua `yaml.safe_load` vào `argparse.ArgumentParser` (`apply_yaml_config`), `MLOpsConfig.from_yaml()` và `load_preprocess_config()`.
4. **Tham số cấu hình liên kết (Active Values trong `default.yaml`):**
   - `data.lookback: 96`, `data.horizon: 24`, `data.num_stations: 12`, `data.num_continuous_features: 11`, `data.include_wind_onehot: true`.
   - `pretrain.seeds: [42, 1024, 2026]`, `pretrain.batch_size: 512`, `pretrain.epochs: 25`, `pretrain.lr: 2.0e-4`, `pretrain.dlinear_lr: 1.0e-3`, `pretrain.val_selection_mode: "balanced_dev"`.
   - `finetune.strategy: "head_only"`, `finetune.strategies: ["head_only", "discriminative_lr", "gradual_unfreeze", "lora_l2sp"]`, `finetune.l2sp_alpha: 0.001`, `finetune.lora_rank: 4`.
5. **Lý do thiết kế kỹ thuật:** Tách biệt hoàn toàn `outputs_test/` trong `smoke_test.yaml` giúp phát hiện sớm 100% lỗi đường dẫn, CLI hoặc lệch chiều tensor trong ~77 giây trên CPU mà không bao giờ ghi đè lên 280 checkpoint chính thức. *(Lưu ý: `configs/config.yaml` chỉ còn được giữ lại cho tương thích lịch sử giai đoạn khởi tạo dự án).*
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`configs/default.yaml`](../configs/default.yaml) • [`configs/smoke_test.yaml`](../configs/smoke_test.yaml) • [`configs/config.yaml`](../configs/config.yaml)
   - Kiểm thử: [`tests/test_wp03_sota_fixes.py`](../tests/test_wp03_sota_fixes.py) (`test_yaml_and_default_constructor_strict_compatibility_for_wp04_wp05`)
   - Tài liệu: [`AGENTS.md`](../AGENTS.md) • [`docs/reports/T0305_SMOKE_TEST_261128_1935.md`](./reports/T0305_SMOKE_TEST_261128_1935.md)

</details>

<details>
<summary>📄 <code>configs/stations_wgs84.json</code> — Danh mục Tọa độ Địa lý & Phân vùng 12 Trạm Quan trắc</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Cung cấp siêu dữ liệu không gian (vĩ độ, kinh độ chuẩn WGS84, phân loại khu vực đô thị/ngoại ô/nền đối chứng và nguồn gốc truy vết) của 12 trạm UCI PRSA cho tầng API (`GET /api/stations`) và bản đồ nội suy gió IDW trên giao diện React.
2. **Logic cốt lõi:** Mỗi bản ghi ánh xạ định danh trạm chuẩn (`station_id`) với tọa độ địa lý nằm nghiêm ngặt trong khung giới hạn thủ đô Bắc Kinh ($\text{lat} \in [39.4, 41.1]$, $\text{lon} \in [115.4, 117.5]$).
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** Mảng JSON gồm `12` phần tử $\rightarrow$ được xác thực qua Pydantic schema `List[StationMetadata]` trong `src/app/schemas.py`.
4. **Tham số cấu hình liên kết:** Đồng bộ 1-1 với danh sách 12 trạm trong `configs/default.yaml::data.stations`.
5. **Lý do thiết kế kỹ thuật:** Lưu tĩnh thành JSON độc lập giúp container Production Tier-1 (`torch-free`) khởi tạo bản đồ trạm tức thời mà không cần truy vấn GIS bên ngoài.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`configs/stations_wgs84.json`](../configs/stations_wgs84.json) • [`src/app/config.py`](../src/app/config.py) (`load_station_registry`)
   - Kiểm thử: [`tests/test_config_and_schemas.py`](../tests/test_config_and_schemas.py) (`test_stations_wgs84_registry_matches_default_yaml_and_bounds`)

</details>

<details>
<summary>📄 <code>utils_metrics.py</code> — Bộ Tính toán Độ đo Chuẩn hóa & Hợp đồng <code>ExperimentMetricsContract</code></summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Là chuẩn đo lường thống nhất nối giữa `WP02` (`train_baseline.py`), `WP03` (`training_loop.py`, `fine_tune.py`, `run_ablation.py`) và `WP06` (`promoter.py`).
2. **Logic cốt lõi / Công thức toán học:**
   - Tính sai số trên tensor dự báo $\hat{Y}$ và thực tế $Y$ kích thước $[N, H, 1]$:
     $$\text{MSE} = \frac{1}{NH}\sum_{i=1}^{N}\sum_{t=1}^{H}(\hat{y}_{i,t} - y_{i,t})^2, \quad \text{RMSE} = \sqrt{\text{MSE}}, \quad \text{MAE} = \frac{1}{NH}\sum_{i=1}^{N}\sum_{t=1}^{H}|\hat{y}_{i,t} - y_{i,t}|$$
   - Tổng hợp đa hạt giống ($K=3$ seeds) với độ lệch chuẩn mẫu ($ddof=1$ khi $K>1$): $\mu \pm \sigma$.
   - Chẩn đoán đỉnh ô nhiễm vật lý ($\mu\text{g/m}^3 \ge 150$) qua `compute_peak_diagnostics`: `spike_mae_ugm3`, `peak_capture_ratio`, `range_ratio`.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:**
   - **Đầu vào:** `y_pred: torch.Tensor [B, H, 1]`, `y_true: torch.Tensor [B, H, 1]`.
   - **Đầu ra:** `Dict[str, float]` (`mse`, `rmse`, `mae`) và đối tượng Pydantic v2 `ExperimentMetricsContract` (kiểm tra `ge=0.0`, `min_length=3` cho `seeds`, `horizon: Literal[24, 48, 96, 192]`).
4. **Tham số cấu hình liên kết:** `data.horizon`, `pretrain.seeds` (`[42, 1024, 2026]`).
5. **Lý do thiết kế kỹ thuật:** Tách riêng độ đo chính thức trên không gian `z-score` (để so sánh công bằng với văn liệu chuỗi thời gian chuẩn) khỏi các chỉ số chẩn đoán đỉnh theo $\mu\text{g/m}^3$, ngăn chặn sai lệch thang đo giữa Baseline và SOTA.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`utils_metrics.py`](../utils_metrics.py)
   - Kiểm thử: [`tests/test_wp03_sota_fixes.py`](../tests/test_wp03_sota_fixes.py) (`test_evaluate_returns_peak_diagnostics_without_changing_standard_metrics`)

</details>

</details>

<details>
<summary><b>🛡️ Tầng 2 — Thu thập & Tiền xử lý Chuỗi thời gian Nhân quả (<code>scripts/download_data.py</code>, <code>src/data_pipeline/</code>)</b></summary>

<details>
<summary>📄 <code>scripts/download_data.py</code> — Trình Tải & Xác thực Băm SHA-256 Bộ Dữ liệu UCI PRSA (ID 501)</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Khởi tạo tầng dữ liệu thô (`data/raw/`), tự động tải gói ZIP lồng nhau từ UCI Machine Learning Repository và xác minh tính toàn vẹn của 12 tệp CSV trạm Bắc Kinh.
2. **Logic cốt lõi:** Lớp `UciBeijingDataDownloader` tải archive vào bộ nhớ RAM (không xả file rác trung gian), giải nén `PRSA2017_Data_20130301-20170228.zip`, kiểm tra đúng `35,064` dòng và đủ `18` cột gốc mỗi trạm, đối chiếu SHA-256 và ghi nguyên tử (`_write_atomically`). Tự động bỏ qua tải mạng (`[SKIP]`) nếu 12 tệp CSV hợp lệ đã hiện diện trên đĩa.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** CLI `--output-dir <Path>` (bắt buộc chỉ định tường minh) $\rightarrow$ `Dict[str, str]` ánh xạ tên tệp CSV sang trạng thái `created` hoặc `already_verified`.
4. **Tham số cấu hình liên kết:** Hằng hợp đồng `EXPECTED_ROWS_PER_STATION = 35_064`, `STATIONS` (12 trạm), `--timeout 60`.
5. **Lý do thiết kế kỹ thuật:** Từ chối ghi đè (`FileExistsError`) nếu phát hiện tệp đích có nội dung khác bản gốc UCI, bảo vệ tuyệt đối tính bất biến của dữ liệu thô.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`scripts/download_data.py`](../scripts/download_data.py)
   - Tài liệu: [`docs/reports/T0305_SMOKE_TEST_261128_1935.md`](./reports/T0305_SMOKE_TEST_261128_1935.md)

</details>

<details>
<summary>📄 <code>src/data_pipeline/preprocess.py</code> — Chia Tập Thời Gian, Điền Khuyết Nhân Quả & Mã hóa <code>D=31</code></summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Biến đổi 12 tệp CSV thô thành 4 phân vùng sạch nhân quả (`train.csv`, `train_dev.csv`, `dev.csv`, `test.csv`) kèm `standard_scaler.pkl` tại `data/preprocess/`.
2. **Logic cốt lõi / Công thức toán học:**
   - **Bước 1 (`split_chronological_per_station`):** Cắt cứng theo mốc thời gian **trước** mọi phép điền khuyết để triệt tiêu rò rỉ biên.
   - **Bước 2 (`causal_impute_splits`):** Chỉ dùng `ffill()` dọc theo trục quá khứ của từng trạm bên trong từng split; các ô đầu chuỗi chưa có lịch sử chỉ điền bằng `median` (cho 11 biến liên tục) và `mode` (cho hướng gió `wd`) tính riêng trên tập `train`.
   - **Bước 3 (`encode_features`):** Mã hóa chu kỳ lượng giác và cố định 16 hướng gió One-Hot (`D = 11 + 4 + 16 = 31`):
     $$\text{hour\_sin} = \sin\left(\frac{2\pi h}{24}\right), \quad \text{hour\_cos} = \cos\left(\frac{2\pi h}{24}\right), \quad \text{month\_sin} = \sin\left(\frac{2\pi m}{12}\right), \quad \text{month\_cos} = \cos\left(\frac{2\pi m}{12}\right)$$
   - **Bước 4 (`verify_causal_preprocessing`):** Tự động chạy *Future Perturbation Test* — gán nhiễu `pm2.5 = 9999.0` vào 50 dòng cuối tập `test`, chạy lại pipeline và kiểm định phần đầu tập `test` bất biến tuyệt đối (`np.allclose`).
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** `PRSA_Data_*.csv` (18 cột thô) $\rightarrow$ 4 tệp CSV có đúng `33` cột (`["station", "datetime"] + CANONICAL_COLS` với `len(CANONICAL_COLS) == 31`, `pm2.5` tại `target_idx = 0`, 0% `NaN`/`Inf`) và `StandardScaler` (`n_features_in_ == 31`).
4. **Tham số cấu hình liên kết:** `paths.data_dir`, `data.train_end`, `data.train_dev_end`, `data.dev_end`, `data.stations`.
5. **Lý do thiết kế kỹ thuật:** Xuất 4 tệp CSV ở đơn vị vật lý đã điền khuyết/mã hóa (chưa nhân z-score trực tiếp vào CSV) đồng thời xuất `standard_scaler.pkl` khớp trên `train`, giúp `training_loop.py` hỗ trợ linh hoạt cả `multivariate` (`D=31`) lẫn `univariate` (`D=1`) và chống lỗi *Double-Scaling*.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/data_pipeline/preprocess.py`](../src/data_pipeline/preprocess.py) • [`src/data_pipeline/README.md`](../src/data_pipeline/README.md)
   - Kiểm thử: [`tests/test_repositories.py`](../tests/test_repositories.py) • [`tests/test_xai_evolution.py`](../tests/test_xai_evolution.py)
   - Tài liệu: [`docs/reports/AUDIT_LAYER2_TO_4_PIPELINE_261128_1037.md`](./reports/AUDIT_LAYER2_TO_4_PIPELINE_261128_1037.md)

</details>

<details>
<summary>📄 <code>src/data_pipeline/dataset.py</code> — Bộ Sinh Cửa Sổ Trượt Đa Trạm (<code>make_sliding_windows</code>)</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Chuyển bảng chuỗi thời gian đã chuẩn hóa thành cặp mảng 3D/2D `(X, y)` nạp vào `TensorDataset` / `DataLoader` cho mọi mô hình.
2. **Logic cốt lõi / Công thức chỉ số:** Với mỗi trạm độc lập có chiều dài $T_s$, tại mỗi vị trí bắt đầu $t \in \{0, \text{stride}, 2\cdot\text{stride}, \dots, T_s - L - H\}$:
   $$X_t = \mathbf{S}_{t : t+L, \text{features}} \in \mathbb{R}^{L \times D}, \qquad y_t = \mathbf{S}_{t+L : t+L+H, \text{pm2.5}} \in \mathbb{R}^{H}$$
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** `df: pd.DataFrame`, `feature_cols: List[str]` $\rightarrow$ `(X: np.ndarray [N, 96, D] float32, y: np.ndarray [N, H] float32)`.
4. **Tham số cấu hình liên kết:** `data.lookback` (`96`), `data.horizon` (`24/48/96/192`), `data.train_stride` (`4`), `data.eval_stride` (`1`).
5. **Lý do thiết kế kỹ thuật:** Nhóm theo từng `station` (`df.groupby("station")`) và sắp xếp lại theo `datetime` trước khi cắt cửa sổ giúp ngăn chặn tuyệt đối lỗi nối đuôi chuỗi cuối năm của trạm A vào đầu chuỗi của trạm B.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/data_pipeline/dataset.py`](../src/data_pipeline/dataset.py)
   - Liên kết tiêu thụ: [`training_loop.py`](../training_loop.py) • [`fine_tune.py`](../fine_tune.py)

</details>

</details>

<details>
<summary><b>🧠 Tầng 3 — Hệ Kiến trúc Mô hình Deep Learning (<code>src/models/</code>)</b></summary>

<details>
<summary>📄 <code>src/models/lstm.py</code> — Kiến trúc <code>LSTMModel</code> Baseline Đa tầng</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Mô hình hồi quy chuỗi tuần tự cơ sở (RNN Baseline của `WP02`), dùng để đối chứng giới hạn suy giảm trí nhớ dài hạn với Transformer ở `RQ1`.
2. **Logic cốt lõi / Công thức toán học:** Đưa chuỗi $X \in \mathbb{R}^{B \times L \times D}$ qua mạng Stacked LSTM $M$ tầng để cập nhật trạng thái ẩn $h_t, c_t$; trích xuất vector trạng thái bước cuối cùng $h_L \in \mathbb{R}^{B \times d_h}$, qua `Dropout` và tầng chiếu tuyến tính `linear_projection` để dự báo đồng thời $H$ bước tương lai:
   $$\hat{Y} = \text{Reshape}_{[B, H, 1]}(W_{\text{proj}} \cdot \text{Dropout}(h_L) + b_{\text{proj}})$$
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** Kế thừa `BaseTimeSeriesModel`: `x: torch.Tensor [B, 96, D]` $\rightarrow$ `torch.Tensor [B, H, 1]`.
4. **Tham số cấu hình liên kết:** `models.lstm.hidden_size: 128`, `models.lstm.num_layers: 2`, `models.lstm.dropout: 0.35`, `models.lstm.lr: 3.0e-4`.
5. **Lý do thiết kế kỹ thuật:** Khởi tạo trực giao (`orthogonal_`) cho trọng số ẩn-ẩn `weight_hh` và Xavier cho `weight_ih`, đồng thời đặt bias cổng quên (*forget gate*) bằng `1.0` giúp ổn định gradient qua chuỗi dài 96 giờ và tương thích xuất ONNX `opset=17`.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/models/lstm.py`](../src/models/lstm.py)
   - Kiểm thử: [`tests/test_wp03_sota_fixes.py`](../tests/test_wp03_sota_fixes.py) (`test_all_models_shape_and_gradients`, `test_onnx_opset17_export_and_parity`)

</details>

<details>
<summary>📄 <code>src/models/dlinear.py</code> — Kiến trúc <code>DLinearModel</code> Phân tách Trend – Seasonal</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Mô hình tuyến tính phân rã chuỗi thời gian theo Zeng et al. (AAAI 2023) — giữ ngôi **Champion MSE toàn cục** ở cả 4 chân trời dự báo trên bản chốt `v3` với chi phí tham số siêu nhẹ (`4.7k–37.3k`).
2. **Logic cốt lõi / Công thức toán học:**
   - `MovingAverageBlock` (kernel lẻ $k=25$, đệm lặp biên đầu-cuối để giữ nguyên chiều dài $L$) tách xu hướng trơn $X_t = \text{AvgPool1d}(\text{Pad}(X))$ và phần dư dao động $X_s = X - X_t$.
   - Hai ánh xạ tuyến tính độc lập dọc trục thời gian $L \rightarrow H$ sau đó chiếu tổng hợp từ $D$ kênh về nồng độ $\text{PM}_{2.5}$ (`projection_pm25` khi $D>1$):
     $$H_s = W_s X_s^{\top}, \quad H_t = W_t X_t^{\top}, \quad \hat{Y} = W_{\text{pm25}}(H_s + H_t)^{\top}$$
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** `x: torch.Tensor [B, 96, D]` $\rightarrow$ `torch.Tensor [B, H, 1]`.
4. **Tham số cấu hình liên kết:** `models.dlinear.kernel_size: 25`, `models.dlinear.lr: 1.0e-3`, `pretrain.dlinear_lr: 1.0e-3`.
5. **Lý do thiết kế kỹ thuật:** Khởi tạo trọng số đồng đều $1/L$ giúp mô hình xuất phát ngay tại điểm cân bằng trung bình trượt thay vì nhiễu ngẫu nhiên, chống overfit cực tốt trước 16 kênh one-hot hướng gió thưa.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/models/dlinear.py`](../src/models/dlinear.py)
   - Kiểm thử: [`tests/test_wp03_sota_fixes.py`](../tests/test_wp03_sota_fixes.py)
   - Tài liệu: [`docs/thesis/DEFENSE_NOTES_261202.md`](./thesis/DEFENSE_NOTES_261202.md)

</details>

<details>
<summary>📄 <code>src/models/informer.py</code> — Kiến trúc <code>InformerModel</code> Cải tiến (<code>ProbSparse</code> & <code>FullAttention</code>)</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Kiến trúc Transformer phức hợp của `WP03` (Zhou et al., AAAI 2021), đóng vai trò trung tâm trong **Ablation 3** (đối chứng `ProbSparse` $O(L \log L)$ với `FullAttention` $O(L^2)$) và đạt MSE thấp nhất toàn hệ thống tại `H=192` sau Fine-tuning `gradual_unfreeze`.
2. **Logic cốt lõi / Công thức toán học:**
   - **Đo độ thưa truy vấn chuẩn Eq. (4):** Đánh giá độ lệch giữa cực đại và trung bình mẫu khóa $U = c \ln L_K$:
     $$\bar{M}(q_i, K) = \max_{j}\left(\frac{q_i k_j^{\top}}{\sqrt{d}}\right) - \frac{1}{U}\sum_{j=1}^{U}\frac{q_i k_j^{\top}}{\sqrt{d}}$$
   - Chỉ chọn Top-$u$ ($u = c \ln L_Q$) truy vấn có $\bar{M}$ cao nhất để tính Softmax Attention; các vị trí còn lại gán trung bình ngữ cảnh $\bar{V}$.
   - **Generative Decoder chống xuất đường phẳng:** Ghép `label_len = 48` bước cuối của chuỗi lịch sử với vector nhúng truy vấn chân trời học được (`horizon_queries`), áp dụng Pre-LayerNorm và mặt nạ nhân quả dạng float (`-1e9`), kết thúc bằng đầu chiếu MLP 2 tầng (`self.projection` dùng `GELU`).
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** `x: torch.Tensor [B, 96, D]` $\rightarrow$ `torch.Tensor [B, H, 1]`.
4. **Tham số cấu hình liên kết:** `models.informer.{d_model: 128, n_heads: 4, e_layers: 2, d_layers: 1, d_ff: 256, factor: 5, label_len: 48, attention_type: "probsparse", deterministic_eval: true}` và `models.informer_full.{attention_type: "full"}`.
5. **Lý do thiết kế kỹ thuật:** Khi chuyển sang `eval()`, `ProbSparseAttention` tự động khóa sang chế độ chọn mẫu tất định (không gọi `torch.randint`), triệt tiêu hoàn toàn dao động ngẫu nhiên giữa các lần suy luận và cho phép xuất sang ONNX `opset=17` với độ trôi `0.00%`.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/models/informer.py`](../src/models/informer.py)
   - Kiểm thử: [`tests/test_wp03_sota_fixes.py`](../tests/test_wp03_sota_fixes.py) (`test_informer_probsparse_vs_full_and_deterministic_eval`, `test_informer_attention_projections_frozen_during_finetune`) • [`tests/test_inference_parity.py`](../tests/test_inference_parity.py)

</details>

<details>
<summary>📄 <code>src/models/patchtst.py</code> — Kiến trúc <code>PatchTST</code> + <code>ExogenousPatchFusion</code></summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Kiến trúc SOTA dựa trên chia đoạn (*Patching*) theo Nie et al. (ICLR 2023) — dẫn đầu toàn hệ thống về **MAE** và **tỷ lệ bắt đỉnh ô nhiễm (`Peak Capture = 72.76%` @ `H=24`)**, đồng thời vô địch tuyệt đối trên bài toán đơn biến.
2. **Logic cốt lõi / Công thức toán học:**
   - Chia mỗi kênh thành $N_p = \lfloor\frac{L - P}{S}\rfloor + 2$ đoạn con (với `patch_len` $P=12$, `stride` $S=6$, đệm lặp cuối chuỗi).
   - Chiếu từng patch sang không gian ẩn $d_{\text{model}} = 128$, đưa qua 3 tầng `FlashTransformerEncoderLayer` (`Pre-LN` + `F.scaled_dot_product_attention`) theo cơ chế *Channel-Independence*.
   - **Cải tiến `ExogenousPatchFusion`:** Kết hợp biểu diễn patch của kênh mục tiêu `pm2.5` với ngữ cảnh ngoại sinh tổng hợp từ 30 kênh khí tượng/chu kỳ qua cổng trộn có học (`exo_fusion`), nối với đầu dự báo đa tầng.
   - Hỗ trợ `RevIN` chọn lọc (`num_continuous_features = 11` kênh vật lý liên tục, chặn dưới $\sigma \ge \text{min\_std} = 0.1$ để kênh `rain` thưa không gây nổ số).
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** `x: torch.Tensor [B, 96, D]` $\rightarrow$ `torch.Tensor [B, H, 1]`.
4. **Tham số cấu hình liên kết:** `models.patchtst.{patch_len: 12, stride: 6, d_model: 128, n_heads: 4, e_layers: 3, d_ff: 256, dropout: 0.30, use_revin: false}`.
5. **Lý do thiết kế kỹ thuật:** Thực nghiệm A/B chỉ ra tắt `RevIN` trên dữ liệu đã chuẩn hóa toàn cục giúp giảm `11.6%` MSE tại `H=24` và `23.2%` MSE tại `H=192` vì giữ được thông tin độ lớn tuyệt đối của các đợt mù mùa đông.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/models/patchtst.py`](../src/models/patchtst.py)
   - Kiểm thử: [`tests/test_wp03_sota_fixes.py`](../tests/test_wp03_sota_fixes.py) (`test_patchtst_selective_revin_handles_constant_channels`)

</details>

</details>

<details>
<summary><b>⚙️ Tầng 4 — Điều phối Huấn luyện Đa Seed, Fine-Tuning Cách B & Ablation (<code>training_loop.py</code>, <code>fine_tune.py</code>, <code>src/training/</code>, <code>run_ablation.py</code>, <code>train_baseline.py</code>)</b></summary>

<details>
<summary>📄 <code>training_loop.py</code> — Pipeline Pre-training Toàn cục 12 Trạm & Hàm Mất mát <code>PeakShapeLoss</code></summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Trái tim huấn luyện của `WP03` (`T0301`): nạp 4 phân vùng WP01, khóa tái lập 3 seeds `[42, 1024, 2026]`, huấn luyện toàn cục 12 trạm với AMP + Step-wise Warmup Cosine LR + Decoupled AdamW, và xuất checkpoint kèm hợp đồng `ExperimentMetricsContract`.
2. **Logic cốt lõi / Công thức toán học:**
   - **Hàm mất mát `PeakShapeLoss`:** Bảo toàn đồng thời biên độ đỉnh mù ($\tau_z = 0.84 \approx 150\ \mu\text{g/m}^3$) và đạo hàm bậc 1 theo thời gian:
     $$w(y) = \min\Big(w_{\max},\ 1 + \alpha \cdot \text{ReLU}(y - \tau_z)\Big)$$
     $$\mathcal{L}_{\text{PeakShape}}(\hat{Y}, Y) = \frac{1}{BH}\sum w(Y)(\hat{Y} - Y)^2 + \lambda_{\text{diff}} \cdot \frac{1}{B(H-1)}\sum \big((\hat{Y}_{t+1}-\hat{Y}_t) - (Y_{t+1}-Y_t)\big)^2$$
   - **Tiêu chí chọn checkpoint cân bằng mùa (`balanced_dev`):** Chuẩn hóa sai số theo phương sai từng tập để không thiên lệch giữa mùa Đông (`train_dev`) và mùa Hè (`dev`):
     $$S_{\text{balanced}} = 0.5 \cdot \frac{\text{MSE}_{\text{train\_dev}}}{\text{Var}(Y_{\text{train\_dev}})} + 0.5 \cdot \frac{\text{MSE}_{\text{dev}}}{\text{Var}(Y_{\text{dev}})}$$
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:**
   - **Đầu vào:** 4 tệp CSV tại `data/preprocess/` + `configs/default.yaml`.
   - **Đầu ra:** Checkpoint `{model}_{mode}_H{horizon}_seed{seed}_pretrained.pt`, bản tốt nhất `{model}_{mode}_H{horizon}_pretrained.pt`, scaler `scaler_12stations_{mode}.joblib`, bảng `global_pretrain_runs_*.csv`, `global_pretrain_summary_*.csv` và `global_pretrain_contracts_*.json`.
4. **Tham số cấu hình liên kết:** `pretrain.{models, seeds, batch_size, epochs, patience, lr, dlinear_lr, weight_decay, peak_threshold_z, peak_alpha, diff_weight, peak_max_weight, val_selection_mode, limit_train_batches, limit_val_batches}`.
5. **Lý do thiết kế kỹ thuật:** `set_seed()` khóa đồng bộ `random`, `numpy`, `torch`, `cudnn.deterministic = True` và gắn `torch.Generator().manual_seed(seed)` vào `DataLoader`; đồng thời đặt `num_workers = 0` trên `TensorDataset` nằm sẵn trong RAM để tránh nhân bản bộ nhớ qua `fork()` ở `H=192`.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`training_loop.py`](../training_loop.py)
   - Kiểm thử: [`tests/test_wp03_sota_fixes.py`](../tests/test_wp03_sota_fixes.py) (`test_peak_shape_loss_and_balanced_selection`, `test_revin_wrapper_restores_mean_and_preserves_exogenous`)

</details>

<details>
<summary>📄 <code>src/training/finetune_strategies.py</code> & <code>fine_tune.py</code> — 4 Chiến lược Tinh chỉnh Riêng Từng Trạm (<code>T0304</code> Cách B)</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Thích nghi mô hình toàn cục 12 trạm xuống phân phối vi khí hậu cục bộ của từng trạm đơn lẻ (`RQ2`), chống hiện tượng *Catastrophic Forgetting* trên tập dữ liệu trạm nhỏ.
2. **Logic cốt lõi / Công thức toán học (4 Chiến lược trong `FineTuneStrategyConfigurator`):**
   1. `head_only`: Đóng băng toàn bộ encoder/attention sâu, chỉ mở khóa tầng chiếu đầu ra cuối cùng (ví dụ `projection.0`, `projection.3`, `horizon_queries` cho Informer — tuyệt đối không chạm `query/key/value_projection`).
   2. `discriminative_lr`: Mở khóa toàn mạng nhưng áp tốc độ học phân tầng $\eta_{\text{backbone}} = \gamma \cdot \eta_{\text{head}}$ ($\gamma = 0.05$).
   3. `gradual_unfreeze`: Giai đoạn 1 (`stage1_epochs = 4`) chỉ học Head; Giai đoạn 2 mở khóa thêm `unfreeze_top_layers = 1` tầng Encoder trên cùng.
   4. `lora_l2sp`: Chèn adapter bậc thấp `LoRALinear` ($W' = W_0 + \frac{\alpha}{r} B A$ với $B=0$ lúc khởi tạo để bảo toàn 100% đầu ra ban đầu) kết hợp điều chuẩn **L2-SP** neo quanh trọng số gốc $\theta_0$:
      $$\Omega_{\text{L2-SP}}(\theta) = \frac{\alpha_{\text{L2SP}}}{2}\sum_{p \in \mathcal{P}_{\text{pre}}} \|\theta_p - \theta_{0,p}\|_2^2$$
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** Checkpoint toàn cục `*_pretrained.pt` + dữ liệu trạm $s$ $\rightarrow$ `{model}_{source}_{mode}_H{H}_seed{seed}_finetuned.pt` (với LoRA đã được `merge_and_unload()` về lại `state_dict` chuẩn `strict=True` nên không làm thay đổi kiến trúc khi xuất ONNX!) cùng bảng đối chứng `before_vs_after_by_station_*.csv` và `before_vs_after_by_model_*.csv`.
4. **Tham số cấu hình liên kết:** `finetune.{strategy, benchmark_strategies, strategies, epochs, stage1_epochs, lr, backbone_lr_ratio, l2sp_alpha, lora_rank, val_selection_mode}`.
5. **Lý do thiết kế kỹ thuật:** Việc gộp trọng số LoRA (`W_0 + scale * B @ A`) ngay trước khi lưu checkpoint giúp tầng XAI (`WP04`) và tầng ONNX Serving (`WP05`) nạp trực tiếp trọng số tinh chỉnh bằng `strict=True` mà không cần biết mô hình từng được huấn luyện bằng LoRA.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/training/finetune_strategies.py`](../src/training/finetune_strategies.py) • [`fine_tune.py`](../fine_tune.py)
   - Kiểm thử: [`tests/test_finetune_strategies.py`](../tests/test_finetune_strategies.py) • [`tests/test_wp03_sota_fixes.py`](../tests/test_wp03_sota_fixes.py)
   - Tài liệu: [`docs/reports/T0304_T0602_261202_1745.md`](./reports/T0304_T0602_261202_1745.md)

</details>

<details>
<summary>📄 <code>run_ablation.py</code> & <code>train_baseline.py</code> — Điều phối Ma trận Đối chứng Ablation & Baseline WP02</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** `train_baseline.py` cung cấp `BaselineTrainer` chuẩn OOP của `WP02`; `run_ablation.py` điều phối tự động 3 nghiên cứu cắt bỏ (`Ablation 1`: Multivariate `D=31` vs Univariate `D=1`; `Ablation 2`: Đa chân trời $H \in \{24, 48, 96, 192\}$; `Ablation 3`: `Informer` ProbSparse vs `Informer_Full` $O(L^2)$) và tổng hợp báo cáo Markdown.
2. **Logic cốt lõi:** Kiểm tra kết quả đã có (`skip_existing=True`), tự động gọi `TrainingPipeline` cho các tổ hợp còn thiếu, tính phần trăm cải thiện sai số ($\Delta\% = \frac{\text{MSE}_{\text{base}} - \text{MSE}_{\text{target}}}{\text{MSE}_{\text{base}}} \times 100\%$), tỷ số tăng tốc (`speedup_ratio`) và gom toàn bộ hợp đồng JSON vào `ablation_contracts.json`.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** `--config configs/default.yaml` $\rightarrow$ `outputs/ablation/ablation{1,2,3}_*.csv`, `ablation_contracts.json` và `ablation_report_summary.md`.
4. **Tham số cấu hình liên kết:** `ablation.{ablations, all_horizons, ab3_horizons, skip_existing, with_finetune, with_wp02_baseline}`, `wp02_baseline.*`.
5. **Lý do thiết kế kỹ thuật:** `run_ablation.py` tái sử dụng kết quả Pre-train `H=24` giữa Ablation 1 và Ablation 2, tiết kiệm hàng giờ GPU trên Kaggle/Colab.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`run_ablation.py`](../run_ablation.py) • [`train_baseline.py`](../train_baseline.py)
   - Tài liệu: [`docs/bug-fixes/261128_1657_ablation-lookback-fix.md`](./bug-fixes/261128_1657_ablation-lookback-fix.md)

</details>

</details>

<details>
<summary><b>🔍 Tầng 5 — Đánh giá Quỹ đạo & Giải thích Mô hình XAI Glass-Box (<code>src/evaluation/</code>, <code>src/xai/</code>)</b></summary>

<details>
<summary>📄 <code>src/xai/shap_explainer.py</code> & <code>src/xai/ig_explainer.py</code> — Giải thích Toàn cục SHAP & Cục bộ Integrated Gradients</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Hiện thực hóa `WP04` (`T0401`, `T0402`): mở hộp đen các kiến trúc SOTA để định lượng đóng góp toàn cục của từng biến khí tượng (`SHAPExplainer`) và giải phẫu từng giờ trong cửa sổ 96h dẫn tới bùng phát đỉnh bụi mịn $\text{PM}_{2.5} > 150\ \mu\text{g/m}^3$ (`IGExplainer`).
2. **Logic cốt lõi / Công thức toán học:**
   - **Integrated Gradients (Sundararajan et al., 2017):** Tích phân đạo hàm dọc đường thẳng nối từ trạng thái nền không khí sạch $x'$ đến cửa sổ thực tế $x \in \mathbb{R}^{96 \times 31}$ qua $M$ bước Riemann (`Captum`):
     $$\text{IG}_{t,d}(x) = (x_{t,d} - x'_{t,d}) \times \int_{\alpha=0}^{1} \frac{\partial F\big(x' + \alpha(x - x')\big)}{\partial x_{t,d}}\, d\alpha$$
   - Kiểm chứng bảo toàn tiên đề đầy đủ (*Completeness Axiom*): $\left|\sum_{t,d}\text{IG}_{t,d}(x) - (F(x) - F(x'))\right| = \delta_{\text{Riemann}}$ (đạt `2.51e-06` trên bản chốt `v3`).
   - **SHAP (`GradientExplainer` / `KernelExplainer`):** Tính giá trị Shapley kỳ vọng trên tập nền trích xuất từ `train` và tập đánh giá từ `test`, xuất biểu đồ Beeswarm, Temporal Profile và Domain Groups.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** Checkpoint qua `ArtifactResolver` + tensor cửa sổ chuẩn hóa `[N, 96, 31]` $\rightarrow$ Ma trận attribution `[N, 96, 31]`, tệp JSON cho Dashboard (`shap_global_importance.json`, `ig_smog_spikes_attribution.json`) và bộ biểu đồ PNG độ phân giải cao.
4. **Tham số cấu hình liên kết:** `xai.{background_split, eval_split, background_samples, eval_samples, nsamples, seed, device}`.
5. **Lý do thiết kế kỹ thuật:** Lớp bọc `_HorizonModel` rút gọn đầu ra `[B, H, 1]` về scalar mục tiêu tại bước dự báo cần giải thích mà vẫn giữ nguyên đồ thị đạo hàm autograd cho Captum và SHAP.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/xai/shap_explainer.py`](../src/xai/shap_explainer.py) • [`src/xai/ig_explainer.py`](../src/xai/ig_explainer.py)
   - Kiểm thử: [`tests/test_xai_mlops.py`](../tests/test_xai_mlops.py) • [`tests/test_inference_parity.py`](../tests/test_inference_parity.py)

</details>

<details>
<summary>📄 <code>src/xai/error_analysis.py</code>, <code>src/xai/evolution_tracker.py</code> & <code>src/evaluation/trajectory_and_confusion.py</code> — Gộp 14 Biến Vật Lý, Tiến hóa <code>v1→v3</code> & Ma trận Nhầm lẫn AQI</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Cung cấp phân tích khoa học chiều sâu cho luận văn và Tab `XAI Lab`: gộp 31 kênh mã hóa về 14 đại lượng vật lý có dấu chiều tác động (`LogicalFeatureMapper`), đối chiếu lịch sử tiến hóa 3 thế hệ mô hình (`v1 -> v2 -> v3`), vẽ quỹ đạo `6h/12h/24h` và đánh giá Ma trận nhầm lẫn cảnh báo sớm AQI 4 mức / Heavy Smog $\ge 150\ \mu\text{g/m}^3$.
2. **Logic cốt lõi:**
   - `LogicalFeatureMapper` cộng gộp độ lớn $|\text{attr}|$ của 16 cột `wd_*` về biến `WD`, `hour_sin/cos` về `HOUR`, `month_sin/cos` về `MONTH`, và xác định nhãn chiều vật lý (` thuận` / ` nghịch` / ` chu kỳ`) qua hệ số tương quan có dấu.
   - `CleanDatasetBuilder.is_partially_scaled_dataframe` tự động phát hiện và phục hồi bảng gốc chưa scale từ `data/raw/` nếu CSV trung gian bị pha trộn thang đo.
   - `ConfusionMatrixEvaluator` phân ngưỡng nồng độ thực tế & dự báo ($\mu\text{g/m}^3$) thành nhị phân Smog ($\ge 150$) và 4 dải AQI (`[0, 75)`, `[75, 150)`, `[150, 250)`, `[250, \infty)`), tính `Precision`, `Recall`, `F1`, `Critical Success Index (CSI)`.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** 4 `ModelBundle` từ `ArtifactResolver` $\rightarrow$ `SharedEvaluationBundle`, bảng tổng hợp tiến hóa 3 thế hệ và 18 biểu đồ chuẩn xuất bản trong `docs/figures/xai_analysis/`.
4. **Tham số cấu hình liên kết:** `configs/default.yaml` (`paths.*`, `data.*`).
5. **Lý do thiết kế kỹ thuật:** Dùng chung một `SharedEvaluationBundle` duy nhất cho cả 4 kiến trúc bảo đảm mọi sự khác biệt trên biểu đồ quỹ đạo và ma trận nhầm lẫn đến 100% từ năng lực mô hình chứ không do lệch mẫu lấy ngẫu nhiên.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/xai/error_analysis.py`](../src/xai/error_analysis.py) • [`src/xai/evolution_tracker.py`](../src/xai/evolution_tracker.py) • [`src/evaluation/trajectory_and_confusion.py`](../src/evaluation/trajectory_and_confusion.py)
   - Kiểm thử: [`tests/test_xai_evolution.py`](../tests/test_xai_evolution.py) • [`tests/test_trajectory_and_confusion.py`](../tests/test_trajectory_and_confusion.py)
   - Tài liệu: [`notebooks/02_xai_analysis.ipynb`](../notebooks/02_xai_analysis.ipynb) • [`docs/figures/xai_analysis/README.md`](./figures/xai_analysis/README.md)

</details>

</details>

<details>
<summary><b>☁️ Tầng 6 — Hạ tầng MLOps: DagsHub, DVC S3, MLflow Registry & Backup/Recovery (<code>src/mlops/</code>, <code>src/utils/exp_backup.py</code>, <code>scripts/restore_backup.py</code>, <code>scripts/sync_dagshub.py</code>)</b></summary>

<details>
<summary>📄 <code>src/mlops/config.py</code>, <code>tracker.py</code> & <code>dvc_setup.py</code> — Kết nối DagsHub, Phân vùng Scope & Fallback SQLite Cục bộ</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Nền móng cấu hình và kết nối của phân hệ `WP06`: quản lý chứng thực DagsHub, tách biệt không gian thực nghiệm cá nhân (`personal`) với không gian chính thức của nhóm (`official`), cấu hình DVC S3 remote và điều phối MLflow Tracking có khả năng chịu lỗi mất mạng.
2. **Logic cốt lõi:**
   - `MLOpsConfig`: Tự động hợp nhất cấu hình từ `configs/default.yaml::mlops`, biến môi trường (`.env`) và `Kaggle Secrets` (tuyệt đối không in giá trị token ra log). Khi `experiment_scope == "personal"`, tự động gắn tiền tố chủ sở hữu vào tên Experiment và chặn quyền ghi đè alias `@champion` toàn cục.
   - `DagsHubMLflowTracker`: Ưu tiên kết nối URI từ xa `https://dagshub.com/<owner>/<repo>.mlflow`; nếu thiếu token hoặc mạng gián đoạn và `offline_fallback=True`, tự động chuyển mượt về `sqlite:///mlruns/mlflow.db` mà không làm sập tiến trình huấn luyện.
   - `DagsHubDVCConfigurator`: Sinh chuỗi lệnh thiết lập DVC S3 remote với cơ chế che mặt nạ secret (`_mask_command`).
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** `configs/default.yaml` + Env/Secrets $\rightarrow$ `MLOpsConfig` (Pydantic v2), phiên `MlflowClient` đã xác thực và cấu hình `.dvc/config`.
4. **Tham số cấu hình liên kết:** `mlops.{dagshub_owner, dagshub_repo, experiment_scope, dvc_remote_name, dvc_protocol, offline_fallback, local_tracking_uri, experiments, registry}`.
5. **Lý do thiết kế kỹ thuật:** Ngăn xung đột khi 5 thành viên cùng chạy huấn luyện trên Kaggle/Colab đẩy log về một kho DagsHub chung.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/mlops/config.py`](../src/mlops/config.py) • [`src/mlops/tracker.py`](../src/mlops/tracker.py) • [`src/mlops/dvc_setup.py`](../src/mlops/dvc_setup.py)
   - Kiểm thử: [`tests/test_mlops.py`](../tests/test_mlops.py) • [`tests/test_mlops_owner_scope.py`](../tests/test_mlops_owner_scope.py)

</details>

<details>
<summary>📄 <code>src/mlops/artifact_resolver.py</code>, <code>promoter.py</code>, <code>sync_experiments.py</code> & <code>dagshub_sync.py</code> — Phân giải Bundle, Thăng hạng Champion & Đồng bộ 1 Lệnh</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Chu trình khép kín sau huấn luyện: `ExperimentSyncer` đẩy toàn bộ đường cong epoch, bảng Ablation và XAI lên MLflow (chống trùng lặp bằng mã băm `fingerprint`); `ChampionPromoter` kiểm định và gán nhãn `@champion` cho mô hình tốt nhất mỗi Horizon; `ArtifactResolver` nạp đồng bộ cặp `(Checkpoint + Scaler)` cho XAI và Serving; `DagsHubPipelinePublisher` (`scripts/sync_dagshub.py`) gói gọn toàn bộ vào 1 lệnh CLI.
2. **Logic cốt lõi:**
   - **Cổng thăng hạng `ChampionPromoter`:** Chỉ thăng hạng ứng viên mới nếu MSE nghiêm ngặt thấp hơn đương kim vô địch (`new_mse < current_champion_mse`) và đang chạy trong `experiment_scope == "official"`.
   - **Phân giải 3 tầng `ArtifactResolver`:** Tìm trên ổ đĩa cục bộ $\rightarrow$ tự động gọi `dvc pull` nếu thiếu $\rightarrow$ kéo từ MLflow Model Registry, sau đó kiểm định chiều đặc trưng của `StandardScaler` khớp chính xác với `in_features` của checkpoint trước khi trả về `ModelBundle`.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** `(model_name, mode, horizon, station_id)` $\rightarrow$ `ModelBundle(model, scaler, feature_cols, metadata)` và tệp `outputs/reports/mlops_sync_summary.json`.
4. **Tham số cấu hình liên kết:** `paths.scaler_template`, `paths.global_ckpt_dir`, `mlops.registry.*`.
5. **Lý do thiết kế kỹ thuật:** Ghép cứng `Checkpoint` với đúng `Scaler` trong `ModelBundle` loại bỏ triệt để lỗi nạp nhầm scaler đa biến (`D=31`) cho mô hình đơn biến (`D=1`).
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/mlops/artifact_resolver.py`](../src/mlops/artifact_resolver.py) • [`src/mlops/promoter.py`](../src/mlops/promoter.py) • [`src/mlops/sync_experiments.py`](../src/mlops/sync_experiments.py) • [`src/mlops/dagshub_sync.py`](../src/mlops/dagshub_sync.py) • [`scripts/sync_dagshub.py`](../scripts/sync_dagshub.py)
   - Kiểm thử: [`tests/test_mlops.py`](../tests/test_mlops.py) • [`tests/test_xai_mlops.py`](../tests/test_xai_mlops.py)
   - Tài liệu: [`dvc.yaml`](../dvc.yaml) • [`docs/guides/DOWNLOAD_CHECKPOINTS_V3.md`](./guides/DOWNLOAD_CHECKPOINTS_V3.md)

</details>

<details>
<summary>📄 <code>src/utils/exp_backup.py</code> & <code>scripts/restore_backup.py</code> — Sao lưu Thực nghiệm Cloud & Khôi phục Log MLflow</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Bảo hiểm dữ liệu cho các phiên huấn luyện kéo dài nhiều giờ trên Kaggle/Colab: xuất `mlflow_runs_export.csv` khớp 100% cấu trúc trang tính `Raw_MLflow_Logs`, đóng gói nén `.zip` và khôi phục an toàn trên máy cục bộ.
2. **Logic cốt lõi:**
   - `MLflowLogExporter`: Tự động chuẩn hóa `MLFLOW_TRACKING_URI` (`file:///`, `sqlite:///`) và dò qua danh sách thư mục dự phòng, đọc được cả cấu trúc file-store (`meta.yaml`) lẫn cơ sở dữ liệu SQLite `mlflow.db`.
   - `BackupInspector` & `BackupExtractor` (`restore_backup.py`): Kiểm định CRC gói ZIP, chống lỗ hổng *Zip Slip* khi giải nén, và tự động tái tạo đủ các dòng run từ `outputs/reports/*.csv` & `outputs/logs/*.csv` ngay cả khi thư mục `mlruns/` trong gói nén bị trống.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** `mlruns/` + `outputs/` $\leftrightarrow$ `dl_pm25_bj_backup_[YYMMDD]_[HHMM].zip` và `outputs/mlflow_runs_export.csv` (`Start Time`, `Duration`, `Run ID`, `Name`, `Source Name`, `Status`, `params.*`, `metrics.*`, `tags.*`).
4. **Tham số cấu hình liên kết:** Biến môi trường `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `GDRIVE_BACKUP_FOLDER_ID`.
5. **Lý do thiết kế kỹ thuật:** `src/utils/__init__.py` dùng nạp trễ PEP 562 (`__getattr__`) để chạy `python -m src.utils.exp_backup` sạch hoàn toàn không phát sinh `RuntimeWarning`.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/utils/exp_backup.py`](../src/utils/exp_backup.py) • [`src/utils/__init__.py`](../src/utils/__init__.py) • [`scripts/restore_backup.py`](../scripts/restore_backup.py)
   - Kiểm thử: [`tests/test_restore_backup.py`](../tests/test_restore_backup.py) • [`tests/test_mlops.py`](../tests/test_mlops.py)
   - Tài liệu: [`docs/bug-fixes/261129_0701_exp-backup-zero-runs.md`](./bug-fixes/261129_0701_exp-backup-zero-runs.md)

</details>

</details>

<details>
<summary><b>🏭 Tầng 7 — Production Serving Backend: ONNX <code>Torch-Free</code> & Guardrails RAM/CPU (<code>scripts/prepare_observatory_assets.py</code>, <code>src/app/</code>)</b></summary>

<details>
<summary>📄 <code>scripts/prepare_observatory_assets.py</code> & <code>src/app/asset_registry.py</code> — Xuất 68 Mô hình ONNX <code>opset=17</code>, Drift Gate & Kiểm định SHA-256</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Cầu nối chuyển giao từ môi trường nghiên cứu PyTorch sang môi trường Production nhẹ: biên dịch danh mục 68 mô hình phục vụ sang ONNX `opset=17`, kiểm định độ lệch số học (*Parity & Drift Gate*), đóng gói `onnx_manifest.json` kèm mã băm SHA-256 và bộ 3 scaler thuần NumPy.
2. **Logic cốt lõi:**
   - `ObservatoryAssetBuilder`: Đánh giá 2 ứng viên adapter tất định (`FixedIndexProbSparse` vs `FullKeyEq4ProbSparse`) trên tập `dev.csv` cho 17 checkpoint Informer; nếu vượt ngưỡng sai số cho phép, tự động đánh dấu `servable = False` (trả mã `503` trung thực thay vì dự báo sai).
   - `AssetRegistry` & `LightweightStandardScaler`: Thay thế `sklearn.preprocessing.StandardScaler` lúc unpickle bằng bộ biến đổi z-score thuần NumPy (`_ScalerShimNumpyUnpickler`) và kiểm chứng SHA-256 có bộ đệm của mọi tệp `.onnx` trước khi cho phép suy luận.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** Checkpoints `.pt` + Scalers `.joblib` $\rightarrow$ `onnx_manifest.json`, 68 tệp `.onnx` và đối tượng `ScalerBundle` / `ManifestStatus`.
4. **Tham số cấu hình liên kết:** Biến môi trường `OBSERVATORY_ASSETS_DIR`, `OBSERVATORY_ENGINE`.
5. **Lý do thiết kế kỹ thuật:** Loại bỏ cả `torch` (~2 GB) lẫn `scikit-learn` khỏi tiến trình web runtime, giữ mức sử dụng RAM đỉnh của container thực tế chỉ ~`220–239 MiB` trên VPS.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`scripts/prepare_observatory_assets.py`](../scripts/prepare_observatory_assets.py) • [`src/app/asset_registry.py`](../src/app/asset_registry.py)
   - Kiểm thử: [`tests/test_inference_parity.py`](../tests/test_inference_parity.py) • [`tests/test_repositories.py`](../tests/test_repositories.py)

</details>

<details>
<summary>📄 <code>src/app/engine_base.py</code>, <code>engine_factory.py</code>, <code>onnx_engine.py</code> & <code>pytorch_engine.py</code> — Kiến trúc Suy luận Đa Cấp LRU Session Cache</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Tầng thực thi suy luận theo mẫu *Factory + Strategy*: Cấp 1 (`OnnxForecastEngine`) chạy hoàn toàn bằng `onnxruntime` với `0%` phụ thuộc PyTorch; Cấp 2 (`PyTorchForecastEngine`) đóng vai trò dự phòng nghiên cứu trên máy trạm có cài PyTorch.
2. **Logic cốt lõi:**
   - Quản lý bộ đệm phiên suy luận giới hạn kích thước (`OBSERVATORY_MAX_CACHED_SESSIONS`, cơ chế *evict-before-load* LRU) và khóa luồng nội bộ `intra_op_num_threads = 1` để ngăn bùng nổ bộ nhớ khi đổi qua lại giữa 68 mô hình.
   - Mọi đầu ra đều đi qua `_validate_and_inverse_transform`: kiểm tra hữu hạn (`np.isfinite`), đúng chiều chân trời `H`, giải chuẩn hóa về $\mu\text{g/m}^3$ và cắt ngưỡng vật lý không âm $\ge 0$.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** Tensor chuẩn hóa `np.ndarray [1, 96, D] float32` + khóa mô hình `(model_id, horizon, variant, station_id)` $\rightarrow$ `ForecastExecutionResult` (chuỗi dự báo $\mu\text{g/m}^3$, thời gian suy luận ms, biến thể thực tế đã phục vụ).
4. **Tham số cấu hình liên kết:** `OBSERVATORY_ENGINE` (`onnx` | `pytorch` | `auto`), `OBSERVATORY_MAX_CACHED_SESSIONS`.
5. **Lý do thiết kế kỹ thuật:** Kiểm thử AST tự động (`test_torch_free_import.py`) đảm bảo khi chạy `ENGINE=onnx`, mô-đun `torch` tuyệt đối không xuất hiện trong `sys.modules` và toàn bộ mã production không dùng lệnh `assert` trần.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/app/engine_base.py`](../src/app/engine_base.py) • [`src/app/engine_factory.py`](../src/app/engine_factory.py) • [`src/app/onnx_engine.py`](../src/app/onnx_engine.py) • [`src/app/pytorch_engine.py`](../src/app/pytorch_engine.py)
   - Kiểm thử: [`tests/test_torch_free_import.py`](../tests/test_torch_free_import.py) • [`tests/test_inference_parity.py`](../tests/test_inference_parity.py)

</details>

<details>
<summary>📄 <code>src/app/preprocessing_service.py</code>, <code>csv_validator.py</code> & <code>data_repository.py</code> — Cổng Sẵn sàng Nhân quả V2 & Kho Dữ liệu Khí quyển</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Bảo vệ tính trung thực khoa học cho cả dữ liệu tập Test có sẵn (`TelemetryRepository`, `SmogEpisodeCatalog`) lẫn tệp CSV bất kỳ do người dùng tải lên từ trình duyệt (`PRSAValidator` cho Mode A khám phá; `InferenceReadinessGate` & `CausalInferencePreprocessor` cho Mode B suy luận thật).
2. **Logic cốt lõi:**
   - Chuẩn hóa toàn bộ mốc thời gian về múi giờ chuẩn Bắc Kinh `Asia/Shanghai` (`UTC+08:00`), kiểm tra lưới giờ đều đặn (`1h`), phát hiện trùng mốc thời gian và đo khoảng trống liên tiếp tối đa (`compute_max_consecutive_gap`) nghiêm ngặt trong phạm vi $\le t_0$.
   - Tự động xử lý BOM UTF-8, CRLF, tên cột hoa/thường lẫn lộn; nếu thiếu biến khí tượng ngoài tầm cứu vãn nhân quả, tự động hạ cấp minh bạch về chế độ đơn biến (`D=1`) hoặc chặn với mã lỗi có cấu trúc nếu token hướng gió `wd` sai hợp đồng.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** Raw CSV bytes ($\le 5\ \text{MiB}$) + mốc gốc $t_0$ $\rightarrow$ `ValidationReport`, `PreparedInferenceWindow` (`tensor [1, 96, 31|1]`) hoặc `StationWindowBundle`.
4. **Tham số cấu hình liên kết:** Giới hạn dòng/cột/độ dài ô CSV trong `ObservatoryConfig`.
5. **Lý do thiết kế kỹ thuật:** Đảm bảo *Perturbation Invariance* — sửa đổi hay chèn `Inf`/`NaN` vào các dòng tương lai $> t_0$ trong file CSV người dùng tải lên không làm thay đổi dù chỉ 1 bit của báo cáo kiểm định hay tensor suy luận tại $t_0$.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/app/preprocessing_service.py`](../src/app/preprocessing_service.py) • [`src/app/csv_validator.py`](../src/app/csv_validator.py) • [`src/app/data_repository.py`](../src/app/data_repository.py)
   - Kiểm thử: [`tests/test_inference_readiness.py`](../tests/test_inference_readiness.py) • [`tests/test_app_csv_validator.py`](../tests/test_app_csv_validator.py) • [`tests/test_repositories.py`](../tests/test_repositories.py)

</details>

<details>
<summary>📄 <code>src/app/concurrency.py</code>, <code>config.py</code>, <code>schemas.py</code> & <code>api.py</code> — Cổng Điều độ <code>BoundedComputeGate</code> & 12 REST Endpoints FastAPI</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Cửa ngõ giao tiếp HTTP của hệ thống Observatory: `ComputeAdmissionMiddleware` kiểm soát tải ngay ở tầng Pure ASGI trước khi đọc body, còn `ObservatoryApiService` phục vụ 12 REST endpoints và mount bản build tĩnh của React SPA.
2. **Logic cốt lõi / Công thức vật lý gió:**
   - **`BoundedComputeGate`:** Giới hạn cứng `max_active = 1` worker thread tính toán đồng thời và hàng đợi `max_waiting = 4`; tự động đọc luồng upload theo từng chunk bên trong slot, hủy tác vụ hợp tác (`ComputeCancelledError`) ngay khi client ngắt kết nối hoặc quá hạn để trả mã `429` / `504` sạch sẽ.
   - **Chiếu vector dòng chảy gió khí tượng (`wind_to_uv` trong `config.py`):** Chuyển hướng gió thổi tới $\theta_{\text{source}}$ sang góc dòng chảy $\theta_{\text{flow}} = (\theta_{\text{source}} + 180^\circ) \bmod 360^\circ$ và vector $(u, v)$ cho trường hạt gió trên bản đồ Bắc Kinh.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** HTTP Requests $\rightarrow$ các phản hồi Pydantic v2 nghiêm ngặt (`HealthResponse` với 8 cờ `CapabilitiesSchema`, `StationInfoResponse`, `SmogEpisodesResponse`, chuỗi dự báo, ma trận XAI và `ApiErrorDetail`).
4. **Tham số cấu hình liên kết:** Cấu hình timeout hàng đợi, giới hạn upload `MAX_CSV_UPLOAD_BYTES` (`5 MiB`), dải phân mức bụi mịn nửa mở trong `ObservatoryConfig`.
5. **Lý do thiết kế kỹ thuật:** Hệ thống tự động thích ứng theo **3 Cấp Vận hành (Operational Tiers)** dựa trên tài nguyên được mount (`Tier 0`: Zero-mount vẫn lên `/api/health` sạch; `Tier 1`: Live Production ONNX nhẹ; `Tier 2`: Full Research kèm PyTorch).
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`src/app/api.py`](../src/app/api.py) • [`src/app/concurrency.py`](../src/app/concurrency.py) • [`src/app/config.py`](../src/app/config.py) • [`src/app/schemas.py`](../src/app/schemas.py) • [`src/app/__init__.py`](../src/app/__init__.py)
   - Kiểm thử: [`tests/test_api_endpoints.py`](../tests/test_api_endpoints.py) • [`tests/test_config_and_schemas.py`](../tests/test_config_and_schemas.py)

</details>

</details>

<details>
<summary><b>🌐 Tầng 8 — Giao diện Trực quan hóa Khí quyển React 19 + ECharts 5 (<code>web/src/</code>)</b></summary>

<details>
<summary>📄 <code>web/src/App.tsx</code>, <code>api/client.ts</code>, <code>types/observatory.ts</code> & <code>utils/</code> — Khung Ứng dụng SPA, Typed Client & Chuẩn Thời gian Bắc Kinh</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Giao diện người dùng hiện đại của **Beijing PM2.5 Atmospheric Observatory** (`https://pm25.joiboi.app`), kết nối bất đồng bộ với 12 REST endpoints của FastAPI.
2. **Logic cốt lõi:**
   - `observatoryApi` (`client.ts`): Đóng gói toàn bộ lời gọi REST, kiểm tra kích thước tệp `MAX_CSV_UPLOAD_BYTES` ngay tại trình duyệt trước khi gửi và ánh xạ lỗi HTTP sang `ObservatoryApiError` có mã lỗi rõ ràng.
   - `shanghaiTime.ts`: Xử lý toàn bộ phép cộng giờ, định dạng hiển thị và chuyển đổi `datetime-local` cố định theo múi giờ `Asia/Shanghai` (`+08:00`) bất kể máy tính người xem đang đặt ở múi giờ nào.
   - `html.ts`: Cung cấp `escapeHtml` chống XSS cho mọi tooltip tùy chỉnh của ECharts.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** JSON từ `/api/*` $\leftrightarrow$ hệ thống kiểu TypeScript nghiêm ngặt trong `types/observatory.ts` (`ObservatoryTabId`, `ModelId`, `ForecastHorizon`, `OperationalTier`, `Pm25SeverityBand`).
4. **Tham số cấu hình liên kết:** Cấu hình bundler Vite tại [`web/vite.config.ts`](../web/vite.config.ts) & [`web/tsconfig.json`](../web/tsconfig.json).
5. **Lý do thiết kế kỹ thuật:** Cố định múi giờ `+08:00` ở tầng tiện ích giúp chu kỳ ngày/đêm và giờ cao điểm giao thông Bắc Kinh luôn hiển thị chính xác tuyệt đối khi thuyết trình từ Việt Nam (`+07:00`) hay quốc tế.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`web/src/App.tsx`](../web/src/App.tsx) • [`web/src/api/client.ts`](../web/src/api/client.ts) • [`web/src/types/observatory.ts`](../web/src/types/observatory.ts) • [`web/src/utils/shanghaiTime.ts`](../web/src/utils/shanghaiTime.ts) • [`web/src/utils/html.ts`](../web/src/utils/html.ts)
   - Tài liệu: [`docs/reports/WEB_QUALITY_SEO_AUDIT_261125.md`](./reports/WEB_QUALITY_SEO_AUDIT_261125.md)

</details>

<details>
<summary>📄 <code>web/src/views/*</code> & <code>web/src/components/*</code> — 4 Không gian Tương tác Chuyên sâu (Map, XAI Lab, Model Arena, CSV Sandbox)</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Biến toàn bộ kết quả dự báo ONNX và giải thích XAI thành trải nghiệm trực quan tương tác thời gian thực qua 4 Tab nghiệp vụ và 6 Component chuyên biệt.
2. **Logic cốt lõi của 4 Views & Bộ Components:**
   - `MapForecastView.tsx` + `BeijingAtmosphereMap.tsx` + `beijingBasemap.ts`: Vẽ bản đồ nền vành đai Bắc Kinh, nội suy trường nồng độ $\text{PM}_{2.5}$ theo khoảng cách nghịch đảo (IDW), mô phỏng dòng chảy gió từ 12 trạm kèm thanh phát lại các đợt *Smog Episodes* lịch sử và biểu đồ nối mượt 96h quá khứ $\rightarrow$ $H$ giờ dự báo (`ForecastChart.tsx`, `KpiStrip.tsx`, `TopNav.tsx`).
   - `XaiLabView.tsx` + `XaiHeatmap.tsx` + `XaiWindRose.tsx`: Trực quan hóa bảng đối chứng `RQ3`, bản đồ nhiệt Integrated Gradients `[96h × đặc trưng]`, hoa gió ô nhiễm 16 hướng và bộ 18 biểu đồ phân tích 3 thế hệ.
   - `ModelArenaView.tsx`: Đấu trường so sánh trực tiếp `LSTM`, `DLinear`, `Informer`, `PatchTST` trên cả 4 chân trời $H \in \{24, 48, 96, 192\}$ và đối chứng Pre-train vs Fine-tune theo trạm.
   - `CsvSandboxView.tsx`: Môi trường thử nghiệm kéo-thả tệp CSV thực tế với báo cáo kiểm định nhân quả trực tiếp và suy luận đa mô hình tại mốc $t_0$ tùy chọn.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** Props có kiểu tĩnh (`MapForecastViewProps`, `XaiLabViewProps`, `ModelArenaViewProps`, `CsvSandboxViewProps`) $\rightarrow$ Canvas WebGL/SVG ECharts 5 mượt mà, đáp ứng chuẩn Core Web Vitals & SEO.
4. **Tham số cấu hình liên kết:** Đồng bộ bảng màu mức độ nghiêm trọng AQI và danh mục mô hình từ `/api/health` & `/api/stations`.
5. **Lý do thiết kế kỹ thuật:** Vẽ bản đồ sơ đồ hóa tọa độ chuẩn trong `beijingBasemap.ts` giúp trang web tải tức thì, không phụ thuộc tile server bên thứ ba hay API key bản đồ trả phí.
6. **Liên kết chéo hai chiều:**
   - Views: [`MapForecastView.tsx`](../web/src/views/MapForecastView.tsx) • [`XaiLabView.tsx`](../web/src/views/XaiLabView.tsx) • [`ModelArenaView.tsx`](../web/src/views/ModelArenaView.tsx) • [`CsvSandboxView.tsx`](../web/src/views/CsvSandboxView.tsx)
   - Components: [`BeijingAtmosphereMap.tsx`](../web/src/components/BeijingAtmosphereMap.tsx) • [`ForecastChart.tsx`](../web/src/components/ForecastChart.tsx) • [`XaiHeatmap.tsx`](../web/src/components/XaiHeatmap.tsx) • [`XaiWindRose.tsx`](../web/src/components/XaiWindRose.tsx) • [`KpiStrip.tsx`](../web/src/components/KpiStrip.tsx) • [`TopNav.tsx`](../web/src/components/TopNav.tsx) • [`beijingBasemap.ts`](../web/src/data/beijingBasemap.ts)

</details>

</details>

<details>
<summary><b>🐳 Tầng 9 — Container 3-Tier, Cloud GPU Notebooks & Cổng Nghiệm thu Production (<code>Dockerfile</code>, <code>deploy/</code>, <code>scripts/</code>, <code>notebooks/</code>)</b></summary>

<details>
<summary>📄 <code>Dockerfile</code>, <code>deploy/*</code> & <code>scripts/{deploy_vps.sh, deploy_checks.py, benchmark_runtime.py}</code> — Đóng gói & Cổng Kiểm định V6/V7</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Đóng gói ứng dụng thành Multi-Stage Docker Image nhẹ (build Node.js SPA + Python ONNX Runtime tách rời `requirements-runtime.txt` khỏi `requirements.txt` nghiên cứu), triển khai sau Nginx reverse proxy + systemd và xác thực hiệu năng thực tế trên Linux VPS.
2. **Logic cốt lõi:**
   - `DeployReadinessValidator` (`deploy_checks.py`): Cổng chặn triển khai bắt buộc `/api/health` trả trạng thái khỏe mạnh trên engine `onnx` với đủ số lượng mô hình `servable` khớp manifest, đồng thời xác minh bản ghi DNS trỏ đúng IPv4 của VPS.
   - `benchmark_runtime.py` (Cổng `V6`): Bắn tải đồng thời qua Nginx thật bằng `http.client`, đo trực tiếp `VmHWM` (đỉnh RAM vật lý tiến trình), bộ nhớ `cgroup`, mức dùng `Swap = 0` và phân vị độ trễ `p95`.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** Cấu hình mục tiêu VPS/URL $\rightarrow$ Báo cáo JSON benchmark (`docs/reports/v6_benchmark_*.json`) và mã thoát hệ thống (`0` = Đạt, khác `0` = Chặn phát hành).
4. **Tham số cấu hình liên kết:** [`requirements-runtime.txt`](../requirements-runtime.txt), [`deploy/nginx-pm25.conf`](../deploy/nginx-pm25.conf), [`deploy/pm25-observatory.service`](../deploy/pm25-observatory.service), [`scripts/docker_entrypoint.sh`](../scripts/docker_entrypoint.sh).
5. **Lý do thiết kế kỹ thuật:** Không chấp nhận một HTTP `200 OK` hình thức ở trạng thái suy giảm (`degraded`); hệ thống chỉ cho phép cắt lưu lượng sang bản mới khi toàn bộ hợp đồng ONNX và RAM đều vượt ngưỡng an toàn.
6. **Liên kết chéo hai chiều:**
   - Mã nguồn: [`Dockerfile`](../Dockerfile) • [`scripts/deploy_checks.py`](../scripts/deploy_checks.py) • [`scripts/benchmark_runtime.py`](../scripts/benchmark_runtime.py) • [`scripts/deploy_vps.sh`](../scripts/deploy_vps.sh) • [`scripts/train.sh`](../scripts/train.sh) • [`scripts/ablation.sh`](../scripts/ablation.sh)
   - Kiểm thử: [`tests/test_deploy_v6_v7_guards.py`](../tests/test_deploy_v6_v7_guards.py)

</details>

<details>
<summary>📄 <code>notebooks/</code> — Khám phá EDA, Báo cáo XAI 3 Thế hệ & Pipeline Huấn luyện GPU Cloud (Colab / Kaggle)</summary>

1. **Vai trò & Vị trí trong luồng xử lý:** Cung cấp môi trường tương tác có lưu vết cho phân tích dữ liệu khám phá (`01_eda.ipynb`), tổng hợp hình ảnh XAI phục vụ bảo vệ khóa luận (`02_xai_analysis.ipynb`), kiểm thử nhanh trước khi thuê GPU (`smoke_test_*.ipynb`) và huấn luyện tự động quy mô lớn trên Google Colab / Kaggle (`train_and_finetune_*.ipynb`).
2. **Logic cốt lõi:** Các notebook Cloud tự động kiểm soát thư mục làm việc (`os.chdir`), giữ nguyên PyTorch CUDA bản địa của máy ảo, chạy xuyên suốt từ `download_data.py` $\rightarrow$ `preprocess.py` $\rightarrow$ `training_loop.py` $\rightarrow$ `fine_tune.py` $\rightarrow$ `run_ablation.py` và tự động gọi `src.utils.exp_backup` ngay cuối cell huấn luyện để chống mất kết quả khi hết phiên.
3. **Hợp đồng dữ liệu Đầu vào / Đầu ra:** `configs/smoke_test.yaml` (chạy `< 5 phút` trên CPU) hoặc `configs/default.yaml` (chạy chính thức 3 seeds trên GPU T4/P100/L4) $\rightarrow$ Gói `.zip` sao lưu đầy đủ checkpoints, báo cáo CSV và `mlflow_runs_export.csv`.
4. **Tham số cấu hình liên kết:** `MLFLOW_TRACKING_URI`, `GDRIVE_BACKUP_FOLDER_ID`.
5. **Lý do thiết kế kỹ thuật:** Cặp notebook `smoke_test_colab.ipynb` & `smoke_test_kaggle.ipynb` đóng vai trò "cầu chì" bắt buộc chạy trước mỗi đợt huấn luyện dài giờ để không lãng phí hạn ngạch GPU hàng tuần.
6. **Liên kết chéo hai chiều:**
   - Nghiên cứu: [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb) • [`notebooks/02_xai_analysis.ipynb`](../notebooks/02_xai_analysis.ipynb)
   - Cloud GPU & Smoke Test: [`notebooks/colab/train_and_finetune_colab.ipynb`](../notebooks/colab/train_and_finetune_colab.ipynb) • [`notebooks/colab/smoke_test_colab.ipynb`](../notebooks/colab/smoke_test_colab.ipynb) • [`notebooks/kaggle/train_and_finetune_kaggle.ipynb`](../notebooks/kaggle/train_and_finetune_kaggle.ipynb) • [`notebooks/kaggle/smoke_test_kaggle.ipynb`](../notebooks/kaggle/smoke_test_kaggle.ipynb)

</details>

</details>

---

## 📊 PHẦN 4 — BẢNG MA TRẬN THỐNG KÊ HIỆN TRẠNG & ĐỘ PHỦ KIỂM THỬ (INVENTORY MATRIX)

Toàn bộ kho lưu trữ hiện có **16 tệp kiểm thử tự động (`tests/test_*.py`) với tổng cộng `125` hàm test chuyên sâu**, bao phủ từ hình học tensor, tính nhân quả không rò rỉ dữ liệu, chiến lược Fine-tuning LoRA/L2-SP, độ khớp số học PyTorch–ONNX đến giới hạn RAM/Concurrency và cổng bảo vệ Git/Deploy.

| Tầng / Phân hệ | Tệp Mã nguồn Chính | Lớp / Thành phần Cốt lõi | Bộ Kiểm thử Liên kết (`tests/`) | Số Test | Mức độ Sẵn sàng |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **1. Cấu hình & Độ đo** | [`configs/default.yaml`](../configs/default.yaml), [`smoke_test.yaml`](../configs/smoke_test.yaml), [`stations_wgs84.json`](../configs/stations_wgs84.json), [`utils_metrics.py`](../utils_metrics.py) | `ExperimentMetricsContract`, `MetricsCalculator` | [`test_config_and_schemas.py`](../tests/test_config_and_schemas.py) | `5` | ✅ Production `v3` |
| **2. Data Pipeline (WP01)** | [`scripts/download_data.py`](../scripts/download_data.py), [`src/data_pipeline/preprocess.py`](../src/data_pipeline/preprocess.py), [`dataset.py`](../src/data_pipeline/dataset.py) | `UciBeijingDataDownloader`, `causal_impute_splits`, `make_sliding_windows` | [`test_repositories.py`](../tests/test_repositories.py), [`test_inference_readiness.py`](../tests/test_inference_readiness.py) | `12 + 12` | ✅ Production `v3` (`0%` Leakage) |
| **3. Mô hình DL (WP02/03)** | [`src/models/lstm.py`](../src/models/lstm.py), [`dlinear.py`](../src/models/dlinear.py), [`informer.py`](../src/models/informer.py), [`patchtst.py`](../src/models/patchtst.py) | `LSTMModel`, `DLinearModel`, `InformerModel`, `PatchTST`, `ExogenousPatchFusion` | [`test_wp03_sota_fixes.py`](../tests/test_wp03_sota_fixes.py) | `13` (mở rộng đa tham số) | ✅ Production `v3` (ONNX `opset=17`) |
| **4. Huấn luyện & Fine-Tune** | [`training_loop.py`](../training_loop.py), [`fine_tune.py`](../fine_tune.py), [`src/training/finetune_strategies.py`](../src/training/finetune_strategies.py), [`run_ablation.py`](../run_ablation.py), [`train_baseline.py`](../train_baseline.py) | `TrainingPipeline`, `PeakShapeLoss`, `FineTuneStrategyConfigurator`, `LoRALinear`, `L2SPRegularizer`, `BaselineTrainer` | [`test_finetune_strategies.py`](../tests/test_finetune_strategies.py), [`test_wp03_sota_fixes.py`](../tests/test_wp03_sota_fixes.py) | `4` (+ suite WP03) | ✅ Production `v3` (280 `.pt` trên DVC) |
| **5. Đánh giá & XAI (WP04)** | [`src/xai/shap_explainer.py`](../src/xai/shap_explainer.py), [`ig_explainer.py`](../src/xai/ig_explainer.py), [`error_analysis.py`](../src/xai/error_analysis.py), [`evolution_tracker.py`](../src/xai/evolution_tracker.py), [`src/evaluation/trajectory_and_confusion.py`](../src/evaluation/trajectory_and_confusion.py) | `SHAPExplainer`, `IGExplainer`, `LogicalFeatureMapper`, `ThreeGenerationEvolutionTracker`, `ConfusionMatrixEvaluator` | [`test_xai_evolution.py`](../tests/test_xai_evolution.py), [`test_trajectory_and_confusion.py`](../tests/test_trajectory_and_confusion.py), [`test_xai_mlops.py`](../tests/test_xai_mlops.py) | `4 + 4 + 3` | ✅ Production `v3` (18 figures XAI) |
| **6. MLOps & Backup (WP06)** | [`src/mlops/config.py`](../src/mlops/config.py), [`tracker.py`](../src/mlops/tracker.py), [`artifact_resolver.py`](../src/mlops/artifact_resolver.py), [`promoter.py`](../src/mlops/promoter.py), [`sync_experiments.py`](../src/mlops/sync_experiments.py), [`dagshub_sync.py`](../src/mlops/dagshub_sync.py), [`dvc_setup.py`](../src/mlops/dvc_setup.py), [`src/utils/exp_backup.py`](../src/utils/exp_backup.py), [`scripts/restore_backup.py`](../scripts/restore_backup.py) | `MLOpsConfig`, `DagsHubMLflowTracker`, `ArtifactResolver`, `ChampionPromoter`, `ExperimentSyncer`, `DagsHubPipelinePublisher`, `ExperimentBackupManager` | [`test_mlops.py`](../tests/test_mlops.py), [`test_mlops_owner_scope.py`](../tests/test_mlops_owner_scope.py), [`test_restore_backup.py`](../tests/test_restore_backup.py) | `23 + 2 + 2` | ✅ Production `v3` (DagsHub + S3) |
| **7. Serving Engine & Gate** | [`scripts/prepare_observatory_assets.py`](../scripts/prepare_observatory_assets.py), [`src/app/asset_registry.py`](../src/app/asset_registry.py), [`onnx_engine.py`](../src/app/onnx_engine.py), [`pytorch_engine.py`](../src/app/pytorch_engine.py), [`engine_factory.py`](../src/app/engine_factory.py), [`preprocessing_service.py`](../src/app/preprocessing_service.py), [`csv_validator.py`](../src/app/csv_validator.py) | `ObservatoryAssetBuilder`, `AssetRegistry`, `OnnxForecastEngine`, `PyTorchForecastEngine`, `InferenceReadinessGate`, `PRSAValidator` | [`test_inference_parity.py`](../tests/test_inference_parity.py), [`test_torch_free_import.py`](../tests/test_torch_free_import.py), [`test_app_csv_validator.py`](../tests/test_app_csv_validator.py) | `8 + 7 + 5` | ✅ Live Production (`Torch-Free`) |
| **8. FastAPI & Concurrency** | [`src/app/api.py`](../src/app/api.py), [`concurrency.py`](../src/app/concurrency.py), [`data_repository.py`](../src/app/data_repository.py), [`config.py`](../src/app/config.py), [`schemas.py`](../src/app/schemas.py) | `ObservatoryApiService`, `ComputeAdmissionMiddleware`, `BoundedComputeGate`, `TelemetryRepository` | [`test_api_endpoints.py`](../tests/test_api_endpoints.py) | `15` | ✅ Live Production (12 Endpoints) |
| **9. React SPA & Deploy** | [`web/src/App.tsx`](../web/src/App.tsx), `web/src/views/*`, `web/src/components/*`, [`Dockerfile`](../Dockerfile), [`scripts/deploy_checks.py`](../scripts/deploy_checks.py), [`scripts/benchmark_runtime.py`](../scripts/benchmark_runtime.py) | 4 Observatory Views, 6 ECharts/Map Components, `DeployReadinessValidator`, `V6` Benchmark | [`test_deploy_v6_v7_guards.py`](../tests/test_deploy_v6_v7_guards.py) | `6` | ✅ Live VPS (`pm25.joiboi.app`) |
| **Tổng cộng** | **Toàn bộ `course_project/`** | **100% OOP & Hợp đồng Kiểu Tĩnh (Pydantic v2 / TypeScript)** | **16 tệp `tests/test_*.py`** | **`125` hàm `test_*`** | **100% Đồng bộ Thực tế** |

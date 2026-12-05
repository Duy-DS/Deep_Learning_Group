# Bộ Hình ảnh XAI & Nhật ký Tiến hóa 3 Đời (`02_xai_analysis.ipynb`)

Thư mục này lưu trọn bộ **18 biểu đồ PNG** được xuất trực tiếp sau quá trình thực thi notebook [02_xai_analysis.ipynb](../../../notebooks/02_xai_analysis.ipynb) trên **cùng bộ dữ liệu kiểm thử sạch 256 cửa sổ phân tầng (12 trạm Bắc Kinh)** và **tập con XAI 64 cửa sổ** (đã chống lỗi *double-scaling* bằng `CleanDatasetBuilder`).

> **Ghi chú:** Bộ 8 biểu đồ Champion XAI đơn lẻ (`shap_*.png`, `ig_*.png`) được tái tạo tự động qua `dvc repro -s xai_shap xai_ig` tại `course_project/outputs/reports/` (gitignored), và bộ 7 biểu đồ quỹ đạo/ma trận nhầm lẫn độc lập nằm tại `outputs/reports/{trajectory_*,confusion_matrix_*}.png`.

## Danh mục 18 Biểu đồ Trong Thư mục

| STT | Tệp hình PNG | Nội dung chính |
| :---: | :--- | :--- |
| 01 | [01_evolution_3gen_summary.png](./01_evolution_3gen_summary.png) | Tổng quan tiến hóa MSE Pre-train (`H=24..192`) và Fine-tuning 12 trạm qua 3 phiên bản (`v1 → v2 → v3 Chốt`) |
| 02 | [02_global_shap_vs_ig_all_models.png](./02_global_shap_vs_ig_all_models.png) | So sánh Global SHAP (%) vs Global Integrated Gradients (%) Top-10 biến hợp nhất trên 4 mô hình chốt (`LSTM`, `DLinear`, `Informer`, `PatchTST`) |
| 03 | [03_physical_direction_and_16_wind.png](./03_physical_direction_and_16_wind.png) | Chiều tác động vật lý (`+` đẩy tăng vs `-` kìm hãm $\text{PM}_{2.5}$) và phân rã chi tiết 16 hướng gió `wd_*` trên `PatchTST` |
| 04 | [04_xai_evolution_3gen_and_ft.png](./04_xai_evolution_3gen_and_ft.png) | Dịch chuyển cơ cấu tỷ trọng XAI (`PM2.5`, `Khí tượng`, `Tiền chất`, `Chu kỳ thời gian`) qua 3 đời & sau Fine-tune trạm cực đoan |
| 05 | [05_regimes_and_failure_modes.png](./05_regimes_and_failure_modes.png) | MAE theo 4 chế độ ô nhiễm (`Clean`, `Moderate`, `Heavy Smog`, `Severe Haze`) & cơ cấu 4 dạng lỗi Smog Spikes |
| 06 | [06_aqi_confusion_4models_gen3.png](./06_aqi_confusion_4models_gen3.png) | Ma trận nhầm lẫn cảnh báo AQI 4 cấp độ cho bộ 4 mô hình chốt Đời 3 (`LSTM`, `DLinear`, `Informer`, `PatchTST`) |
| 07 | [07_aqi_confusion_evolution_and_rq3.png](./07_aqi_confusion_evolution_and_rq3.png) | Đối chiếu Ma trận nhầm lẫn AQI qua 3 phiên bản (`v1 → v2 → v3`) và bằng chứng **RQ3** (`PatchTST` đa biến vs `PatchTST_UNI` đơn biến) |
| 08 | [08_horizon_degradation_lt24_vs_24.png](./08_horizon_degradation_lt24_vs_24.png) | Đường cong suy giảm MAE từng giờ (`+1h..+24h`) và đối chiếu `< 24h` vs mốc `= 24h` |
| 09 | [09_xai_horizon_shift_6h_12h_24h.png](./09_xai_horizon_shift_6h_12h_24h.png) | Dịch chuyển tỷ trọng IG (`%`) từ `+6h → +12h → +24h` cho `PatchTST` và `DLinear` |
| 10 | [10_case1_extreme_24h_trajectory.png](./10_case1_extreme_24h_trajectory.png) | **Ca 1 (Đỉnh cực đoan nhất tập Test — Khung 24h):** Quỹ đạo 4 mô hình chốt + `PatchTST_UNI` |
| 11 | [11_case1_extreme_24h_ig_heatmap.png](./11_case1_extreme_24h_ig_heatmap.png) | **Ca 1 (Khung 24h):** Bản đồ nhiệt IG `[48h × Top-10 Đặc trưng]` trên 4 mô hình chốt |
| 12 | [12_case1_extreme_6h_trajectory.png](./12_case1_extreme_6h_trajectory.png) | **Ca 1 (Khung 6h):** Quỹ đạo dự báo siêu ngắn `+1h..+6h` |
| 13 | [13_case1_extreme_6h_ig_heatmap.png](./13_case1_extreme_6h_ig_heatmap.png) | **Ca 1 (Khung 6h):** Bản đồ nhiệt IG `[6h × Top-10 Đặc trưng]` |
| 14 | [14_case1_extreme_12h_trajectory.png](./14_case1_extreme_12h_trajectory.png) | **Ca 1 (Khung 12h):** Quỹ đạo dự báo ngắn hạn `+1h..+12h` |
| 15 | [15_case1_extreme_12h_ig_heatmap.png](./15_case1_extreme_12h_ig_heatmap.png) | **Ca 1 (Khung 12h):** Bản đồ nhiệt IG `[12h × Top-10 Đặc trưng]` |
| 16 | [16_case2_active_smog_24h_trajectory.png](./16_case2_active_smog_24h_trajectory.png) | **Ca 2 (Active Heavy Smog lịch sử `>=150` — Khung 24h):** Quỹ đạo 4 mô hình chốt + `PatchTST_UNI` |
| 17 | [17_case2_active_smog_24h_ig_heatmap.png](./17_case2_active_smog_24h_ig_heatmap.png) | **Ca 2 (Active Smog):** Bản đồ nhiệt IG `[48h × Top-10 Đặc trưng]` |
| 18 | [18_case2_3gen_and_ft_comparison.png](./18_case2_3gen_and_ft_comparison.png) | Đối chiếu trực tiếp quỹ đạo 3 phiên bản (`v1 → v2 → v3`) trên Ca 2 & tác động Fine-tuning (`Global vs FT`) trên Ca 1 |

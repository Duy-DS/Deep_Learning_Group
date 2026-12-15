# Báo cáo Tổng kết LaTeX — Dự án Dự báo $\text{PM}_{2.5}$ Bắc Kinh (`DL-PM25-BJ`)

Thư mục này chứa toàn bộ mã nguồn LaTeX mô-đun **tự đóng gói độc lập (self-contained)** biên dịch bằng **LuaLaTeX + Biber** (font mặc định chuẩn Unicode `NewComputerModern Book`), có thể clone từ GitHub hoặc tải trực tiếp lên Overleaf để biên dịch `main.pdf` mà không cần thư mục `model_v3/` cục bộ. Bảng số liệu và dữ liệu đồ thị vector được sinh tự động từ kết quả thực nghiệm gốc trong `course_project/model_v3/`.

## 1. Cấu trúc thư mục

- `metadata.tex`: **Tệp duy nhất cần chỉnh sửa** để điền tên Trường/Khoa, Mã lớp, Giảng viên hướng dẫn, Họ tên/MSSV/tỷ lệ `%` đóng góp của từng thành viên và khai báo công cụ AI.
- `main.tex`, `preamble.tex`, `macros.tex`, `latexmkrc`: Khung dàn trang, cấu hình gói, macro toán học và quy tắc biên dịch tự động.
- `references.bib`: 47 tài liệu tham khảo chuẩn BibLaTeX/Biber (khớp 100% với các `\cite{}` trong văn bản).
- `frontmatter/`: Trang bìa chính/phụ, bảng phân công, cam đoan trung thực học thuật, danh mục từ viết tắt/ký hiệu, tóm tắt và Phần Mở đầu.
- `chapters/`: Chương 1–5 và Kết luận.
- `appendices/`: Phụ lục A (cấu hình YAML), B (mã nguồn OOP), C (bảng chi tiết 3 seeds & 12 trạm + Smoke Test), D (Docker, REST API, VPS & ảnh chụp 4 tab Observatory).
- `tables/`: 11 bảng `.tex` chuẩn `booktabs` + `siunitx` sinh tự động từ CSV/JSON gốc.
- `figures/`: Toàn bộ tài nguyên đồ họa đóng gói tự lập gồm sơ đồ vector `TikZ`/`PGFPlots`, tọa độ dữ liệu sinh tự động (`figures/data/`), 8 ảnh chụp giao diện HD 1920px (`figures/ui/`), 4 biểu đồ EDA (`figures/eda/`) và 11 biểu đồ thực nghiệm/XAI bản chốt v3 (`figures/v3/`).
- `.gitignore`: Loại trừ các tệp tạm sinh ra khi biên dịch (`.aux`, `.log`, `.fls`, `.synctex.gz`...) nhưng giữ lại `main.pdf` cùng toàn bộ mã nguồn và hình ảnh.
- `scripts/generate_tables.py`: Sinh lại toàn bộ `tables/*.tex` và `figures/data/*.tex` từ kết quả thực nghiệm gốc.
- `scripts/audit_parity.py`: Kiểm định tự động 6 cổng (log biên dịch, đối chiếu 100% số liệu, 0 placeholder, 100% citation, `pdfinfo` A4, `chktex`).

## 2. Hướng dẫn biên dịch lại sau khi cập nhật `metadata.tex`

Chạy trong thư mục `course_project/docs/thesis/` (PowerShell hoặc Terminal):

```powershell
# 1. (Tùy chọn) Sinh lại bảng & dữ liệu đồ thị nếu cập nhật kết quả thực nghiệm
python scripts/generate_tables.py

# 2. Biên dịch PDF hoàn chỉnh (tự động chạy LuaLaTeX + Biber nhiều lượt)
latexmk

# 3. Kiểm định chất lượng tự động 6 cổng
python scripts/audit_parity.py
```

> **Biên dịch trên máy khác hoặc Overleaf:** Do toàn bộ 23 ảnh PNG và 11 bảng `.tex` đã được đóng gói sẵn bên trong `course_project/docs/thesis/`, chỉ cần chạy `latexmk` (hoặc nén thư mục `thesis/` tải lên Overleaf và chọn trình biên dịch **LuaLaTeX**) là tạo ra đúng `main.pdf` (100 trang A4). Hai kịch bản trong `scripts/` chỉ cần chạy lại khi có thay đổi số liệu CSV/JSON gốc trong `course_project/model_v3/`.

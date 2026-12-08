# [BUG-FIX] Google Drive backup không được khởi chạy OAuth tương tác

- **Ngày thực hiện:** 2026-12-01
- **Người thực hiện:** AI Coding Agent
- **Gói công việc liên quan:** WP06
- **Task ID:** `BPM25_T0602`
- **Nhánh Git:** `feat/BPM25_T0602_dagshub-kaggle-integration`
- **Mức độ:** Medium
- **Tệp liên quan:** `src/utils/exp_backup.py`, `tests/test_mlops.py`, bốn notebook Colab/Kaggle.

## 1. Triệu chứng và nguyên nhân

Luồng backup Google Drive trước đây có thể rơi vào OAuth tương tác, không phù hợp với chạy batch trên Kaggle/Colab. Trong lúc hoàn thiện, nhánh xử lý Service Account có lỗi cú pháp và gọi refresh lặp. Bốn notebook cũng có các block Drive Secrets đặt sai mức thụt lề; một lần chỉnh trước đó vô tình thay block DagsHub trong notebook Colab, sau đó đã khôi phục từ source đã lưu trước khi chỉnh.

## 2. Giải pháp

- Chỉ upload Drive bằng credentials non-interactive có sẵn trong process environment: OAuth refresh token, Service Account JSON/path hoặc access token. Thiếu credentials/dependency hoặc gặp lỗi API thì giữ backup cục bộ và skip upload.
- `ExperimentBackupManager` không tự nạp `.env` vào process environment; bổ sung regression test bảo đảm giá trị chỉ có trong `.env` không bật upload.
- Sửa lỗi cú pháp và bỏ lần refresh Service Account trùng lặp.
- Sửa các block lấy Drive Secrets trong notebook theo đúng `try/except`, không in giá trị bí mật; giữ nguyên luồng DagsHub và các cell train/data/backup còn lại.
- `.env.example` chỉ giữ placeholder cho các khóa bí mật.

## 3. Bằng chứng kiểm thử

Các bộ test chạy riêng, thành công:

```text
python -m pytest tests/test_mlops.py -q --disable-warnings
25 passed, 16 warnings in 50.95s

python -m pytest tests/test_wp03_sota_fixes.py -q --disable-warnings
60 passed, 32 warnings in 70.10s

python -m pytest tests/test_xai_mlops.py -q --disable-warnings
3 passed, 35 warnings in 55.35s
```

Kiểm tra notebook: JSON hợp lệ; IPython transform + AST parse thành công **49 code cell** trên cả bốn notebook. `git diff --check` thành công. Các warning là deprecation warnings từ dependency MLflow/Pydantic.

## 4. Giới hạn xác minh

Không chạy cell notebook end-to-end trên Colab/Kaggle, không mount Drive và không upload thật; do đó xác minh này chứng minh cú pháp/code tests cục bộ, không chứng minh quyền truy cập cloud hay upload thực tế. Không commit hoặc push bí mật/artifact.
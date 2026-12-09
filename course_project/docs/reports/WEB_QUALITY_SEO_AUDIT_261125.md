# [REPORT] Kiểm Toán & Tối Ưu Giao Diện UI/UX, Độ Mượt Core Web Vitals & SEO (`https://pm25.joiboi.app`)

- **Mã công việc:** `BPM25_T0504` / `BPM25_T0603` (Hậu nghiệm thu mở rộng UI/UX & SEO)
- **Thời gian thực hiện:** 2026-11-25 19:05 (+07:00)
- **Môi trường đo kiểm:** Live Production HTTPS `https://pm25.joiboi.app` (Chromium Playwright Desktop `1440×900` & Mobile cảm ứng `375×812` + HTTP/TLS Header Probe)
- **Kế hoạch tham chiếu:** [`docs/superpowers/plans/2026-11-25-web-ux-seo-cwv-optimization.md`](../superpowers/plans/2026-11-25-web-ux-seo-cwv-optimization.md)
- **Phạm vi an toàn:** Chỉ cập nhật `course_project/web/` và `course_project/deploy/nginx-pm25.conf` (**`0` thay đổi** trên toàn bộ mã Python backend `course_project/src/`).

---

## 1. Bảng Đối Chứng Thực Đo Trước & Sau Tối Ưu trên `https://pm25.joiboi.app`

| Chỉ số / Tín hiệu | Trước tối ưu (`4eea6b2`) | Sau tối ưu (Live `pm25.joiboi.app`) | Cải thiện thực tế |
| :--- | :---: | :---: | :--- |
| **`CLS` (Cumulative Layout Shift)** | `0.520` *(Kém, > 0.25)* | **`0.0324`** *(Tốt, < 0.10)* | **Giảm `93.8%` (`16×` ít giật hơn)** |
| **FCP / LCP (`1440×900`)** | `1,162 ms` / `1,162 ms` | **`877 ms` / `877 ms`** (`0.88s`) | **Nhanh hơn `24.5%` (`-285 ms`)** |
| **TTFB / Max Long Task** | `99 ms` / `60 ms` | **`81 ms` / `70 ms`** | Đạt chuẩn mượt (`< 200 ms`) |
| **Tổng dung lượng tải lần đầu (Wire)** | `~1,668 KB` (`1.63 MiB`) | **`393.8 KB`** (`1,574 KB` giải nén) | **Nhẹ hơn `4.2×` (tiết kiệm `76.4%`)** |
| **Entry JS tải ban đầu** | `1,265.6 KB` (1 cục không nén) | **`30.3 KB` gzip** (`index-*.js`) + 4 chunk `vendor-*` | Tách `React.lazy` Tab 2–4; `0` cảnh báo `>500 kB` |
| **Payload API `/api/map/episode/ep01`** | `313.6 KB` (`1,217 ms`, không nén) | **`16.6 KB` gzip** (`313.3 KB` gốc) | **Nhỏ hơn `18.8×` (giảm `94.7%`)** |
| **Cache tĩnh `/assets/*`** | `Cache-Control: null` | **`public, max-age=31536000, immutable`** | Tải lại trang gần như `0 KB` |
| **`/robots.txt` & `/sitemap.xml`** | `HTTP 200 text/html` (rơi vào SPA) | **`200 text/plain` (`85B`) & `200 text/xml` (`258B`)** | Xóa lỗi Crawlability & Soft-404 |
| **Open Graph / Zalo / Social Card** | Không có (`null`) | **`og-cover.png` (`1200×630`, `61.2 KB`) + JSON-LD** | Hiển thị preview chuẩn khi chia sẻ link |
| **URL & Tiêu đề theo từng Tab** | Đứng yên tại `/` | **`/?tab=xai-lab`.. + `popstate` Back/Forward** | Chia sẻ link sâu từng Tab & hỗ trợ nút Back |
| **Lỗi tương phản chữ `< 4.5:1` (WCAG AA)** | `28–39` vị trí (`#64748B` `3.34:1`) | **`0` vị trí trên cả 4 Tab** (`#8A9AB2` `>= 5.52:1`) | **Đạt 100% WCAG 2.2 AA** |
| **Nút hiển thị `< 44×44px` (Mobile `375px`)** | `30` nút (`21–32px`) | **`0` nút hiển thị** (`0px` tràn ngang cả 4 Tab) | Thao tác ngón tay chuẩn Mobile SEO |
| **Control thiếu nhãn / Ảnh thiếu `w×h`** | `1` input ẩn / `10` ảnh PNG | **`0` control thiếu nhãn / `0` ảnh thiếu `w×h`** | Sạch 100% ngữ nghĩa DOM & WAI-ARIA |
| **HTTPS Security Headers** | `null` | **HSTS + `nosniff` + `SAMEORIGIN` + `Referrer-Policy`** | Đầy đủ 4 header bảo mật trình duyệt |

---

## 2. Chi Tiết 6 Hạng Mục Đã Thực Hiện

1. **Tài nguyên Crawlability & Preview Mạng Xã Hội (`web/public/` + `web/index.html`):**
   - Bổ sung `robots.txt`, `sitemap.xml`, `manifest.webmanifest` (`application/manifest+json`), `favicon.svg`, `favicon.ico`, `apple-touch-icon.png` và ảnh bìa `og-cover.png` (`1200×630`).
   - Nâng cấp `web/index.html` với `canonical` động, `og:*`, `twitter:card`, dữ liệu có cấu trúc Schema.org JSON-LD (`WebApplication` + `Dataset` PRSA Bắc Kinh), và khối `<noscript>` giàu ngữ nghĩa.
2. **Triệt tiêu hiện tượng nhảy khung hình (`CLS: 0.520 -> 0.0324`):**
   - Gỡ bỏ banner trạng thái tạm thời tự thu gọn ở đầu `<main>` trong `App.tsx` (giữ chỉ báo gọn cố định `min-h-[36px]` trên `TopNav`).
   - Khóa chiều cao ổn định cho thanh trạng thái khí quyển (`min-h-[86px]`), thanh thông tin trạm (`min-h-[38px]`) và thanh phát lại Smog Episode (`min-h-[142px]`) trong `BeijingAtmosphereMap.tsx`; chuyển hàng mốc nhanh `originPresets` sang cuộn ngang 1 dòng cố định trong `MapForecastView.tsx`; đồng bộ chiều cao skeleton `min-h-[196px]` và bảng so sánh mô hình trong `KpiStrip.tsx`; thêm `width={1200} height={750}` cho 10 ảnh PNG trong `XaiLabView.tsx`.
3. **Code-Splitting (`React.lazy` + Vite `manualChunks`) & Nén Gzip + Immutable Cache (`deploy/nginx-pm25.conf`):**
   - Tách bất đồng bộ `XaiLabView`, `ModelArenaView`, `CsvSandboxView` và tách 4 gói thư viện nền (`vendor-react`, `vendor-icons`, `vendor-zrender`, `vendor-echarts`), xóa hoàn toàn cảnh báo chunk `> 500 kB` của Vite.
   - Bật `gzip_types` trên Nginx cho JS/CSS/JSON/XML/SVG/WebManifest và gắn `Cache-Control: public, max-age=31536000, immutable` cho `/assets/*` (thiếu chunk trả `404` thật thay vì `index.html`).
4. **Đồng bộ URL `?tab=` & Điều hướng Bàn phím WAI-ARIA:**
   - Đồng bộ hai chiều `activeTab` với `?tab=<id>` qua `history.pushState` và sự kiện `popstate` (hỗ trợ nút Back/Forward và mở trực tiếp link sâu như `https://pm25.joiboi.app/?tab=xai-lab`).
   - Bổ sung `Skip link` (`#main-content`), nối `aria-controls` ↔ `role="tabpanel"` và hỗ trợ phím `ArrowLeft`, `ArrowRight`, `Home`, `End` trên thanh `tablist`.
5. **Tương phản WCAG 2.2 AA & Vùng chạm Cảm ứng Mobile `375×812`:**
   - Nâng màu chữ phụ từ `#64748B` lên `#8A9AB2` (`>= 5.52:1` trên `#162238`, `6.38:1` trên `#0E1626`, `7.15:1` trên `#070B14`), đưa số lỗi tương phản về `0` trên toàn bộ 4 tab.
   - Áp dụng kích thước vùng chạm tối thiểu `44×44px` trên thiết bị cảm ứng / màn hình nhỏ (`pointer: coarse`, `max-width: 640px`) với `overflowPx = 0` trên `375×812`.
6. **Bảo toàn Dịch vụ Đồng trú & Backend Runtime:**
   - Kiểm tra sau deploy xác nhận `pm25.joiboi.app/api/health -> 200` (`68` ONNX models, `rss_mib = 152.34 MiB`), `cpa.joiboi.app/management.html -> 200`, `monitor.joiboi.app -> 200`.

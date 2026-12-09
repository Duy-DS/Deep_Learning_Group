# Observatory UI/UX, Core Web Vitals & SEO Optimization Implementation Plan

> **For agentic workers:** Executing inline per user approval ("duyệt, tôi muốn bạn lên kế hoạch và thực hiện cả 6 hạng mục... sau đó deploy lên https://pm25.joiboi.app và đo đối chứng Trước/Sau bằng Playwright").

**Goal:** Eliminate initial layout shift (`CLS 0.520 -> <= 0.02`), cut initial network transfer ~5x via Nginx Gzip + immutable caching + `React.lazy`/Vite chunk splitting, fix critical SEO crawlability (`/robots.txt`, `/sitemap.xml`, OpenGraph, JSON-LD, URL tab sync), and bring WCAG 2.2 AA contrast, ARIA tabpanels, and mobile touch targets to production polish on `https://pm25.joiboi.app`.

**Architecture:** Pure frontend (`course_project/web/`) + Nginx reverse-proxy (`course_project/deploy/nginx-pm25.conf`) upgrade. Zero modifications to Python backend modules (`course_project/src/app/*.py`), preserving 100% of ONNX runtime memory/parity/concurrency invariants.

**Tech Stack:** React 19, TypeScript 5.8, Vite 6, Tailwind CSS v4, Apache ECharts 5 (`echarts/core`), Nginx 1.24 (`certbot` TLS), Playwright Chromium.

**Spec:** `course_project/docs/superpowers/specs/2026-11-24-beijing-pm25-observatory-design.md` (v3.4)

## Global Constraints

- Do NOT modify `course_project/src/app/*.py`, `src/data_pipeline/`, `src/models/`, `src/xai/`, or `outputs/`.
- Do NOT introduce emojis into UI components (`@phosphor-icons/react` vector icons only).
- Do NOT disturb co-hosted VPS services (`cpa.joiboi.app` `:8317` and `monitor.joiboi.app` `:8090`).
- Maintain `0px` horizontal overflow on `375×812`, `390×844`, and `1440×900` across all 4 tabs.
- Pass all existing `65` `.venv` tests and `20` `.venv-runtime` tests (including `V7GitHygieneVerifier`).

## Review Focus

- Nginx `add_header` inheritance: repeating security headers inside `location ^~ /assets/` and `location = /index.html` so `Cache-Control` overrides never strip HSTS or `X-Content-Type-Options: nosniff`.
- Missing static chunks under `/assets/*`: `try_files $uri =404;` so stale chunk requests fail cleanly instead of returning `index.html` with `text/html`.
- Invalid `?tab=...` query values: fallback cleanly to `'map-forecast'` without breaking browser Back/Forward (`popstate`).
- `React.lazy` suspense fallback height: reserve `min-h-[640px]` so switching tabs for the first time never triggers secondary layout shift.
- Mobile touch target sizing (`>= 44px` on coarse/mobile viewports): prevent horizontal wrap overflow at `375px` width.

---

### Task 1: Static Crawlability Assets, Social Card (`1200×630` PNG), Metadata & JSON-LD

**Files:**
- Create: `course_project/web/public/robots.txt`
- Create: `course_project/web/public/sitemap.xml`
- Create: `course_project/web/public/manifest.webmanifest`
- Create: `course_project/web/public/favicon.svg`
- Create: `course_project/web/public/favicon.ico`
- Create: `course_project/web/public/apple-touch-icon.png`
- Create: `course_project/web/public/og-cover.png`
- Modify: `course_project/web/index.html`

- [ ] **Step 1:** Generate deterministic `1200×630` dark-observatory `og-cover.png`, `180×180` `apple-touch-icon.png`, `32×32` `favicon.ico`, and vector `favicon.svg` in `course_project/web/public/`.
- [ ] **Step 2:** Create valid `robots.txt` (`Allow: /`, `Disallow: /api/`, `Sitemap: https://pm25.joiboi.app/sitemap.xml`), `sitemap.xml` (canonical root + 4 workspace tab URLs `?tab=...`), and `manifest.webmanifest`.
- [ ] **Step 3:** Upgrade `course_project/web/index.html` with `<link rel="canonical" href="https://pm25.joiboi.app/" />`, `<meta name="robots" content="index, follow, max-image-preview:large" />`, Open Graph (`og:*`), Twitter Card (`twitter:*`), JSON-LD `@graph` (`WebApplication` + `Dataset` for Beijing PRSA 12 stations), and accessible `<noscript>` fallback summary.

---

### Task 2: URL Tab Routing, Dynamic Document Title, Zero-CLS Layout & Code-Splitting

**Files:**
- Modify: `course_project/web/vite.config.ts`
- Modify: `course_project/web/src/App.tsx`
- Modify: `course_project/web/src/views/MapForecastView.tsx`
- Modify: `course_project/web/src/components/KpiStrip.tsx`
- Modify: `course_project/web/src/components/BeijingAtmosphereMap.tsx`
- Modify: `course_project/web/src/views/XaiLabView.tsx`

- [ ] **Step 1:** Configure `build.rollupOptions.output.manualChunks` in `vite.config.ts` (`vendor-react`, `vendor-echarts`, `vendor-icons`) and convert `XaiLabView`, `ModelArenaView`, and `CsvSandboxView` in `App.tsx` to `React.lazy` with a height-reserved `<Suspense>` skeleton (`MapForecastView` stays eager for fastest LCP on Tab 1).
- [ ] **Step 2:** Synchronize `activeTab` in `App.tsx` with `?tab=<id>` (`URLSearchParams` + `history.pushState` + `window` `popstate` listener) and update `document.title` + `<link rel="canonical">` per tab.
- [ ] **Step 3:** Eliminate `CLS = 0.520` by removing the collapsing top-of-`<main>` loading banner in `App.tsx` (`TopNav` already displays boot status), reserving stable `min-h` slots in `MapForecastView.tsx` (`originPresets`), `KpiStrip.tsx` (`min-h-[132px]` cards), and `BeijingAtmosphereMap.tsx` (status strip & replay bar), and adding explicit `width={1200} height={750}` attributes on all `<img>` tags in `XaiLabView.tsx`.

---

### Task 3: WCAG 2.2 AA Contrast, WAI-ARIA Tabs/Skip-Link & Mobile Touch Targets

**Files:**
- Modify: `course_project/web/src/index.css`
- Modify: `course_project/web/src/components/TopNav.tsx`
- Modify: `course_project/web/src/App.tsx`
- Modify: `course_project/web/src/views/*.tsx` & `course_project/web/src/components/*.tsx` (`#64748B` -> `#8A9AB2` subtle token)

- [ ] **Step 1:** Lift `--color-obs-subtle` / `--obs-ink-subtle` and `#64748B` text instances to `#8A9AB2` (`>= 5.5:1` contrast on `#162238`, `#0E1626`, and `#070B14`, passing WCAG 2.2 AA `4.5:1` across all 4 tabs).
- [ ] **Step 2:** Add a keyboard `Skip to main content` link (`href="#main-content"`), wire `id="tab-<id>"` + `aria-controls="panel-<id>"` + `ArrowLeft`/`ArrowRight`/`Home`/`End` keyboard roving navigation in `TopNav.tsx`, and wrap active workspace content in `<div id="panel-<id>" role="tabpanel" aria-labelledby="tab-<id>">` inside `App.tsx`.
- [ ] **Step 3:** Add responsive coarse-pointer/mobile touch target sizing (`>= 44×44px` on `@media (pointer: coarse), (max-width: 640px)`) and enlarge cramped replay/filter controls while preserving `0px` horizontal overflow at `375×812`.

---

### Task 4: Nginx Gzip, Immutable Static Caching & HTTPS Security Headers

**Files:**
- Modify: `course_project/deploy/nginx-pm25.conf`

- [ ] **Step 1:** Enable `gzip on; gzip_vary on; gzip_proxied any; gzip_comp_level 6; gzip_min_length 512;` with `gzip_types text/plain text/css text/xml application/xml application/json application/javascript image/svg+xml application/manifest+json;`.
- [ ] **Step 2:** Add `location ^~ /assets/` (`try_files $uri =404;` + `Cache-Control "public, max-age=31536000, immutable"`), explicit `Cache-Control "no-cache"` on `/index.html`, explicit static handling for `/robots.txt` & `/sitemap.xml`, and security headers (`Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, `Referrer-Policy: strict-origin-when-cross-origin`) across all locations.

---

### Task 5: Build, Test, Live VPS Deploy & Before/After Playwright Verification

**Files:**
- Create: `course_project/docs/reports/WEB_QUALITY_SEO_AUDIT_261125.md`
- Create: `course_project/docs/dev-logs/261125_1850.md`

- [ ] **Step 1:** Run `npx tsc --noEmit && npm run build`, verify chunk sizes & zero emojis, and run full Python test suites (`.venv` `65 passed`, `.venv-runtime` `20 passed, 1 skipped`).
- [ ] **Step 2:** Deploy to `https://pm25.joiboi.app` via `bash course_project/scripts/deploy_vps.sh --ssh-key "D:/Misc/vps/cpa_key.pem" --force-nginx-conf`, verifying `pm25`, `cpa`, and `monitor` all return `HTTP 200` with intact Let's Encrypt TLS.
- [ ] **Step 3:** Re-run the identical HTTP + Playwright audit script on live `https://pm25.joiboi.app` (Desktop `1440×900` + Mobile `375×812`), record Before vs. After metrics in `WEB_QUALITY_SEO_AUDIT_261125.md`, commit, and push.

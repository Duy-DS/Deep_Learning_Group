import { Suspense, lazy, useCallback, useEffect, useState } from 'react';
import {
  ArrowClockwise,
  ShieldWarning,
  SpinnerGap,
  WarningCircle,
} from '@phosphor-icons/react';
import { ObservatoryApiError, observatoryApi } from './api/client';
import { TopNav } from './components/TopNav';
import { MapForecastView } from './views/MapForecastView';
import {
  type HealthResponse,
  type ObservatoryTabId,
  type StationInfoResponse,
} from './types/observatory';

const XaiLabView = lazy(() =>
  import('./views/XaiLabView').then((m) => ({ default: m.XaiLabView })),
);
const ModelArenaView = lazy(() =>
  import('./views/ModelArenaView').then((m) => ({ default: m.ModelArenaView })),
);
const CsvSandboxView = lazy(() =>
  import('./views/CsvSandboxView').then((m) => ({ default: m.CsvSandboxView })),
);

const VALID_TAB_IDS: ReadonlySet<ObservatoryTabId> = new Set<ObservatoryTabId>([
  'map-forecast',
  'xai-lab',
  'model-arena',
  'csv-sandbox',
]);

const TAB_SEO_META: Record<
  ObservatoryTabId,
  { title: string; canonicalUrl: string }
> = {
  'map-forecast': {
    title:
      'Bản Đồ Trường Gió & Dự Báo PM2.5 — Beijing PM2.5 Atmospheric Observatory',
    canonicalUrl: 'https://pm25.joiboi.app/',
  },
  'xai-lab': {
    title:
      'XAI Glass-Box Lab (SHAP & Integrated Gradients) — Beijing PM2.5 Observatory',
    canonicalUrl: 'https://pm25.joiboi.app/?tab=xai-lab',
  },
  'model-arena': {
    title:
      'Model Arena & Đối Chứng Thực Nghiệm RQ1–RQ3 — Beijing PM2.5 Observatory',
    canonicalUrl: 'https://pm25.joiboi.app/?tab=model-arena',
  },
  'csv-sandbox': {
    title:
      'CSV Sandbox Kiểm Toán Nhân Quả & Suy Luận — Beijing PM2.5 Observatory',
    canonicalUrl: 'https://pm25.joiboi.app/?tab=csv-sandbox',
  },
};

function readTabFromUrl(): ObservatoryTabId {
  if (typeof window === 'undefined') return 'map-forecast';
  const params = new URLSearchParams(window.location.search);
  const queryTab = params.get('tab') as ObservatoryTabId | null;
  if (queryTab && VALID_TAB_IDS.has(queryTab)) {
    return queryTab;
  }
  const hashTab = window.location.hash.replace(/^#/, '') as ObservatoryTabId;
  if (hashTab && VALID_TAB_IDS.has(hashTab)) {
    return hashTab;
  }
  return 'map-forecast';
}

export function App() {
  const [activeTab, setActiveTab] = useState<ObservatoryTabId>(readTabFromUrl);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stations, setStations] = useState<StationInfoResponse[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [apiError, setApiError] = useState<ObservatoryApiError | null>(null);
  const [reloadNonce, setReloadNonce] = useState<number>(0);

  const handleTabChange = useCallback((nextTab: ObservatoryTabId) => {
    setActiveTab(nextTab);
    if (typeof window !== 'undefined') {
      const nextUrl =
        nextTab === 'map-forecast'
          ? window.location.pathname
          : `${window.location.pathname}?tab=${nextTab}`;
      const currentFull = `${window.location.pathname}${window.location.search}`;
      if (currentFull !== nextUrl) {
        window.history.pushState({ tab: nextTab }, '', nextUrl);
      }
    }
  }, []);

  // Hỗ trợ nút Back / Forward trình duyệt đồng bộ với Tab đang mở
  useEffect(() => {
    const onPopState = () => {
      setActiveTab(readTabFromUrl());
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  // Chuẩn hóa đường dẫn lạ về canonical `/` hoặc `?tab=...` và cập nhật document.title + canonical tag
  useEffect(() => {
    if (typeof document === 'undefined') return;
    const meta = TAB_SEO_META[activeTab];
    document.title = meta.title;
    const canonicalEl = document.getElementById(
      'canonical-link',
    ) as HTMLLinkElement | null;
    if (canonicalEl) {
      canonicalEl.href = meta.canonicalUrl;
    }
    if (
      typeof window !== 'undefined' &&
      window.location.pathname !== '/' &&
      window.location.pathname !== '/index.html'
    ) {
      const normalized =
        activeTab === 'map-forecast' ? '/' : `/?tab=${activeTab}`;
      window.history.replaceState({ tab: activeTab }, '', normalized);
    }
  }, [activeTab]);

  const handleRefresh = useCallback(() => {
    setReloadNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let cancelled = false;

    async function bootstrap() {
      setIsLoading(true);
      setApiError(null);
      try {
        const [healthData, stationsData] = await Promise.all([
          observatoryApi.getHealth(controller.signal),
          observatoryApi.getStations(controller.signal),
        ]);
        if (cancelled) return;
        setHealth(healthData);
        setStations(stationsData);
      } catch (err) {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ObservatoryApiError) {
          setApiError(err);
        } else {
          setApiError(
            new ObservatoryApiError({
              status: 0,
              errorCode: 'BOOTSTRAP_ERROR',
              userMessage:
                err instanceof Error
                  ? err.message
                  : 'Không thể khởi tạo dữ liệu từ API Observatory.',
            }),
          );
        }
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    }

    void bootstrap();

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [reloadNonce]);

  const capabilities = health?.capabilities;
  const isTierZero = health?.tier === 'tier_0_zero_mount';

  const lazyFallback = (
    <div className="obs-panel flex min-h-[620px] items-center justify-center gap-3 rounded-2xl p-8 text-sm text-[#94A3B8]">
      <SpinnerGap size={20} className="animate-spin text-sky-400" aria-hidden="true" />
      <span>Đang tải không gian làm việc...</span>
    </div>
  );

  return (
    <div className="obs-grid-backdrop flex min-h-screen flex-col bg-[#070B14] text-[#F1F5F9]">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded-xl focus:border focus:border-sky-400 focus:bg-[#0E1626] focus:px-4 focus:py-2.5 focus:text-xs focus:font-semibold focus:text-[#F1F5F9] focus:shadow-xl"
      >
        Bỏ qua điều hướng tới nội dung chính
      </a>

      <TopNav
        activeTab={activeTab}
        onTabChange={handleTabChange}
        health={health}
        isHealthLoading={isLoading}
        healthError={apiError}
        onRefreshHealth={handleRefresh}
      />

      <main
        id="main-content"
        className="mx-auto flex w-full max-w-[1600px] flex-1 flex-col gap-5 px-3 py-5 sm:px-6"
      >
        {/* Global Error State */}
        {apiError && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-red-500/40 bg-red-500/10 px-4 py-3.5 text-sm text-red-100"
          >
            <div className="flex items-start gap-3">
              <WarningCircle
                size={20}
                weight="fill"
                className="mt-0.5 shrink-0 text-red-400"
                aria-hidden="true"
              />
              <div>
                <div className="font-semibold">
                  Không thể kết nối REST API ({apiError.errorCode})
                </div>
                <p className="mt-0.5 text-xs text-red-200/90">
                  {apiError.userMessage}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={handleRefresh}
              className="inline-flex items-center gap-1.5 rounded-xl border border-red-400/40 bg-red-500/20 px-3 py-1.5 text-xs font-semibold text-red-100 transition hover:bg-red-500/30"
            >
              <ArrowClockwise size={14} aria-hidden="true" />
              Kết nối lại
            </button>
          </div>
        )}

        {/* Tier 0 / Degraded Capability Banner */}
        {health && (isTierZero || !capabilities?.live_inference || !capabilities?.map_replay) && (
          <div className="flex items-start gap-3 rounded-2xl border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-xs text-amber-100">
            <ShieldWarning
              size={18}
              weight="fill"
              className="mt-0.5 shrink-0 text-amber-400"
              aria-hidden="true"
            />
            <div className="space-y-1">
              <div className="font-semibold text-amber-200">
                Chế độ vận hành giới hạn tài nguyên ({health.tier})
              </div>
              <p className="leading-relaxed text-amber-100/90">
                Các mô-đun đóng gói sẵn (<code className="text-amber-200">csv_audit</code>,{' '}
                <code className="text-amber-200">xai_archived_summary</code>,{' '}
                <code className="text-amber-200">arena_metrics</code>) vẫn hoạt động bình thường.
                {health.missing_assets.length > 0 && (
                  <>
                    {' '}Tài nguyên chưa mount:{' '}
                    <span className="font-mono text-[11px]">
                      {health.missing_assets.join(', ')}
                    </span>
                    .
                  </>
                )}
              </p>
            </div>
          </div>
        )}

        {/* Active Workspace Tabpanel (WAI-ARIA linked + Lazy Code-Split for Tabs 2..4) */}
        <div
          id={`panel-${activeTab}`}
          role="tabpanel"
          aria-labelledby={`tab-${activeTab}`}
          className="min-w-0 outline-none"
        >
          {activeTab === 'map-forecast' && (
            <MapForecastView
              health={health}
              stations={stations}
              isBootLoading={isLoading}
            />
          )}

          {activeTab === 'xai-lab' && (
            <Suspense fallback={lazyFallback}>
              <XaiLabView health={health} />
            </Suspense>
          )}

          {activeTab === 'model-arena' && (
            <Suspense fallback={lazyFallback}>
              <ModelArenaView health={health} />
            </Suspense>
          )}

          {activeTab === 'csv-sandbox' && (
            <Suspense fallback={lazyFallback}>
              <CsvSandboxView health={health} stations={stations} />
            </Suspense>
          )}
        </div>
      </main>

      <footer className="border-t border-slate-800/80 bg-[#070B14]/90 py-3 text-center text-[11px] text-[#8A9AB2]">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-2 px-3 sm:px-6">
          <span>
            Beijing PM2.5 Atmospheric Observatory · Hợp đồng API v3.4 · Múi giờ Asia/Shanghai (+08:00)
          </span>
          <span className="font-mono-tabular">
            PatchTST · Informer · DLinear · LSTM
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;

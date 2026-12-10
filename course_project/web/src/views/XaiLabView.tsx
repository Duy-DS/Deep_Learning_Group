import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as echarts from 'echarts/core';
import { BarChart, PieChart } from 'echarts/charts';
import {
  GridComponent,
  LegendComponent,
  TooltipComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { EChartsCoreOption } from 'echarts/core';
import {
  ArrowClockwise,
  CaretLeft,
  CaretRight,
  ChartBarHorizontal,
  ChartDonut,
  GitBranch,
  Image,
  MagnifyingGlassPlus,
  Microscope,
  ShieldWarning,
  SpinnerGap,
  Table,
  WarningCircle,
  X,
} from '@phosphor-icons/react';
import { ObservatoryApiError, observatoryApi } from '../api/client';
import { XaiHeatmap } from '../components/XaiHeatmap';
import { XaiWindRose } from '../components/XaiWindRose';
import type {
  HealthResponse,
  XAISummaryResponse,
} from '../types/observatory';
import { escapeHtml } from '../utils/html';

echarts.use([
  BarChart,
  PieChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  CanvasRenderer,
]);

export interface XaiLabViewProps {
  health: HealthResponse | null;
}

interface DomainGroupBucket {
  key: 'autoregressive' | 'emissions' | 'time_cyclic' | 'meteorology';
  label: string;
  color: string;
  value: number;
  sharePct: number;
}

interface FigureMeta {
  task: 'T0401' | 'T0402' | 'T0403';
  title: string;
  caption: string;
}

const FIGURE_CATALOG: Record<string, FigureMeta> = {
  'shap_global_importance.png': {
    task: 'T0401',
    title: 'SHAP Global Importance (31 biến)',
    caption:
      'Xếp hạng mean(|SHAP|) toàn cục (50 mẫu, seed=42): pm2.5 dẫn đầu cùng month_sin và month_cos.',
  },
  'shap_temporal_profile.png': {
    task: 'T0401',
    title: 'SHAP Temporal Profile (96h)',
    caption:
      'Phân rã tầm ảnh hưởng qua 96 bước trễ lịch sử cho thấy quán tính bụi tập trung mạnh trong 24 giờ gần nhất.',
  },
  'shap_domain_groups.png': {
    task: 'T0401',
    title: 'SHAP 4 Nhóm Miền Đặc trưng',
    caption:
      'Tỷ trọng đóng góp theo 4 nhóm khoa học: Bụi tự hồi quy, Chu kỳ thời gian, Khí phát thải và Khí tượng & Gió.',
  },
  'shap_beeswarm_summary.png': {
    task: 'T0401',
    title: 'SHAP Beeswarm Summary',
    caption:
      'Biểu đồ phân bố giá trị SHAP âm/dương thể hiện chiều tác động của 12 biến hàng đầu.',
  },
  'ig_smog_spike_heatmap.png': {
    task: 'T0402',
    title: 'IG Smog Spike Heatmap (WP04 gốc)',
    caption:
      'Ma trận nhiệt tổng hợp chuỗi tích tụ vật lý trên Cohort A (30 mẫu Smog Spike > 150 µg/m³).',
  },
  'ig_spike_vs_normal_comparison.png': {
    task: 'T0402',
    title: 'IG Smog Spikes vs. Ngày Bình thường',
    caption:
      'Đối chứng cường độ attribution giữa 30 mẫu đỉnh khói mù và 30 mẫu ngày bình thường: vai trò điểm sương & gió Tây Bắc tăng vọt.',
  },
  'ig_temporal_attribution_curve.png': {
    task: 'T0402',
    title: 'IG Temporal Attribution Curve (30 mẫu)',
    caption:
      'Đường cong tích lũy attribution trung bình 30 mẫu Cohort A tăng dựng đứng khi tiến sát mốc bùng phát t₀.',
  },
  'ig_wind_directions_breakdown.png': {
    task: 'T0402',
    title: 'IG 16 Hướng Gió Chi tiết',
    caption:
      'Xếp hạng 16 hướng gió one-hot trong đợt Smog Spike: WNW, NNW, W và WSW dẫn đầu.',
  },
  'rq3_multivariate_vs_univariate_mae.png': {
    task: 'T0403',
    title: 'RQ3 Multivariate vs. Univariate MAE',
    caption:
      'Đối chứng sai số trên 1,906 cửa sổ Smog Spikes (Cohort B, phiên bản v3) tại H=1, 6, 12, 24h; đạt đỉnh +7.13% MAE ở H=12h.',
  },
  'rq3_error_vs_meteorology.png': {
    task: 'T0403',
    title: 'RQ3 Sai số Dự báo vs. Khí tượng',
    caption:
      'Tương quan giữa sai số dự báo dư thừa với điểm sương (dewp) và tốc độ gió (wspm) trong Cohort B.',
  },
};

function classifyWp04Domain(
  featureName: string,
): DomainGroupBucket['key'] {
  const lower = featureName.toLowerCase();
  if (lower === 'pm2.5' || lower === 'pm10') {
    return 'autoregressive';
  }
  if (lower === 'so2' || lower === 'no2' || lower === 'co' || lower === 'o3') {
    return 'emissions';
  }
  if (lower.includes('hour_') || lower.includes('month_')) {
    return 'time_cyclic';
  }
  return 'meteorology';
}

function getDomainColor(key: DomainGroupBucket['key']): string {
  switch (key) {
    case 'autoregressive':
      return '#EF4444';
    case 'emissions':
      return '#F59E0B';
    case 'time_cyclic':
      return '#10B981';
    case 'meteorology':
      return '#38BDF8';
  }
}

function truncateHash(value: string, head = 14): string {
  if (!value) return 'N/A';
  if (value.length <= head + 8) return value;
  return `${value.slice(0, head)}...${value.slice(-8)}`;
}

export function XaiLabView({ health }: XaiLabViewProps) {
  const [summary, setSummary] = useState<XAISummaryResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<ObservatoryApiError | null>(null);
  const [reloadNonce, setReloadNonce] = useState<number>(0);

  const [lightboxFilename, setLightboxFilename] = useState<string | null>(null);

  const shapBarContainerRef = useRef<HTMLDivElement | null>(null);
  const shapBarChartRef = useRef<echarts.ECharts | null>(null);
  const domainDonutContainerRef = useRef<HTMLDivElement | null>(null);
  const domainDonutChartRef = useRef<echarts.ECharts | null>(null);

  const xaiSupported = health?.capabilities?.xai_archived_summary !== false;

  useEffect(() => {
    if (health && !health.capabilities.xai_archived_summary) {
      setLoading(false);
      return;
    }

    const controller = new AbortController();
    let cancelled = false;

    async function loadXai() {
      setLoading(true);
      setError(null);
      try {
        const res = await observatoryApi.getXaiSummary(controller.signal);
        if (cancelled) return;
        setSummary(res);
      } catch (err) {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ObservatoryApiError) {
          setError(err);
        } else {
          setError(
            new ObservatoryApiError({
              status: 0,
              errorCode: 'XAI_LOAD_ERROR',
              userMessage:
                err instanceof Error
                  ? err.message
                  : 'Không thể tải báo cáo XAI Glass-Box từ API.',
            }),
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    void loadXai();

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [health, reloadNonce]);

  // Khởi tạo 2 chart SHAP (Top-15 Bar & 4 Domain Groups Donut)
  useEffect(() => {
    if (!summary) return;
    const barEl = shapBarContainerRef.current;
    const donutEl = domainDonutContainerRef.current;
    if (!barEl || !donutEl) return;

    const barInstance = echarts.init(barEl, undefined, { renderer: 'canvas' });
    const donutInstance = echarts.init(donutEl, undefined, { renderer: 'canvas' });
    shapBarChartRef.current = barInstance;
    domainDonutChartRef.current = donutInstance;

    const resizeObserver = new ResizeObserver(() => {
      if (barEl.clientWidth > 0 && barEl.clientHeight > 0) {
        barInstance.resize({ animation: { duration: 0 } });
      }
      if (donutEl.clientWidth > 0 && donutEl.clientHeight > 0) {
        donutInstance.resize({ animation: { duration: 0 } });
      }
    });
    resizeObserver.observe(barEl);
    resizeObserver.observe(donutEl);

    return () => {
      resizeObserver.disconnect();
      barInstance.dispose();
      donutInstance.dispose();
      shapBarChartRef.current = null;
      domainDonutChartRef.current = null;
    };
  }, [summary]);

  const sortedShapAll = useMemo(() => {
    if (!summary) return [];
    const entries = Object.entries(summary.shap_global.global_feature_importance ?? {});
    return entries
      .map(([name, val]) => ({
        name,
        value: typeof val === 'number' && Number.isFinite(val) ? val : 0,
        domain: classifyWp04Domain(name),
      }))
      .sort((a, b) => b.value - a.value);
  }, [summary]);

  const shapTop15 = useMemo(() => sortedShapAll.slice(0, 15), [sortedShapAll]);

  const domainBuckets = useMemo<DomainGroupBucket[]>(() => {
    const totals: Record<DomainGroupBucket['key'], number> = {
      autoregressive: 0,
      emissions: 0,
      time_cyclic: 0,
      meteorology: 0,
    };

    for (const item of sortedShapAll) {
      totals[item.domain] += item.value;
    }
    const grandTotal =
      totals.autoregressive +
        totals.emissions +
        totals.time_cyclic +
        totals.meteorology || 1;

    const meta: Array<{
      key: DomainGroupBucket['key'];
      label: string;
    }> = [
      { key: 'autoregressive', label: 'Bụi tự hồi quy (PM2.5, PM10)' },
      { key: 'time_cyclic', label: 'Chu kỳ thời gian (Giờ & Tháng sin/cos)' },
      { key: 'meteorology', label: 'Khí tượng & Gió (TEMP, DEWP, PRES, WD...)' },
      { key: 'emissions', label: 'Khí phát thải (SO2, NO2, CO, O3)' },
    ];

    return meta.map((m) => ({
      key: m.key,
      label: m.label,
      color: getDomainColor(m.key),
      value: totals[m.key],
      sharePct: (totals[m.key] / grandTotal) * 100,
    }));
  }, [sortedShapAll]);

  const igTop15 = useMemo(() => {
    if (!summary) return [];
    return Object.entries(summary.ig_smog_spikes.all_attributions ?? {})
      .map(([name, val]) => ({
        name,
        value: typeof val === 'number' && Number.isFinite(val) ? val : 0,
      }))
      .sort((a, b) => b.value - a.value)
      .slice(0, 15);
  }, [summary]);

  const shapBarOption = useMemo<EChartsCoreOption | null>(() => {
    if (shapTop15.length === 0) return null;
    const reversed = [...shapTop15].reverse();
    return {
      backgroundColor: 'transparent',
      animationDuration: 240,
      animationDurationUpdate: 0,
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: 'rgba(14, 22, 38, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.28)',
        borderWidth: 1,
        textStyle: { color: '#F1F5F9', fontSize: 11.5 },
        formatter: (raw: unknown) => {
          const list = Array.isArray(raw) ? raw : [raw];
          const first = list[0] as { name?: string; value?: number };
          const val = typeof first?.value === 'number' ? first.value : 0;
          return (
            `<div style="font-weight:600;margin-bottom:2px;"><code>${escapeHtml(first?.name ?? '')}</code></div>` +
            `<div style="font-family:'IBM Plex Mono',monospace;color:#38BDF8;">mean(|SHAP|) = ${val.toFixed(6)}</div>`
          );
        },
      },
      grid: {
        left: 92,
        right: 36,
        top: 12,
        bottom: 28,
      },
      xAxis: {
        type: 'value',
        splitLine: {
          lineStyle: { color: 'rgba(148, 163, 184, 0.1)', type: 'dashed' },
        },
        axisLabel: { color: '#94A3B8', fontSize: 10 },
      },
      yAxis: {
        type: 'category',
        data: reversed.map((r) => r.name),
        axisLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.25)' } },
        axisLabel: {
          color: '#E2E8F0',
          fontSize: 10.5,
          fontFamily: 'IBM Plex Mono, monospace',
        },
      },
      series: [
        {
          name: 'mean(|SHAP|)',
          type: 'bar',
          barWidth: '66%',
          data: reversed.map((r) => ({
            value: r.value,
            itemStyle: {
              color: getDomainColor(r.domain),
              borderRadius: [0, 4, 4, 0],
            },
          })),
          label: {
            show: true,
            position: 'right',
            color: '#CBD5E1',
            fontSize: 10,
            fontFamily: 'IBM Plex Mono, monospace',
            formatter: (raw: unknown) => {
              const p = raw as { value?: number };
              return typeof p?.value === 'number' ? p.value.toFixed(4) : '';
            },
          },
        },
      ],
    };
  }, [shapTop15]);

  const domainDonutOption = useMemo<EChartsCoreOption | null>(() => {
    if (domainBuckets.length === 0) return null;
    return {
      backgroundColor: 'transparent',
      animationDuration: 240,
      animationDurationUpdate: 0,
      tooltip: {
        trigger: 'item',
        backgroundColor: 'rgba(14, 22, 38, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.28)',
        borderWidth: 1,
        textStyle: { color: '#F1F5F9', fontSize: 11.5 },
        formatter: (raw: unknown) => {
          const item = raw as { name?: string; value?: number; percent?: number };
          const val = typeof item?.value === 'number' ? item.value : 0;
          const pct = typeof item?.percent === 'number' ? item.percent : 0;
          return (
            `<div style="font-weight:600;margin-bottom:3px;">${escapeHtml(item?.name ?? '')}</div>` +
            `<div style="font-family:'IBM Plex Mono',monospace;">Tổng mean(|SHAP|): ${val.toFixed(4)} (${pct.toFixed(1)}%)</div>`
          );
        },
      },
      series: [
        {
          name: '4 Nhóm Miền WP04',
          type: 'pie',
          radius: ['46%', '76%'],
          center: ['50%', '50%'],
          avoidLabelOverlap: true,
          itemStyle: {
            borderColor: '#0E1626',
            borderWidth: 2,
          },
          label: {
            show: true,
            color: '#E2E8F0',
            fontSize: 10.5,
            formatter: '{d}%',
          },
          data: domainBuckets.map((b) => ({
            name: b.label,
            value: Number(b.value.toFixed(6)),
            itemStyle: { color: b.color },
          })),
        },
      ],
    };
  }, [domainBuckets]);

  useEffect(() => {
    const barInst = shapBarChartRef.current;
    if (barInst && shapBarOption) {
      barInst.setOption(shapBarOption, { notMerge: true });
    }
    const donutInst = domainDonutChartRef.current;
    if (donutInst && domainDonutOption) {
      donutInst.setOption(domainDonutOption, { notMerge: true });
    }
  }, [shapBarOption, domainDonutOption]);

  // Lightbox keyboard navigation (Escape, ArrowLeft, ArrowRight)
  const figures = summary?.whitelisted_figures ?? [];
  const lightboxIndex = lightboxFilename ? figures.indexOf(lightboxFilename) : -1;

  const stepLightbox = useCallback(
    (delta: number) => {
      if (figures.length === 0 || lightboxIndex < 0) return;
      const nextIdx = (lightboxIndex + delta + figures.length) % figures.length;
      setLightboxFilename(figures[nextIdx]);
    },
    [figures, lightboxIndex],
  );

  useEffect(() => {
    if (!lightboxFilename) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setLightboxFilename(null);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stepLightbox(-1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        stepLightbox(1);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [lightboxFilename, stepLightbox]);

  if (!xaiSupported) {
    return (
      <section className="obs-panel rounded-2xl p-6">
        <div className="flex items-start gap-3">
          <WarningCircle size={22} weight="fill" className="text-amber-400" aria-hidden="true" />
          <div>
            <h2 className="text-base font-semibold text-[#F1F5F9]">
              Dữ liệu XAI Lưu trữ WP04 chưa khả dụng
            </h2>
            <p className="mt-1 text-xs text-[#94A3B8]">
              Máy chủ báo cáo cờ <code className="text-amber-200">xai_archived_summary = false</code>. Kiểm tra thư mục <code className="text-sky-300">outputs/reports/</code> và <code className="text-sky-300">docs/reports/WP04_Summary_261123_2140.md</code>.
            </p>
          </div>
        </div>
      </section>
    );
  }

  if (loading) {
    return (
      <div className="obs-panel flex items-center gap-3 rounded-2xl p-6 text-sm text-[#94A3B8]">
        <SpinnerGap size={20} className="animate-spin text-sky-400" aria-hidden="true" />
        <span>Đang tải báo cáo XAI Glass-Box WP04 và ma trận IG tương tác...</span>
      </div>
    );
  }

  if (error || !summary) {
    return (
      <div
        role="alert"
        className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-red-500/40 bg-red-500/10 p-5 text-sm text-red-100"
      >
        <div className="flex items-start gap-3">
          <WarningCircle size={20} weight="fill" className="mt-0.5 text-red-400" aria-hidden="true" />
          <div>
            <div className="font-semibold">
              Không thể tải dữ liệu XAI ({error?.errorCode ?? 'XAI_UNAVAILABLE'})
            </div>
            <p className="mt-0.5 text-xs text-red-200/90">
              {error?.userMessage ?? 'Dữ liệu XAI không khả dụng.'}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setReloadNonce((n) => n + 1)}
          className="inline-flex items-center gap-1.5 rounded-xl border border-red-400/40 bg-red-500/20 px-3 py-1.5 text-xs font-semibold text-red-100 hover:bg-red-500/30"
        >
          <ArrowClockwise size={14} aria-hidden="true" />
          Thử tải lại
        </button>
      </div>
    );
  }

  const prov = summary.archived_provenance;
  const peakRq3Row = summary.rq3_smog_spikes_table.reduce<
    (typeof summary.rq3_smog_spikes_table)[number] | null
  >(
    (best, row) =>
      best === null || row.mae_improvement_pct > best.mae_improvement_pct
        ? row
        : best,
    null,
  );

  return (
    <div className="space-y-5">
      {/* 1. Archived WP04 Provenance & Scientific Audit Banner */}
      <section
        aria-label="Kiểm toán khoa học artifact WP04"
        className="rounded-2xl border border-amber-500/45 bg-gradient-to-br from-amber-500/12 via-[#0E1626] to-[#0E1626] p-4 shadow-lg sm:p-5"
      >
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-amber-500/25 pb-3">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-amber-400/40 bg-amber-500/15 text-amber-300">
              <ShieldWarning size={22} weight="fill" aria-hidden="true" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-semibold text-amber-100 sm:text-base">
                  Hồ sơ Kiểm toán Khoa học WP04 (Lưu trữ Đóng băng)
                </h2>
                <span className="rounded-full border border-amber-400/50 bg-amber-500/20 px-2.5 py-0.5 font-mono-tabular text-[10.5px] font-semibold text-amber-200">
                  validation_status = {prov.validation_status}
                </span>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-amber-50/90 sm:text-[13px]">
                {prov.warning_banner}
              </p>
            </div>
          </div>
        </div>

        {/* Chi tiết đối chiếu Seed, SHA-256, Preprocessing & Convergence Delta */}
        <div className="mt-3.5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <div className="rounded-xl border border-slate-700/70 bg-[#070B14]/75 p-3 text-xs">
            <div className="text-[11px] font-medium text-[#94A3B8]">
              Checkpoint WP04 (Archived XAI)
            </div>
            <div className="mt-1 font-mono-tabular font-semibold text-amber-200">
              seed = {prov.wp04_seed} · target_horizon_idx = {prov.target_horizon_idx} (t₀+1h)
            </div>
            <div
              className="mt-1 truncate font-mono-tabular text-[10.5px] text-[#CBD5E1]"
              title={prov.wp04_checkpoint_sha256}
            >
              SHA-256: {truncateHash(prov.wp04_checkpoint_sha256)}
            </div>
          </div>

          <div className="rounded-xl border border-slate-700/70 bg-[#070B14]/75 p-3 text-xs">
            <div className="text-[11px] font-medium text-[#94A3B8]">
              Serving Canonical (Tab 1 Live)
            </div>
            <div className="mt-1 font-mono-tabular font-semibold text-sky-300">
              seed = {prov.serving_canonical_patchtst_h24_seed} (chuẩn hóa s2)
            </div>
            <div
              className="mt-1 truncate font-mono-tabular text-[10.5px] text-[#CBD5E1]"
              title={prov.serving_canonical_patchtst_h24_sha256}
            >
              SHA-256: {truncateHash(prov.serving_canonical_patchtst_h24_sha256)}
            </div>
          </div>

          <div className="rounded-xl border border-slate-700/70 bg-[#070B14]/75 p-3 text-xs">
            <div className="text-[11px] font-medium text-[#94A3B8]">
              Tiền xử lý WP04 ghi nhận
            </div>
            <div className="mt-1 font-mono-tabular font-semibold text-amber-200">
              {prov.preprocessing_version}
            </div>
            <div className="mt-1 text-[10.5px] text-[#94A3B8]">
              Cột pm2.5 ở đơn vị vật lý µg/m³ (chưa qua scaler s2).
            </div>
          </div>

          <div className="rounded-xl border border-slate-700/70 bg-[#070B14]/75 p-3 text-xs">
            <div className="text-[11px] font-medium text-[#94A3B8]">
              IG Convergence Delta (thô)
            </div>
            <div className="mt-1 font-mono-tabular font-semibold text-pink-200">
              mean_convergence_delta = {prov.convergence_delta_raw.toFixed(4)}
            </div>
            <div className="mt-1 text-[10.5px] leading-snug text-[#94A3B8]">
              {prov.convergence_delta_note}
            </div>
          </div>
        </div>
      </section>

      {/* 2. Phân tách Tường minh Cohort A (IG 30 mẫu) vs Cohort B (RQ3 1,906 mẫu) + Bảng RQ3 */}
      <section className="obs-panel rounded-2xl p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
          <div className="flex items-center gap-2.5">
            <GitBranch size={19} weight="duotone" className="text-sky-400" aria-hidden="true" />
            <div>
              <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                Phân tách Hai Tập Mẫu Thực nghiệm (Cohort A vs. Cohort B) & Bảng Đối chứng RQ3
              </h3>
              <p className="text-xs text-[#94A3B8]">
                Không đánh đồng tập mẫu Integrated Gradients (30 mẫu) với tập đánh giá quy mô lớn RQ3 (1,906 cửa sổ)
              </p>
            </div>
          </div>
        </div>

        <div className="mt-3.5 grid gap-3 md:grid-cols-2">
          <div className="obs-surface rounded-xl p-3.5">
            <div className="flex items-center justify-between gap-2">
              <span className="rounded-full border border-pink-400/40 bg-pink-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-pink-200">
                Cohort A — Integrated Gradients (T0402)
              </span>
              <span className="font-mono-tabular text-[11px] text-[#94A3B8]">
                N = {summary.ig_smog_spikes.num_samples} + 30
              </span>
            </div>
            <div className="mt-2 font-mono-tabular text-xs font-semibold text-[#F1F5F9]">
              {prov.ig_cohort_definition}
            </div>
            <p className="mt-1 text-[11.5px] leading-relaxed text-[#94A3B8]">
              Lọc theo giá trị tại giờ dự báo đầu tiên <code className="text-pink-200">y[:, 0] &gt; 150 µg/m³</code> để cô lập 30 cửa sổ đỉnh bùng phát và 30 ngày bình thường (≤ 75 µg/m³) cho phân tích gradient cục bộ.
            </p>
          </div>

          <div className="obs-surface rounded-xl p-3.5">
            <div className="flex items-center justify-between gap-2">
              <span className="rounded-full border border-emerald-400/40 bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-200">
                Cohort B — Nghiệm thu RQ3 (T0403)
              </span>
              <span className="font-mono-tabular text-[11px] text-[#94A3B8]">
                N = 1,906 cửa sổ
              </span>
            </div>
            <div className="mt-2 font-mono-tabular text-xs font-semibold text-[#F1F5F9]">
              {prov.rq3_cohort_definition}
            </div>
            <p className="mt-1 text-[11.5px] leading-relaxed text-[#94A3B8]">
              Lọc mọi cửa sổ test có ít nhất 1 giờ đạt đỉnh khói mù trong toàn dải 24h <code className="text-emerald-200">any(y[0:24] &gt; 150 µg/m³)</code>, đối chiếu Đa biến vs. Đơn biến ở H ∈ &#123;1, 6, 12, 24&#125;h.
            </p>
          </div>
        </div>

        {/* Bảng 4 dòng RQ3 đọc trực tiếp từ WP04_Summary_261123_2140.md */}
        <div className="mt-4 overflow-hidden rounded-xl border border-slate-800 bg-[#070B14]/70">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-3.5 py-2.5">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#F1F5F9]">
              <Table size={15} className="text-emerald-400" aria-hidden="true" />
              Bảng Định lượng RQ3 (Cohort B · 1,906 Smog Spike windows, v3)
            </span>
            <span className="font-mono-tabular text-[11px] text-emerald-300">
              {peakRq3Row
                ? `Đạt đỉnh cải thiện tại ${peakRq3Row.horizon_label} (${peakRq3Row.mae_improvement_str} MAE / ${peakRq3Row.rmse_improvement_str} RMSE)`
                : 'Đạt đỉnh cải thiện tại H=12h (+7.13% MAE / +4.31% RMSE)'}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[720px] text-left text-xs">
              <thead className="border-b border-slate-800 bg-[#0E1626] text-[11px] uppercase tracking-wide text-[#94A3B8]">
                <tr>
                  <th className="px-3.5 py-2 font-medium">Horizon</th>
                  <th className="px-3.5 py-2 text-right font-medium">
                    MAE Đa biến (<span className="normal-case">µg/m³</span>)
                  </th>
                  <th className="px-3.5 py-2 text-right font-medium">
                    MAE Đơn biến (<span className="normal-case">µg/m³</span>)
                  </th>
                  <th className="px-3.5 py-2 text-right font-medium">Cải thiện MAE</th>
                  <th className="px-3.5 py-2 text-right font-medium">
                    RMSE Đa biến (<span className="normal-case">µg/m³</span>)
                  </th>
                  <th className="px-3.5 py-2 text-right font-medium">
                    RMSE Đơn biến (<span className="normal-case">µg/m³</span>)
                  </th>
                  <th className="px-3.5 py-2 text-right font-medium">Cải thiện RMSE</th>
                  <th className="px-3.5 py-2 font-medium">Ý nghĩa Cơ chế Dự báo</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {summary.rq3_smog_spikes_table.map((row) => {
                  const isPeakGain = row.horizon === 12;
                  return (
                    <tr
                      key={row.horizon}
                      className={
                        isPeakGain
                          ? 'bg-emerald-500/10 text-[#F1F5F9]'
                          : 'hover:bg-[#162238]/50'
                      }
                    >
                      <td className="px-3.5 py-2.5 font-mono-tabular font-semibold">
                        <span className="inline-flex items-center gap-1.5">
                          {row.horizon_label}
                          {isPeakGain && (
                            <span className="rounded-full border border-emerald-400/40 bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-200">
                              Đỉnh
                            </span>
                          )}
                        </span>
                      </td>
                      <td className="px-3.5 py-2.5 text-right font-mono-tabular">
                        {row.multivariate_mae.toFixed(2)}
                      </td>
                      <td className="px-3.5 py-2.5 text-right font-mono-tabular text-[#94A3B8]">
                        {row.univariate_mae.toFixed(2)}
                      </td>
                      <td
                        className={`px-3.5 py-2.5 text-right font-mono-tabular font-semibold ${
                          row.mae_improvement_pct >= 0
                            ? 'text-emerald-300'
                            : 'text-amber-300'
                        }`}
                      >
                        {row.mae_improvement_str}
                      </td>
                      <td className="px-3.5 py-2.5 text-right font-mono-tabular">
                        {row.multivariate_rmse.toFixed(2)}
                      </td>
                      <td className="px-3.5 py-2.5 text-right font-mono-tabular text-[#94A3B8]">
                        {row.univariate_rmse.toFixed(2)}
                      </td>
                      <td
                        className={`px-3.5 py-2.5 text-right font-mono-tabular font-semibold ${
                          row.rmse_improvement_pct >= 0
                            ? 'text-emerald-300'
                            : 'text-amber-300'
                        }`}
                      >
                        {row.rmse_improvement_str}
                      </td>
                      <td className="px-3.5 py-2.5 text-[11.5px] leading-snug text-[#CBD5E1]">
                        {row.mechanism_note}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* 3. SHAP Global Top-15 Bar + 4 Nhóm Miền Khoa học Donut */}
      <div className="grid gap-5 lg:grid-cols-12">
        <section className="obs-panel min-w-0 rounded-2xl p-4 sm:p-5 lg:col-span-7">
          <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-800/80 pb-3">
            <div className="flex items-start gap-2.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-sky-400/25 bg-[#162238] text-sky-400">
                <ChartBarHorizontal size={18} weight="duotone" aria-hidden="true" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                  SHAP Global Feature Importance — Top 15 / 31 Biến
                </h3>
                <p className="text-xs text-[#94A3B8]">
                  Tính từ <code className="text-sky-300">shap.GradientExplainer</code> (
                  <span className="font-mono-tabular">
                    num_samples={summary.shap_global.num_samples}, lookback={summary.shap_global.lookback}, seed=42
                  </span>
                  )
                </p>
              </div>
            </div>
          </div>

          <div className="mt-2 h-[370px] w-full min-w-0">
            <div ref={shapBarContainerRef} className="h-full w-full" />
          </div>
        </section>

        <section className="obs-panel flex min-w-0 flex-col justify-between rounded-2xl p-4 sm:p-5 lg:col-span-5">
          <div className="flex items-start gap-2.5 border-b border-slate-800/80 pb-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-emerald-400/25 bg-[#162238] text-emerald-400">
              <ChartDonut size={18} weight="duotone" aria-hidden="true" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                4 Nhóm Miền Khoa học WP04 (SHAP Domain Breakdown)
              </h3>
              <p className="text-xs text-[#94A3B8]">
                Phân rã chuẩn theo quy tắc <code className="text-emerald-300">shap_explainer.py</code> trên đủ 31 đặc trưng
              </p>
            </div>
          </div>

          <div className="mt-2 h-[220px] w-full min-w-0">
            <div ref={domainDonutContainerRef} className="h-full w-full" />
          </div>

          <div className="mt-2 space-y-2 border-t border-slate-800/80 pt-3">
            {domainBuckets.map((b) => (
              <div
                key={b.key}
                className="flex items-center justify-between gap-2 rounded-lg bg-[#070B14]/70 px-3 py-1.5 text-xs"
              >
                <div className="flex min-w-0 items-center gap-2">
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: b.color }}
                  />
                  <span className="truncate text-[#CBD5E1]">{b.label}</span>
                </div>
                <div className="shrink-0 font-mono-tabular text-[11.5px]">
                  <span className="font-semibold text-[#F1F5F9]">
                    {b.sharePct.toFixed(1)}%
                  </span>
                  <span className="ml-2 text-[#8A9AB2]">
                    ({b.value.toFixed(4)})
                  </span>
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* 4. La bàn gió 16 hướng (IG vs SHAP) + Bảng Top-15 IG Smog Spikes */}
      <div className="grid gap-5 lg:grid-cols-12">
        <div className="min-w-0 lg:col-span-6">
          <XaiWindRose
            igAllAttributions={summary.ig_smog_spikes.all_attributions ?? {}}
            shapGlobalImportance={summary.shap_global.global_feature_importance ?? {}}
          />
        </div>

        <section className="obs-panel flex min-w-0 flex-col rounded-2xl p-4 sm:p-5 lg:col-span-6">
          <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-800/80 pb-3">
            <div className="flex items-start gap-2.5">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-pink-400/25 bg-[#162238] text-pink-300">
                <Microscope size={18} weight="duotone" aria-hidden="true" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                  Top 15 Đặc trưng — IG Smog Spikes (Cohort A)
                </h3>
                <p className="text-xs text-[#94A3B8]">
                  Trung bình <code className="text-pink-200">|IG|</code> trên {summary.ig_smog_spikes.num_samples} đỉnh Smog Spike (đơn vị thô WP04 chưa chuẩn hóa)
                </p>
              </div>
            </div>
            <span className="rounded-full border border-pink-400/35 bg-pink-500/15 px-2.5 py-0.5 font-mono-tabular text-[10.5px] text-pink-200">
              Δ Riemann = {summary.ig_smog_spikes.mean_convergence_delta.toFixed(2)}
            </span>
          </div>

          <div className="mt-3 flex-1 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-[11px] uppercase tracking-wide text-[#94A3B8]">
                <tr>
                  <th className="py-2 pr-2 font-medium">#</th>
                  <th className="py-2 pr-3 font-medium">Đặc trưng</th>
                  <th className="py-2 pr-3 font-medium">Miền</th>
                  <th className="py-2 text-right font-medium">mean(|IG|)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {igTop15.map((row, idx) => {
                  const domain = classifyWp04Domain(row.name);
                  const maxIg = igTop15[0]?.value || 1;
                  const barPct = Math.max(3, (row.value / maxIg) * 100);
                  return (
                    <tr key={row.name} className="hover:bg-[#162238]/50">
                      <td className="py-1.5 pr-2 font-mono-tabular text-[#8A9AB2]">
                        {idx + 1}
                      </td>
                      <td className="py-1.5 pr-3 font-mono-tabular font-semibold text-[#F1F5F9]">
                        {row.name}
                      </td>
                      <td className="w-40 py-1.5 pr-3">
                        <div className="h-2 w-full overflow-hidden rounded-full bg-[#070B14]">
                          <div
                            className="h-full rounded-full"
                            style={{
                              width: `${barPct}%`,
                              backgroundColor: getDomainColor(domain),
                            }}
                          />
                        </div>
                      </td>
                      <td className="py-1.5 text-right font-mono-tabular text-pink-200">
                        {row.value.toFixed(4)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* 5. Heatmap IG Tái lập Tương tác & Đường cong 96h sample_0 */}
      <XaiHeatmap
        interactiveMatrix={summary.interactive_matrix}
        reconstructionProvenance={summary.reconstruction_provenance}
        onOpenOriginalFigure={(filename) => setLightboxFilename(filename)}
      />

      {/* 6. Bộ sưu tập 10 Biểu đồ PNG Gốc WP04 + Lightbox Modal */}
      <section className="obs-panel rounded-2xl p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-sky-400/25 bg-[#162238] text-sky-400">
              <Image size={18} weight="duotone" aria-hidden="true" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                Bộ 10 Biểu đồ PNG Gốc WP04 (Danh sách Trắng Đóng băng)
              </h3>
              <p className="text-xs text-[#94A3B8]">
                Nhấp vào bất kỳ biểu đồ nào để phóng to trong Lightbox (hỗ trợ phím <kbd className="rounded bg-[#070B14] px-1">Esc</kbd>, <kbd className="rounded bg-[#070B14] px-1">←</kbd>, <kbd className="rounded bg-[#070B14] px-1">→</kbd>)
              </p>
            </div>
          </div>

          <span className="rounded-full border border-slate-700 bg-[#070B14] px-2.5 py-1 font-mono-tabular text-[11px] text-[#CBD5E1]">
            {figures.length} tệp PNG · /api/xai/figures/*
          </span>
        </div>

        <div className="mt-4 grid gap-3.5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
          {figures.map((filename) => {
            const meta = FIGURE_CATALOG[filename] ?? {
              task: 'T0401',
              title: filename,
              caption: 'Biểu đồ lưu trữ từ gói công việc WP04.',
            };
            const url = observatoryApi.getXaiFigureUrl(filename);
            return (
              <button
                key={filename}
                type="button"
                onClick={() => setLightboxFilename(filename)}
                className="group obs-surface flex flex-col overflow-hidden rounded-xl text-left transition hover:border-sky-400/55 hover:bg-[#1D2D4A]"
              >
                <div className="relative aspect-[16/10] w-full overflow-hidden bg-slate-950">
                  <img
                    src={url}
                    alt={meta.title}
                    width={1200}
                    height={750}
                    loading="lazy"
                    decoding="async"
                    className="h-full w-full object-contain p-1 transition duration-200 group-hover:scale-[1.03]"
                  />
                  <span className="absolute left-2 top-2 rounded border border-slate-700/80 bg-[#070B14]/90 px-1.5 py-0.5 font-mono-tabular text-[10px] font-semibold text-sky-300">
                    {meta.task}
                  </span>
                  <span className="absolute bottom-2 right-2 flex h-7 w-7 items-center justify-center rounded-full bg-[#070B14]/85 text-[#CBD5E1] opacity-85 transition group-hover:bg-sky-500/30 group-hover:text-sky-100">
                    <MagnifyingGlassPlus size={14} aria-hidden="true" />
                  </span>
                </div>
                <div className="flex flex-1 flex-col justify-between p-2.5">
                  <div>
                    <div className="line-clamp-1 text-xs font-semibold text-[#F1F5F9]">
                      {meta.title}
                    </div>
                    <div className="mt-0.5 line-clamp-2 text-[11px] leading-snug text-[#94A3B8]">
                      {meta.caption}
                    </div>
                  </div>
                  <div className="mt-2 truncate font-mono-tabular text-[10px] text-[#8A9AB2]">
                    {filename}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Lightbox Modal cho 10 ảnh WP04 */}
      {lightboxFilename && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`Xem biểu đồ ${lightboxFilename}`}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-3 backdrop-blur-sm sm:p-6"
          onClick={() => setLightboxFilename(null)}
        >
          <div
            className="obs-panel flex max-h-[92vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-slate-700"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="rounded border border-sky-400/40 bg-sky-500/15 px-2 py-0.5 font-mono-tabular text-[10.5px] font-semibold text-sky-200">
                    {FIGURE_CATALOG[lightboxFilename]?.task ?? 'WP04'}
                  </span>
                  <h4 className="truncate text-sm font-semibold text-[#F1F5F9] sm:text-base">
                    {FIGURE_CATALOG[lightboxFilename]?.title ?? lightboxFilename}
                  </h4>
                </div>
                <div className="mt-0.5 truncate font-mono-tabular text-[11px] text-[#94A3B8]">
                  {lightboxFilename} · Ảnh {lightboxIndex + 1} / {figures.length}
                </div>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => stepLightbox(-1)}
                  className="obs-surface inline-flex items-center gap-1 rounded-xl px-2.5 py-1.5 text-xs font-medium text-[#CBD5E1] hover:border-sky-400/50 hover:text-[#F1F5F9]"
                >
                  <CaretLeft size={14} aria-hidden="true" />
                  Trước
                </button>
                <button
                  type="button"
                  onClick={() => stepLightbox(1)}
                  className="obs-surface inline-flex items-center gap-1 rounded-xl px-2.5 py-1.5 text-xs font-medium text-[#CBD5E1] hover:border-sky-400/50 hover:text-[#F1F5F9]"
                >
                  Sau
                  <CaretRight size={14} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  onClick={() => setLightboxFilename(null)}
                  aria-label="Đóng Lightbox"
                  className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-[#070B14] px-2.5 py-1.5 text-xs font-medium text-[#CBD5E1] hover:border-red-400/50 hover:text-red-200"
                >
                  <X size={14} aria-hidden="true" />
                  Đóng
                </button>
              </div>
            </div>

            <div className="flex flex-1 items-center justify-center overflow-auto bg-[#070B14] p-4">
              <img
                src={observatoryApi.getXaiFigureUrl(lightboxFilename)}
                alt={FIGURE_CATALOG[lightboxFilename]?.title ?? lightboxFilename}
                className="max-h-[70vh] w-auto max-w-full rounded-lg bg-white/95 object-contain p-1.5 shadow-xl"
              />
            </div>

            <div className="border-t border-slate-800 bg-[#0E1626] px-4 py-2.5 text-xs text-[#CBD5E1]">
              {FIGURE_CATALOG[lightboxFilename]?.caption ??
                'Biểu đồ phân tích giải thích mô hình WP04.'}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

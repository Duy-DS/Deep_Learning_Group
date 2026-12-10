import { useEffect, useMemo, useRef, useState } from 'react';
import * as echarts from 'echarts/core';
import {
  BarChart,
  CustomChart,
  HeatmapChart,
  LineChart,
  ScatterChart,
} from 'echarts/charts';
import {
  GridComponent,
  LegendComponent,
  TooltipComponent,
  VisualMapComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { EChartsCoreOption } from 'echarts/core';
import {
  ArrowClockwise,
  ChartBar,
  ChartLineUp,
  Cpu,
  GridFour,
  Info,
  Lightning,
  Scales,
  SpinnerGap,
  Swap,
  WarningCircle,
} from '@phosphor-icons/react';
import { ObservatoryApiError, observatoryApi } from '../api/client';
import {
  MODEL_COLORS,
  MODEL_META,
  type ArenaMetricsResponse,
  type ArenaSeriesMetadata,
  type HealthResponse,
  type ModelId,
} from '../types/observatory';
import { escapeHtml } from '../utils/html';

echarts.use([
  LineChart,
  BarChart,
  ScatterChart,
  HeatmapChart,
  CustomChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  VisualMapComponent,
  CanvasRenderer,
]);

export interface ModelArenaViewProps {
  health: HealthResponse | null;
}

type DisplayUnit = 'z_score' | 'physical';
type MetricChoice = 'mse' | 'rmse' | 'mae';

interface CustomRenderApi {
  value: (dim: number) => number;
  coord: (point: [number, number]) => [number, number];
  size?: (dataSize: [number, number]) => [number, number];
  barLayout?: (opt: {
    count: number;
    barWidth?: string | number;
    barGap?: string | number;
  }) => Array<{ offsetCenter: number; width: number }>;
}

/**
 * Quy tắc bắt buộc: chỉ cho phép vẽ error bars khi n_seeds >= 2 VÀ supports_error_bars === true.
 */
function canDrawErrorBars(series: ArenaSeriesMetadata | undefined): boolean {
  return Boolean(
    series && series.n_seeds >= 2 && series.supports_error_bars === true,
  );
}

function getMetricMeanStd(
  row: Record<string, unknown>,
  metric: MetricChoice,
  unit: DisplayUnit,
): { mean: number; std: number } {
  const suffix = unit === 'physical' ? '_ugm3' : '';
  const meanKey = `${metric}${suffix}_mean`;
  const stdKey = `${metric}${suffix}_std`;
  const rawMean = row[meanKey];
  const rawStd = row[stdKey];
  return {
    mean: typeof rawMean === 'number' && Number.isFinite(rawMean) ? rawMean : 0,
    std: typeof rawStd === 'number' && Number.isFinite(rawStd) ? rawStd : 0,
  };
}

function getMetricUnitLabel(metric: MetricChoice, unit: DisplayUnit): string {
  if (unit === 'z_score') {
    return metric === 'mse' ? 'z-score²' : 'z-score';
  }
  return metric === 'mse' ? '(µg/m³)²' : 'µg/m³';
}

function formatMetricNumber(value: number, metric: MetricChoice, unit: DisplayUnit): string {
  if (unit === 'physical' && metric === 'mse') {
    return value.toFixed(1);
  }
  if (unit === 'physical') {
    return value.toFixed(2);
  }
  return value.toFixed(4);
}

function numVal(row: Record<string, unknown>, key: string): number {
  const v = row[key];
  return typeof v === 'number' && Number.isFinite(v) ? v : 0;
}

export function ModelArenaView({ health }: ModelArenaViewProps) {
  const [metrics, setMetrics] = useState<ArenaMetricsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<ObservatoryApiError | null>(null);
  const [reloadNonce, setReloadNonce] = useState<number>(0);

  const [displayUnit, setDisplayUnit] = useState<DisplayUnit>('physical');
  const [metricChoice, setMetricChoice] = useState<MetricChoice>('mse');
  const [isCompactViewport, setIsCompactViewport] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth < 640 : false,
  );

  useEffect(() => {
    const onWinResize = () => {
      setIsCompactViewport(window.innerWidth < 640);
    };
    window.addEventListener('resize', onWinResize);
    return () => window.removeEventListener('resize', onWinResize);
  }, []);

  const ab2ContainerRef = useRef<HTMLDivElement | null>(null);
  const ab2ChartRef = useRef<echarts.ECharts | null>(null);

  const paretoContainerRef = useRef<HTMLDivElement | null>(null);
  const paretoChartRef = useRef<echarts.ECharts | null>(null);

  const ab3BarContainerRef = useRef<HTMLDivElement | null>(null);
  const ab3BarChartRef = useRef<echarts.ECharts | null>(null);

  const ftHeatmapContainerRef = useRef<HTMLDivElement | null>(null);
  const ftHeatmapChartRef = useRef<echarts.ECharts | null>(null);

  const ab1ContainerRef = useRef<HTMLDivElement | null>(null);
  const ab1ChartRef = useRef<echarts.ECharts | null>(null);

  const arenaSupported = health?.capabilities?.arena_metrics !== false;

  useEffect(() => {
    if (health && !health.capabilities.arena_metrics) {
      setLoading(false);
      return;
    }

    const controller = new AbortController();
    let cancelled = false;

    async function loadArena() {
      setLoading(true);
      setError(null);
      try {
        const res = await observatoryApi.getArenaMetrics(controller.signal);
        if (cancelled) return;
        setMetrics(res);
      } catch (err) {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ObservatoryApiError) {
          setError(err);
        } else {
          setError(
            new ObservatoryApiError({
              status: 0,
              errorCode: 'ARENA_LOAD_ERROR',
              userMessage:
                err instanceof Error
                  ? err.message
                  : 'Không thể tải dữ liệu thực nghiệm Model Arena.',
            }),
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    void loadArena();

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [health, reloadNonce]);

  // Khởi tạo 5 ECharts instances + ResizeObserver
  useEffect(() => {
    if (!metrics) return;
    const refs: Array<{
      el: HTMLDivElement | null;
      assign: (inst: echarts.ECharts | null) => void;
    }> = [
      { el: ab2ContainerRef.current, assign: (i) => { ab2ChartRef.current = i; } },
      { el: paretoContainerRef.current, assign: (i) => { paretoChartRef.current = i; } },
      { el: ab3BarContainerRef.current, assign: (i) => { ab3BarChartRef.current = i; } },
      { el: ftHeatmapContainerRef.current, assign: (i) => { ftHeatmapChartRef.current = i; } },
      { el: ab1ContainerRef.current, assign: (i) => { ab1ChartRef.current = i; } },
    ];

    const pairs: Array<{ el: HTMLDivElement; inst: echarts.ECharts }> = [];
    const observer = new ResizeObserver(() => {
      for (const pair of pairs) {
        if (pair.el.clientWidth > 0 && pair.el.clientHeight > 0) {
          pair.inst.resize({ animation: { duration: 0 } });
        }
      }
    });

    for (const item of refs) {
      if (!item.el) continue;
      const inst = echarts.init(item.el, undefined, { renderer: 'canvas' });
      item.assign(inst);
      pairs.push({ el: item.el, inst });
      observer.observe(item.el);
    }

    return () => {
      observer.disconnect();
      for (const pair of pairs) {
        pair.inst.dispose();
      }
      for (const item of refs) {
        item.assign(null);
      }
    };
  }, [metrics]);

  // 1. Ablation 2 Option (RQ1: Multi-horizon H=24..192 with error bars n_seeds=3)
  const ab2Option = useMemo<EChartsCoreOption | null>(() => {
    if (!metrics) return null;
    const group = metrics.ablation2_multi_horizon;
    const horizons = [24, 48, 96, 192];
    const xLabels = horizons.map((h) => `H=${h}h`);
    const unitLabel = getMetricUnitLabel(metricChoice, displayUnit);

    const seriesList: Array<Record<string, unknown>> = [];

    for (const s of group.series) {
      const mId = s.series_id as ModelId;
      const color = MODEL_COLORS[mId] ?? '#38BDF8';
      const byH = new Map<number, Record<string, unknown>>();
      for (const r of s.rows) {
        byH.set(Number(r.horizon), r);
      }

      const lineData = horizons.map((h) => {
        const row = byH.get(h);
        if (!row) return null;
        return getMetricMeanStd(row, metricChoice, displayUnit).mean;
      });

      seriesList.push({
        name: s.label,
        type: 'line',
        data: lineData,
        symbol: 'circle',
        symbolSize: 7,
        lineStyle: { color, width: 2.4 },
        itemStyle: { color },
      });

      if (canDrawErrorBars(s)) {
        const errData = horizons
          .map((h, idx) => {
            const row = byH.get(h);
            if (!row) return null;
            const { mean, std } = getMetricMeanStd(row, metricChoice, displayUnit);
            return [idx, mean - std, mean + std, mean, std];
          })
          .filter((d): d is number[] => d !== null);

        seriesList.push({
          name: `${s.label} (±std)`,
          type: 'custom',
          silent: true,
          tooltip: { show: false },
          renderItem: (_params: unknown, api: CustomRenderApi) => {
            const xIdx = api.value(0);
            const low = api.coord([xIdx, api.value(1)]);
            const high = api.coord([xIdx, api.value(2)]);
            const cap = 4;
            return {
              type: 'group',
              children: [
                {
                  type: 'line',
                  shape: { x1: low[0], y1: low[1], x2: high[0], y2: high[1] },
                  style: { stroke: color, lineWidth: 1.5, opacity: 0.85 },
                },
                {
                  type: 'line',
                  shape: { x1: high[0] - cap, y1: high[1], x2: high[0] + cap, y2: high[1] },
                  style: { stroke: color, lineWidth: 1.5, opacity: 0.85 },
                },
                {
                  type: 'line',
                  shape: { x1: low[0] - cap, y1: low[1], x2: low[0] + cap, y2: low[1] },
                  style: { stroke: color, lineWidth: 1.5, opacity: 0.85 },
                },
              ],
            };
          },
          data: errData,
          z: 5,
        });
      }
    }

    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        backgroundColor: 'rgba(14, 22, 38, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.28)',
        borderWidth: 1,
        textStyle: { color: '#F1F5F9', fontSize: 11.5 },
        formatter: (raw: unknown) => {
          const list = Array.isArray(raw) ? raw : [];
          if (list.length === 0) return '';
          const first = list[0] as { dataIndex?: number; axisValue?: string };
          const hIdx = typeof first.dataIndex === 'number' ? first.dataIndex : 0;
          const hVal = horizons[hIdx] ?? 24;
          const lines = [
            `<div style="font-weight:600;margin-bottom:5px;border-bottom:1px solid rgba(148,163,184,0.2);padding-bottom:3px;">Tầm dự báo H = ${hVal}h (${escapeHtml(unitLabel)}) · n_seeds = 3</div>`,
          ];
          for (const s of group.series) {
            const row = s.rows.find((r) => Number(r.horizon) === hVal);
            if (!row) continue;
            const { mean, std } = getMetricMeanStd(row, metricChoice, displayUnit);
            const color = MODEL_COLORS[s.series_id as ModelId] ?? '#38BDF8';
            lines.push(
              `<div style="display:flex;justify-content:space-between;gap:14px;margin:2px 0;">` +
                `<span><span style="display:inline-block;width:8px;height:8px;border-radius:999px;background:${escapeHtml(color)};margin-right:6px;"></span>${escapeHtml(s.label)}</span>` +
                `<span style="font-family:'IBM Plex Mono',monospace;font-weight:600;">${formatMetricNumber(mean, metricChoice, displayUnit)} ± ${formatMetricNumber(std, metricChoice, displayUnit)}</span>` +
                `</div>`,
            );
          }
          return lines.join('');
        },
      },
      legend: {
        top: 4,
        data: group.series.map((s) => s.label),
        textStyle: { color: '#CBD5E1', fontSize: 11 },
      },
      grid: {
        left: 60,
        right: 22,
        top: 44,
        bottom: 34,
      },
      xAxis: {
        type: 'category',
        data: xLabels,
        axisLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.25)' } },
        axisLabel: { color: '#CBD5E1', fontSize: 11, fontFamily: 'IBM Plex Mono, monospace' },
      },
      yAxis: {
        type: 'value',
        name: `${metricChoice.toUpperCase()} (${unitLabel})`,
        nameTextStyle: { color: '#94A3B8', fontSize: 10.5 },
        splitLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.1)', type: 'dashed' } },
        axisLabel: { color: '#94A3B8', fontSize: 10.5 },
      },
      series: seriesList,
    };
  }, [metrics, metricChoice, displayUnit]);

  // 2. Ablation 3 Pareto Scatter (Train Time vs MSE, bubble = Peak VRAM)
  const paretoOption = useMemo<EChartsCoreOption | null>(() => {
    if (!metrics) return null;
    const group = metrics.ablation3_probsparse_vs_full;
    const mseUnit = getMetricUnitLabel('mse', displayUnit);

    const seriesList = group.series.map((s) => {
      const isProb = s.series_id === 'probsparse';
      const color = isProb ? '#A78BFA' : '#FB923C';
      const shortPrefix = isProb ? 'ProbSparse O(L ln L)' : 'Full Attention O(L²)';
      return {
        name: `${shortPrefix} (${s.model_variant})`,
        type: 'scatter' as const,
        data: s.rows.map((row) => {
          const { mean, std } = getMetricMeanStd(row, 'mse', displayUnit);
          const timeSec = numVal(row, 'train_time_sec');
          const vramMb = numVal(row, 'peak_vram_mb');
          const h = Number(row.horizon);
          return {
            value: [timeSec, mean, vramMb, h, std],
            name: `H=${h}h`,
            rowMeta: row,
          };
        }),
        symbolSize: (val: number[]) => {
          const vram = val[2] ?? 1000;
          return Math.max(18, Math.min(44, Math.sqrt(vram) * 0.85));
        },
        itemStyle: {
          color,
          opacity: 0.85,
          borderColor: '#F8FAFC',
          borderWidth: 1.2,
        },
        label: {
          show: true,
          position: 'top' as const,
          color: '#E2E8F0',
          fontSize: 10,
          fontFamily: 'IBM Plex Mono, monospace',
          formatter: (raw: unknown) => {
            const p = raw as { data?: { name?: string } };
            return p?.data?.name ?? '';
          },
        },
      };
    });

    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'item',
        backgroundColor: 'rgba(14, 22, 38, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.28)',
        borderWidth: 1,
        textStyle: { color: '#F1F5F9', fontSize: 11.5 },
        formatter: (raw: unknown) => {
          const p = raw as {
            seriesName?: string;
            data?: { value?: number[]; rowMeta?: Record<string, unknown> };
          };
          const v = p?.data?.value ?? [];
          const row = p?.data?.rowMeta ?? {};
          return (
            `<div style="font-weight:600;margin-bottom:4px;">${escapeHtml(p?.seriesName ?? '')} · H=${escapeHtml(v[3] ?? '')}h</div>` +
            `<div>Thời gian huấn luyện: <strong style="font-family:'IBM Plex Mono',monospace;">${Number(v[0] ?? 0).toFixed(1)} s</strong></div>` +
            `<div>MSE: <strong style="font-family:'IBM Plex Mono',monospace;">${formatMetricNumber(Number(v[1] ?? 0), 'mse', displayUnit)} ± ${formatMetricNumber(Number(v[4] ?? 0), 'mse', displayUnit)} ${escapeHtml(mseUnit)}</strong></div>` +
            `<div>Peak VRAM: <strong style="font-family:'IBM Plex Mono',monospace;">${Number(v[2] ?? 0).toFixed(1)} MB</strong></div>` +
            `<div style="color:#34D399;margin-top:2px;">Tăng tốc: ${escapeHtml(row.speedup_ratio ?? '')} · Tiết kiệm VRAM: ${numVal(row, 'vram_saved_pct').toFixed(2)}%</div>`
          );
        },
      },
      legend: {
        top: 0,
        left: 6,
        itemGap: 6,
        textStyle: { color: '#CBD5E1', fontSize: 10 },
      },
      grid: {
        left: 62,
        right: 24,
        top: 76,
        bottom: 40,
      },
      xAxis: {
        type: 'value',
        name: 'Thời gian huấn luyện (giây)',
        nameLocation: 'middle',
        nameGap: 25,
        nameTextStyle: { color: '#94A3B8', fontSize: 10.5 },
        splitLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.1)', type: 'dashed' } },
        axisLabel: { color: '#94A3B8', fontSize: 10 },
      },
      yAxis: {
        type: 'value',
        name: `MSE (${mseUnit})`,
        nameTextStyle: { color: '#94A3B8', fontSize: 10.5 },
        scale: true,
        splitLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.1)', type: 'dashed' } },
        axisLabel: { color: '#94A3B8', fontSize: 10 },
      },
      series: seriesList,
    };
  }, [metrics, displayUnit]);

  // 3. Ablation 3 Side-by-side Bar (ProbSparse vs Full Attention, with error bars)
  const ab3BarOption = useMemo<EChartsCoreOption | null>(() => {
    if (!metrics) return null;
    const group = metrics.ablation3_probsparse_vs_full;
    const horizons = [96, 192];
    const unitLabel = getMetricUnitLabel(metricChoice, displayUnit);
    const probSeries = group.series.find((s) => s.series_id === 'probsparse');
    const fullSeries = group.series.find((s) => s.series_id === 'full_attention');
    if (!probSeries || !fullSeries) return null;

    const getVal = (s: ArenaSeriesMetadata, h: number) => {
      const row = s.rows.find((r) => Number(r.horizon) === h);
      return row ? getMetricMeanStd(row, metricChoice, displayUnit) : { mean: 0, std: 0 };
    };

    const seriesList: Array<Record<string, unknown>> = [
      {
        name: probSeries.model_variant,
        type: 'bar',
        barWidth: '28%',
        barGap: '20%',
        data: horizons.map((h) => getVal(probSeries, h).mean),
        itemStyle: { color: '#A78BFA', borderRadius: [4, 4, 0, 0] },
      },
      {
        name: fullSeries.model_variant,
        type: 'bar',
        barWidth: '28%',
        barGap: '20%',
        data: horizons.map((h) => getVal(fullSeries, h).mean),
        itemStyle: { color: '#FB923C', borderRadius: [4, 4, 0, 0] },
      },
    ];

    const addGroupedBarError = (
      s: ArenaSeriesMetadata,
      barIdx: number,
      color: string,
    ) => {
      if (!canDrawErrorBars(s)) return;
      seriesList.push({
        name: `${s.model_variant} (±std)`,
        type: 'custom',
        silent: true,
        tooltip: { show: false },
        renderItem: (_params: unknown, api: CustomRenderApi) => {
          const xIdx = api.value(0);
          const low = api.coord([xIdx, api.value(1)]);
          const high = api.coord([xIdx, api.value(2)]);
          let offset = 0;
          if (api.barLayout) {
            const layout = api.barLayout({ count: 2, barWidth: '28%', barGap: '20%' });
            offset = layout[barIdx]?.offsetCenter ?? 0;
          } else if (api.size) {
            const catW = api.size([1, 0])[0];
            offset = (barIdx === 0 ? -0.17 : 0.17) * catW;
          }
          const cx = low[0] + offset;
          return {
            type: 'group',
            children: [
              {
                type: 'line',
                shape: { x1: cx, y1: low[1], x2: cx, y2: high[1] },
                style: { stroke: color, lineWidth: 1.6 },
              },
              {
                type: 'line',
                shape: { x1: cx - 4, y1: high[1], x2: cx + 4, y2: high[1] },
                style: { stroke: color, lineWidth: 1.6 },
              },
              {
                type: 'line',
                shape: { x1: cx - 4, y1: low[1], x2: cx + 4, y2: low[1] },
                style: { stroke: color, lineWidth: 1.6 },
              },
            ],
          };
        },
        data: horizons.map((h, idx) => {
          const { mean, std } = getVal(s, h);
          return [idx, mean - std, mean + std];
        }),
        z: 5,
      });
    };

    addGroupedBarError(probSeries, 0, '#DDD6FE');
    addGroupedBarError(fullSeries, 1, '#FED7AA');

    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: 'rgba(14, 22, 38, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.28)',
        borderWidth: 1,
        textStyle: { color: '#F1F5F9', fontSize: 11.5 },
        formatter: (raw: unknown) => {
          const list = Array.isArray(raw) ? raw : [];
          const first = list[0] as { dataIndex?: number } | undefined;
          const idx = typeof first?.dataIndex === 'number' ? first.dataIndex : 0;
          const hVal = horizons[idx] ?? 96;
          const p = getVal(probSeries, hVal);
          const f = getVal(fullSeries, hVal);
          return (
            `<div style="font-weight:600;margin-bottom:5px;border-bottom:1px solid rgba(148,163,184,0.2);padding-bottom:3px;">Informer · H = ${hVal}h (${escapeHtml(unitLabel)}) · n_seeds = 3</div>` +
            `<div style="display:flex;justify-content:space-between;gap:14px;margin:2px 0;">` +
            `<span style="color:#DDD6FE;">${escapeHtml(probSeries.model_variant)}</span>` +
            `<span style="font-family:'IBM Plex Mono',monospace;font-weight:600;">${formatMetricNumber(p.mean, metricChoice, displayUnit)} ± ${formatMetricNumber(p.std, metricChoice, displayUnit)}</span>` +
            `</div>` +
            `<div style="display:flex;justify-content:space-between;gap:14px;margin:2px 0;">` +
            `<span style="color:#FED7AA;">${escapeHtml(fullSeries.model_variant)}</span>` +
            `<span style="font-family:'IBM Plex Mono',monospace;font-weight:600;">${formatMetricNumber(f.mean, metricChoice, displayUnit)} ± ${formatMetricNumber(f.std, metricChoice, displayUnit)}</span>` +
            `</div>`
          );
        },
      },
      legend: {
        top: 0,
        itemGap: 6,
        data: [probSeries.model_variant, fullSeries.model_variant],
        textStyle: { color: '#CBD5E1', fontSize: 10 },
      },
      grid: {
        left: 60,
        right: 20,
        top: 64,
        bottom: 34,
      },
      xAxis: {
        type: 'category',
        data: horizons.map((h) => `H=${h}h`),
        axisLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.25)' } },
        axisLabel: { color: '#CBD5E1', fontSize: 11, fontFamily: 'IBM Plex Mono, monospace' },
      },
      yAxis: {
        type: 'value',
        name: `${metricChoice.toUpperCase()} (${unitLabel})`,
        nameTextStyle: { color: '#94A3B8', fontSize: 10.5 },
        splitLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.1)', type: 'dashed' } },
        axisLabel: { color: '#94A3B8', fontSize: 10 },
      },
      series: seriesList,
    };
  }, [metrics, metricChoice, displayUnit]);

  // 4. Fine-Tune by Station Heatmap (12 stations × 4 models, ZERO error bars)
  const ftHeatmapOption = useMemo<EChartsCoreOption | null>(() => {
    if (!metrics) return null;
    const group = metrics.finetune_by_station;
    const modelOrder = ['patchtst', 'informer', 'dlinear', 'lstm'];
    const orderedSeries = modelOrder
      .map((m) => group.series.find((s) => s.series_id === `finetune_station_${m}`))
      .filter((s): s is ArenaSeriesMetadata => Boolean(s));

    if (orderedSeries.length === 0) return null;
    const stationNames = orderedSeries[0].rows.map((r) => String(r.station));
    const mseUnit = getMetricUnitLabel('mse', displayUnit);

    const dataCells: Array<{
      value: [number, number, number];
      rowMeta: Record<string, unknown>;
    }> = [];

    orderedSeries.forEach((s, yIdx) => {
      const byStation = new Map<string, Record<string, unknown>>();
      for (const r of s.rows) {
        byStation.set(String(r.station), r);
      }
      stationNames.forEach((st, xIdx) => {
        const row = byStation.get(st);
        const pct = row ? numVal(row, 'mse_improvement_pct') : 0;
        dataCells.push({
          value: [xIdx, yIdx, pct],
          rowMeta: row ?? {},
        });
      });
    });

    return {
      backgroundColor: 'transparent',
      tooltip: {
        position: 'top',
        backgroundColor: 'rgba(14, 22, 38, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.28)',
        borderWidth: 1,
        textStyle: { color: '#F1F5F9', fontSize: 11.5 },
        formatter: (raw: unknown) => {
          const p = raw as {
            data?: { value?: [number, number, number]; rowMeta?: Record<string, unknown> };
          };
          const val = p?.data?.value;
          const r = p?.data?.rowMeta ?? {};
          if (!val) return '';
          const st = stationNames[val[0]] ?? '';
          const mId = modelOrder[val[1]] as ModelId;
          const mLabel = MODEL_META[mId]?.label ?? mId;
          const beforeKey = displayUnit === 'physical' ? 'before_mse_ugm3' : 'before_mse';
          const afterKey = displayUnit === 'physical' ? 'after_mse_ugm3' : 'after_mse';
          const beforeVal = numVal(r, beforeKey);
          const afterVal = numVal(r, afterKey);
          const impPct = val[2];
          return (
            `<div style="font-weight:600;margin-bottom:4px;">${escapeHtml(mLabel)} · Trạm ${escapeHtml(st)} (n_seeds=1)</div>` +
            `<div>Trước FT: <span style="font-family:'IBM Plex Mono',monospace;">${formatMetricNumber(beforeVal, 'mse', displayUnit)} ${escapeHtml(mseUnit)}</span></div>` +
            `<div>Sau FT: <span style="font-family:'IBM Plex Mono',monospace;">${formatMetricNumber(afterVal, 'mse', displayUnit)} ${escapeHtml(mseUnit)}</span></div>` +
            `<div style="margin-top:3px;font-weight:600;color:${impPct > 0 ? '#34D399' : impPct < 0 ? '#FCA5A5' : '#CBD5E1'};">Cải thiện MSE: ${impPct >= 0 ? '+' : ''}${impPct.toFixed(3)}% (${r.improved ? 'Cải thiện' : 'Không tăng'})</div>`
          );
        },
      },
      grid: {
        left: isCompactViewport ? 62 : 88,
        right: isCompactViewport ? 10 : 26,
        top: 18,
        bottom: 76,
      },
      xAxis: {
        type: 'category',
        data: stationNames,
        axisLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.25)' } },
        axisLabel: {
          color: '#CBD5E1',
          fontSize: isCompactViewport ? 9.5 : 10.5,
          rotate: 28,
        },
      },
      yAxis: {
        type: 'category',
        data: modelOrder.map((m) => MODEL_META[m as ModelId]?.label ?? m),
        axisLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.25)' } },
        axisLabel: {
          color: '#F1F5F9',
          fontSize: isCompactViewport ? 10 : 11,
          fontWeight: 600,
        },
      },
      visualMap: {
        min: -2.0,
        max: 2.0,
        calculable: false,
        orient: 'horizontal',
        left: 'center',
        bottom: 4,
        text: ['+2.0% MSE', '-2.0% MSE'],
        textStyle: { color: '#94A3B8', fontSize: 10 },
        inRange: {
          color: ['#DC2626', '#7F1D1D', '#1E293B', '#059669', '#34D399'],
        },
      },
      series: [
        {
          name: 'MSE Improvement %',
          type: 'heatmap',
          data: dataCells,
          label: {
            show: true,
            color: '#F8FAFC',
            fontSize: isCompactViewport ? 8.5 : 10,
            fontFamily: 'IBM Plex Mono, monospace',
            formatter: (raw: unknown) => {
              const p = raw as { data?: { value?: [number, number, number] } };
              const v = p?.data?.value?.[2];
              if (typeof v !== 'number') return '';
              if (isCompactViewport) {
                return `${v >= 0 ? '+' : ''}${v.toFixed(1)}`;
              }
              return `${v >= 0 ? '+' : ''}${v.toFixed(2)}%`;
            },
          },
          itemStyle: {
            borderColor: '#070B14',
            borderWidth: 1.5,
          },
        },
      ],
    };
  }, [metrics, displayUnit, isCompactViewport]);

  // 5. Ablation 1 Grouped Bar (Multivar s2 vs Univar s2_uni at H=24, error bars n_seeds=3)
  const ab1Option = useMemo<EChartsCoreOption | null>(() => {
    if (!metrics) return null;
    const group = metrics.ablation1_multivar_vs_univar;
    const multiSeries = group.series.find((s) => s.series_id === 'multivariate');
    const uniSeries = group.series.find((s) => s.series_id === 'univariate');
    if (!multiSeries || !uniSeries) return null;

    const modelOrder: ModelId[] = ['patchtst', 'informer', 'dlinear', 'lstm'];
    const unitLabel = getMetricUnitLabel(metricChoice, displayUnit);

    const getRow = (s: ArenaSeriesMetadata, mId: ModelId) =>
      s.rows.find((r) => String(r.model).toLowerCase() === mId);

    const seriesList: Array<Record<string, unknown>> = [
      {
        name: `Multivariate D=31 (scaler ${multiSeries.scaler_ref})`,
        type: 'bar',
        barWidth: '28%',
        barGap: '20%',
        data: modelOrder.map((m) => {
          const row = getRow(multiSeries, m);
          return row ? getMetricMeanStd(row, metricChoice, displayUnit).mean : 0;
        }),
        itemStyle: { color: '#38BDF8', borderRadius: [4, 4, 0, 0] },
      },
      {
        name: `Univariate D=1 (scaler ${uniSeries.scaler_ref})`,
        type: 'bar',
        barWidth: '28%',
        barGap: '20%',
        data: modelOrder.map((m) => {
          const row = getRow(uniSeries, m);
          return row ? getMetricMeanStd(row, metricChoice, displayUnit).mean : 0;
        }),
        itemStyle: { color: '#FBBF24', borderRadius: [4, 4, 0, 0] },
      },
    ];

    const addBarErr = (s: ArenaSeriesMetadata, barIdx: number, color: string) => {
      if (!canDrawErrorBars(s)) return;
      seriesList.push({
        name: `${s.series_id} (±std)`,
        type: 'custom',
        silent: true,
        tooltip: { show: false },
        renderItem: (_params: unknown, api: CustomRenderApi) => {
          const xIdx = api.value(0);
          const low = api.coord([xIdx, api.value(1)]);
          const high = api.coord([xIdx, api.value(2)]);
          let offset = 0;
          if (api.barLayout) {
            const layout = api.barLayout({ count: 2, barWidth: '28%', barGap: '20%' });
            offset = layout[barIdx]?.offsetCenter ?? 0;
          } else if (api.size) {
            const catW = api.size([1, 0])[0];
            offset = (barIdx === 0 ? -0.17 : 0.17) * catW;
          }
          const cx = low[0] + offset;
          return {
            type: 'group',
            children: [
              {
                type: 'line',
                shape: { x1: cx, y1: low[1], x2: cx, y2: high[1] },
                style: { stroke: color, lineWidth: 1.6 },
              },
              {
                type: 'line',
                shape: { x1: cx - 4, y1: high[1], x2: cx + 4, y2: high[1] },
                style: { stroke: color, lineWidth: 1.6 },
              },
              {
                type: 'line',
                shape: { x1: cx - 4, y1: low[1], x2: cx + 4, y2: low[1] },
                style: { stroke: color, lineWidth: 1.6 },
              },
            ],
          };
        },
        data: modelOrder.map((m, idx) => {
          const row = getRow(s, m);
          const { mean, std } = row
            ? getMetricMeanStd(row, metricChoice, displayUnit)
            : { mean: 0, std: 0 };
          return [idx, mean - std, mean + std];
        }),
        z: 5,
      });
    };

    addBarErr(multiSeries, 0, '#BAE6FD');
    addBarErr(uniSeries, 1, '#FDE68A');

    return {
      backgroundColor: 'transparent',
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: 'rgba(14, 22, 38, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.28)',
        borderWidth: 1,
        textStyle: { color: '#F1F5F9', fontSize: 11.5 },
        formatter: (raw: unknown) => {
          const list = Array.isArray(raw) ? raw : [];
          const first = list[0] as { dataIndex?: number } | undefined;
          const idx = typeof first?.dataIndex === 'number' ? first.dataIndex : 0;
          const mId = modelOrder[idx] ?? 'patchtst';
          const mRow = getRow(multiSeries, mId);
          const uRow = getRow(uniSeries, mId);
          const mStat = mRow ? getMetricMeanStd(mRow, metricChoice, displayUnit) : { mean: 0, std: 0 };
          const uStat = uRow ? getMetricMeanStd(uRow, metricChoice, displayUnit) : { mean: 0, std: 0 };
          return (
            `<div style="font-weight:600;margin-bottom:5px;border-bottom:1px solid rgba(148,163,184,0.2);padding-bottom:3px;">${escapeHtml(MODEL_META[mId].label)} · H = 24h (${escapeHtml(unitLabel)}) · n_seeds = 3</div>` +
            `<div style="display:flex;justify-content:space-between;gap:14px;margin:2px 0;">` +
            `<span style="color:#7DD3FC;">Multivariate D=31 (${escapeHtml(multiSeries.scaler_ref)})</span>` +
            `<span style="font-family:'IBM Plex Mono',monospace;font-weight:600;">${formatMetricNumber(mStat.mean, metricChoice, displayUnit)} ± ${formatMetricNumber(mStat.std, metricChoice, displayUnit)}</span>` +
            `</div>` +
            `<div style="display:flex;justify-content:space-between;gap:14px;margin:2px 0;">` +
            `<span style="color:#FDE68A;">Univariate D=1 (${escapeHtml(uniSeries.scaler_ref)})</span>` +
            `<span style="font-family:'IBM Plex Mono',monospace;font-weight:600;">${formatMetricNumber(uStat.mean, metricChoice, displayUnit)} ± ${formatMetricNumber(uStat.std, metricChoice, displayUnit)}</span>` +
            `</div>`
          );
        },
      },
      legend: {
        top: 0,
        itemGap: 6,
        data: [
          `Multivariate D=31 (scaler ${multiSeries.scaler_ref})`,
          `Univariate D=1 (scaler ${uniSeries.scaler_ref})`,
        ],
        textStyle: { color: '#CBD5E1', fontSize: 10.5 },
      },
      grid: {
        left: 60,
        right: 22,
        top: 62,
        bottom: 34,
      },
      xAxis: {
        type: 'category',
        data: modelOrder.map((m) => MODEL_META[m].label),
        axisLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.25)' } },
        axisLabel: { color: '#F1F5F9', fontSize: 11, fontWeight: 600 },
      },
      yAxis: {
        type: 'value',
        name: `${metricChoice.toUpperCase()} (${unitLabel})`,
        nameTextStyle: { color: '#94A3B8', fontSize: 10.5 },
        splitLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.1)', type: 'dashed' } },
        axisLabel: { color: '#94A3B8', fontSize: 10 },
      },
      series: seriesList,
    };
  }, [metrics, metricChoice, displayUnit]);

  // Áp dụng các ECharts options
  useEffect(() => {
    if (ab2ChartRef.current && ab2Option) {
      ab2ChartRef.current.setOption(ab2Option, { notMerge: true });
    }
    if (paretoChartRef.current && paretoOption) {
      paretoChartRef.current.setOption(paretoOption, { notMerge: true });
    }
    if (ab3BarChartRef.current && ab3BarOption) {
      ab3BarChartRef.current.setOption(ab3BarOption, { notMerge: true });
    }
    if (ftHeatmapChartRef.current && ftHeatmapOption) {
      ftHeatmapChartRef.current.setOption(ftHeatmapOption, { notMerge: true });
    }
    if (ab1ChartRef.current && ab1Option) {
      ab1ChartRef.current.setOption(ab1Option, { notMerge: true });
    }
  }, [ab2Option, paretoOption, ab3BarOption, ftHeatmapOption, ab1Option]);

  if (!arenaSupported) {
    return (
      <section className="obs-panel rounded-2xl p-6">
        <div className="flex items-start gap-3">
          <WarningCircle size={22} weight="fill" className="text-amber-400" aria-hidden="true" />
          <div>
            <h2 className="text-base font-semibold text-[#F1F5F9]">
              Dữ liệu Model Arena chưa khả dụng
            </h2>
            <p className="mt-1 text-xs text-[#94A3B8]">
              Cờ <code className="text-amber-200">arena_metrics = false</code>. Kiểm tra 5 tệp CSV tại <code className="text-sky-300">outputs/ablation/</code> và <code className="text-sky-300">outputs/reports/</code>.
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
        <span>Đang tải 5 nhóm bảng chỉ số thực nghiệm WP03/T0601...</span>
      </div>
    );
  }

  if (error || !metrics) {
    return (
      <div
        role="alert"
        className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-red-500/40 bg-red-500/10 p-5 text-sm text-red-100"
      >
        <div className="flex items-start gap-3">
          <WarningCircle size={20} weight="fill" className="mt-0.5 text-red-400" aria-hidden="true" />
          <div>
            <div className="font-semibold">
              Không thể tải Model Arena ({error?.errorCode ?? 'ARENA_UNAVAILABLE'})
            </div>
            <p className="mt-0.5 text-xs text-red-200/90">
              {error?.userMessage ?? 'Dữ liệu thực nghiệm không khả dụng.'}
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

  const mseUnit = getMetricUnitLabel('mse', displayUnit);
  const linearUnit = getMetricUnitLabel('rmse', displayUnit);
  const metricUnit = getMetricUnitLabel(metricChoice, displayUnit);
  const targetScale =
    metrics.ablation2_multi_horizon.series[0]?.target_scale_ugm3 ?? 80.6958;

  const ftByModelRows = metrics.finetune_by_model.series[0]?.rows ?? [];
  const ab3Prob = metrics.ablation3_probsparse_vs_full.series.find(
    (s) => s.series_id === 'probsparse',
  );
  const ab3Full = metrics.ablation3_probsparse_vs_full.series.find(
    (s) => s.series_id === 'full_attention',
  );
  const ab1Multi = metrics.ablation1_multivar_vs_univar.series.find(
    (s) => s.series_id === 'multivariate',
  );
  const ab1Uni = metrics.ablation1_multivar_vs_univar.series.find(
    (s) => s.series_id === 'univariate',
  );

  return (
    <div className="space-y-5">
      {/* Thanh Điều khiển Đơn vị & Chỉ số Toàn cục của Model Arena */}
      <section className="obs-panel rounded-2xl p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-sky-400/25 bg-[#162238] text-sky-400">
              <Scales size={21} weight="duotone" aria-hidden="true" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                Model Arena — Thực nghiệm Đối chứng Ablation & Transfer Learning (RQ1–RQ3)
              </h2>
              <p className="text-xs text-[#94A3B8]">
                Quy đổi vật lý theo chuẩn <code className="text-sky-300">target_scale = {targetScale.toFixed(4)} µg/m³</code>: MSE vật lý có đơn vị{' '}
                <strong className="text-sky-200">(µg/m³)²</strong>, RMSE/MAE có đơn vị <strong className="text-sky-200">µg/m³</strong>.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {/* Bộ chuyển đơn vị z-score vs Vật lý (µg/m³) */}
            <div
              className="inline-flex rounded-xl border border-slate-800 bg-[#070B14] p-1"
              role="group"
              aria-label="Chuyển đơn vị đo lường"
            >
              <button
                type="button"
                onClick={() => setDisplayUnit('z_score')}
                aria-pressed={displayUnit === 'z_score'}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  displayUnit === 'z_score'
                    ? 'bg-violet-500/25 text-violet-200 ring-1 ring-violet-400/50'
                    : 'text-[#94A3B8] hover:text-[#F1F5F9]'
                }`}
              >
                <Swap size={13} aria-hidden="true" />
                Chuẩn hóa (z-score)
              </button>
              <button
                type="button"
                onClick={() => setDisplayUnit('physical')}
                aria-pressed={displayUnit === 'physical'}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  displayUnit === 'physical'
                    ? 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/50'
                    : 'text-[#94A3B8] hover:text-[#F1F5F9]'
                }`}
              >
                <Swap size={13} aria-hidden="true" />
                Vật lý (µg/m³ / (µg/m³)²)
              </button>
            </div>

            {/* Chọn chỉ số biểu đồ */}
            <div
              className="inline-flex rounded-xl border border-slate-800 bg-[#070B14] p-1"
              role="group"
              aria-label="Chọn chỉ số hiển thị biểu đồ"
            >
              {(['mse', 'rmse', 'mae'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setMetricChoice(m)}
                  aria-pressed={metricChoice === m}
                  className={`rounded-lg px-2.5 py-1.5 font-mono-tabular text-xs font-semibold uppercase transition ${
                    metricChoice === m
                      ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/50'
                      : 'text-[#94A3B8] hover:text-[#F1F5F9]'
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Panel 1 (RQ1): Ablation 2 — Độ suy giảm đa tầm nhìn H=24..192 (n_seeds=3, CÓ error bars) */}
      <section className="obs-panel min-w-0 rounded-2xl p-4 sm:p-5">
        <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-800/80 pb-3">
          <div className="flex items-start gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-sky-400/25 bg-[#162238] text-sky-400">
              <ChartLineUp size={18} weight="duotone" aria-hidden="true" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                {metrics.ablation2_multi_horizon.title}
              </h3>
              <p className="text-xs text-[#94A3B8]">
                {metrics.ablation2_multi_horizon.description} · Đang hiển thị{' '}
                <strong className="text-sky-200">
                  {metricChoice.toUpperCase()} ({metricUnit})
                </strong>{' '}
                kèm thanh sai số ±std (3 seeds: 42, 1024, 2026)
              </p>
            </div>
          </div>
          <span className="rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-0.5 font-mono-tabular text-[10.5px] font-medium text-emerald-200">
            n_seeds = 3 · supports_error_bars = true
          </span>
        </div>

        <div className="mt-3 h-[340px] w-full min-w-0">
          <div ref={ab2ContainerRef} className="h-full w-full" />
        </div>

        {/* Bảng chi tiết H=24..192 */}
        <div className="mt-4 overflow-x-auto rounded-xl border border-slate-800 bg-[#070B14]/70">
          <table className="w-full min-w-[780px] text-left text-xs">
            <thead className="border-b border-slate-800 bg-[#0E1626] text-[11px] uppercase tracking-wide text-[#94A3B8]">
              <tr>
                <th className="px-3.5 py-2 font-medium">Horizon</th>
                <th className="px-3.5 py-2 font-medium">Mô hình</th>
                <th className="px-3.5 py-2 text-right font-medium">Params</th>
                <th className="px-3.5 py-2 text-right font-medium">
                  MSE (<span className="normal-case">{mseUnit}</span>)
                </th>
                <th className="px-3.5 py-2 text-right font-medium">
                  RMSE (<span className="normal-case">{linearUnit}</span>)
                </th>
                <th className="px-3.5 py-2 text-right font-medium">
                  MAE (<span className="normal-case">{linearUnit}</span>)
                </th>
                <th className="px-3.5 py-2 text-right font-medium">Train Time</th>
                <th className="px-3.5 py-2 text-right font-medium">Peak VRAM</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {[24, 48, 96, 192].flatMap((h) =>
                metrics.ablation2_multi_horizon.series.map((s) => {
                  const row = s.rows.find((r) => Number(r.horizon) === h);
                  if (!row) return null;
                  const mse = getMetricMeanStd(row, 'mse', displayUnit);
                  const rmse = getMetricMeanStd(row, 'rmse', displayUnit);
                  const mae = getMetricMeanStd(row, 'mae', displayUnit);
                  const color = MODEL_COLORS[s.series_id as ModelId] ?? '#38BDF8';
                  return (
                    <tr key={`${h}-${s.series_id}`} className="hover:bg-[#162238]/50">
                      <td className="px-3.5 py-2 font-mono-tabular font-semibold text-[#CBD5E1]">
                        H={h}h
                      </td>
                      <td className="px-3.5 py-2">
                        <span className="inline-flex items-center gap-1.5 font-semibold text-[#F1F5F9]">
                          <span
                            className="h-2 w-2 rounded-full"
                            style={{ backgroundColor: color }}
                          />
                          {s.label}
                        </span>
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-[#94A3B8]">
                        {numVal(row, 'trainable_params').toLocaleString('en-US')}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-[#F1F5F9]">
                        {formatMetricNumber(mse.mean, 'mse', displayUnit)} ±{' '}
                        {formatMetricNumber(mse.std, 'mse', displayUnit)}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-[#CBD5E1]">
                        {formatMetricNumber(rmse.mean, 'rmse', displayUnit)} ±{' '}
                        {formatMetricNumber(rmse.std, 'rmse', displayUnit)}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-[#CBD5E1]">
                        {formatMetricNumber(mae.mean, 'mae', displayUnit)} ±{' '}
                        {formatMetricNumber(mae.std, 'mae', displayUnit)}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-[#94A3B8]">
                        {numVal(row, 'train_time_mean_sec').toFixed(1)} s
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-[#94A3B8]">
                        {numVal(row, 'peak_vram_max_mb').toFixed(1)} MB
                      </td>
                    </tr>
                  );
                }),
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Panel 2 (RQ2 Kiến trúc): Ablation 3 — ProbSparse vs Full Attention (Pareto + Comparison) */}
      <section className="obs-panel min-w-0 rounded-2xl p-4 sm:p-5">
        <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-800/80 pb-3">
          <div className="flex items-start gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-violet-400/30 bg-[#162238] text-violet-300">
              <Lightning size={18} weight="duotone" aria-hidden="true" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                {metrics.ablation3_probsparse_vs_full.title}
              </h3>
              <p className="text-xs text-[#94A3B8]">
                {metrics.ablation3_probsparse_vs_full.description} · Tách bạch nhãn huấn luyện WP03
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {ab3Prob && (
              <span className="rounded-full border border-violet-400/40 bg-violet-500/15 px-2.5 py-0.5 font-mono-tabular text-[10.5px] text-violet-200">
                {ab3Prob.model_variant}
              </span>
            )}
            {ab3Full && (
              <span className="rounded-full border border-orange-400/40 bg-orange-500/15 px-2.5 py-0.5 font-mono-tabular text-[10.5px] text-orange-200">
                {ab3Full.model_variant}
              </span>
            )}
          </div>
        </div>

        <div className="mt-4 grid gap-5 lg:grid-cols-12">
          <div className="min-w-0 lg:col-span-6">
            <div className="mb-1.5 text-xs font-semibold text-[#CBD5E1]">
              Pareto Trade-off: Thời gian Huấn luyện vs. MSE ({mseUnit}) (Kích thước bong bóng = Peak VRAM)
            </div>
            <div className="h-[330px] w-full min-w-0">
              <div ref={paretoContainerRef} className="h-full w-full" />
            </div>
          </div>

          <div className="min-w-0 lg:col-span-6">
            <div className="mb-1.5 text-xs font-semibold text-[#CBD5E1]">
              So sánh Trực tiếp ProbSparse vs. Full Attention ({metricChoice.toUpperCase()} · {metricUnit}, có error bar 3 seeds)
            </div>
            <div className="h-[330px] w-full min-w-0">
              <div ref={ab3BarContainerRef} className="h-full w-full" />
            </div>
          </div>
        </div>

        {/* Bảng đối chiếu ProbSparse vs Full Attention */}
        {ab3Prob && ab3Full && (
          <div className="mt-4 overflow-x-auto rounded-xl border border-slate-800 bg-[#070B14]/70">
            <table className="w-full min-w-[740px] text-left text-xs">
              <thead className="border-b border-slate-800 bg-[#0E1626] text-[11px] uppercase tracking-wide text-[#94A3B8]">
                <tr>
                  <th className="px-3.5 py-2 font-medium">Horizon</th>
                  <th className="px-3.5 py-2 text-right font-medium">
                    ProbSparse MSE (<span className="normal-case">{mseUnit}</span>)
                  </th>
                  <th className="px-3.5 py-2 text-right font-medium">
                    Full Attn MSE (<span className="normal-case">{mseUnit}</span>)
                  </th>
                  <th className="px-3.5 py-2 text-right font-medium">Speedup</th>
                  <th className="px-3.5 py-2 text-right font-medium">VRAM ProbSparse / Full</th>
                  <th className="px-3.5 py-2 text-right font-medium">VRAM Saved</th>
                  <th className="px-3.5 py-2 text-right font-medium">RMSE Reduction</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {[96, 192].map((h) => {
                  const pRow = ab3Prob.rows.find((r) => Number(r.horizon) === h);
                  const fRow = ab3Full.rows.find((r) => Number(r.horizon) === h);
                  if (!pRow || !fRow) return null;
                  const pMse = getMetricMeanStd(pRow, 'mse', displayUnit);
                  const fMse = getMetricMeanStd(fRow, 'mse', displayUnit);
                  return (
                    <tr key={h} className="hover:bg-[#162238]/50">
                      <td className="px-3.5 py-2 font-mono-tabular font-semibold text-[#F1F5F9]">
                        H={h}h
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-violet-200">
                        {formatMetricNumber(pMse.mean, 'mse', displayUnit)} ±{' '}
                        {formatMetricNumber(pMse.std, 'mse', displayUnit)}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-orange-200">
                        {formatMetricNumber(fMse.mean, 'mse', displayUnit)} ±{' '}
                        {formatMetricNumber(fMse.std, 'mse', displayUnit)}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular font-semibold text-emerald-300">
                        {String(pRow.speedup_ratio ?? '')}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-[#CBD5E1]">
                        {numVal(pRow, 'peak_vram_mb').toFixed(1)} /{' '}
                        {numVal(fRow, 'peak_vram_mb').toFixed(1)} MB
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular font-semibold text-emerald-300">
                        {numVal(pRow, 'vram_saved_pct').toFixed(2)}%
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-sky-300">
                        +{numVal(pRow, 'rmse_reduction_pct').toFixed(2)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Panel 3 (RQ2 Fine-Tuning): 4 Mô hình & Ma trận 12 Trạm × 4 Mô hình (n_seeds=1, ZERO error bars) */}
      <section className="obs-panel min-w-0 rounded-2xl p-4 sm:p-5">
        <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-800/80 pb-3">
          <div className="flex items-start gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-emerald-400/25 bg-[#162238] text-emerald-400">
              <GridFour size={18} weight="duotone" aria-hidden="true" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                {metrics.finetune_by_station.title}
              </h3>
              <p className="text-xs text-[#94A3B8]">
                {metrics.finetune_by_station.description}
              </p>
            </div>
          </div>

          <span className="rounded-full border border-amber-500/35 bg-amber-500/15 px-2.5 py-0.5 font-mono-tabular text-[10.5px] font-medium text-amber-200">
            seed = 42 · n_seeds = 1 · supports_error_bars = false (Không vẽ error bar)
          </span>
        </div>

        {/* Ghi chú rõ ràng về single-seed */}
        <div className="mt-3 flex items-start gap-2 rounded-xl border border-slate-700/80 bg-[#070B14]/75 px-3.5 py-2.5 text-xs text-[#CBD5E1]">
          <Info size={15} className="mt-0.5 shrink-0 text-amber-300" aria-hidden="true" />
          <span>
            Thử nghiệm Station Fine-Tuning được thực thi trên đơn hạt giống (
            <code className="text-amber-200">n_seeds = 1</code>, <code className="text-amber-200">seed = 42</code>,{' '}
            <code className="text-amber-200">freeze_backbone = True</code> tại H=24). Theo hợp đồng trung thực khoa học,{' '}
            <strong className="text-[#F1F5F9]">tuyệt đối không vẽ thanh sai số</strong> cho hai nhóm kết quả Fine-Tuning này.
          </span>
        </div>

        {/* 4 thẻ tóm tắt theo mô hình */}
        <div className="mt-3.5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {ftByModelRows.map((row) => {
            const mId = String(row.model) as ModelId;
            const meta = MODEL_META[mId];
            const color = MODEL_COLORS[mId] ?? '#38BDF8';
            const beforeKey = displayUnit === 'physical' ? 'mean_before_mse_ugm3' : 'mean_before_mse';
            const afterKey = displayUnit === 'physical' ? 'mean_after_mse_ugm3' : 'mean_after_mse';
            const gainPct = numVal(row, 'avg_mse_gain_pct');
            return (
              <div
                key={mId}
                className="obs-surface flex flex-col justify-between rounded-xl p-3.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-2 text-xs font-semibold text-[#F1F5F9]">
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: color }}
                    />
                    {meta?.label ?? mId}
                  </span>
                  <span
                    className={`rounded-full border px-2 py-0.5 font-mono-tabular text-[10.5px] font-semibold ${
                      gainPct > 0
                        ? 'border-emerald-400/40 bg-emerald-500/15 text-emerald-200'
                        : 'border-red-400/40 bg-red-500/15 text-red-200'
                    }`}
                  >
                    {String(row.stations_improved)} trạm
                  </span>
                </div>

                <div className="mt-2.5 space-y-1 font-mono-tabular text-xs">
                  <div className="flex justify-between text-[#94A3B8]">
                    <span>Trước → Sau MSE ({mseUnit}):</span>
                  </div>
                  <div className="font-semibold text-[#F1F5F9]">
                    {formatMetricNumber(numVal(row, beforeKey), 'mse', displayUnit)} →{' '}
                    {formatMetricNumber(numVal(row, afterKey), 'mse', displayUnit)}
                  </div>
                  <div
                    className={`text-[11px] font-semibold ${
                      gainPct > 0 ? 'text-emerald-300' : 'text-red-300'
                    }`}
                  >
                    Cải thiện TB: {gainPct >= 0 ? '+' : ''}
                    {gainPct.toFixed(3)}% MSE
                  </div>
                </div>

                <div className="mt-2 flex items-center justify-between border-t border-slate-800/80 pt-2 font-mono-tabular text-[10.5px] text-[#8A9AB2]">
                  <span>{numVal(row, 'mean_finetune_time_sec').toFixed(1)} s/trạm</span>
                  <span>{numVal(row, 'peak_vram_max_mb').toFixed(1)} MB VRAM</span>
                </div>
              </div>
            );
          })}
        </div>

        {/* Heatmap 12 trạm × 4 mô hình */}
        <div className="mt-4 h-[340px] w-full min-w-0">
          <div ref={ftHeatmapContainerRef} className="h-full w-full" />
        </div>
      </section>

      {/* Panel 4 (RQ3): Ablation 1 — Multivariate (D=31, s2) vs Univariate (D=1, s2_uni) tại H=24 */}
      <section className="obs-panel min-w-0 rounded-2xl p-4 sm:p-5">
        <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-800/80 pb-3">
          <div className="flex items-start gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-sky-400/25 bg-[#162238] text-sky-400">
              <ChartBar size={18} weight="duotone" aria-hidden="true" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                {metrics.ablation1_multivar_vs_univar.title}
              </h3>
              <p className="text-xs text-[#94A3B8]">
                {metrics.ablation1_multivar_vs_univar.description} · Đang hiển thị{' '}
                <strong className="text-sky-200">
                  {metricChoice.toUpperCase()} ({metricUnit})
                </strong>
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono-tabular text-[10.5px]">
            <span className="rounded-full border border-sky-400/40 bg-sky-500/15 px-2.5 py-0.5 text-sky-200">
              D=31 · scaler_ref = {ab1Multi?.scaler_ref ?? 's2'}
            </span>
            <span className="rounded-full border border-amber-400/40 bg-amber-500/15 px-2.5 py-0.5 text-amber-200">
              D=1 · scaler_ref = {ab1Uni?.scaler_ref ?? 's2_uni'}
            </span>
          </div>
        </div>

        <div className="mt-3 h-[310px] w-full min-w-0">
          <div ref={ab1ContainerRef} className="h-full w-full" />
        </div>

        {ab1Multi && ab1Uni && (
          <div className="mt-4 overflow-x-auto rounded-xl border border-slate-800 bg-[#070B14]/70">
            <table className="w-full min-w-[740px] text-left text-xs">
              <thead className="border-b border-slate-800 bg-[#0E1626] text-[11px] uppercase tracking-wide text-[#94A3B8]">
                <tr>
                  <th className="px-3.5 py-2 font-medium">Mô hình (H=24)</th>
                  <th className="px-3.5 py-2 text-right font-medium">
                    Đa biến MSE (<span className="normal-case">{mseUnit}</span>)
                  </th>
                  <th className="px-3.5 py-2 text-right font-medium">
                    Đơn biến MSE (<span className="normal-case">{mseUnit}</span>)
                  </th>
                  <th className="px-3.5 py-2 text-right font-medium">Giảm MSE (%)</th>
                  <th className="px-3.5 py-2 text-right font-medium">
                    Đa biến RMSE (<span className="normal-case">{linearUnit}</span>)
                  </th>
                  <th className="px-3.5 py-2 text-right font-medium">
                    Đơn biến RMSE (<span className="normal-case">{linearUnit}</span>)
                  </th>
                  <th className="px-3.5 py-2 text-right font-medium">Giảm RMSE (%)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {(['patchtst', 'informer', 'dlinear', 'lstm'] as const).map((mId) => {
                  const mRow = ab1Multi.rows.find(
                    (r) => String(r.model).toLowerCase() === mId,
                  );
                  const uRow = ab1Uni.rows.find(
                    (r) => String(r.model).toLowerCase() === mId,
                  );
                  if (!mRow || !uRow) return null;
                  const mMse = getMetricMeanStd(mRow, 'mse', displayUnit);
                  const uMse = getMetricMeanStd(uRow, 'mse', displayUnit);
                  const mRmse = getMetricMeanStd(mRow, 'rmse', displayUnit);
                  const uRmse = getMetricMeanStd(uRow, 'rmse', displayUnit);
                  const mseRed = numVal(mRow, 'mse_reduction_pct');
                  const rmseRed = numVal(mRow, 'rmse_reduction_pct');
                  return (
                    <tr key={mId} className="hover:bg-[#162238]/50">
                      <td className="px-3.5 py-2 font-semibold text-[#F1F5F9]">
                        <span className="inline-flex items-center gap-1.5">
                          <span
                            className="h-2 w-2 rounded-full"
                            style={{ backgroundColor: MODEL_COLORS[mId] }}
                          />
                          {MODEL_META[mId].label}
                        </span>
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-sky-200">
                        {formatMetricNumber(mMse.mean, 'mse', displayUnit)} ±{' '}
                        {formatMetricNumber(mMse.std, 'mse', displayUnit)}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-amber-200">
                        {formatMetricNumber(uMse.mean, 'mse', displayUnit)} ±{' '}
                        {formatMetricNumber(uMse.std, 'mse', displayUnit)}
                      </td>
                      <td
                        className={`px-3.5 py-2 text-right font-mono-tabular font-semibold ${
                          mseRed >= 0 ? 'text-emerald-300' : 'text-amber-300'
                        }`}
                      >
                        {mseRed >= 0 ? '+' : ''}
                        {mseRed.toFixed(2)}%
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-[#CBD5E1]">
                        {formatMetricNumber(mRmse.mean, 'rmse', displayUnit)} ±{' '}
                        {formatMetricNumber(mRmse.std, 'rmse', displayUnit)}
                      </td>
                      <td className="px-3.5 py-2 text-right font-mono-tabular text-[#CBD5E1]">
                        {formatMetricNumber(uRmse.mean, 'rmse', displayUnit)} ±{' '}
                        {formatMetricNumber(uRmse.std, 'rmse', displayUnit)}
                      </td>
                      <td
                        className={`px-3.5 py-2 text-right font-mono-tabular font-semibold ${
                          rmseRed >= 0 ? 'text-emerald-300' : 'text-amber-300'
                        }`}
                      >
                        {rmseRed >= 0 ? '+' : ''}
                        {rmseRed.toFixed(2)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        <p className="mt-3 flex items-start gap-1.5 text-[11px] text-[#94A3B8]">
          <Cpu size={14} className="mt-0.5 shrink-0 text-sky-400" aria-hidden="true" />
          <span>
            Trên toàn bộ tập test thông thường ở tầm ngắn H=24h, tác động của biến ngoại sinh ở mức khiêm tốn (thậm chí DLinear giữ nguyên ổn định đơn biến); giá trị cốt lõi của Đa biến bộc lộ rõ nhất tại các đỉnh Smog Spikes ở H=12h (xem Tab 2 Bảng RQ3: +7.13% MAE).
          </span>
        </p>
      </section>
    </div>
  );
}

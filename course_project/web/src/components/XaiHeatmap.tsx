import { useEffect, useMemo, useRef } from 'react';
import * as echarts from 'echarts/core';
import { HeatmapChart, LineChart } from 'echarts/charts';
import {
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  VisualMapComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { EChartsCoreOption } from 'echarts/core';
import {
  ClockCounterClockwise,
  Flame,
  Image,
  ShieldWarning,
  WarningCircle,
} from '@phosphor-icons/react';
import type {
  XAIInteractiveMatrixPayload,
  XAIReconstructionProvenance,
} from '../types/observatory';
import { escapeHtml } from '../utils/html';
import { formatShanghaiDisplay } from '../utils/shanghaiTime';

echarts.use([
  HeatmapChart,
  LineChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  VisualMapComponent,
  MarkLineComponent,
  CanvasRenderer,
]);

export interface XaiHeatmapProps {
  interactiveMatrix: XAIInteractiveMatrixPayload | null;
  reconstructionProvenance: XAIReconstructionProvenance | null;
  onOpenOriginalFigure?: (filename: string) => void;
}

function truncateSha(sha: string | null | undefined, head = 12): string {
  if (!sha) return 'N/A';
  if (sha.length <= head + 4) return sha;
  return `${sha.slice(0, head)}...${sha.slice(-6)}`;
}

export function XaiHeatmap({
  interactiveMatrix,
  reconstructionProvenance,
  onOpenOriginalFigure,
}: XaiHeatmapProps) {
  const heatmapContainerRef = useRef<HTMLDivElement | null>(null);
  const heatmapChartRef = useRef<echarts.ECharts | null>(null);
  const curveContainerRef = useRef<HTMLDivElement | null>(null);
  const curveChartRef = useRef<echarts.ECharts | null>(null);

  const sample = interactiveMatrix?.heatmap_sample_0 ?? null;
  const prov = reconstructionProvenance;
  const isAvailable = Boolean(
    sample &&
      prov &&
      Array.isArray(sample.values_signed) &&
      sample.values_signed.length > 0 &&
      Array.isArray(sample.feature_names_top15) &&
      Array.isArray(sample.lookback_lags),
  );

  // Khởi tạo 2 canvas ECharts khi có ma trận tái lập
  useEffect(() => {
    if (!isAvailable) return;
    const hmEl = heatmapContainerRef.current;
    const cvEl = curveContainerRef.current;
    if (!hmEl || !cvEl) return;

    const hmInstance = echarts.init(hmEl, undefined, { renderer: 'canvas' });
    const cvInstance = echarts.init(cvEl, undefined, { renderer: 'canvas' });
    heatmapChartRef.current = hmInstance;
    curveChartRef.current = cvInstance;

    const resizeObserver = new ResizeObserver(() => {
      if (hmEl.clientWidth > 0 && hmEl.clientHeight > 0) {
        hmInstance.resize({ animation: { duration: 0 } });
      }
      if (cvEl.clientWidth > 0 && cvEl.clientHeight > 0) {
        cvInstance.resize({ animation: { duration: 0 } });
      }
    });
    resizeObserver.observe(hmEl);
    resizeObserver.observe(cvEl);

    return () => {
      resizeObserver.disconnect();
      hmInstance.dispose();
      cvInstance.dispose();
      heatmapChartRef.current = null;
      curveChartRef.current = null;
    };
  }, [isAvailable]);

  const heatmapOption = useMemo<EChartsCoreOption | null>(() => {
    if (!isAvailable || !sample) return null;
    const features = sample.feature_names_top15;
    const lags = sample.lookback_lags;
    const matrix = sample.values_signed;
    const vmax =
      typeof sample.vmax_p98 === 'number' && sample.vmax_p98 > 0
        ? sample.vmax_p98
        : 1.0;

    const dataPoints: Array<[number, number, number]> = [];
    for (let y = 0; y < features.length; y += 1) {
      const row = matrix[y] ?? [];
      for (let x = 0; x < lags.length; x += 1) {
        const val = typeof row[x] === 'number' && Number.isFinite(row[x]) ? row[x] : 0;
        dataPoints.push([x, y, val]);
      }
    }

    return {
      backgroundColor: 'transparent',
      animationDuration: 240,
      animationDurationUpdate: 0,
      tooltip: {
        position: 'top',
        backgroundColor: 'rgba(14, 22, 38, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.28)',
        borderWidth: 1,
        textStyle: {
          color: '#F1F5F9',
          fontSize: 11.5,
        },
        formatter: (raw: unknown) => {
          const p = raw as { value?: [number, number, number] };
          const tuple = p?.value;
          if (!tuple) return '';
          const [xIdx, yIdx, val] = tuple;
          const feat = features[yIdx] ?? '';
          const lag = lags[xIdx] ?? '';
          const signColor = val >= 0 ? '#FCA5A5' : '#93C5FD';
          const clippedNote =
            Math.abs(val) > vmax
              ? `<div style="font-size:10px;color:#FBBF24;margin-top:2px;">Vượt ngưỡng bão hòa ±p98 (±${vmax.toFixed(4)})</div>`
              : '';
          return (
            `<div style="font-weight:600;margin-bottom:3px;"><code>${escapeHtml(feat)}</code> tại trễ <code>${escapeHtml(lag)}</code></div>` +
            `<div>IG có dấu (sample_0): <span style="font-family:'IBM Plex Mono',monospace;font-weight:700;color:${escapeHtml(signColor)};">${val >= 0 ? '+' : ''}${val.toFixed(5)}</span></div>` +
            clippedNote
          );
        },
      },
      grid: {
        left: 88,
        right: 26,
        top: 16,
        bottom: 62,
      },
      xAxis: {
        type: 'category',
        data: lags,
        splitArea: { show: false },
        axisLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.25)' } },
        axisLabel: {
          color: '#94A3B8',
          fontSize: 10,
          interval: 11,
        },
      },
      yAxis: {
        type: 'category',
        data: features,
        inverse: true,
        axisLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.25)' } },
        axisLabel: {
          color: '#E2E8F0',
          fontSize: 10.5,
          fontFamily: 'IBM Plex Mono, monospace',
        },
      },
      visualMap: {
        min: -vmax,
        max: vmax,
        calculable: false,
        orient: 'horizontal',
        left: 'center',
        bottom: 8,
        itemWidth: 12,
        itemHeight: 190,
        text: [`+${vmax.toFixed(2)}`, `-${vmax.toFixed(2)}`],
        textStyle: {
          color: '#94A3B8',
          fontSize: 10,
          fontFamily: 'IBM Plex Mono, monospace',
        },
        inRange: {
          // Thang phân kỳ RdBu_r đối xứng quanh 0
          color: [
            '#1D4ED8',
            '#3B82F6',
            '#93C5FD',
            '#E2E8F0',
            '#FCA5A5',
            '#EF4444',
            '#B91C1C',
          ],
        },
      },
      series: [
        {
          name: 'IG Signed (sample_0)',
          type: 'heatmap',
          data: dataPoints,
          emphasis: {
            itemStyle: {
              borderColor: '#F8FAFC',
              borderWidth: 1,
            },
          },
        },
      ],
    };
  }, [isAvailable, sample]);

  const temporalCurveOption = useMemo<EChartsCoreOption | null>(() => {
    if (!isAvailable || !sample) return null;
    const features = sample.feature_names_top15;
    const lags = sample.lookback_lags;
    const matrix = sample.values_signed;

    const totalAbsByLag: number[] = lags.map((_, xIdx) => {
      let sum = 0;
      for (let y = 0; y < matrix.length; y += 1) {
        const v = matrix[y]?.[xIdx];
        if (typeof v === 'number' && Number.isFinite(v)) {
          sum += Math.abs(v);
        }
      }
      return Number(sum.toFixed(6));
    });

    const pm25RowIdx = features.findIndex((f) => f.toLowerCase() === 'pm2.5');
    const pm25AbsByLag: number[] = lags.map((_, xIdx) => {
      if (pm25RowIdx < 0) return 0;
      const v = matrix[pm25RowIdx]?.[xIdx];
      return typeof v === 'number' && Number.isFinite(v)
        ? Number(Math.abs(v).toFixed(6))
        : 0;
    });

    const nonPm25AbsByLag: number[] = lags.map((_, xIdx) => {
      let sum = 0;
      for (let y = 0; y < matrix.length; y += 1) {
        if (y === pm25RowIdx) continue;
        const v = matrix[y]?.[xIdx];
        if (typeof v === 'number' && Number.isFinite(v)) {
          sum += Math.abs(v);
        }
      }
      return Number(sum.toFixed(6));
    });

    const markIdx24 = lags.indexOf('t-24h');
    const markIdx12 = lags.indexOf('t-12h');
    const markLines: Array<Record<string, unknown>> = [];
    if (markIdx24 >= 0) {
      markLines.push({
        xAxis: markIdx24,
        lineStyle: { color: '#94A3B8', type: 'dotted', width: 1.4 },
        label: { formatter: 't-24h', color: '#CBD5E1', fontSize: 10 },
      });
    }
    if (markIdx12 >= 0) {
      markLines.push({
        xAxis: markIdx12,
        lineStyle: { color: '#FB923C', type: 'dotted', width: 1.4 },
        label: { formatter: 't-12h', color: '#FDBA74', fontSize: 10 },
      });
    }

    return {
      backgroundColor: 'transparent',
      animationDuration: 240,
      animationDurationUpdate: 0,
      tooltip: {
        trigger: 'axis',
        backgroundColor: 'rgba(14, 22, 38, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.28)',
        borderWidth: 1,
        textStyle: { color: '#F1F5F9', fontSize: 11.5 },
      },
      legend: {
        top: 2,
        left: 8,
        textStyle: { color: '#CBD5E1', fontSize: 11 },
      },
      grid: {
        left: 52,
        right: 20,
        top: 42,
        bottom: 34,
      },
      xAxis: {
        type: 'category',
        data: lags,
        boundaryGap: false,
        axisLine: { lineStyle: { color: 'rgba(148, 163, 184, 0.25)' } },
        axisLabel: {
          color: '#94A3B8',
          fontSize: 10,
          interval: 11,
        },
      },
      yAxis: {
        type: 'value',
        name: '|IG| (sample_0)',
        nameTextStyle: { color: '#94A3B8', fontSize: 10.5 },
        splitLine: {
          lineStyle: { color: 'rgba(148, 163, 184, 0.1)', type: 'dashed' },
        },
        axisLabel: { color: '#94A3B8', fontSize: 10 },
      },
      series: [
        {
          name: 'Tổng |IG| Top-15 (sample_0)',
          type: 'line',
          data: totalAbsByLag,
          showSymbol: false,
          lineStyle: { color: '#EC4899', width: 2.3 },
          itemStyle: { color: '#EC4899' },
          markLine: {
            silent: true,
            symbol: ['none', 'none'],
            data: markLines,
          },
        },
        {
          name: '|IG| pm2.5 (sample_0)',
          type: 'line',
          data: pm25AbsByLag,
          showSymbol: false,
          lineStyle: { color: '#38BDF8', width: 2 },
          itemStyle: { color: '#38BDF8' },
        },
        {
          name: 'Tổng |IG| ngoại sinh & chu kỳ trong Top-15',
          type: 'line',
          data: nonPm25AbsByLag,
          showSymbol: false,
          lineStyle: { color: '#34D399', width: 1.8, type: 'dashed' },
          itemStyle: { color: '#34D399' },
        },
      ],
    };
  }, [isAvailable, sample]);

  useEffect(() => {
    const hm = heatmapChartRef.current;
    if (hm && heatmapOption) {
      hm.setOption(heatmapOption, { notMerge: true });
    }
    const cv = curveChartRef.current;
    if (cv && temporalCurveOption) {
      cv.setOption(temporalCurveOption, { notMerge: true });
    }
  }, [heatmapOption, temporalCurveOption]);

  // Chế độ suy giảm Cấp 0 hoặc chưa mount web_cache/xai_interactive.json
  if (!isAvailable || !sample || !prov) {
    return (
      <section className="obs-panel rounded-2xl p-5">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800/80 pb-3">
          <div className="flex items-start gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-amber-500/35 bg-amber-500/15 text-amber-300">
              <WarningCircle size={18} weight="fill" aria-hidden="true" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                Heatmap IG Tương tác [15 × 96] & Đường cong 96h
              </h3>
              <p className="text-xs text-[#94A3B8]">
                Cổng suy giảm Cấp 0 — Không tự bịa dữ liệu ma trận khi <code className="text-amber-300">interactive_matrix = null</code>
              </p>
            </div>
          </div>
          <span className="rounded-full border border-amber-500/35 bg-amber-500/10 px-2.5 py-0.5 text-[11px] font-medium text-amber-200">
            Chưa mount xai_interactive.json
          </span>
        </div>

        <p className="mt-3 text-xs leading-relaxed text-[#94A3B8]">
          Máy chủ hiện chưa gắn tệp tái lập <code className="text-amber-200">outputs/web_cache/xai_interactive.json</code>.
          Toàn bộ 10 biểu đồ PNG gốc của WP04 (bao gồm Heatmap tổng hợp 30 mẫu và đường cong 96h gốc) vẫn khả dụng trực tiếp qua Lightbox bên dưới.
        </p>

        {onOpenOriginalFigure && (
          <div className="mt-3 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => onOpenOriginalFigure('ig_smog_spike_heatmap.png')}
              className="obs-surface inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:border-sky-400/50"
            >
              <Image size={14} aria-hidden="true" />
              Mở PNG gốc: ig_smog_spike_heatmap.png
            </button>
            <button
              type="button"
              onClick={() => onOpenOriginalFigure('ig_temporal_attribution_curve.png')}
              className="obs-surface inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:border-sky-400/50"
            >
              <Image size={14} aria-hidden="true" />
              Mở PNG gốc: ig_temporal_attribution_curve.png
            </button>
          </div>
        )}
      </section>
    );
  }

  return (
    <div className="space-y-4">
      {/* Heatmap [15, 96] có gắn nhãn Tái lập + Metadata truy vết đầy đủ */}
      <section className="obs-panel min-w-0 rounded-2xl p-4 sm:p-5">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800/80 pb-3">
          <div className="flex items-start gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-pink-400/30 bg-[#162238] text-pink-300">
              <Flame size={18} weight="duotone" aria-hidden="true" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                  Heatmap Tương tác Integrated Gradients [15 × 96] (Mẫu đơn sample_0)
                </h3>
                <span className="rounded-full border border-amber-400/45 bg-amber-500/15 px-2.5 py-0.5 font-mono-tabular text-[10.5px] font-semibold text-amber-200">
                  is_reconstructed = {String(prov.is_reconstructed)}
                </span>
              </div>
              <p className="mt-0.5 text-xs text-amber-200/95">
                {prov.reconstruction_label}
              </p>
            </div>
          </div>

          {onOpenOriginalFigure && (
            <button
              type="button"
              onClick={() => onOpenOriginalFigure('ig_smog_spike_heatmap.png')}
              className="obs-surface inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:border-sky-400/50"
            >
              <Image size={14} aria-hidden="true" />
              Đối chiếu PNG gốc WP04
            </button>
          )}
        </div>

        {/* Metadata truy vết bản tái lập */}
        <div className="mt-3 grid gap-2 rounded-xl border border-amber-500/25 bg-[#070B14]/70 p-3 text-[11px] sm:grid-cols-2 lg:grid-cols-4">
          <div className="min-w-0">
            <div className="text-[#8A9AB2]">Mẫu đơn (sample_idx = {sample.sample_idx})</div>
            <div className="truncate font-semibold text-[#F1F5F9]">
              Trạm {sample.sample_station} · {sample.aggregation}
            </div>
            <div className="font-mono-tabular text-[10.5px] text-sky-300">
              {formatShanghaiDisplay(sample.window_start_iso)} →{' '}
              {formatShanghaiDisplay(sample.window_end_iso)}
            </div>
          </div>
          <div className="min-w-0">
            <div className="text-[#8A9AB2]">Đích giải thích & Trục thời gian</div>
            <div className="font-mono-tabular font-semibold text-pink-200">
              t₀+1h: {formatShanghaiDisplay(sample.target_first_hour_iso)}
            </div>
            <div className="text-[10.5px] text-[#94A3B8]">
              {prov.time_origin_definition}
            </div>
          </div>
          <div className="min-w-0">
            <div className="text-[#8A9AB2]">SHA-256 Checkpoint & test.csv</div>
            <div
              className="truncate font-mono-tabular text-[#CBD5E1]"
              title={prov.checkpoint_sha256}
            >
              ckpt: {truncateSha(prov.checkpoint_sha256)}
            </div>
            <div
              className="truncate font-mono-tabular text-[#94A3B8]"
              title={prov.input_test_csv_sha256}
            >
              test.csv: {truncateSha(prov.input_test_csv_sha256)}
            </div>
          </div>
          <div className="min-w-0">
            <div className="text-[#8A9AB2]">Kiểm định đối khớp JSON</div>
            <div className="font-mono-tabular text-emerald-300">
              self_check_diff = {prov.serialization_self_check_max_diff.toExponential(1)}
            </div>
            <div className="font-mono-tabular text-[#CBD5E1]">
              agg30_vs_json = {prov.aggregate_30_vs_archived_json_max_abs_diff.toFixed(6)}
            </div>
          </div>
        </div>

        <div className="mt-3 h-[380px] w-full min-w-0 sm:h-[420px]">
          <div ref={heatmapContainerRef} className="h-full w-full" />
        </div>

        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2.5 text-[11px] text-[#94A3B8]">
          <span className="flex items-center gap-1.5">
            <ShieldWarning size={14} className="text-amber-300" aria-hidden="true" />
            Thang màu phân kỳ đối xứng <code className="text-slate-200">RdBu_r</code> theo ngưỡng p98 ={' '}
            <span className="font-mono-tabular text-slate-200">±{sample.vmax_p98.toFixed(4)}</span> (đỏ = kéo tăng dự báo PM2.5, xanh = kéo giảm).
          </span>
          <span className="font-mono-tabular text-[#8A9AB2]">
            shape [{sample.shape.join(' × ')}] · seed={prov.seed} · stride={prov.stride} · n_steps={prov.n_steps}
          </span>
        </div>
      </section>

      {/* Đường cong 96h trễ cho sample_0 tái lập + nút mở PNG gốc 30/50 mẫu */}
      <section className="obs-panel min-w-0 rounded-2xl p-4 sm:p-5">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800/80 pb-3">
          <div className="flex items-start gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-sky-400/25 bg-[#162238] text-sky-400">
              <ClockCounterClockwise size={18} weight="duotone" aria-hidden="true" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                Đường cong Phân bổ theo 96h Trễ — Bản tái lập mẫu đơn sample_0 ({sample.sample_station})
              </h3>
              <p className="text-xs text-[#94A3B8]">
                Trích xuất trực tiếp từ 1 mẫu <code className="text-amber-200">sample_0</code> (Top-15 đặc trưng) qua cửa sổ <code className="text-sky-300">t-96h .. t-1h</code> — không phải trung bình 30 hay 50 mẫu.
              </p>
            </div>
          </div>

          {onOpenOriginalFigure && (
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => onOpenOriginalFigure('shap_temporal_profile.png')}
                className="obs-surface inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-[11px] font-medium text-sky-200 transition hover:border-sky-400/50"
              >
                <Image size={13} aria-hidden="true" />
                Xem PNG SHAP 50 mẫu
              </button>
              <button
                type="button"
                onClick={() => onOpenOriginalFigure('ig_temporal_attribution_curve.png')}
                className="obs-surface inline-flex items-center gap-1.5 rounded-xl px-2.5 py-1.5 text-[11px] font-medium text-pink-200 transition hover:border-pink-400/50"
              >
                <Image size={13} aria-hidden="true" />
                Xem PNG IG 30 mẫu
              </button>
            </div>
          )}
        </div>

        <div className="mt-3 h-[280px] w-full min-w-0 sm:h-[310px]">
          <div ref={curveContainerRef} className="h-full w-full" />
        </div>
      </section>
    </div>
  );
}

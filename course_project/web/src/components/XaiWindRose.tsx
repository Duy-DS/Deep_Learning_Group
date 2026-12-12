import { useEffect, useMemo, useRef, useState } from 'react';
import * as echarts from 'echarts/core';
import { BarChart } from 'echarts/charts';
import { PolarComponent, TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { EChartsCoreOption } from 'echarts/core';
import { Compass, Info } from '@phosphor-icons/react';
import { escapeHtml } from '../utils/html';

echarts.use([BarChart, PolarComponent, TooltipComponent, CanvasRenderer]);

const COMPASS_DIRECTIONS = [
  'N',
  'NNE',
  'NE',
  'ENE',
  'E',
  'ESE',
  'SE',
  'SSE',
  'S',
  'SSW',
  'SW',
  'WSW',
  'W',
  'WNW',
  'NW',
  'NNW',
] as const;

type WindRoseMode = 'ig' | 'shap';

export interface XaiWindRoseProps {
  igAllAttributions: Record<string, number>;
  shapGlobalImportance: Record<string, number>;
}

export function XaiWindRose({
  igAllAttributions,
  shapGlobalImportance,
}: XaiWindRoseProps) {
  const [mode, setMode] = useState<WindRoseMode>('ig');
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const instance = echarts.init(el, undefined, { renderer: 'canvas' });
    chartRef.current = instance;

    const resizeObserver = new ResizeObserver(() => {
      if (el.clientWidth > 0 && el.clientHeight > 0) {
        instance.resize({ animation: { duration: 0 } });
      }
    });
    resizeObserver.observe(el);

    return () => {
      resizeObserver.disconnect();
      instance.dispose();
      chartRef.current = null;
    };
  }, []);

  const directionItems = useMemo(() => {
    const source = mode === 'ig' ? igAllAttributions : shapGlobalImportance;
    const items = COMPASS_DIRECTIONS.map((dir) => {
      const raw = source[`wd_${dir}`];
      const value = typeof raw === 'number' && Number.isFinite(raw) ? raw : 0;
      return { dir, featureKey: `wd_${dir}`, value };
    });
    const ranked = [...items].sort((a, b) => b.value - a.value);
    const top3Set = new Set(ranked.slice(0, 3).map((item) => item.dir));
    return { items, top3: ranked.slice(0, 3), top3Set };
  }, [mode, igAllAttributions, shapGlobalImportance]);

  const chartOption = useMemo<EChartsCoreOption>(() => {
    const accentPrimary = mode === 'ig' ? '#EC4899' : '#38BDF8';
    const accentMuted =
      mode === 'ig' ? 'rgba(236, 72, 153, 0.34)' : 'rgba(56, 189, 248, 0.34)';

    return {
      backgroundColor: 'transparent',
      animationDuration: 240,
      animationDurationUpdate: 0,
      tooltip: {
        trigger: 'item',
        backgroundColor: 'rgba(14, 22, 38, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.28)',
        borderWidth: 1,
        textStyle: {
          color: '#F1F5F9',
          fontSize: 12,
        },
        formatter: (raw: unknown) => {
          const item = raw as { name?: string; value?: number };
          const dir = item?.name ?? '';
          const val = typeof item?.value === 'number' ? item.value : 0;
          const metricLabel =
            mode === 'ig'
              ? 'IG Smog Spikes (mean |IG|)'
              : 'SHAP Global (mean |SHAP|)';
          const safeDir = escapeHtml(dir);
          return (
            `<div style="font-weight:600;margin-bottom:4px;">Hướng gió ${safeDir} (<code>wd_${safeDir}</code>)</div>` +
            `<div style="font-size:11px;color:#94A3B8;margin-bottom:2px;">${escapeHtml(metricLabel)}</div>` +
            `<div style="font-family:'IBM Plex Mono',monospace;font-weight:600;color:${escapeHtml(accentPrimary)};">${val.toFixed(6)}</div>`
          );
        },
      },
      polar: {
        radius: ['14%', '74%'],
        center: ['50%', '52%'],
      },
      angleAxis: {
        type: 'category',
        data: [...COMPASS_DIRECTIONS],
        startAngle: 90,
        clockwise: true,
        axisLine: {
          lineStyle: { color: 'rgba(148, 163, 184, 0.25)' },
        },
        axisTick: {
          show: false,
        },
        axisLabel: {
          color: '#CBD5E1',
          fontSize: 10.5,
          fontWeight: 600,
          margin: 10,
        },
      },
      radiusAxis: {
        splitNumber: 3,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: {
          lineStyle: {
            color: 'rgba(148, 163, 184, 0.14)',
            type: 'dashed',
          },
        },
        axisLabel: {
          color: '#64748B',
          fontSize: 9.5,
          formatter: (v: number) => v.toFixed(3),
        },
      },
      series: [
        {
          type: 'bar',
          coordinateSystem: 'polar',
          barWidth: '72%',
          data: directionItems.items.map((item) => {
            const isTop3 = directionItems.top3Set.has(item.dir);
            return {
              name: item.dir,
              value: item.value,
              itemStyle: {
                color: isTop3 ? accentPrimary : accentMuted,
                borderColor: isTop3 ? '#F8FAFC' : 'rgba(148, 163, 184, 0.22)',
                borderWidth: isTop3 ? 1 : 0.6,
                borderRadius: [3, 3, 0, 0],
              },
            };
          }),
        },
      ],
    };
  }, [mode, directionItems]);

  useEffect(() => {
    const instance = chartRef.current;
    if (!instance) return;
    instance.setOption(chartOption, { notMerge: true });
  }, [chartOption]);

  return (
    <section className="obs-panel flex min-w-0 flex-col rounded-2xl p-4 sm:p-5">
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800/80 pb-3">
        <div className="flex items-start gap-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-sky-400/25 bg-[#162238] text-sky-400">
            <Compass size={18} weight="duotone" aria-hidden="true" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
              La bàn Gió XAI 16 Hướng (Polar Rose)
            </h3>
            <p className="text-xs text-[#94A3B8]">
              So sánh đóng góp 16 hướng gió one-hot (<code className="text-sky-300">wd_*</code>) giữa IG Smog Spikes và SHAP Global
            </p>
          </div>
        </div>

        <div
          className="inline-flex rounded-xl border border-slate-800 bg-[#070B14] p-1"
          role="group"
          aria-label="Chọn chế độ dữ liệu la bàn gió"
        >
          <button
            type="button"
            onClick={() => setMode('ig')}
            aria-pressed={mode === 'ig'}
            className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
              mode === 'ig'
                ? 'bg-pink-500/25 text-pink-200 ring-1 ring-pink-400/50'
                : 'text-[#94A3B8] hover:text-[#F1F5F9]'
            }`}
          >
            IG Smog Spikes
          </button>
          <button
            type="button"
            onClick={() => setMode('shap')}
            aria-pressed={mode === 'shap'}
            className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
              mode === 'shap'
                ? 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/50'
                : 'text-[#94A3B8] hover:text-[#F1F5F9]'
            }`}
          >
            SHAP Global
          </button>
        </div>
      </div>

      <div className="mt-2 h-[320px] w-full min-w-0 sm:h-[340px]">
        <div ref={containerRef} className="h-full w-full" />
      </div>

      <div className="mt-2 space-y-2 border-t border-slate-800/80 pt-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium text-[#94A3B8]">
            Top 3 hướng nổi bật ({mode === 'ig' ? 'IG Cohort A' : 'SHAP Global'}):
          </span>
          {directionItems.top3.map((item, idx) => (
            <span
              key={item.dir}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono-tabular text-[11px] font-semibold ${
                mode === 'ig'
                  ? 'border-pink-400/40 bg-pink-500/15 text-pink-200'
                  : 'border-sky-400/40 bg-sky-500/15 text-sky-200'
              }`}
            >
              <span>#{idx + 1}</span>
              <span>{item.featureKey}</span>
              <span className="text-[#CBD5E1]">{item.value.toFixed(4)}</span>
            </span>
          ))}
        </div>
        <p className="flex items-start gap-1.5 text-[11px] leading-relaxed text-[#94A3B8]">
          <Info size={14} className="mt-0.5 shrink-0 text-sky-400" aria-hidden="true" />
          <span>
            {mode === 'ig'
              ? 'Tại các đỉnh Smog Spike (30 mẫu Cohort A), nhóm gió Tây/Tây Bắc (WNW, NNW, W, WSW) dẫn đầu hoàn toàn, phản ánh cơ chế gió yếu hoặc đổi chiều nén bụi vào lòng chảo Bắc Kinh.'
              : 'Trên phân phối toàn cục 50 mẫu, gió Tây Bắc (NW, NNW, WNW) giữ vai trò chi phối quá trình khuếch tán sạch hoặc tích tụ khu vực.'}
          </span>
        </p>
      </div>
    </section>
  );
}

import { useEffect, useMemo, useRef } from 'react';
import * as echarts from 'echarts/core';
import { LineChart } from 'echarts/charts';
import {
  DataZoomComponent,
  GridComponent,
  LegendComponent,
  MarkAreaComponent,
  MarkLineComponent,
  TooltipComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { EChartsCoreOption } from 'echarts/core';
import {
  ChartLineUp,
  Info,
  Lock,
  SpinnerGap,
  WarningCircle,
} from '@phosphor-icons/react';
import type { ObservatoryApiError } from '../api/client';
import {
  classifyPm25SeverityBand,
  getPm25SeverityMeta,
  MODEL_COLORS,
  MODEL_META,
  type ForecastPoint,
  type GroundTruthPoint,
  type ModelId,
  type StationForecastResponse,
} from '../types/observatory';
import {
  buildHourlyTimelineIso,
  formatShanghaiDisplay,
  formatShanghaiShort,
  formatUtcMsToShanghaiIso,
  parseShanghaiIsoToUtcMs,
} from '../utils/shanghaiTime';
import { escapeHtml } from '../utils/html';

echarts.use([
  LineChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  DataZoomComponent,
  MarkLineComponent,
  MarkAreaComponent,
  CanvasRenderer,
]);

export interface ForecastChartProps {
  data: StationForecastResponse | null;
  isLoading: boolean;
  error: ObservatoryApiError | null;
  showGroundTruth: boolean;
  liveInferenceEnabled: boolean;
  missingAssets: string[];
  onRetry?: () => void;
}

function formatObservedFlagHtml(isObserved: boolean | null | undefined): string {
  if (isObserved === true) {
    return '<span style="color:#34D399;font-weight:600;">Quan trắc thật</span>';
  }
  if (isObserved === false) {
    return '<span style="color:#FBBF24;font-weight:600;">Điền khuyết (loại khỏi KPI)</span>';
  }
  return '<span style="color:#94A3B8;">Không rõ nguồn mask</span>';
}

export function ForecastChart({
  data,
  isLoading,
  error,
  showGroundTruth,
  liveInferenceEnabled,
  missingAssets,
  onRetry,
}: ForecastChartProps) {
  const chartContainerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  // Khởi tạo ECharts instance + ResizeObserver và dispose sạch khi unmount
  useEffect(() => {
    const el = chartContainerRef.current;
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

  const chartOption = useMemo<EChartsCoreOption | null>(() => {
    if (!data) return null;

    const timelineIsos = buildHourlyTimelineIso(data.origin_iso, data.horizon, 96);
    if (timelineIsos.length === 0) return null;

    const originMs = parseShanghaiIsoToUtcMs(data.origin_iso);
    const originNormalizedIso =
      originMs !== null ? formatUtcMsToShanghaiIso(originMs, true) : data.origin_iso;
    const originIndex = timelineIsos.indexOf(originNormalizedIso);

    const historyByMs = new Map<number, GroundTruthPoint>();
    for (const pt of data.history) {
      const ms = parseShanghaiIsoToUtcMs(pt.timestamp_iso);
      if (ms !== null) historyByMs.set(ms, pt);
    }

    const gtByMs = new Map<number, GroundTruthPoint>();
    for (const pt of data.ground_truth) {
      const ms = parseShanghaiIsoToUtcMs(pt.timestamp_iso);
      if (ms !== null) gtByMs.set(ms, pt);
    }

    const forecastMaps = data.forecasts.map((series) => {
      const ptsMap = new Map<number, ForecastPoint>();
      for (const pt of series.points) {
        const ms = parseShanghaiIsoToUtcMs(pt.timestamp_iso);
        if (ms !== null) ptsMap.set(ms, pt);
      }
      return { series, ptsMap };
    });

    // Tính giá trị Y lớn nhất thực tế để vẽ markArea >= 150 µg/m³ gọn đẹp
    let maxVal = 160;
    for (const pt of data.history) {
      if (typeof pt.pm25_ugm3 === 'number' && Number.isFinite(pt.pm25_ugm3)) {
        maxVal = Math.max(maxVal, pt.pm25_ugm3);
      }
    }
    if (showGroundTruth) {
      for (const pt of data.ground_truth) {
        if (typeof pt.pm25_ugm3 === 'number' && Number.isFinite(pt.pm25_ugm3)) {
          maxVal = Math.max(maxVal, pt.pm25_ugm3);
        }
      }
    }
    for (const { series } of forecastMaps) {
      for (const pt of series.points) {
        if (Number.isFinite(pt.pm25_ugm3)) {
          maxVal = Math.max(maxVal, pt.pm25_ugm3);
        }
      }
    }
    const yAxisMax = Math.max(190, Math.ceil((maxVal * 1.12) / 10) * 10);

    const timelineMs = timelineIsos.map((iso) => parseShanghaiIsoToUtcMs(iso) ?? 0);

    const historyValues = timelineMs.map((ms) => {
      const pt = historyByMs.get(ms);
      return pt && pt.pm25_ugm3 !== null && Number.isFinite(pt.pm25_ugm3) ? pt.pm25_ugm3 : null;
    });

    const gtValues = timelineMs.map((ms) => {
      const pt = gtByMs.get(ms);
      if (!pt || pt.pm25_ugm3 === null || !Number.isFinite(pt.pm25_ugm3)) {
        return null;
      }
      const pointColor =
        pt.is_observed === true
          ? '#CBD5E1'
          : pt.is_observed === false
            ? '#F59E0B'
            : '#64748B';
      return {
        value: pt.pm25_ugm3,
        itemStyle: { color: pointColor },
      };
    });

    const forecastSeriesList = forecastMaps.map(({ series, ptsMap }) => {
      const modelId = series.model as ModelId;
      const color = MODEL_COLORS[modelId] ?? '#38BDF8';
      const label = MODEL_META[modelId]?.label ?? series.model;
      return {
        name: label,
        type: 'line' as const,
        data: timelineMs.map((ms) => {
          const pt = ptsMap.get(ms);
          return pt && Number.isFinite(pt.pm25_ugm3) ? pt.pm25_ugm3 : null;
        }),
        showSymbol: false,
        symbol: 'circle',
        symbolSize: 5,
        connectNulls: false,
        lineStyle: {
          color,
          width: 2.4,
        },
        itemStyle: {
          color,
        },
        emphasis: {
          focus: 'series' as const,
        },
      };
    });

    const markLineData: Array<Record<string, unknown>> = [
      {
        yAxis: 150,
        lineStyle: {
          color: '#EC4899',
          type: 'dashed',
          width: 1.4,
        },
        label: {
          formatter: 'Ngưỡng Smog Spike ≥ 150 µg/m³ theo giờ (KHÔNG phải AQI 24h)',
          position: 'insideEndTop',
          color: '#F9A8D4',
          fontSize: 10,
          backgroundColor: 'rgba(14, 22, 38, 0.9)',
          padding: [2, 6],
          borderRadius: 4,
        },
      },
    ];

    if (originIndex >= 0) {
      markLineData.push({
        xAxis: originIndex,
        lineStyle: {
          color: '#38BDF8',
          type: 'dashed',
          width: 1.7,
        },
        label: {
          formatter: 't₀ (Mốc dự báo)',
          position: 'insideEndTop',
          color: '#7DD3FC',
          fontSize: 10,
          backgroundColor: 'rgba(7, 11, 20, 0.9)',
          padding: [2, 6],
          borderRadius: 4,
        },
      });
    }

    const allSeries: Array<Record<string, unknown>> = [
      {
        name: 'Lịch sử 96h',
        type: 'line',
        data: historyValues,
        showSymbol: false,
        symbol: 'circle',
        symbolSize: 4,
        connectNulls: false,
        lineStyle: {
          color: '#F8FAFC',
          width: 2,
        },
        itemStyle: {
          color: '#F8FAFC',
        },
        markLine: {
          silent: true,
          symbol: ['none', 'none'],
          data: markLineData,
        },
        markArea: {
          silent: true,
          itemStyle: {
            color: 'rgba(236, 72, 153, 0.085)',
          },
          data: [[{ yAxis: 150 }, { yAxis: yAxisMax }]],
        },
      },
      ...forecastSeriesList,
    ];

    if (showGroundTruth) {
      allSeries.push({
        name: 'Ground Truth thực tế',
        type: 'line',
        data: gtValues,
        showSymbol: data.horizon <= 48,
        symbol: 'circle',
        symbolSize: 4.5,
        connectNulls: false,
        lineStyle: {
          color: '#94A3B8',
          type: 'dotted',
          width: 2,
        },
        itemStyle: {
          color: '#94A3B8',
        },
      });
    }

    // Mặc định hiển thị từ t₀ - 48h đến hết tầm H để nhìn rõ cả lịch sử gần lẫn dự báo
    const defaultStartIdx = Math.max(0, 96 - 48);

    return {
      backgroundColor: 'transparent',
      animationDuration: 320,
      grid: {
        left: 52,
        right: 22,
        top: 52,
        bottom: 72,
      },
      legend: {
        top: 6,
        left: 12,
        right: 12,
        itemWidth: 16,
        itemHeight: 8,
        textStyle: {
          color: '#CBD5E1',
          fontSize: 11,
        },
      },
      tooltip: {
        trigger: 'axis',
        backgroundColor: 'rgba(14, 22, 38, 0.96)',
        borderColor: 'rgba(148, 163, 184, 0.28)',
        borderWidth: 1,
        textStyle: {
          color: '#F1F5F9',
          fontSize: 12,
        },
        axisPointer: {
          type: 'line',
          lineStyle: {
            color: 'rgba(56, 189, 248, 0.45)',
            type: 'dashed',
          },
        },
        formatter: (rawParams: unknown) => {
          const list = Array.isArray(rawParams) ? rawParams : [];
          if (list.length === 0) return '';
          const first = list[0] as { dataIndex?: number };
          const idx = typeof first.dataIndex === 'number' ? first.dataIndex : -1;
          if (idx < 0 || idx >= timelineIsos.length) return '';

          const tsIso = timelineIsos[idx];
          const ms = timelineMs[idx];
          const diffHours = originMs !== null ? Math.round((ms - originMs) / 3_600_000) : null;
          const phaseLabel =
            diffHours === null
              ? ''
              : diffHours === 0
                ? 'Mốc phát dự báo t₀'
                : diffHours < 0
                  ? `Lịch sử (${diffHours}h)`
                  : `Dự báo (+${diffHours}h)`;

          const rows: string[] = [
            `<div style="margin-bottom:6px;padding-bottom:4px;border-bottom:1px solid rgba(148,163,184,0.2);">` +
              `<div style="font-weight:600;font-family:'IBM Plex Mono',monospace;">${escapeHtml(
                formatShanghaiDisplay(tsIso),
              )}</div>` +
              `<div style="font-size:11px;color:#7DD3FC;">${escapeHtml(phaseLabel)}</div>` +
              `</div>`,
          ];

          const histPt = historyByMs.get(ms);
          if (histPt) {
            const valStr =
              histPt.pm25_ugm3 !== null && Number.isFinite(histPt.pm25_ugm3)
                ? `${histPt.pm25_ugm3.toFixed(1)} µg/m³`
                : 'N/A';
            rows.push(
              `<div style="display:flex;justify-content:space-between;gap:14px;margin:2px 0;">` +
                `<span><span style="display:inline-block;width:8px;height:8px;border-radius:999px;background:#F8FAFC;margin-right:6px;"></span>Lịch sử</span>` +
                `<span style="font-family:'IBM Plex Mono',monospace;font-weight:600;">${escapeHtml(valStr)}</span>` +
                `</div>` +
                `<div style="font-size:10.5px;margin-bottom:4px;">Trạng thái: ${formatObservedFlagHtml(histPt.is_observed)}</div>`,
            );
          }

          for (const { series, ptsMap } of forecastMaps) {
            const pt = ptsMap.get(ms);
            if (!pt) continue;
            const mId = series.model as ModelId;
            const color = MODEL_COLORS[mId] ?? '#38BDF8';
            const label = MODEL_META[mId]?.label ?? series.model;
            const sevMeta =
              getPm25SeverityMeta(pt.severity_band) ??
              getPm25SeverityMeta(classifyPm25SeverityBand(pt.pm25_ugm3));

            rows.push(
              `<div style="margin:4px 0;padding:3px 0;border-top:1px dashed rgba(148,163,184,0.12);">` +
                `<div style="display:flex;justify-content:space-between;gap:14px;">` +
                `<span><span style="display:inline-block;width:8px;height:8px;border-radius:999px;background:${color};margin-right:6px;"></span>${escapeHtml(
                  label,
                )}</span>` +
                `<span style="font-family:'IBM Plex Mono',monospace;font-weight:600;color:${
                  sevMeta?.color ?? '#F1F5F9'
                };">${pt.pm25_ugm3.toFixed(1)} µg/m³</span>` +
                `</div>` +
                `<div style="font-size:10px;color:#94A3B8;display:flex;justify-content:space-between;gap:10px;">` +
                `<span>${escapeHtml(series.serving_variant)}</span>` +
                `<span style="font-family:'IBM Plex Mono',monospace;">${series.latency_ms.toFixed(1)} ms</span>` +
                `</div>` +
                `</div>`,
            );
          }

          if (showGroundTruth) {
            const gtPt = gtByMs.get(ms);
            if (gtPt) {
              const gtStr =
                gtPt.pm25_ugm3 !== null && Number.isFinite(gtPt.pm25_ugm3)
                  ? `${gtPt.pm25_ugm3.toFixed(1)} µg/m³`
                  : 'N/A';
              rows.push(
                `<div style="margin-top:5px;padding-top:4px;border-top:1px solid rgba(148,163,184,0.2);">` +
                  `<div style="display:flex;justify-content:space-between;gap:14px;">` +
                  `<span><span style="display:inline-block;width:8px;height:8px;border-radius:999px;background:#94A3B8;margin-right:6px;"></span>Ground Truth</span>` +
                  `<span style="font-family:'IBM Plex Mono',monospace;font-weight:600;">${escapeHtml(gtStr)}</span>` +
                  `</div>` +
                  `<div style="font-size:10.5px;">Mặt nạ: ${formatObservedFlagHtml(gtPt.is_observed)}</div>` +
                  `</div>`,
              );
            }
          }

          return rows.join('');
        },
      },
      xAxis: {
        type: 'category',
        data: timelineIsos,
        boundaryGap: false,
        axisLine: {
          lineStyle: { color: 'rgba(148, 163, 184, 0.25)' },
        },
        axisTick: {
          lineStyle: { color: 'rgba(148, 163, 184, 0.25)' },
        },
        axisLabel: {
          color: '#94A3B8',
          fontSize: 10,
          formatter: (val: string) => formatShanghaiShort(val),
        },
      },
      yAxis: {
        type: 'value',
        name: 'PM2.5 (µg/m³)',
        nameTextStyle: {
          color: '#94A3B8',
          fontSize: 11,
          padding: [0, 0, 0, 10],
        },
        min: 0,
        max: yAxisMax,
        splitLine: {
          lineStyle: {
            color: 'rgba(148, 163, 184, 0.1)',
            type: 'dashed',
          },
        },
        axisLabel: {
          color: '#94A3B8',
          fontSize: 10.5,
        },
      },
      dataZoom: [
        {
          type: 'inside',
          xAxisIndex: 0,
          filterMode: 'none',
        },
        {
          type: 'slider',
          xAxisIndex: 0,
          height: 22,
          bottom: 10,
          startValue: defaultStartIdx,
          endValue: timelineIsos.length - 1,
          borderColor: 'rgba(148, 163, 184, 0.22)',
          backgroundColor: '#070B14',
          fillerColor: 'rgba(56, 189, 248, 0.15)',
          handleStyle: {
            color: '#38BDF8',
            borderColor: '#7DD3FC',
          },
          moveHandleStyle: {
            color: '#64748B',
          },
          textStyle: {
            color: '#94A3B8',
            fontSize: 10,
          },
          labelFormatter: (_value: number, valueStr: string) =>
            formatShanghaiShort(valueStr),
        },
      ],
      series: allSeries,
    };
  }, [data, showGroundTruth]);

  useEffect(() => {
    const instance = chartRef.current;
    if (!instance) return;
    if (!chartOption) {
      instance.clear();
      return;
    }
    instance.setOption(chartOption, { notMerge: true });
  }, [chartOption]);

  return (
    <section className="obs-panel flex flex-col overflow-hidden rounded-2xl">
      {/* Header biểu đồ */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-3">
        <div className="flex items-center gap-2">
          <ChartLineUp size={18} weight="duotone" className="text-sky-400" aria-hidden="true" />
          <div>
            <h3 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
              Biểu đồ Lịch sử 96h & Dự báo Đa mô hình
            </h3>
            <p className="text-xs text-[#94A3B8]">
              {data
                ? `Trạm ${data.station} · Mốc t₀ ${formatShanghaiDisplay(data.origin_iso)} · H = ${data.horizon}h · ${
                    data.feature_mode === 'univariate' ? 'Univariate (D=1)' : 'Multivariate (D=31)'
                  } · ${data.variant} (${data.engine})`
                : 'Hiển thị chuỗi 96h lịch sử, đường dự báo 1..4 mô hình và Ground Truth'}
            </p>
          </div>
        </div>

        <span className="inline-flex items-center gap-1.5 rounded-full border border-pink-500/35 bg-pink-500/10 px-2.5 py-1 text-[11px] font-medium text-pink-200">
          <Info size={13} aria-hidden="true" />
          Vùng hồng ≥ 150 µg/m³: Ngưỡng Smog Spike theo giờ (KHÔNG phải AQI 24h)
        </span>
      </div>

      {/* Vùng canvas ECharts luôn gắn DOM + lớp phủ trạng thái */}
      <div className="relative h-[380px] w-full bg-[#070B14]/40 sm:h-[430px]">
        <div ref={chartContainerRef} className="h-full w-full" />

        {isLoading && (
          <div className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-2 bg-[#070B14]/70 backdrop-blur-[2px]">
            <SpinnerGap size={28} className="animate-spin text-sky-400" aria-hidden="true" />
            <span className="text-xs font-medium text-[#F1F5F9]">
              Đang thực thi suy luận tuần tự qua hàng đợi bảo toàn RAM...
            </span>
          </div>
        )}

        {!isLoading && error && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#070B14]/85 p-4">
            <div className="max-w-lg rounded-2xl border border-red-500/40 bg-[#0E1626] p-4 text-xs text-red-100 shadow-xl">
              <div className="flex items-start gap-2.5">
                <WarningCircle
                  size={18}
                  weight="fill"
                  className="mt-0.5 shrink-0 text-red-400"
                  aria-hidden="true"
                />
                <div className="space-y-1.5">
                  <div className="font-semibold text-red-200">
                    Không thể tải kết quả dự báo ({error.errorCode})
                  </div>
                  <p className="leading-relaxed text-red-100/90">{error.userMessage}</p>
                  {error.blockedModels.length > 0 && (
                    <div className="font-mono text-[11px] text-amber-200">
                      Mô hình bị chặn: {error.blockedModels.join(', ')}
                    </div>
                  )}
                  {error.missingAssets.length > 0 && (
                    <div className="font-mono text-[11px] text-amber-200">
                      Thiếu tài nguyên: {error.missingAssets.join(', ')}
                    </div>
                  )}
                  {onRetry && (
                    <button
                      type="button"
                      onClick={onRetry}
                      className="mt-1 inline-flex items-center rounded-lg border border-red-400/40 bg-red-500/20 px-3 py-1 font-medium text-red-100 transition hover:bg-red-500/30"
                    >
                      Thử chạy lại
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {!isLoading && !error && !data && (
          <div className="absolute inset-0 z-10 flex items-center justify-center p-4">
            <div className="max-w-md rounded-2xl border border-slate-800 bg-[#0E1626]/95 p-5 text-center text-xs text-[#94A3B8]">
              {!liveInferenceEnabled ? (
                <div className="space-y-2">
                  <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-xl border border-amber-500/35 bg-amber-500/15 text-amber-300">
                    <Lock size={20} weight="duotone" aria-hidden="true" />
                  </div>
                  <div className="font-semibold text-[#F1F5F9]">
                    Suy luận thời gian thực chưa khả dụng (Cấp 0 / Thiếu tài nguyên)
                  </div>
                  <p className="leading-relaxed">
                    Máy chủ cần mount thư mục mô hình ONNX/PyTorch, 3 scaler và dữ liệu telemetry để chạy dự báo trực tiếp.
                  </p>
                  {missingAssets.length > 0 && (
                    <p className="font-mono text-[10.5px] text-amber-200/85">
                      Thiếu: {missingAssets.join(', ')}
                    </p>
                  )}
                </div>
              ) : (
                <div className="space-y-1.5">
                  <div className="font-semibold text-[#F1F5F9]">
                    Chưa có chuỗi dự báo được hiển thị
                  </div>
                  <p>
                    Chọn trạm, mốc thời gian t₀, tầm nhìn và ít nhất 1 mô hình rồi nhấn{' '}
                    <strong className="text-sky-300">Chạy dự báo</strong>.
                  </p>
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Ghi chú đọc biểu đồ Ground Truth & DataZoom */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 bg-[#070B14]/70 px-4 py-2 text-[11px] text-[#94A3B8]">
        <span>
          Cuộn chuột hoặc kéo thanh trượt phía dưới biểu đồ để phóng to cửa sổ thời gian.
        </span>
        {showGroundTruth && (
          <span>
            Ground Truth: chấm sáng = <strong className="text-emerald-300">Quan trắc thật</strong> ·
            chấm hổ phách = <strong className="text-amber-300">Điền khuyết</strong> (không tính vào MAE/RMSE).
          </span>
        )}
      </div>
    </section>
  );
}

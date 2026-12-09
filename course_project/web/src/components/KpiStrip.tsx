import {
  Clock,
  CloudFog,
  Gauge,
  Thermometer,
  TrendUp,
  Wind,
} from '@phosphor-icons/react';
import {
  classifyPm25SeverityBand,
  getPm25SeverityMeta,
  MODEL_COLORS,
  MODEL_META,
  type ModelForecastSeries,
  type ModelId,
  type StationForecastResponse,
} from '../types/observatory';
import { formatShanghaiDisplay, formatShanghaiShort } from '../utils/shanghaiTime';

export interface KpiStripProps {
  data: StationForecastResponse | null;
  isLoading: boolean;
  expectedModelCount?: number;
}

function getMaskObservationBadge(isObserved: boolean | null | undefined): {
  label: string;
  badgeClass: string;
} {
  if (isObserved === true) {
    return {
      label: 'Quan trắc thật',
      badgeClass: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300',
    };
  }
  if (isObserved === false) {
    return {
      label: 'Điền khuyết',
      badgeClass: 'border-amber-500/40 bg-amber-500/15 text-amber-200',
    };
  }
  return {
    label: 'Không rõ nguồn mask',
    badgeClass: 'border-slate-600/60 bg-slate-800/70 text-slate-300',
  };
}

function formatKpiUnavailableReason(data: StationForecastResponse): string {
  if (data.kpi_unavailable_reason === 'no_observed_ground_truth_in_window') {
    return 'N/A (0 giờ quan trắc thật)';
  }
  if (data.kpi_unavailable_reason === 'observed_mask_source_unavailable') {
    return 'N/A (Thiếu nguồn mặt nạ quan trắc thô)';
  }
  if (!data.observed_mask_available) {
    return 'N/A (Thiếu nguồn mặt nạ quan trắc thô)';
  }
  return 'N/A (0 giờ quan trắc thật)';
}

function canDisplayObservedKpi(data: StationForecastResponse): boolean {
  return (
    data.observed_mask_available === true &&
    data.observed_gt_count !== null &&
    data.observed_gt_count > 0
  );
}

function formatSeriesMetric(
  data: StationForecastResponse,
  value: number | null,
): string {
  if (!canDisplayObservedKpi(data)) {
    return formatKpiUnavailableReason(data);
  }
  if (value === null || !Number.isFinite(value)) {
    return 'N/A';
  }
  return `${value.toFixed(2)} µg/m³`;
}

export function KpiStrip({
  data,
  isLoading,
  expectedModelCount = 2,
}: KpiStripProps) {
  if (!data) {
    const placeholderRows = Math.max(1, expectedModelCount);
    return (
      <div className="space-y-3">
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {[
            'PM2.5 tại mốc t₀',
            'Đỉnh dự báo & Giờ ≥ 150 µg/m³',
            'MAE / RMSE (Quan trắc thật)',
            'Khí tượng tại t₀',
          ].map((title) => (
            <div
              key={title}
              className="obs-panel flex min-h-[196px] flex-col justify-between rounded-2xl p-4"
            >
              <div className="text-xs font-medium text-[#94A3B8]">{title}</div>
              <div className="font-mono-tabular text-lg font-semibold text-[#8A9AB2]">
                {isLoading ? 'Đang tính...' : 'Đang khởi tạo...'}
              </div>
              <div className="text-[11px] text-[#8A9AB2]">
                Đang đồng bộ cửa sổ dự báo trạm PRSA
              </div>
            </div>
          ))}
        </div>

        <div className="obs-panel overflow-hidden rounded-2xl">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-2.5">
            <div className="flex items-center gap-2 text-xs font-semibold text-[#F1F5F9]">
              <Clock size={15} className="text-sky-400" aria-hidden="true" />
              <span>Bảng đối chiếu mô hình suy luận ({placeholderRows} mô hình)</span>
            </div>
            <span className="font-mono-tabular text-[11px] text-[#8A9AB2]">
              {isLoading ? 'Đang thực thi suy luận ONNX...' : 'Chờ dữ liệu trạm'}
            </span>
          </div>
          <div className="divide-y divide-slate-800/70">
            <div className="h-[34px] bg-[#070B14]/70" />
            {Array.from({ length: placeholderRows }).map((_, idx) => (
              <div key={idx} className="flex h-[53px] items-center px-4 text-xs text-[#8A9AB2]">
                Đang chuẩn bị kết quả mô hình #{idx + 1}...
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  const met = data.meteorology_at_origin;
  const lastHistoryPoint =
    data.history.length > 0 ? data.history[data.history.length - 1] : null;
  const originPm25 =
    typeof met?.pm25_ugm3 === 'number' && Number.isFinite(met.pm25_ugm3)
      ? met.pm25_ugm3
      : (lastHistoryPoint?.pm25_ugm3 ?? null);
  const originIsObserved =
    met?.pm25_is_observed !== undefined
      ? met.pm25_is_observed
      : lastHistoryPoint?.is_observed;
  const originSevMeta =
    originPm25 !== null
      ? getPm25SeverityMeta(classifyPm25SeverityBand(originPm25))
      : null;
  const originObsBadge = getMaskObservationBadge(originIsObserved);

  const primarySeries: ModelForecastSeries | null = data.forecasts[0] ?? null;
  const primaryModelLabel = primarySeries
    ? (MODEL_META[primarySeries.model as ModelId]?.label ?? primarySeries.model)
    : 'N/A';

  const hasObservedKpi = canDisplayObservedKpi(data);
  const unavailableLabel = formatKpiUnavailableReason(data);

  return (
    <div className="space-y-3">
      {/* 4 Thẻ KPI Chính (min-h-[196px] khớp skeleton chống CLS) */}
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {/* Card 1: PM2.5 tại mốc t₀ */}
        <div className="obs-panel flex min-h-[196px] flex-col justify-between rounded-2xl p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#94A3B8]">
              <CloudFog size={15} className="text-sky-400" aria-hidden="true" />
              PM2.5 tại mốc t₀
            </span>
            <span
              className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${originObsBadge.badgeClass}`}
            >
              {originObsBadge.label}
            </span>
          </div>

          <div className="mt-2.5 flex flex-wrap items-baseline gap-2">
            <span
              className="font-mono-tabular text-2xl font-bold"
              style={{ color: originSevMeta?.color ?? '#F1F5F9' }}
            >
              {originPm25 !== null ? `${originPm25.toFixed(1)}` : 'N/A'}
            </span>
            {originPm25 !== null && (
              <span className="text-xs text-[#94A3B8]">µg/m³</span>
            )}
            {originSevMeta && (
              <span
                className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${originSevMeta.badgeClass}`}
              >
                {originSevMeta.shortLabelVi}
              </span>
            )}
          </div>

          <div className="mt-2 font-mono-tabular text-[11px] text-[#8A9AB2]">
            {formatShanghaiDisplay(data.origin_iso)}
          </div>
        </div>

        {/* Card 2: Đỉnh dự báo & Số giờ >= 150 µg/m³ */}
        <div className="obs-panel flex flex-col justify-between rounded-2xl p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#94A3B8]">
              <TrendUp size={15} className="text-pink-400" aria-hidden="true" />
              Đỉnh dự báo ({primaryModelLabel})
            </span>
            {primarySeries && (
              <span className="rounded-full border border-pink-500/35 bg-pink-500/15 px-2 py-0.5 font-mono-tabular text-[10px] font-medium text-pink-200">
                {primarySeries.smog_spike_hours}/{data.horizon}h ≥ 150
              </span>
            )}
          </div>

          <div className="mt-2.5 flex items-baseline gap-2">
            <span className="font-mono-tabular text-2xl font-bold text-[#F1F5F9]">
              {primarySeries?.peak_pm25_ugm3 !== null &&
              primarySeries?.peak_pm25_ugm3 !== undefined
                ? primarySeries.peak_pm25_ugm3.toFixed(1)
                : 'N/A'}
            </span>
            {primarySeries?.peak_pm25_ugm3 !== null &&
              primarySeries?.peak_pm25_ugm3 !== undefined && (
                <span className="text-xs text-[#94A3B8]">µg/m³</span>
              )}
          </div>

          <div className="mt-2 flex items-center justify-between gap-2 text-[11px] text-[#8A9AB2]">
            <span>
              Đỉnh lúc:{' '}
              <span className="font-mono-tabular text-[#CBD5E1]">
                {primarySeries?.peak_timestamp_iso
                  ? formatShanghaiShort(primarySeries.peak_timestamp_iso)
                  : 'N/A'}
              </span>
            </span>
            <span>Ngưỡng giờ</span>
          </div>
        </div>

        {/* Card 3: MAE / RMSE trên giờ quan trắc thật */}
        <div className="obs-panel flex min-w-0 flex-col justify-between rounded-2xl p-4">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#94A3B8]">
              <Gauge size={15} className="shrink-0 text-emerald-400" aria-hidden="true" />
              <span>KPI ({primaryModelLabel})</span>
            </span>
            {hasObservedKpi && (
              <span className="shrink-0 whitespace-nowrap rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2 py-0.5 font-mono-tabular text-[10px] font-medium text-emerald-300">
                {data.observed_gt_count}/{data.horizon}h thật
              </span>
            )}
          </div>

          {hasObservedKpi ? (
            <>
              <div className="mt-2.5 space-y-1.5">
                <div className="flex items-baseline justify-between gap-2 rounded-lg bg-[#070B14]/45 px-2.5 py-1.5">
                  <span className="text-[10.5px] font-medium uppercase tracking-wide text-[#94A3B8]">
                    MAE
                  </span>
                  <span className="font-mono-tabular text-base font-bold text-[#F1F5F9]">
                    {data.mae !== null && Number.isFinite(data.mae)
                      ? data.mae.toFixed(2)
                      : 'N/A'}
                    <span className="ml-1 text-[10.5px] font-normal text-[#94A3B8]">
                      µg/m³
                    </span>
                  </span>
                </div>
                <div className="flex items-baseline justify-between gap-2 rounded-lg bg-[#070B14]/45 px-2.5 py-1.5">
                  <span className="text-[10.5px] font-medium uppercase tracking-wide text-[#94A3B8]">
                    RMSE
                  </span>
                  <span className="font-mono-tabular text-base font-bold text-[#F1F5F9]">
                    {data.rmse !== null && Number.isFinite(data.rmse)
                      ? data.rmse.toFixed(2)
                      : 'N/A'}
                    <span className="ml-1 text-[10.5px] font-normal text-[#94A3B8]">
                      µg/m³
                    </span>
                  </span>
                </div>
              </div>
              <div className="mt-1.5 text-[10.5px] text-[#8A9AB2]">
                Chỉ tính trên {data.observed_gt_count}/{data.horizon} giờ có pm25_is_observed = true
              </div>
            </>
          ) : (
            <div className="mt-2.5 space-y-1">
              <div className="font-mono-tabular text-sm font-semibold text-amber-200">
                {unavailableLabel}
              </div>
              <p className="text-[10.5px] leading-snug text-[#8A9AB2]">
                {data.kpi_unavailable_reason === 'observed_mask_source_unavailable' ||
                !data.observed_mask_available
                  ? 'Không tính sai số giả trên dữ liệu đã điền khuyết khi thiếu nguồn mặt nạ thô.'
                  : 'Cửa sổ tương lai không có giờ quan trắc thật nào để đối chiếu.'}
              </p>
            </div>
          )}
        </div>

        {/* Card 4: Khí tượng tại mốc t₀ */}
        <div className="obs-panel flex flex-col justify-between rounded-2xl p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#94A3B8]">
              <Thermometer size={15} className="text-orange-300" aria-hidden="true" />
              Khí tượng tại t₀
            </span>
            <span className="inline-flex items-center gap-1 font-mono-tabular text-[11px] text-sky-300">
              <Wind size={13} aria-hidden="true" />
              {met?.wd ?? 'N/A'}
            </span>
          </div>

          <div className="mt-2 grid grid-cols-2 gap-1.5 font-mono-tabular text-[10.5px]">
            <div className="flex min-w-0 items-center justify-between gap-1 rounded-lg bg-[#070B14]/45 px-2 py-1">
              <span className="text-[#8A9AB2]">TEMP</span>
              <span className="whitespace-nowrap font-semibold text-[#F1F5F9]">
                {typeof met?.temp_c === 'number' ? `${met.temp_c.toFixed(1)}°C` : 'N/A'}
              </span>
            </div>
            <div className="flex min-w-0 items-center justify-between gap-1 rounded-lg bg-[#070B14]/45 px-2 py-1">
              <span className="text-[#8A9AB2]">DEWP</span>
              <span className="whitespace-nowrap font-semibold text-[#F1F5F9]">
                {typeof met?.dewp_c === 'number' ? `${met.dewp_c.toFixed(1)}°C` : 'N/A'}
              </span>
            </div>
            <div className="flex min-w-0 items-center justify-between gap-1 rounded-lg bg-[#070B14]/45 px-2 py-1">
              <span className="text-[#8A9AB2]">PRES</span>
              <span className="whitespace-nowrap font-semibold text-[#F1F5F9]">
                {typeof met?.pres_hpa === 'number' ? `${met.pres_hpa.toFixed(0)} hPa` : 'N/A'}
              </span>
            </div>
            <div className="flex min-w-0 items-center justify-between gap-1 rounded-lg bg-[#070B14]/45 px-2 py-1">
              <span className="text-[#8A9AB2]">WSPM</span>
              <span className="whitespace-nowrap font-semibold text-[#F1F5F9]">
                {typeof met?.wspm_ms === 'number' ? `${met.wspm_ms.toFixed(1)} m/s` : 'N/A'}
              </span>
            </div>
          </div>

          <div className="mt-1.5 flex items-center justify-between font-mono-tabular text-[10.5px] text-[#8A9AB2]">
            <span>Mưa: {typeof met?.rain_mm === 'number' ? `${met.rain_mm.toFixed(1)} mm` : 'N/A'}</span>
            <span>
              {typeof met?.wd_flow_deg === 'number'
                ? `Dòng gió ${met.wd_flow_deg.toFixed(0)}°`
                : 'Không rõ góc dòng'}
            </span>
          </div>
        </div>
      </div>

      {/* Bảng đối chiếu chi tiết theo từng mô hình (hiển thị độ trễ, serving_variant, MAE/RMSE riêng) */}
      {data.forecasts.length > 0 && (
        <div className="obs-panel overflow-hidden rounded-2xl">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-2.5">
            <div className="flex items-center gap-2 text-xs font-semibold text-[#F1F5F9]">
              <Clock size={15} className="text-sky-400" aria-hidden="true" />
              <span>
                So sánh {data.forecasts.length} mô hình đã chạy (Engine: {data.engine})
              </span>
            </div>
            <span className="font-mono-tabular text-[11px] text-[#94A3B8]">
              {hasObservedKpi
                ? `MAE/RMSE đối chiếu trên ${data.observed_gt_count}/${data.horizon} giờ quan trắc thật`
                : unavailableLabel}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] text-left text-xs">
              <thead className="border-b border-slate-800/80 bg-[#070B14]/70 text-[11px] uppercase tracking-wide text-[#94A3B8]">
                <tr>
                  <th className="px-4 py-2 font-medium">Mô hình</th>
                  <th className="px-4 py-2 font-medium">Biến thể phục vụ</th>
                  <th className="px-4 py-2 font-medium text-right">Độ trễ</th>
                  <th className="px-4 py-2 font-medium text-right">Đỉnh dự báo</th>
                  <th className="px-4 py-2 font-medium text-right">Giờ ≥ 150</th>
                  <th className="px-4 py-2 font-medium text-right">MAE</th>
                  <th className="px-4 py-2 font-medium text-right">RMSE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {data.forecasts.map((series) => {
                  const mId = series.model as ModelId;
                  const meta = MODEL_META[mId];
                  const color = MODEL_COLORS[mId] ?? '#38BDF8';
                  const isInformerDeterministic =
                    series.serving_variant.includes('DeterministicServing');

                  return (
                    <tr
                      key={series.model_key}
                      className="transition hover:bg-[#162238]/60"
                    >
                      <td className="px-4 py-2.5">
                        <div className="flex items-center gap-2">
                          <span
                            className="h-2.5 w-2.5 shrink-0 rounded-full"
                            style={{ backgroundColor: color }}
                          />
                          <div>
                            <div className="font-semibold text-[#F1F5F9]">
                              {meta?.label ?? series.model}
                            </div>
                            <div className="font-mono-tabular text-[10px] text-[#8A9AB2]">
                              {series.model_key}
                            </div>
                          </div>
                        </div>
                      </td>
                      <td className="px-4 py-2.5">
                        <span
                          className={`inline-flex rounded-full border px-2 py-0.5 font-mono-tabular text-[10.5px] font-medium ${
                            isInformerDeterministic
                              ? 'border-violet-400/40 bg-violet-500/15 text-violet-200'
                              : 'border-slate-700 bg-[#070B14] text-[#CBD5E1]'
                          }`}
                        >
                          {series.serving_variant}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono-tabular text-[#CBD5E1]">
                        {series.latency_ms.toFixed(1)} ms
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono-tabular">
                        <span className="font-semibold text-[#F1F5F9]">
                          {series.peak_pm25_ugm3 !== null
                            ? `${series.peak_pm25_ugm3.toFixed(1)} µg/m³`
                            : 'N/A'}
                        </span>
                        {series.peak_timestamp_iso && (
                          <div className="text-[10px] text-[#8A9AB2]">
                            {formatShanghaiShort(series.peak_timestamp_iso)}
                          </div>
                        )}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono-tabular text-[#CBD5E1]">
                        {series.smog_spike_hours}/{data.horizon}h
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono-tabular font-semibold text-[#F1F5F9]">
                        {formatSeriesMetric(data, series.mae)}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono-tabular font-semibold text-[#F1F5F9]">
                        {formatSeriesMetric(data, series.rmse)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

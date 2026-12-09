import { type KeyboardEvent, useRef, useState } from 'react';
import {
  ArrowClockwise,
  Broadcast,
  CaretDown,
  CaretUp,
  ChartBar,
  CheckCircle,
  Cpu,
  FileCsv,
  MapTrifold,
  Microscope,
  ShieldCheck,
  ShieldWarning,
  SpinnerGap,
  WarningCircle,
  Wind,
  XCircle,
} from '@phosphor-icons/react';
import type { ObservatoryApiError } from '../api/client';
import type {
  CapabilitiesSchema,
  HealthResponse,
  ObservatoryTabId,
} from '../types/observatory';

export interface TopNavProps {
  activeTab: ObservatoryTabId;
  onTabChange: (tab: ObservatoryTabId) => void;
  health: HealthResponse | null;
  isHealthLoading: boolean;
  healthError: ObservatoryApiError | null;
  onRefreshHealth: () => void;
}

interface NavTabItem {
  id: ObservatoryTabId;
  title: string;
  subtitleVi: string;
  Icon: typeof MapTrifold;
}

const WORKSPACE_TABS: readonly NavTabItem[] = [
  {
    id: 'map-forecast',
    title: 'Map & Forecast',
    subtitleVi: 'Bản đồ & Dự báo',
    Icon: MapTrifold,
  },
  {
    id: 'xai-lab',
    title: 'XAI Lab',
    subtitleVi: 'Giải thích Glass-Box',
    Icon: Microscope,
  },
  {
    id: 'model-arena',
    title: 'Model Arena',
    subtitleVi: 'Đấu trường Ablation',
    Icon: ChartBar,
  },
  {
    id: 'csv-sandbox',
    title: 'CSV Sandbox',
    subtitleVi: 'Kiểm toán & Suy luận',
    Icon: FileCsv,
  },
];

const CAPABILITY_LABELS: ReadonlyArray<{
  key: keyof CapabilitiesSchema;
  labelVi: string;
}> = [
  { key: 'map_replay', labelVi: 'Phát lại bản đồ 12 trạm (map_replay)' },
  { key: 'live_inference', labelVi: 'Suy luận thời gian thực (live_inference)' },
  { key: 'observed_gt_kpi', labelVi: 'KPI trên mặt nạ thật (observed_gt_kpi)' },
  { key: 'xai_archived_summary', labelVi: 'XAI lưu trữ WP04 (xai_archived_summary)' },
  { key: 'xai_interactive_matrix', labelVi: 'Heatmap IG tái lập (xai_interactive_matrix)' },
  { key: 'arena_metrics', labelVi: 'Bảng chỉ số Arena (arena_metrics)' },
  { key: 'csv_audit', labelVi: 'Kiểm toán CSV (csv_audit)' },
  { key: 'csv_sample_available', labelVi: 'CSV mẫu chỉ đọc (csv_sample_available)' },
];

function formatTierLabel(tier: string): string {
  switch (tier) {
    case 'tier_1_onnx_runtime':
      return 'Cấp 1 · ONNX';
    case 'tier_2_pytorch_fallback':
      return 'Cấp 2 · PyTorch';
    case 'tier_0_zero_mount':
      return 'Cấp 0 · Zero-Mount';
    default:
      return tier;
  }
}

export function TopNav({
  activeTab,
  onTabChange,
  health,
  isHealthLoading,
  healthError,
  onRefreshHealth,
}: TopNavProps) {
  const [detailsOpen, setDetailsOpen] = useState(false);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const isTierZero = health?.tier === 'tier_0_zero_mount';
  const manifestVerified = Boolean(health?.manifest_verified);
  const servableCount = health?.servable_models_count ?? 0;

  const handleTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    const count = WORKSPACE_TABS.length;
    let nextIdx: number | null = null;
    if (e.key === 'ArrowRight') {
      nextIdx = (idx + 1) % count;
    } else if (e.key === 'ArrowLeft') {
      nextIdx = (idx - 1 + count) % count;
    } else if (e.key === 'Home') {
      nextIdx = 0;
    } else if (e.key === 'End') {
      nextIdx = count - 1;
    }
    if (nextIdx !== null) {
      e.preventDefault();
      const targetTab = WORKSPACE_TABS[nextIdx];
      onTabChange(targetTab.id);
      tabRefs.current[nextIdx]?.focus();
    }
  };

  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#070B14]/95 backdrop-blur-md">
      <div className="mx-auto max-w-[1600px] px-3 sm:px-6">
        <div className="flex flex-wrap items-center justify-between gap-3 py-2.5">
          {/* Brand Title */}
          <div className="flex min-w-0 max-w-full flex-1 items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-sky-400/30 bg-[#0E1626] text-sky-400 shadow-[0_0_20px_-6px_rgba(56,189,248,0.45)]">
              <Wind size={22} weight="duotone" aria-hidden="true" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="flex min-w-0 items-center gap-2">
                <h1 className="truncate text-sm font-semibold tracking-tight text-[#F1F5F9] sm:text-base">
                  Beijing PM2.5 Atmospheric Observatory
                </h1>
                <span className="hidden shrink-0 rounded border border-sky-400/30 bg-sky-500/10 px-1.5 py-0.5 font-mono-tabular text-[10px] font-medium uppercase tracking-wider text-sky-300 md:inline-block">
                  DL-PM25-BJ
                </span>
              </div>
              <p className="truncate text-xs text-[#94A3B8]">
                Đài Quan Trắc Khí Quyển 12 Trạm PRSA Bắc Kinh · +08:00
              </p>
            </div>
          </div>

          {/* Live Engine & Capability Status Pill (min-h-9 ổn định chống giật chiều cao Header) */}
          <div className="relative flex min-h-[36px] max-w-full items-center gap-2">
            {isHealthLoading && !health ? (
              <div className="flex h-9 items-center gap-2 rounded-full border border-slate-700/70 bg-[#0E1626] px-3.5 text-xs text-[#94A3B8]">
                <SpinnerGap size={15} className="animate-spin text-sky-400" aria-hidden="true" />
                <span>Đang kiểm tra API...</span>
              </div>
            ) : healthError && !health ? (
              <div className="flex min-h-[36px] items-center gap-2 rounded-full border border-red-500/40 bg-red-500/10 px-3 py-1.5 text-xs text-red-200">
                <WarningCircle size={15} weight="fill" className="text-red-400" aria-hidden="true" />
                <span>Mất kết nối API</span>
                <button
                  type="button"
                  onClick={onRefreshHealth}
                  className="ml-1 inline-flex items-center gap-1 rounded-full bg-red-500/20 px-2.5 py-1 text-[11px] font-medium text-red-100 transition hover:bg-red-500/30"
                >
                  <ArrowClockwise size={12} aria-hidden="true" />
                  Thử lại
                </button>
              </div>
            ) : health ? (
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => setDetailsOpen((prev) => !prev)}
                  aria-expanded={detailsOpen}
                  className={`inline-flex min-h-[36px] items-center gap-2 rounded-full border px-3.5 py-1.5 text-xs transition ${
                    isTierZero
                      ? 'border-amber-500/40 bg-amber-500/10 text-amber-200 hover:bg-amber-500/15'
                      : 'border-slate-700/80 bg-[#0E1626] text-[#F1F5F9] hover:border-sky-400/40 hover:bg-[#162238]'
                  }`}
                >
                  <Broadcast
                    size={15}
                    weight="fill"
                    className={isTierZero ? 'text-amber-400' : 'text-emerald-400'}
                    aria-hidden="true"
                  />
                  <span className="font-medium">{formatTierLabel(health.tier)}</span>
                  <span className="text-slate-500" aria-hidden="true">|</span>
                  <span className="inline-flex items-center gap-1 font-mono-tabular text-[11px] text-sky-300">
                    <Cpu size={13} aria-hidden="true" />
                    {health.engine}
                  </span>
                  <span className="hidden text-slate-500 sm:inline" aria-hidden="true">|</span>
                  <span className="hidden font-mono-tabular text-[11px] text-[#94A3B8] sm:inline">
                    {servableCount} mô hình phục vụ
                  </span>
                  <span
                    className={`hidden items-center gap-1 rounded-full px-1.5 py-0.5 text-[10px] font-medium md:inline-flex ${
                      manifestVerified
                        ? 'bg-emerald-500/15 text-emerald-300'
                        : 'bg-amber-500/15 text-amber-300'
                    }`}
                  >
                    {manifestVerified ? (
                      <ShieldCheck size={12} weight="fill" aria-hidden="true" />
                    ) : (
                      <ShieldWarning size={12} weight="fill" aria-hidden="true" />
                    )}
                    {manifestVerified ? 'Manifest SHA-256' : 'Chưa có Manifest'}
                  </span>
                  {health.informer_release_blocked === true && (
                    <span className="hidden rounded-full bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-medium text-amber-200 lg:inline">
                      Informer bị chặn
                    </span>
                  )}
                  {detailsOpen ? (
                    <CaretUp size={13} className="text-[#94A3B8]" aria-hidden="true" />
                  ) : (
                    <CaretDown size={13} className="text-[#94A3B8]" aria-hidden="true" />
                  )}
                </button>

                <button
                  type="button"
                  onClick={onRefreshHealth}
                  disabled={isHealthLoading}
                  title="Làm mới trạng thái /api/health"
                  className="inline-flex h-9 w-9 items-center justify-center rounded-full border border-slate-700/80 bg-[#0E1626] text-[#94A3B8] transition hover:border-sky-400/40 hover:bg-[#162238] hover:text-[#F1F5F9] disabled:opacity-50"
                >
                  <ArrowClockwise
                    size={15}
                    className={isHealthLoading ? 'animate-spin text-sky-400' : ''}
                    aria-hidden="true"
                  />
                  <span className="sr-only">Làm mới trạng thái hệ thống</span>
                </button>
              </div>
            ) : null}

            {/* Diagnostic Capability Popover */}
            {detailsOpen && health && (
              <div className="obs-panel absolute right-0 top-full z-50 mt-2 w-[320px] rounded-xl p-3.5 text-xs sm:w-[370px]">
                <div className="mb-2.5 flex items-center justify-between border-b border-slate-800 pb-2">
                  <div>
                    <div className="font-semibold text-[#F1F5F9]">
                      Năng lực Runtime & Tài nguyên
                    </div>
                    <div className="font-mono-tabular text-[11px] text-[#94A3B8]">
                      tier={health.tier} · engine={health.engine}
                      {typeof health.rss_mib === 'number' ? ` · RSS ${health.rss_mib.toFixed(1)} MiB` : ''}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setDetailsOpen(false)}
                    className="rounded px-2 py-1 text-[11px] text-[#94A3B8] hover:bg-[#162238] hover:text-[#F1F5F9]"
                  >
                    Đóng
                  </button>
                </div>

                <ul className="space-y-1.5">
                  {CAPABILITY_LABELS.map(({ key, labelVi }) => {
                    const enabled = Boolean(health.capabilities[key]);
                    return (
                      <li
                        key={key}
                        className="flex items-center justify-between gap-2 rounded-md bg-[#070B14]/60 px-2 py-1"
                      >
                        <span className="truncate text-[#94A3B8]">{labelVi}</span>
                        {enabled ? (
                          <span className="inline-flex shrink-0 items-center gap-1 font-medium text-emerald-300">
                            <CheckCircle size={13} weight="fill" aria-hidden="true" />
                            Bật
                          </span>
                        ) : (
                          <span className="inline-flex shrink-0 items-center gap-1 font-medium text-slate-400">
                            <XCircle size={13} weight="fill" aria-hidden="true" />
                            Tắt
                          </span>
                        )}
                      </li>
                    );
                  })}
                </ul>

                <div className="mt-2.5 grid grid-cols-2 gap-2 border-t border-slate-800 pt-2 font-mono-tabular text-[11px]">
                  <div className="rounded bg-[#070B14]/60 px-2 py-1">
                    <div className="text-[#8A9AB2]">Mô hình phục vụ</div>
                    <div className="font-semibold text-[#F1F5F9]">
                      {health.servable_models_count}
                    </div>
                  </div>
                  <div className="rounded bg-[#070B14]/60 px-2 py-1">
                    <div className="text-[#8A9AB2]">Informer Adapter</div>
                    <div className="truncate font-semibold text-[#F1F5F9]">
                      {health.informer_release_blocked
                        ? 'Bị chặn (fail-closed)'
                        : (health.selected_informer_adapter ?? 'Chưa kích hoạt')}
                    </div>
                  </div>
                </div>

                {health.missing_assets.length > 0 && (
                  <div className="mt-2.5 rounded-lg border border-amber-500/30 bg-amber-500/10 p-2 text-[11px] text-amber-200">
                    <div className="mb-1 font-semibold">
                      Tài nguyên chưa gắn ({health.missing_assets.length}):
                    </div>
                    <div className="max-h-24 overflow-y-auto font-mono text-[10px] leading-relaxed text-amber-100/90">
                      {health.missing_assets.join(', ')}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* 4 Workspace Tabs (WAI-ARIA Roving Tabindex + Tabpanel Controls) */}
        <nav
          aria-label="Không gian làm việc chính"
          role="tablist"
          className="-mb-px flex items-stretch gap-1 overflow-x-auto pb-0.5"
        >
          {WORKSPACE_TABS.map(({ id, title, subtitleVi, Icon }, idx) => {
            const isActive = activeTab === id;
            return (
              <button
                key={id}
                ref={(el) => {
                  tabRefs.current[idx] = el;
                }}
                id={`tab-${id}`}
                type="button"
                role="tab"
                aria-selected={isActive}
                aria-controls={`panel-${id}`}
                tabIndex={isActive ? 0 : -1}
                onClick={() => onTabChange(id)}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
                className={`group flex shrink-0 items-center gap-2.5 border-b-2 px-3.5 py-2.5 text-left transition ${
                  isActive
                    ? 'border-sky-400 bg-[#0E1626]/90 text-[#F1F5F9]'
                    : 'border-transparent text-[#94A3B8] hover:border-slate-700 hover:bg-[#0E1626]/40 hover:text-[#F1F5F9]'
                }`}
              >
                <Icon
                  size={18}
                  weight={isActive ? 'duotone' : 'regular'}
                  className={
                    isActive
                      ? 'text-sky-400'
                      : 'text-[#8A9AB2] transition group-hover:text-sky-300'
                  }
                  aria-hidden="true"
                />
                <span className="flex flex-col leading-tight">
                  <span className="text-xs font-semibold sm:text-[13px]">{title}</span>
                  <span className="text-[10px] text-[#8A9AB2] group-hover:text-[#CBD5E1]">
                    {subtitleVi}
                  </span>
                </span>
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
}

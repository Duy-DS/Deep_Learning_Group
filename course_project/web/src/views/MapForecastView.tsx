import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowClockwise,
  CalendarCheck,
  Check,
  ClockCountdown,
  Eye,
  EyeSlash,
  Lock,
  Play,
  ShieldWarning,
  SlidersHorizontal,
  Sparkle,
  SpinnerGap,
  WarningCircle,
} from '@phosphor-icons/react';
import { ObservatoryApiError, observatoryApi } from '../api/client';
import { BeijingAtmosphereMap } from '../components/BeijingAtmosphereMap';
import { ForecastChart } from '../components/ForecastChart';
import { KpiStrip } from '../components/KpiStrip';
import {
  MODEL_COLORS,
  MODEL_IDS,
  MODEL_META,
  type FeatureMode,
  type ForecastHorizon,
  type HealthResponse,
  type MapFrameResponse,
  type ModelId,
  type ModelVariant,
  type SmogEpisodeSummary,
  type StationForecastResponse,
  type StationInfoResponse,
} from '../types/observatory';
import {
  addHoursShanghaiIso,
  formatShanghaiDisplay,
  formatShanghaiShort,
  parseShanghaiInputToIso,
  toShanghaiDateTimeLocalValue,
  validateOriginForStation,
} from '../utils/shanghaiTime';

const HORIZONS: readonly ForecastHorizon[] = [24, 48, 96, 192] as const;

export interface MapForecastViewProps {
  health: HealthResponse | null;
  stations: StationInfoResponse[];
  isBootLoading: boolean;
}

export function MapForecastView({
  health,
  stations,
  isBootLoading,
}: MapForecastViewProps) {
  const [selectedStationId, setSelectedStationId] = useState<string>('Dongsi');
  const [originIso, setOriginIso] = useState<string>('');
  const [draftOriginLocal, setDraftOriginLocal] = useState<string>('');
  const [draftOriginError, setDraftOriginError] = useState<string | null>(null);

  const [horizon, setHorizon] = useState<ForecastHorizon>(24);
  const [selectedModels, setSelectedModels] = useState<ModelId[]>(['patchtst', 'dlinear']);
  const [variant, setVariant] = useState<ModelVariant>('pretrained');
  const [featureMode, setFeatureMode] = useState<FeatureMode>('multivariate');
  const [showGroundTruth, setShowGroundTruth] = useState<boolean>(true);

  const [episodes, setEpisodes] = useState<SmogEpisodeSummary[]>([]);
  const [episodesSettled, setEpisodesSettled] = useState<boolean>(false);
  const [activeReplayFrame, setActiveReplayFrame] = useState<MapFrameResponse | null>(null);

  const [forecastData, setForecastData] = useState<StationForecastResponse | null>(null);
  const [forecastLoading, setForecastLoading] = useState<boolean>(false);
  const [forecastError, setForecastError] = useState<ObservatoryApiError | null>(null);
  const [forecastNonce, setForecastNonce] = useState<number>(0);

  const hasUserChosenOriginRef = useRef<boolean>(false);

  const capabilities = health?.capabilities;
  const liveInferenceEnabled = capabilities?.live_inference === true;
  const mapReplayEnabled = capabilities?.map_replay === true;
  const missingAssets = health?.missing_assets ?? [];
  const informerBlocked = health?.informer_release_blocked === true;

  // Đồng bộ trạm mặc định nếu danh sách trạm không có Dongsi
  useEffect(() => {
    if (stations.length === 0) return;
    if (!stations.some((s) => s.station_id === selectedStationId)) {
      setSelectedStationId(stations[0].station_id);
    }
  }, [stations, selectedStationId]);

  const selectedStation = useMemo(
    () => stations.find((s) => s.station_id === selectedStationId) ?? stations[0],
    [stations, selectedStationId],
  );

  // Tự động loại bỏ Informer nếu manifest chặn fail-closed
  useEffect(() => {
    if (!informerBlocked) return;
    setSelectedModels((prev) => {
      if (!prev.includes('informer')) return prev;
      const remaining = prev.filter((m) => m !== 'informer');
      return remaining.length > 0 ? remaining : ['patchtst'];
    });
  }, [informerBlocked]);

  // Tự động reset về 'pretrained' khi Fine-Tuned không hợp lệ (H > 24 hoặc Univariate)
  const finetunedDisabled = horizon > 24 || featureMode === 'univariate';
  useEffect(() => {
    if (finetunedDisabled && variant === 'finetuned') {
      setVariant('pretrained');
    }
  }, [finetunedDisabled, variant]);

  // Chế độ Univariate (D=1) chỉ phục vụ checkpoint Global Pretrained H=24
  useEffect(() => {
    if (featureMode === 'univariate' && horizon !== 24) {
      setHorizon(24);
    }
  }, [featureMode, horizon]);

  const originValidation = useMemo(
    () => validateOriginForStation(originIso, selectedStation),
    [originIso, selectedStation],
  );

  const validateTimestampAsOrigin = useCallback(
    (timestampIso: string) => validateOriginForStation(timestampIso, selectedStation),
    [selectedStation],
  );

  // Khởi tạo mốc t₀ mặc định ban đầu từ đỉnh Smog Episode #01 hoặc test_stats
  useEffect(() => {
    if (hasUserChosenOriginRef.current) return;
    if (isBootLoading || !selectedStation) return;
    if (mapReplayEnabled && !episodesSettled) return;

    if (episodes.length > 0) {
      const candidatePeak = episodes[0].peak_iso;
      const check = validateOriginForStation(candidatePeak, selectedStation);
      if (check.valid) {
        setOriginIso(candidatePeak);
        setDraftOriginLocal(toShanghaiDateTimeLocalValue(candidatePeak));
        setDraftOriginError(null);
        return;
      }
    }

    // Nếu không có episodes (hoặc map_replay tắt), thử dùng test_end - 24h hoặc test_end
    const testEndIso = selectedStation.test_stats?.test_end_iso ?? null;
    if (testEndIso && !originIso) {
      const minus24 = addHoursShanghaiIso(testEndIso, -24);
      const candidate =
        minus24 && validateOriginForStation(minus24, selectedStation).valid
          ? minus24
          : testEndIso;
      if (validateOriginForStation(candidate, selectedStation).valid) {
        setOriginIso(candidate);
        setDraftOriginLocal(toShanghaiDateTimeLocalValue(candidate));
        setDraftOriginError(null);
      }
    }
  }, [
    isBootLoading,
    mapReplayEnabled,
    episodesSettled,
    episodes,
    selectedStation,
    originIso,
  ]);

  const applyNewOriginIso = useCallback(
    (nextIso: string, markUserChosen = true) => {
      if (markUserChosen) {
        hasUserChosenOriginRef.current = true;
      }
      setOriginIso(nextIso);
      setDraftOriginLocal(toShanghaiDateTimeLocalValue(nextIso));
      setDraftOriginError(null);
    },
    [],
  );

  const handleEpisodesReady = useCallback((loadedEpisodes: SmogEpisodeSummary[]) => {
    setEpisodes(loadedEpisodes);
    setEpisodesSettled(true);
  }, []);

  const handleActiveFrameChange = useCallback((frame: MapFrameResponse | null) => {
    setActiveReplayFrame(frame);
  }, []);

  const handleApplyReplayTimestamp = useCallback(
    (timestampIso: string) => {
      const check = validateOriginForStation(timestampIso, selectedStation);
      if (!check.valid) {
        setDraftOriginError(check.reason ?? 'Mốc thời gian nằm ngoài phạm vi hợp lệ.');
        return;
      }
      applyNewOriginIso(timestampIso, true);
    },
    [selectedStation, applyNewOriginIso],
  );

  const handleApplyManualOrigin = useCallback(() => {
    const parsedIso = parseShanghaiInputToIso(draftOriginLocal);
    if (!parsedIso) {
      setDraftOriginError('Định dạng ngày giờ không hợp lệ.');
      return;
    }
    const check = validateOriginForStation(parsedIso, selectedStation);
    if (!check.valid) {
      setDraftOriginError(check.reason ?? 'Mốc thời gian nằm ngoài phạm vi test của trạm.');
      return;
    }
    applyNewOriginIso(parsedIso, true);
  }, [draftOriginLocal, selectedStation, applyNewOriginIso]);

  const handleRunForecastClick = useCallback(() => {
    const currentLocal = originIso ? toShanghaiDateTimeLocalValue(originIso) : '';
    if (draftOriginLocal && draftOriginLocal !== currentLocal) {
      const parsedIso = parseShanghaiInputToIso(draftOriginLocal);
      if (!parsedIso) {
        setDraftOriginError('Định dạng ngày giờ không hợp lệ.');
        return;
      }
      const check = validateOriginForStation(parsedIso, selectedStation);
      if (!check.valid) {
        setDraftOriginError(check.reason ?? 'Mốc thời gian nằm ngoài phạm vi test của trạm.');
        return;
      }
      applyNewOriginIso(parsedIso, true);
      if (parsedIso === originIso) {
        setForecastNonce((n) => n + 1);
      }
      return;
    }
    setForecastNonce((n) => n + 1);
  }, [draftOriginLocal, originIso, selectedStation, applyNewOriginIso]);

  const handleToggleModel = (modelId: ModelId) => {
    if (modelId === 'informer' && informerBlocked) return;
    setSelectedModels((prev) => {
      if (prev.includes(modelId)) {
        if (prev.length <= 1) return prev;
        return prev.filter((id) => id !== modelId);
      }
      const nextSet = new Set([...prev, modelId]);
      return MODEL_IDS.filter((id) => nextSet.has(id));
    });
  };

  const handleFeatureModeChange = (nextMode: FeatureMode) => {
    setFeatureMode(nextMode);
    if (nextMode === 'univariate') {
      setHorizon(24);
      setVariant('pretrained');
    }
  };

  // Gọi POST /api/forecast/station khi đủ điều kiện (có debounce nhẹ + AbortController)
  useEffect(() => {
    if (isBootLoading || !liveInferenceEnabled) {
      setForecastLoading(false);
      return;
    }
    if (!selectedStationId || !originIso || !originValidation.valid) {
      setForecastData(null);
      setForecastError(null);
      setForecastLoading(false);
      return;
    }
    if (selectedModels.length === 0) {
      return;
    }

    const controller = new AbortController();
    let cancelled = false;

    const timer = window.setTimeout(async () => {
      setForecastLoading(true);
      setForecastError(null);
      try {
        const result = await observatoryApi.forecastStation(
          {
            station: selectedStationId,
            origin_iso: originIso,
            horizon,
            models: selectedModels,
            variant,
            feature_mode: featureMode,
          },
          controller.signal,
        );
        if (cancelled) return;
        setForecastData(result);
      } catch (err) {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ObservatoryApiError) {
          setForecastError(err);
        } else {
          setForecastError(
            new ObservatoryApiError({
              status: 0,
              errorCode: 'FORECAST_REQUEST_FAILED',
              userMessage:
                err instanceof Error
                  ? err.message
                  : 'Không thể thực hiện suy luận dự báo cho trạm.',
            }),
          );
        }
      } finally {
        if (!cancelled) {
          setForecastLoading(false);
        }
      }
    }, 120);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [
    isBootLoading,
    liveInferenceEnabled,
    selectedStationId,
    originIso,
    originValidation.valid,
    horizon,
    selectedModels,
    variant,
    featureMode,
    forecastNonce,
  ]);

  // Danh sách các mốc t₀ gợi ý nhanh (Peak episode, Khung replay hiện tại, Biên trái/phải)
  const originPresets = useMemo(() => {
    const items: Array<{ id: string; label: string; iso: string; valid: boolean; reason?: string }> = [];

    if (episodes.length > 0) {
      const ep = episodes[0];
      const chk = validateOriginForStation(ep.peak_iso, selectedStation);
      items.push({
        id: 'ep-peak',
        label: `Đỉnh ${ep.episode_id.toUpperCase()} (${formatShanghaiShort(ep.peak_iso)})`,
        iso: ep.peak_iso,
        valid: chk.valid,
        reason: chk.reason,
      });
    }

    if (activeReplayFrame) {
      const chk = validateOriginForStation(activeReplayFrame.timestamp_iso, selectedStation);
      items.push({
        id: 'replay-cursor',
        label: `Khung replay (${formatShanghaiShort(activeReplayFrame.timestamp_iso)})`,
        iso: activeReplayFrame.timestamp_iso,
        valid: chk.valid,
        reason: chk.reason,
      });
    }

    if (originValidation.minOriginIso) {
      items.push({
        id: 'left-bound',
        label: `Biên trái test_start+95h (${formatShanghaiShort(originValidation.minOriginIso)})`,
        iso: originValidation.minOriginIso,
        valid: true,
      });
    }

    if (originValidation.maxOriginIso) {
      items.push({
        id: 'right-bound',
        label: `Biên phải test_end (${formatShanghaiShort(originValidation.maxOriginIso)})`,
        iso: originValidation.maxOriginIso,
        valid: true,
      });
    }

    return items;
  }, [episodes, activeReplayFrame, selectedStation, originValidation.minOriginIso, originValidation.maxOriginIso]);

  return (
    <div className="space-y-5">
      {/* Bố cục chính Tab 1: Bản đồ Khí quyển (Trái) & Studio Dự báo Đa mô hình (Phải) */}
      <div className="grid items-start gap-5 xl:grid-cols-12">
        {/* Cột trái: Bản đồ Khí quyển 12 trạm + Trường hạt gió + Thanh Replay 73 khung giờ */}
        <div className="min-w-0 xl:col-span-5">
          <BeijingAtmosphereMap
            stations={stations}
            selectedStationId={selectedStationId}
            onSelectStation={setSelectedStationId}
            capabilities={capabilities}
            isBootLoading={isBootLoading}
            missingAssets={missingAssets}
            onApplyTimestampAsOrigin={handleApplyReplayTimestamp}
            validateTimestampAsOrigin={validateTimestampAsOrigin}
            onEpisodesReady={handleEpisodesReady}
            onActiveFrameChange={handleActiveFrameChange}
          />
        </div>

        {/* Cột phải: Bảng điều khiển Studio Dự báo, KPI Strip & Biểu đồ ECharts */}
        <div className="min-w-0 space-y-4 xl:col-span-7">
          {/* Thông báo Cấp 0 / suy giảm nếu live_inference === false */}
          {health && !liveInferenceEnabled && (
            <div className="flex items-start gap-3 rounded-2xl border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-xs text-amber-100">
              <ShieldWarning
                size={18}
                weight="fill"
                className="mt-0.5 shrink-0 text-amber-400"
                aria-hidden="true"
              />
              <div className="space-y-1">
                <div className="font-semibold text-amber-200">
                  Studio Dự báo đang ở chế độ chờ tài nguyên ({health.tier})
                </div>
                <p className="leading-relaxed text-amber-100/90">
                  Tính năng suy luận thời gian thực (<code>POST /api/forecast/station</code>) cần mount mô hình ONNX/PyTorch, 3 bộ scaler và dữ liệu telemetry.
                  {!mapReplayEnabled && ' Bản đồ tĩnh 12 trạm vẫn hiển thị metadata WGS84.'}
                </p>
                {missingAssets.length > 0 && (
                  <p className="font-mono text-[10.5px] text-amber-200/85">
                    Thiếu: {missingAssets.join(', ')}
                  </p>
                )}
              </div>
            </div>
          )}

          {/* Bảng điều khiển tham số dự báo */}
          <section className="obs-panel rounded-2xl p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-2.5">
              <div className="flex items-center gap-2">
                <SlidersHorizontal size={17} weight="duotone" className="text-sky-400" aria-hidden="true" />
                <h2 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                  Studio Dự báo Đa mô hình (Tab 1)
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {/* Nút Bật/Tắt Ground Truth */}
                <button
                  type="button"
                  onClick={() => setShowGroundTruth((prev) => !prev)}
                  className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                    showGroundTruth
                      ? 'border-slate-500/60 bg-[#162238] text-[#F1F5F9]'
                      : 'border-slate-700/70 bg-[#070B14] text-[#94A3B8] hover:text-[#F1F5F9]'
                  }`}
                >
                  {showGroundTruth ? (
                    <Eye size={14} className="text-sky-400" aria-hidden="true" />
                  ) : (
                    <EyeSlash size={14} aria-hidden="true" />
                  )}
                  <span>Hiện Ground Truth</span>
                </button>

                {/* Nút Chạy dự báo */}
                <button
                  type="button"
                  onClick={handleRunForecastClick}
                  disabled={
                    !liveInferenceEnabled ||
                    forecastLoading ||
                    !originValidation.valid ||
                    selectedModels.length === 0
                  }
                  className="inline-flex items-center gap-1.5 rounded-xl border border-sky-400/50 bg-sky-500/20 px-3.5 py-1.5 text-xs font-semibold text-sky-100 transition hover:bg-sky-500/30 disabled:cursor-not-allowed disabled:opacity-45"
                >
                  {forecastLoading ? (
                    <SpinnerGap size={14} className="animate-spin" aria-hidden="true" />
                  ) : (
                    <Play size={14} weight="fill" aria-hidden="true" />
                  )}
                  <span>{forecastLoading ? 'Đang suy luận...' : 'Chạy dự báo'}</span>
                </button>
              </div>
            </div>

            <div className="grid gap-3.5 md:grid-cols-2">
              {/* Chọn trạm PRSA (đồng bộ với bản đồ) */}
              <div className="space-y-1.5">
                <label
                  htmlFor="forecast-station-select"
                  className="block text-xs font-medium text-[#94A3B8]"
                >
                  Trạm quan trắc mục tiêu
                </label>
                <select
                  id="forecast-station-select"
                  value={selectedStationId}
                  onChange={(e) => setSelectedStationId(e.target.value)}
                  disabled={stations.length === 0}
                  className="obs-surface w-full rounded-xl px-3 py-2 text-xs text-[#F1F5F9]"
                >
                  {stations.map((st) => (
                    <option key={st.station_id} value={st.station_id}>
                      {st.station_id} — {st.zone}
                      {st.test_stats
                        ? ` (Obs ${(st.test_stats.observed_pm25_rate * 100).toFixed(0)}%)`
                        : ''}
                    </option>
                  ))}
                </select>
              </div>

              {/* Chọn mốc phát dự báo t₀ (Giờ Bắc Kinh +08:00) */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="forecast-origin-input"
                    className="block text-xs font-medium text-[#94A3B8]"
                  >
                    Mốc phát dự báo t₀ (Giờ Bắc Kinh +08:00)
                  </label>
                  {originIso && (
                    <span className="font-mono-tabular text-[10.5px] text-sky-300">
                      {formatShanghaiShort(originIso)}
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  <input
                    id="forecast-origin-input"
                    type="datetime-local"
                    step={3600}
                    min={
                      originValidation.minOriginIso
                        ? toShanghaiDateTimeLocalValue(originValidation.minOriginIso)
                        : undefined
                    }
                    max={
                      originValidation.maxOriginIso
                        ? toShanghaiDateTimeLocalValue(originValidation.maxOriginIso)
                        : undefined
                    }
                    value={draftOriginLocal}
                    onChange={(e) => {
                      setDraftOriginLocal(e.target.value);
                      setDraftOriginError(null);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault();
                        handleApplyManualOrigin();
                      }
                    }}
                    className="obs-surface min-w-0 flex-1 rounded-xl px-3 py-1.5 font-mono-tabular text-xs text-[#F1F5F9]"
                  />
                  <button
                    type="button"
                    onClick={handleApplyManualOrigin}
                    disabled={!draftOriginLocal}
                    className="obs-surface shrink-0 rounded-xl px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:border-sky-400/50 hover:bg-[#1D2D4A] disabled:opacity-45"
                  >
                    Áp dụng t₀
                  </button>
                </div>
              </div>
            </div>

            {/* Các mốc gợi ý nhanh cho t₀ + Cảnh báo kiểm tra biên (1 dòng cuộn ngang ổn định chiều cao h-7, CLS = 0) */}
            <div className="mt-2.5 min-h-[28px] space-y-1.5">
              {originPresets.length > 0 ? (
                <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5 whitespace-nowrap">
                  <span className="inline-flex shrink-0 items-center gap-1 text-[11px] text-[#8A9AB2]">
                    <CalendarCheck size={13} aria-hidden="true" />
                    Mốc nhanh:
                  </span>
                  {originPresets.map((preset) => {
                    const isCurrent = preset.iso === originIso;
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        disabled={!preset.valid}
                        title={preset.valid ? formatShanghaiDisplay(preset.iso) : preset.reason}
                        onClick={() => applyNewOriginIso(preset.iso, true)}
                        className={`shrink-0 rounded-lg border px-2 py-0.5 font-mono-tabular text-[10.5px] transition ${
                          isCurrent
                            ? 'border-sky-400/60 bg-sky-500/20 font-semibold text-sky-200'
                            : 'border-slate-700/80 bg-[#070B14] text-[#94A3B8] hover:border-slate-500 hover:text-[#F1F5F9]'
                        } disabled:cursor-not-allowed disabled:opacity-40`}
                      >
                        {preset.label}
                      </button>
                    );
                  })}
                </div>
              ) : (
                <div className="flex h-[26px] items-center gap-1.5 text-[11px] text-[#8A9AB2]">
                  <CalendarCheck size={13} aria-hidden="true" />
                  <span>Đang đồng bộ các mốc gợi ý nhanh từ tập kiểm thử PRSA...</span>
                </div>
              )}

              {draftOriginError && (
                <p className="flex items-center gap-1.5 text-[11px] text-red-300">
                  <WarningCircle size={13} weight="fill" aria-hidden="true" />
                  {draftOriginError}
                </p>
              )}

              {!draftOriginError && originIso && !originValidation.valid && (
                <p className="flex items-center gap-1.5 text-[11px] text-amber-300">
                  <WarningCircle size={13} weight="fill" aria-hidden="true" />
                  {originValidation.reason}
                </p>
              )}
            </div>

            {/* Tầm dự báo H + Chế độ trọng số + Chế độ đặc trưng */}
            <div className="mt-3.5 grid gap-3 border-t border-slate-800/80 pt-3 sm:grid-cols-3">
              {/* Horizon Pills */}
              <div className="space-y-1.5">
                <div className="flex items-center gap-1.5 text-xs font-medium text-[#94A3B8]">
                  <ClockCountdown size={14} className="text-sky-400" aria-hidden="true" />
                  <span>Tầm dự báo (H)</span>
                </div>
                <div
                  className="grid grid-cols-4 gap-1 rounded-xl border border-slate-800 bg-[#070B14] p-1"
                  role="group"
                  aria-label="Chọn tầm dự báo"
                >
                  {HORIZONS.map((h) => {
                    const isSelected = horizon === h;
                    const disabled = featureMode === 'univariate' && h > 24;
                    return (
                      <button
                        key={h}
                        type="button"
                        disabled={disabled}
                        onClick={() => setHorizon(h)}
                        title={
                          disabled
                            ? 'Checkpoint Univariate (D=1) chỉ phục vụ tầm nhìn H=24h'
                            : `Dự báo ${h} giờ tới`
                        }
                        className={`rounded-lg py-1 font-mono-tabular text-xs font-semibold transition ${
                          isSelected
                            ? 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/50'
                            : 'text-[#94A3B8] hover:text-[#F1F5F9]'
                        } disabled:cursor-not-allowed disabled:opacity-35`}
                      >
                        {h}h
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Global Pretrained vs Station Fine-Tuned */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-1 text-xs font-medium text-[#94A3B8]">
                  <span>Trọng số mô hình</span>
                  {finetunedDisabled && (
                    <span className="text-[10px] text-amber-300">Chỉ H=24 & D=31</span>
                  )}
                </div>
                <div
                  className="grid grid-cols-2 gap-1 rounded-xl border border-slate-800 bg-[#070B14] p-1"
                  role="group"
                  aria-label="Chọn biến thể trọng số"
                >
                  <button
                    type="button"
                    onClick={() => setVariant('pretrained')}
                    className={`rounded-lg px-2 py-1 text-[11px] font-medium transition ${
                      variant === 'pretrained'
                        ? 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/50'
                        : 'text-[#94A3B8] hover:text-[#F1F5F9]'
                    }`}
                  >
                    Global Pretrained
                  </button>
                  <button
                    type="button"
                    disabled={finetunedDisabled}
                    onClick={() => setVariant('finetuned')}
                    title={
                      finetunedDisabled
                        ? 'Station Fine-Tuned chỉ khả dụng với Multivariate (D=31) ở tầm nhìn H=24h'
                        : `Dùng checkpoint tinh chỉnh riêng cho trạm ${selectedStationId}`
                    }
                    className={`rounded-lg px-2 py-1 text-[11px] font-medium transition ${
                      variant === 'finetuned'
                        ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-400/50'
                        : 'text-[#94A3B8] hover:text-[#F1F5F9]'
                    } disabled:cursor-not-allowed disabled:opacity-40`}
                  >
                    Station Fine-Tuned
                  </button>
                </div>
              </div>

              {/* Multivariate (D=31) vs Univariate (D=1) */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-1 text-xs font-medium text-[#94A3B8]">
                  <span>Chế độ đặc trưng</span>
                  {featureMode === 'univariate' && (
                    <span className="text-[10px] text-sky-300">H=24 pretrained</span>
                  )}
                </div>
                <div
                  className="grid grid-cols-2 gap-1 rounded-xl border border-slate-800 bg-[#070B14] p-1"
                  role="group"
                  aria-label="Chọn chế độ đặc trưng đầu vào"
                >
                  <button
                    type="button"
                    onClick={() => handleFeatureModeChange('multivariate')}
                    className={`rounded-lg px-2 py-1 text-[11px] font-medium transition ${
                      featureMode === 'multivariate'
                        ? 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/50'
                        : 'text-[#94A3B8] hover:text-[#F1F5F9]'
                    }`}
                  >
                    Multivariate (D=31)
                  </button>
                  <button
                    type="button"
                    onClick={() => handleFeatureModeChange('univariate')}
                    title="Chế độ Univariate (D=1) phục vụ các checkpoint Global Pretrained H=24h"
                    className={`rounded-lg px-2 py-1 text-[11px] font-medium transition ${
                      featureMode === 'univariate'
                        ? 'bg-amber-500/20 text-amber-200 ring-1 ring-amber-400/50'
                        : 'text-[#94A3B8] hover:text-[#F1F5F9]'
                    }`}
                  >
                    Univariate (D=1)
                  </button>
                </div>
              </div>
            </div>

            {/* Bộ chọn 4 Kiến trúc mô hình + Huy hiệu Informer_DeterministicServing */}
            <div className="mt-3.5 border-t border-slate-800/80 pt-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-[#94A3B8]">
                  Kiến trúc mô hình đối chiếu (chọn 1–4):
                </span>

                <div className="flex flex-wrap items-center gap-2">
                  {informerBlocked ? (
                    <span className="inline-flex items-center gap-1 rounded-full border border-red-500/40 bg-red-500/15 px-2.5 py-0.5 text-[10.5px] font-medium text-red-200">
                      <Lock size={12} weight="fill" aria-hidden="true" />
                      Informer bị khóa bởi cổng Manifest/Drift
                    </span>
                  ) : (
                    <span
                      title={
                        health?.selected_informer_adapter
                          ? `Adapter tất định đang phục vụ: ${health.selected_informer_adapter}`
                          : 'Biến thể phục vụ tất định đã xác thực parity cho Informer'
                      }
                      className="inline-flex items-center gap-1 rounded-full border border-violet-400/40 bg-violet-500/15 px-2.5 py-0.5 font-mono-tabular text-[10.5px] font-medium text-violet-200"
                    >
                      <Sparkle size={12} weight="fill" aria-hidden="true" />
                      Informer_DeterministicServing
                      {health?.selected_informer_adapter
                        ? ` (${health.selected_informer_adapter})`
                        : ''}
                    </span>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {MODEL_IDS.map((modelId) => {
                  const meta = MODEL_META[modelId];
                  const color = MODEL_COLORS[modelId];
                  const isSelected = selectedModels.includes(modelId);
                  const isBlocked = modelId === 'informer' && informerBlocked;
                  const isLastSelected = isSelected && selectedModels.length === 1;

                  return (
                    <button
                      key={modelId}
                      type="button"
                      disabled={isBlocked}
                      onClick={() => handleToggleModel(modelId)}
                      aria-pressed={isSelected}
                      title={
                        isBlocked
                          ? 'Informer bị chặn phát hành (informer_release_blocked = true trong manifest)'
                          : isLastSelected
                            ? 'Phải chọn ít nhất 1 mô hình để hiển thị dự báo'
                            : `${meta.label} (${meta.family})`
                      }
                      className={`flex items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left text-xs transition ${
                        isBlocked
                          ? 'cursor-not-allowed border-red-500/30 bg-red-500/5 opacity-55'
                          : isSelected
                            ? 'border-slate-500/70 bg-[#162238] text-[#F1F5F9] shadow-sm'
                            : 'border-slate-800 bg-[#070B14]/80 text-[#94A3B8] hover:border-slate-700 hover:text-[#F1F5F9]'
                      }`}
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-full"
                          style={{ backgroundColor: isBlocked ? '#64748B' : color }}
                        />
                        <div className="min-w-0">
                          <div className="truncate font-semibold">{meta.label}</div>
                          <div className="truncate text-[10px] text-[#8A9AB2]">
                            {isBlocked ? 'Bị chặn manifest' : meta.family}
                          </div>
                        </div>
                      </div>

                      {isBlocked ? (
                        <Lock size={14} className="shrink-0 text-red-400" aria-hidden="true" />
                      ) : isSelected ? (
                        <Check
                          size={14}
                          weight="bold"
                          style={{ color }}
                          className="shrink-0"
                          aria-hidden="true"
                        />
                      ) : null}
                    </button>
                  );
                })}
              </div>
            </div>
          </section>

          {/* Dải KPI & Bảng so sánh đa mô hình */}
          <KpiStrip
            data={forecastData}
            isLoading={forecastLoading}
            expectedModelCount={selectedModels.length}
          />

          {/* Biểu đồ ECharts Lịch sử 96h + Dự báo 4 mô hình + Ground Truth */}
          <ForecastChart
            data={forecastData}
            isLoading={forecastLoading}
            error={forecastError}
            showGroundTruth={showGroundTruth}
            liveInferenceEnabled={liveInferenceEnabled}
            missingAssets={missingAssets}
            onRetry={() => setForecastNonce((n) => n + 1)}
          />

          {/* Nút đồng bộ lại nhanh nếu cần khi test_stats trống */}
          {forecastError && (
            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => setForecastNonce((n) => n + 1)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-[#0E1626] px-3 py-1.5 text-xs text-[#CBD5E1] hover:border-sky-400/50 hover:text-[#F1F5F9]"
              >
                <ArrowClockwise size={14} aria-hidden="true" />
                Thử chạy lại suy luận
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent,
} from 'react';
import {
  Check,
  CheckCircle,
  ClockCountdown,
  CloudArrowUp,
  Database,
  DownloadSimple,
  FileCsv,
  FileJs,
  Lock,
  Play,
  ShieldCheck,
  ShieldWarning,
  SpinnerGap,
  Sparkle,
  WarningCircle,
  XCircle,
} from '@phosphor-icons/react';
import {
  MAX_CSV_UPLOAD_BYTES,
  ObservatoryApiError,
  observatoryApi,
} from '../api/client';
import { ForecastChart } from '../components/ForecastChart';
import {
  MODEL_COLORS,
  MODEL_IDS,
  MODEL_META,
  type CsvAuditResponse,
  type CsvForecastResponse,
  type ForecastHorizon,
  type HealthResponse,
  type InferenceReadinessReport,
  type ModelId,
  type ModelVariant,
  type StationForecastResponse,
  type StationInfoResponse,
  type ValidationReport,
} from '../types/observatory';
import { formatShanghaiDisplay, formatShanghaiShort } from '../utils/shanghaiTime';

const HORIZONS: readonly ForecastHorizon[] = [24, 48, 96, 192] as const;

export interface CsvSandboxViewProps {
  health: HealthResponse | null;
  stations: StationInfoResponse[];
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function csvEscape(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return '';
  let str = String(value);
  const isSafeNumeric =
    (typeof value === 'number' && Number.isFinite(value)) ||
    /^-\d+(\.\d+)?$/.test(str);
  if (/^[=+\-@\t\r]/.test(str) && !isSafeNumeric) {
    str = `'${str}`;
  }
  if (/[",\n\r]/.test(str)) {
    return `"${str.replaceAll('"', '""')}"`;
  }
  return str;
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function adaptCsvForecastToChartData(
  res: CsvForecastResponse,
): StationForecastResponse {
  const normalizedFeatureMode =
    res.feature_mode === 'univariate_fallback' ? 'univariate' : res.feature_mode;
  return {
    station: res.station,
    origin_iso: res.origin_iso,
    horizon: res.effective_horizon,
    variant: res.forecasts[0]?.serving_variant ?? 'pretrained',
    feature_mode: normalizedFeatureMode,
    engine: res.engine,
    history: res.history,
    forecasts: res.forecasts,
    ground_truth: [],
    observed_mask_available: false,
    observed_gt_count: null,
    mae: null,
    rmse: null,
    kpi_unavailable_reason: null,
    meteorology_at_origin: res.meteorology_at_origin,
  };
}

function formatStructuredErrorDetails(err: ObservatoryApiError): string[] {
  const items: string[] = [];
  if (err.status === 413) {
    items.push('Giới hạn kích thước tệp tối đa là 5 MiB (5,242,880 bytes).');
  }
  if (err.status === 429) {
    if (err.overloadSource) {
      items.push(`Nguồn quá tải: ${err.overloadSource}`);
    }
    if (err.retryAfterSeconds !== null) {
      items.push(`Khuyến nghị thử lại sau ${err.retryAfterSeconds} giây.`);
    }
  }
  if (err.status === 503) {
    if (err.blockedModels.length > 0) {
      items.push(`Mô hình bị chặn: ${err.blockedModels.join(', ')}`);
    }
    if (err.missingAssets.length > 0) {
      items.push(`Thiếu tài nguyên: ${err.missingAssets.join(', ')}`);
    }
  }
  if (err.status === 504) {
    items.push('Tác vụ vượt quá thời gian xử lý tối đa 30 giây trên single-worker gate.');
  }
  const readiness = err.details?.data_readiness;
  if (readiness && typeof readiness === 'object') {
    const rec = readiness as Partial<InferenceReadinessReport>;
    if (rec.error_code) {
      items.push(`Mã cổng nhân quả: ${rec.error_code}`);
    }
    if (Array.isArray(rec.errors) && rec.errors.length > 0) {
      items.push(...rec.errors.map(String));
    }
  }
  return items;
}

export function CsvSandboxView({ health, stations }: CsvSandboxViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const auditAbortRef = useRef<AbortController | null>(null);
  const auditSeqRef = useRef<number>(0);
  const forecastAbortRef = useRef<AbortController | null>(null);
  const forecastSeqRef = useRef<number>(0);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);

  const [targetStation, setTargetStation] = useState<string>('');
  const [originIso, setOriginIso] = useState<string>('');
  const [manualOriginInput, setManualOriginInput] = useState<string>('');

  const [horizon, setHorizon] = useState<ForecastHorizon>(24);
  const [selectedModels, setSelectedModels] = useState<ModelId[]>(['patchtst', 'dlinear']);
  const [variant, setVariant] = useState<ModelVariant>('pretrained');

  const [auditResult, setAuditResult] = useState<CsvAuditResponse | null>(null);
  const [auditLoading, setAuditLoading] = useState<boolean>(false);

  const [forecastResult, setForecastResult] = useState<CsvForecastResponse | null>(null);
  const [forecastLoading, setForecastLoading] = useState<boolean>(false);

  const [actionError, setActionError] = useState<ObservatoryApiError | null>(null);

  const capabilities = health?.capabilities;
  const csvAuditEnabled = capabilities?.csv_audit !== false;
  const liveInferenceEnabled = capabilities?.live_inference === true;
  const sampleAvailable =
    capabilities?.csv_sample_available === true && liveInferenceEnabled;
  const informerBlocked = health?.informer_release_blocked === true;

  const knownStationSet = useMemo(
    () => new Set(stations.map((s) => s.station_id)),
    [stations],
  );

  // Tự động loại bỏ Informer nếu manifest chặn fail-closed
  useEffect(() => {
    if (!informerBlocked) return;
    setSelectedModels((prev) => {
      if (!prev.includes('informer')) return prev;
      const next = prev.filter((m) => m !== 'informer');
      return next.length > 0 ? next : ['patchtst'];
    });
  }, [informerBlocked]);

  const isUnivariateFallbackDetected =
    auditResult?.data_readiness.feature_mode === 'univariate_fallback';
  const finetunedDisabled = horizon > 24 || isUnivariateFallbackDetected;

  useEffect(() => {
    if (finetunedDisabled && variant === 'finetuned') {
      setVariant('pretrained');
    }
  }, [finetunedDisabled, variant]);

  const cancelInFlightAudit = useCallback(() => {
    auditSeqRef.current += 1;
    auditAbortRef.current?.abort();
    auditAbortRef.current = null;
    setAuditLoading(false);
  }, []);

  const cancelInFlightForecast = useCallback(() => {
    forecastSeqRef.current += 1;
    forecastAbortRef.current?.abort();
    forecastAbortRef.current = null;
    setForecastLoading(false);
  }, []);

  useEffect(() => {
    return () => {
      auditSeqRef.current += 1;
      forecastSeqRef.current += 1;
      auditAbortRef.current?.abort();
      forecastAbortRef.current?.abort();
    };
  }, []);

  const runCsvAudit = useCallback(
    async (
      file: File,
      opts?: { station?: string; originIso?: string; horizonOverride?: ForecastHorizon },
    ) => {
      auditAbortRef.current?.abort();
      const seq = ++auditSeqRef.current;
      const controller = new AbortController();
      auditAbortRef.current = controller;

      setAuditLoading(true);
      setActionError(null);
      try {
        const effHorizon = opts?.horizonOverride ?? horizon;
        const effVariant = effHorizon > 24 ? 'pretrained' : variant;
        const result = await observatoryApi.auditCsv(
          {
            file,
            station: opts?.station || undefined,
            originIso: opts?.originIso || undefined,
            horizon: effHorizon,
            models: selectedModels,
            variant: effVariant,
          },
          controller.signal,
        );
        if (controller.signal.aborted || seq !== auditSeqRef.current) return;

        setAuditResult(result);
        const resolvedStation =
          result.data_readiness.station || result.stations[0] || '';
        const latestValidOrigin =
          result.valid_origins.length > 0
            ? result.valid_origins[result.valid_origins.length - 1]
            : '';
        const resolvedOrigin =
          opts?.originIso !== undefined
            ? result.data_readiness.origin_iso
            : result.data_readiness.origin_iso || latestValidOrigin;

        setTargetStation(resolvedStation);
        setOriginIso(resolvedOrigin);
        setManualOriginInput(resolvedOrigin);
      } catch (err) {
        if (
          (err instanceof DOMException && err.name === 'AbortError') ||
          controller.signal.aborted ||
          seq !== auditSeqRef.current
        ) {
          return;
        }
        setAuditResult(null);
        if (err instanceof ObservatoryApiError) {
          setActionError(err);
        } else {
          setActionError(
            new ObservatoryApiError({
              status: 0,
              errorCode: 'CSV_AUDIT_FAILED',
              userMessage:
                err instanceof Error
                  ? err.message
                  : 'Không thể kiểm toán tệp CSV.',
            }),
          );
        }
      } finally {
        if (seq === auditSeqRef.current) {
          auditAbortRef.current = null;
          setAuditLoading(false);
        }
      }
    },
    [horizon, selectedModels, variant],
  );

  const handleAcceptFile = useCallback(
    (file: File | null | undefined) => {
      if (!file) return;
      cancelInFlightAudit();
      cancelInFlightForecast();
      setForecastResult(null);
      setAuditResult(null);
      setActionError(null);

      // Client-side pre-check <= 5 MiB trước khi upload
      if (file.size > MAX_CSV_UPLOAD_BYTES) {
        setSelectedFile(file);
        setAuditResult(null);
        setActionError(
          new ObservatoryApiError({
            status: 413,
            errorCode: 'CLIENT_UPLOAD_TOO_LARGE',
            userMessage: `Tệp "${file.name}" có dung lượng ${formatBytes(
              file.size,
            )}, vượt giới hạn tối đa 5.00 MiB (${formatBytes(
              MAX_CSV_UPLOAD_BYTES,
            )}). Trình duyệt đã chặn gửi lên để bảo vệ RAM máy chủ.`,
          }),
        );
        return;
      }

      if (!file.name.toLowerCase().endsWith('.csv') && file.type !== 'text/csv') {
        setSelectedFile(file);
        setAuditResult(null);
        setActionError(
          new ObservatoryApiError({
            status: 422,
            errorCode: 'INVALID_FILE_EXTENSION',
            userMessage: `Tệp "${file.name}" không phải định dạng .csv hợp lệ.`,
          }),
        );
        return;
      }

      setSelectedFile(file);
      setTargetStation('');
      setOriginIso('');
      setManualOriginInput('');
      void runCsvAudit(file);
    },
    [cancelInFlightAudit, cancelInFlightForecast, runCsvAudit],
  );

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(false);
    const file = e.dataTransfer.files?.[0];
    handleAcceptFile(file);
  };

  const handleToggleModel = (modelId: ModelId) => {
    if (modelId === 'informer' && informerBlocked) return;
    cancelInFlightForecast();
    setForecastResult(null);
    setSelectedModels((prev) => {
      if (prev.includes(modelId)) {
        if (prev.length <= 1) return prev;
        return prev.filter((id) => id !== modelId);
      }
      const nextSet = new Set([...prev, modelId]);
      return MODEL_IDS.filter((id) => nextSet.has(id));
    });
  };

  const handleVariantSelect = (nextVariant: ModelVariant) => {
    if (nextVariant === 'finetuned' && finetunedDisabled) return;
    cancelInFlightForecast();
    setForecastResult(null);
    setVariant(nextVariant);
  };

  const handleStationChange = (nextStation: string) => {
    cancelInFlightForecast();
    setTargetStation(nextStation);
    setForecastResult(null);
    if (selectedFile && selectedFile.size <= MAX_CSV_UPLOAD_BYTES) {
      // Để backend chọn lại valid_origins cho trạm mới (latest valid origin)
      void runCsvAudit(selectedFile, { station: nextStation, originIso: '' });
    }
  };

  const handleOriginQuickChange = (nextOrigin: string) => {
    cancelInFlightForecast();
    setOriginIso(nextOrigin);
    setManualOriginInput(nextOrigin);
    setForecastResult(null);
    if (selectedFile && selectedFile.size <= MAX_CSV_UPLOAD_BYTES) {
      void runCsvAudit(selectedFile, {
        station: targetStation,
        originIso: nextOrigin,
      });
    }
  };

  const handleApplyManualOrigin = () => {
    const trimmed = manualOriginInput.trim();
    if (!trimmed) return;
    cancelInFlightForecast();
    setOriginIso(trimmed);
    setForecastResult(null);
    if (selectedFile && selectedFile.size <= MAX_CSV_UPLOAD_BYTES) {
      void runCsvAudit(selectedFile, {
        station: targetStation,
        originIso: trimmed,
      });
    }
  };

  const handleHorizonSelect = (nextH: ForecastHorizon) => {
    cancelInFlightForecast();
    setHorizon(nextH);
    setForecastResult(null);
    if (nextH > 24 && variant === 'finetuned') {
      setVariant('pretrained');
    }
    if (selectedFile && selectedFile.size <= MAX_CSV_UPLOAD_BYTES) {
      void runCsvAudit(selectedFile, {
        station: targetStation,
        originIso: originIso || manualOriginInput.trim() || undefined,
        horizonOverride: nextH,
      });
    }
  };

  const handleRunUploadedCsvForecast = async () => {
    if (!selectedFile || selectedFile.size > MAX_CSV_UPLOAD_BYTES) return;
    forecastAbortRef.current?.abort();
    const seq = ++forecastSeqRef.current;
    const controller = new AbortController();
    forecastAbortRef.current = controller;

    setForecastLoading(true);
    setActionError(null);
    try {
      const effectiveVariant: ModelVariant =
        horizon > 24 || isUnivariateFallbackDetected ? 'pretrained' : variant;
      const res = await observatoryApi.forecastCsv(
        {
          file: selectedFile,
          station: targetStation || undefined,
          originIso: originIso || manualOriginInput.trim() || undefined,
          horizon,
          models: selectedModels,
          variant: effectiveVariant,
        },
        controller.signal,
      );
      if (controller.signal.aborted || seq !== forecastSeqRef.current) return;
      setForecastResult(res);
    } catch (err) {
      if (
        (err instanceof DOMException && err.name === 'AbortError') ||
        controller.signal.aborted ||
        seq !== forecastSeqRef.current
      ) {
        return;
      }
      if (err instanceof ObservatoryApiError) {
        setActionError(err);
      } else {
        setActionError(
          new ObservatoryApiError({
            status: 0,
            errorCode: 'CSV_FORECAST_FAILED',
            userMessage:
              err instanceof Error
                ? err.message
                : 'Không thể chạy suy luận trên tệp CSV.',
          }),
        );
      }
    } finally {
      if (seq === forecastSeqRef.current) {
        forecastAbortRef.current = null;
        setForecastLoading(false);
      }
    }
  };

  const handleRunSamplePrsa = async () => {
    cancelInFlightAudit();
    forecastAbortRef.current?.abort();
    const seq = ++forecastSeqRef.current;
    const controller = new AbortController();
    forecastAbortRef.current = controller;

    setSelectedFile(null);
    setForecastResult(null);
    setAuditResult(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    setForecastLoading(true);
    setActionError(null);
    try {
      const effectiveVariant: ModelVariant = horizon > 24 ? 'pretrained' : variant;
      const res = await observatoryApi.forecastCsvSample(
        {
          horizon,
          models: selectedModels,
          variant: effectiveVariant,
        },
        controller.signal,
      );
      if (controller.signal.aborted || seq !== forecastSeqRef.current) return;
      setForecastResult(res);
      // Đồng bộ báo cáo audit & readiness từ mẫu PRSA để người dùng quan sát trọn vẹn provenance
      setAuditResult({
        audit_valid: res.audit_report.is_valid,
        audit_report: res.audit_report,
        data_readiness: res.data_readiness,
        runtime_inference_available: liveInferenceEnabled,
        valid_origins: [res.origin_iso],
        stations: res.audit_report.stations,
      });
      setTargetStation(res.station);
      setOriginIso(res.origin_iso);
      setManualOriginInput(res.origin_iso);
    } catch (err) {
      if (
        (err instanceof DOMException && err.name === 'AbortError') ||
        controller.signal.aborted ||
        seq !== forecastSeqRef.current
      ) {
        return;
      }
      if (err instanceof ObservatoryApiError) {
        setActionError(err);
      } else {
        setActionError(
          new ObservatoryApiError({
            status: 0,
            errorCode: 'SAMPLE_FORECAST_FAILED',
            userMessage:
              err instanceof Error
                ? err.message
                : 'Không thể chạy dự báo trên mẫu PRSA thực tế.',
          }),
        );
      }
    } finally {
      if (seq === forecastSeqRef.current) {
        forecastAbortRef.current = null;
        setForecastLoading(false);
      }
    }
  };

  const handleDownloadCsv = () => {
    if (!forecastResult) return;
    const headers = [
      'source_name',
      'station',
      'origin_iso',
      'feature_mode',
      'preprocessing_version',
      'requested_horizon',
      'effective_horizon',
      'model',
      'model_key',
      'serving_variant',
      'step',
      'timestamp_iso',
      'pm25_ugm3',
      'severity_band',
    ];
    const lines = [headers.join(',')];
    for (const series of forecastResult.forecasts) {
      for (const pt of series.points) {
        lines.push(
          [
            csvEscape(forecastResult.source_name),
            csvEscape(forecastResult.station),
            csvEscape(forecastResult.origin_iso),
            csvEscape(forecastResult.feature_mode),
            csvEscape(forecastResult.preprocessing_version),
            csvEscape(forecastResult.requested_horizon),
            csvEscape(forecastResult.effective_horizon),
            csvEscape(series.model),
            csvEscape(series.model_key),
            csvEscape(series.serving_variant),
            csvEscape(pt.step),
            csvEscape(pt.timestamp_iso),
            csvEscape(pt.pm25_ugm3),
            csvEscape(pt.severity_band),
          ].join(','),
        );
      }
    }
    const safeOrigin = forecastResult.origin_iso.replace(/[:+]/g, '-');
    const blob = new Blob(['\uFEFF' + lines.join('\n')], {
      type: 'text/csv;charset=utf-8;',
    });
    triggerBlobDownload(
      blob,
      `forecast_${forecastResult.station}_${safeOrigin}.csv`,
    );
  };

  const handleDownloadJson = () => {
    if (!forecastResult) return;
    const safeOrigin = forecastResult.origin_iso.replace(/[:+]/g, '-');
    const blob = new Blob([JSON.stringify(forecastResult, null, 2)], {
      type: 'application/json;charset=utf-8;',
    });
    triggerBlobDownload(
      blob,
      `forecast_${forecastResult.station}_${safeOrigin}.json`,
    );
  };

  const activeAuditReport: ValidationReport | null =
    auditResult?.audit_report ?? forecastResult?.audit_report ?? null;
  const activeReadiness: InferenceReadinessReport | null =
    auditResult?.data_readiness ?? forecastResult?.data_readiness ?? null;

  const chartData = useMemo(
    () => (forecastResult ? adaptCsvForecastToChartData(forecastResult) : null),
    [forecastResult],
  );

  const reversedValidOrigins = useMemo(() => {
    const origins = auditResult?.valid_origins ?? [];
    return [...origins].reverse();
  }, [auditResult?.valid_origins]);

  const missingRateEntries = useMemo(() => {
    if (!activeAuditReport) return [];
    return Object.entries(activeAuditReport.missing_rates ?? {}).sort(
      (a, b) => b[1] - a[1],
    );
  }, [activeAuditReport]);

  const canRunUploadForecast = Boolean(
    selectedFile &&
      selectedFile.size <= MAX_CSV_UPLOAD_BYTES &&
      auditResult?.audit_valid &&
      auditResult?.data_readiness.inference_ready &&
      liveInferenceEnabled &&
      selectedModels.length > 0 &&
      !auditLoading &&
      !forecastLoading,
  );

  const errorDetailItems = actionError
    ? formatStructuredErrorDetails(actionError)
    : [];

  return (
    <div className="space-y-5">
      {/* 1. Vùng Tải lên CSV (<= 5 MiB) & Nút 1-click Dùng mẫu PRSA thực tế */}
      <section className="obs-panel rounded-2xl p-4 sm:p-5">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800/80 pb-3">
          <div className="flex items-start gap-2.5">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-sky-400/25 bg-[#162238] text-sky-400">
              <FileCsv size={22} weight="duotone" aria-hidden="true" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
                CSV Sandbox — Kiểm toán Chất lượng & Suy luận Nhân quả Tệp CSV
              </h2>
              <p className="text-xs text-[#94A3B8]">
                Kiểm tra giới hạn 5 MiB ngay trên trình duyệt, tách bạch Kiểm toán cấu trúc (<code className="text-sky-300">PRSAValidator</code>) với Cổng sẵn sàng nhân quả <code className="text-emerald-300">&lt;= t₀</code> (<code className="text-emerald-300">prep_v1_wp01_causal_upload</code>).
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={() => void handleRunSamplePrsa()}
            disabled={!sampleAvailable || forecastLoading || auditLoading}
            title={
              sampleAvailable
                ? 'Chạy ngay suy luận trên tệp PRSA thực tế chỉ đọc trên máy chủ'
                : 'Chức năng mẫu PRSA yêu cầu csv_sample_available = true và live_inference = true'
            }
            className="inline-flex items-center gap-2 rounded-xl border border-emerald-400/50 bg-emerald-500/20 px-3.5 py-2 text-xs font-semibold text-emerald-100 transition hover:bg-emerald-500/30 disabled:cursor-not-allowed disabled:opacity-45"
          >
            {forecastLoading ? (
              <SpinnerGap size={15} className="animate-spin" aria-hidden="true" />
            ) : (
              <Database size={15} weight="duotone" aria-hidden="true" />
            )}
            <span>Dùng mẫu PRSA thực tế (chỉ đọc)</span>
          </button>
        </div>

        {/* Vùng Drag & Drop + File Picker */}
        <div className="mt-4 grid gap-4 lg:grid-cols-12">
          <div className="lg:col-span-5">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragOver(true);
              }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              role="button"
              tabIndex={0}
              aria-label="Kéo thả hoặc chọn tệp CSV để kiểm toán"
              className={`flex h-full min-h-[164px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-5 text-center transition ${
                isDragOver
                  ? 'border-sky-400 bg-sky-500/15'
                  : 'border-slate-700 bg-[#070B14]/70 hover:border-sky-400/60 hover:bg-[#0E1626]'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,text/csv"
                aria-label="Chọn tệp CSV tải lên để kiểm toán"
                tabIndex={-1}
                className="sr-only"
                onChange={(e) => {
                  handleAcceptFile(e.target.files?.[0]);
                  e.target.value = '';
                }}
              />
              <CloudArrowUp
                size={32}
                weight="duotone"
                className="text-sky-400"
                aria-hidden="true"
              />
              <div className="mt-2 text-xs font-semibold text-[#F1F5F9]">
                Kéo & thả tệp <code className="text-sky-300">.csv</code> vào đây hoặc nhấp để chọn
              </div>
              <div className="mt-1 text-[11px] text-[#94A3B8]">
                Giới hạn tối đa: <span className="font-mono-tabular text-sky-200">5.00 MiB</span> · Tối đa 50,000 dòng × 40 cột
              </div>

              {selectedFile && (
                <div className="mt-3 inline-flex max-w-full items-center gap-2 rounded-full border border-slate-700 bg-[#162238] px-3 py-1 text-[11px]">
                  <FileCsv size={14} className="shrink-0 text-sky-300" aria-hidden="true" />
                  <span className="truncate font-semibold text-[#F1F5F9]">
                    {selectedFile.name}
                  </span>
                  <span className="shrink-0 font-mono-tabular text-[#94A3B8]">
                    ({formatBytes(selectedFile.size)})
                  </span>
                </div>
              )}

              {auditLoading && (
                <div className="mt-2 inline-flex items-center gap-1.5 text-[11px] text-sky-300">
                  <SpinnerGap size={13} className="animate-spin" aria-hidden="true" />
                  <span>Đang gọi POST /api/csv/audit...</span>
                </div>
              )}
            </div>
          </div>

          {/* Cấu hình Suy luận CSV (Mô hình, Tầm nhìn H, Trọng số) */}
          <div className="obs-surface flex flex-col justify-between rounded-2xl p-4 lg:col-span-7">
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold text-[#F1F5F9]">
                  Tham số Suy luận trên CSV
                </span>
                {informerBlocked ? (
                  <span className="inline-flex items-center gap-1 rounded-full border border-red-500/40 bg-red-500/15 px-2 py-0.5 text-[10.5px] text-red-200">
                    <Lock size={11} weight="fill" aria-hidden="true" />
                    Informer bị khóa
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded-full border border-violet-400/40 bg-violet-500/15 px-2 py-0.5 font-mono-tabular text-[10.5px] text-violet-200">
                    <Sparkle size={11} weight="fill" aria-hidden="true" />
                    Informer_DeterministicServing
                  </span>
                )}
              </div>

              {/* 4 Model checkboxes */}
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {MODEL_IDS.map((modelId) => {
                  const meta = MODEL_META[modelId];
                  const color = MODEL_COLORS[modelId];
                  const isSelected = selectedModels.includes(modelId);
                  const isBlocked = modelId === 'informer' && informerBlocked;

                  return (
                    <button
                      key={modelId}
                      type="button"
                      disabled={isBlocked}
                      onClick={() => handleToggleModel(modelId)}
                      aria-pressed={isSelected}
                      className={`flex items-center justify-between gap-1.5 rounded-xl border px-2.5 py-2 text-left text-xs transition ${
                        isBlocked
                          ? 'cursor-not-allowed border-red-500/30 bg-red-500/5 opacity-55'
                          : isSelected
                            ? 'border-slate-500/70 bg-[#0E1626] text-[#F1F5F9]'
                            : 'border-slate-800 bg-[#070B14]/70 text-[#94A3B8] hover:text-[#F1F5F9]'
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-1.5">
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-full"
                          style={{ backgroundColor: isBlocked ? '#64748B' : color }}
                        />
                        <span className="truncate font-semibold">{meta.label}</span>
                      </span>
                      {isBlocked ? (
                        <Lock size={12} className="shrink-0 text-red-400" aria-hidden="true" />
                      ) : isSelected ? (
                        <Check size={13} weight="bold" style={{ color }} aria-hidden="true" />
                      ) : null}
                    </button>
                  );
                })}
              </div>

              {/* Horizon & Variant */}
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="space-y-1">
                  <div className="flex items-center gap-1.5 text-[11px] font-medium text-[#94A3B8]">
                    <ClockCountdown size={13} className="text-sky-400" aria-hidden="true" />
                    <span>Tầm dự báo (H)</span>
                  </div>
                  <div className="grid grid-cols-4 gap-1 rounded-xl border border-slate-800 bg-[#070B14] p-1">
                    {HORIZONS.map((h) => (
                      <button
                        key={h}
                        type="button"
                        onClick={() => handleHorizonSelect(h)}
                        className={`rounded-lg py-1 font-mono-tabular text-xs font-semibold transition ${
                          horizon === h
                            ? 'bg-sky-500/25 text-sky-200 ring-1 ring-sky-400/50'
                            : 'text-[#94A3B8] hover:text-[#F1F5F9]'
                        }`}
                      >
                        {h}h
                      </button>
                    ))}
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] font-medium text-[#94A3B8]">
                    <span>Biến thể trọng số</span>
                    {finetunedDisabled && (
                      <span className="text-[10px] text-amber-300">
                        {isUnivariateFallbackDetected
                          ? 'Khóa Pretrained (D=1)'
                          : 'Chỉ H=24 & D=31'}
                      </span>
                    )}
                  </div>
                  <div className="grid grid-cols-2 gap-1 rounded-xl border border-slate-800 bg-[#070B14] p-1">
                    <button
                      type="button"
                      onClick={() => handleVariantSelect('pretrained')}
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
                      onClick={() => handleVariantSelect('finetuned')}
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
              </div>
            </div>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-3">
              <span className="text-[11px] text-[#94A3B8]">
                {!csvAuditEnabled
                  ? 'Kiểm toán CSV đang tắt.'
                  : !liveInferenceEnabled
                    ? 'Máy chủ ở Cấp 0: chỉ hỗ trợ kiểm toán CSV, suy luận bị khóa.'
                    : selectedFile
                      ? 'Kiểm toán đạt cả Cấu trúc & Cổng Nhân quả để chạy suy luận.'
                      : 'Tải lên tệp .csv hoặc bấm "Dùng mẫu PRSA thực tế" ở góc trên.'}
              </span>

              <button
                type="button"
                disabled={!canRunUploadForecast}
                onClick={() => void handleRunUploadedCsvForecast()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-sky-400/50 bg-sky-500/20 px-4 py-1.5 text-xs font-semibold text-sky-100 transition hover:bg-sky-500/30 disabled:cursor-not-allowed disabled:opacity-45"
              >
                {forecastLoading ? (
                  <SpinnerGap size={14} className="animate-spin" aria-hidden="true" />
                ) : (
                  <Play size={14} weight="fill" aria-hidden="true" />
                )}
                <span>Chạy suy luận trên tệp CSV</span>
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Biểu ngữ Lỗi chuẩn hóa (413 / 422 / 429 / 503 / 504) */}
      {actionError && (
        <div
          role="alert"
          className="rounded-2xl border border-red-500/45 bg-red-500/10 p-4 text-xs text-red-100"
        >
          <div className="flex items-start gap-2.5">
            <WarningCircle
              size={19}
              weight="fill"
              className="mt-0.5 shrink-0 text-red-400"
              aria-hidden="true"
            />
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2 font-semibold text-red-200">
                <span>Lỗi xử lý CSV ({actionError.errorCode})</span>
                {actionError.status > 0 && (
                  <span className="rounded bg-red-500/25 px-1.5 py-0.5 font-mono-tabular text-[10px]">
                    HTTP {actionError.status}
                  </span>
                )}
              </div>
              <p className="leading-relaxed text-red-100/95">
                {actionError.userMessage}
              </p>
              {errorDetailItems.length > 0 && (
                <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-amber-200">
                  {errorDetailItems.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </div>
      )}

      {/* 2. Hai Bảng Tách biệt: (A) Cấu trúc CSV (audit_valid) & (B) Cổng Sẵn sàng Nhân quả <= t₀ */}
      {(activeAuditReport || activeReadiness) && (
        <div className="grid gap-5 lg:grid-cols-12">
          {/* Panel A: ValidationReport */}
          {activeAuditReport && (
            <section className="obs-panel flex min-w-0 flex-col rounded-2xl p-4 sm:p-5 lg:col-span-6">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
                <div>
                  <h3 className="text-sm font-semibold text-[#F1F5F9]">
                    1. Kiểm toán Cấu trúc CSV (PRSAValidator)
                  </h3>
                  <p className="text-[11px] text-[#94A3B8]">
                    Tệp: <code className="text-sky-300">{activeAuditReport.source_name}</code> · Encoding:{' '}
                    <code className="text-slate-200">{activeAuditReport.encoding_used || 'N/A'}</code>
                  </p>
                </div>

                <span
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                    activeAuditReport.is_valid
                      ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200'
                      : 'border-red-500/40 bg-red-500/15 text-red-200'
                  }`}
                >
                  {activeAuditReport.is_valid ? (
                    <CheckCircle size={13} weight="fill" aria-hidden="true" />
                  ) : (
                    <XCircle size={13} weight="fill" aria-hidden="true" />
                  )}
                  {activeAuditReport.is_valid ? 'audit_valid = true' : 'audit_valid = false'}
                </span>
              </div>

              <div className="mt-3 grid grid-cols-2 gap-2 font-mono-tabular text-xs sm:grid-cols-3">
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">Số dòng</div>
                  <div className="font-semibold text-[#F1F5F9]">
                    {activeAuditReport.row_count.toLocaleString('en-US')}
                  </div>
                </div>
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">Số trạm</div>
                  <div className="font-semibold text-[#F1F5F9]">
                    {activeAuditReport.stations.length}
                  </div>
                </div>
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">Khoảng hở &gt; 1h</div>
                  <div className="font-semibold text-[#F1F5F9]">
                    {activeAuditReport.hourly_gap_count}
                  </div>
                </div>
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">Trùng (trạm, giờ)</div>
                  <div className="font-semibold text-[#F1F5F9]">
                    {activeAuditReport.duplicate_count}
                  </div>
                </div>
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">Lỗi timestamp</div>
                  <div className="font-semibold text-[#F1F5F9]">
                    {activeAuditReport.invalid_timestamp_count}
                  </div>
                </div>
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">Phạm vi giờ</div>
                  <div className="truncate text-[10.5px] font-semibold text-sky-200">
                    {activeAuditReport.start_time ?? 'N/A'} → {activeAuditReport.end_time ?? 'N/A'}
                  </div>
                </div>
              </div>

              {missingRateEntries.length > 0 && (
                <div className="mt-3">
                  <div className="mb-1.5 text-[11px] font-medium text-[#94A3B8]">
                    Tỷ lệ thiếu dữ liệu (missing_rates) theo cột gốc:
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {missingRateEntries.map(([col, rate]) => (
                      <span
                        key={col}
                        className={`rounded-lg border px-2 py-0.5 font-mono-tabular text-[10.5px] ${
                          rate > 0.25
                            ? 'border-amber-500/40 bg-amber-500/15 text-amber-200'
                            : 'border-slate-700 bg-[#070B14] text-[#CBD5E1]'
                        }`}
                      >
                        {col}: {(rate * 100).toFixed(1)}%
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {activeAuditReport.errors.length > 0 && (
                <div className="mt-3 rounded-xl border border-red-500/35 bg-red-500/10 p-2.5 text-[11px] text-red-200">
                  {activeAuditReport.errors.map((e) => (
                    <div key={e}>{e}</div>
                  ))}
                </div>
              )}

              {activeAuditReport.warnings.length > 0 && (
                <div className="mt-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-2.5 text-[11px] text-amber-100">
                  {activeAuditReport.warnings.map((w) => (
                    <div key={w}>• {w}</div>
                  ))}
                </div>
              )}

              <div className="mt-2.5 text-[10.5px] text-[#8A9AB2]">
                {activeAuditReport.timezone_note}
              </div>
            </section>
          )}

          {/* Panel B: Cổng Sẵn sàng Nhân quả <= t₀ + Trạm / Origin picker + Runtime */}
          {activeReadiness && (
            <section className="obs-panel flex min-w-0 flex-col rounded-2xl p-4 sm:p-5 lg:col-span-6">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
                <div>
                  <h3 className="text-sm font-semibold text-[#F1F5F9]">
                    2. Cổng Sẵn sàng Nhân quả &lt;= t₀ (InferenceReadinessGate)
                  </h3>
                  <p className="text-[11px] text-[#94A3B8]">
                    Phiên bản tiền xử lý: <code className="text-sky-300">{activeReadiness.preprocessing_version}</code>
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                      activeReadiness.inference_ready
                        ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200'
                        : 'border-red-500/40 bg-red-500/15 text-red-200'
                    }`}
                  >
                    {activeReadiness.inference_ready ? (
                      <ShieldCheck size={13} weight="fill" aria-hidden="true" />
                    ) : (
                      <ShieldWarning size={13} weight="fill" aria-hidden="true" />
                    )}
                    {activeReadiness.inference_ready
                      ? 'inference_ready = true'
                      : activeReadiness.error_code ?? 'BLOCKED'}
                  </span>

                  <span
                    className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                      liveInferenceEnabled
                        ? 'border-sky-500/35 bg-sky-500/15 text-sky-200'
                        : 'border-amber-500/35 bg-amber-500/15 text-amber-200'
                    }`}
                  >
                    {liveInferenceEnabled
                      ? `Máy chủ sẵn sàng (${health?.engine})`
                      : 'Máy chủ Cấp 0 (Không chạy inference)'}
                  </span>
                </div>
              </div>

              {/* Bộ chọn Trạm & Mốc t₀ (khi đang mở file upload) */}
              {selectedFile && auditResult && (
                <div className="mt-3 grid gap-2.5 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="csv-station-select"
                      className="mb-1 block text-[11px] font-medium text-[#94A3B8]"
                    >
                      Trạm trong CSV
                    </label>
                    <select
                      id="csv-station-select"
                      value={targetStation}
                      onChange={(e) => handleStationChange(e.target.value)}
                      disabled={auditResult.stations.length === 0}
                      className="obs-surface w-full rounded-xl px-2.5 py-1.5 text-xs text-[#F1F5F9]"
                    >
                      {auditResult.stations.map((st) => (
                        <option key={st} value={st}>
                          {st}
                          {knownStationSet.has(st) ? ' (PRSA 12 trạm)' : ' (Trạm ngoài)'}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="csv-origin-select"
                      className="mb-1 block text-[11px] font-medium text-[#94A3B8]"
                    >
                      Mốc t₀ gợi ý ({reversedValidOrigins.length} mốc)
                    </label>
                    <select
                      id="csv-origin-select"
                      value={
                        reversedValidOrigins.includes(originIso)
                          ? originIso
                          : ''
                      }
                      onChange={(e) => {
                        if (e.target.value) handleOriginQuickChange(e.target.value);
                      }}
                      disabled={reversedValidOrigins.length === 0}
                      className="obs-surface w-full rounded-xl px-2.5 py-1.5 font-mono-tabular text-xs text-[#F1F5F9]"
                    >
                      {reversedValidOrigins.length === 0 ? (
                        <option value="">Không có mốc t₀ gợi ý</option>
                      ) : (
                        reversedValidOrigins.map((orig) => (
                          <option key={orig} value={orig}>
                            {orig}
                          </option>
                        ))
                      )}
                    </select>
                  </div>

                  <div className="sm:col-span-2">
                    <label
                      htmlFor="csv-origin-manual"
                      className="mb-1 block text-[11px] font-medium text-[#94A3B8]"
                    >
                      Hoặc nhập mốc t₀ thủ công (Asia/Shanghai +08:00)
                    </label>
                    <div className="flex gap-2">
                      <input
                        id="csv-origin-manual"
                        type="text"
                        value={manualOriginInput}
                        onChange={(e) => setManualOriginInput(e.target.value)}
                        placeholder="YYYY-MM-DD HH:MM hoặc 2017-02-28T23:00:00+08:00"
                        className="obs-surface min-w-0 flex-1 rounded-xl px-3 py-1.5 font-mono-tabular text-xs text-[#F1F5F9]"
                      />
                      <button
                        type="button"
                        onClick={handleApplyManualOrigin}
                        disabled={!manualOriginInput.trim() || auditLoading}
                        className="obs-surface shrink-0 rounded-xl px-3 py-1.5 text-xs font-medium text-sky-200 hover:border-sky-400/50 disabled:opacity-45"
                      >
                        Kiểm định t₀
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* Chỉ số Gate Nhân quả <= t₀ */}
              <div className="mt-3 grid grid-cols-2 gap-2 font-mono-tabular text-xs sm:grid-cols-3">
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">PM2.5 hữu hạn (96h)</div>
                  <div className="font-semibold text-[#F1F5F9]">
                    {activeReadiness.observed_pm25_hours} / 96h
                  </div>
                </div>
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">Khoảng thiếu PM2.5 max</div>
                  <div className="font-semibold text-[#F1F5F9]">
                    {activeReadiness.max_consecutive_pm25_gap_hours}h (≤ 12h)
                  </div>
                </div>
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">PM2.5 tại đúng t₀</div>
                  <div
                    className={`font-semibold ${
                      activeReadiness.pm25_observed_at_origin
                        ? 'text-emerald-300'
                        : 'text-red-300'
                    }`}
                  >
                    {activeReadiness.pm25_observed_at_origin ? 'Có giá trị' : 'Thiếu (NaN)'}
                  </div>
                </div>
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">Chế độ đặc trưng</div>
                  <div className="font-semibold text-sky-200">
                    {activeReadiness.feature_mode}
                  </div>
                </div>
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">±Inf trước biên loại bỏ</div>
                  <div className="font-semibold text-[#F1F5F9]">
                    {activeReadiness.pre_boundary_non_finite_excluded_count}
                  </div>
                </div>
                <div className="rounded-xl bg-[#070B14]/75 p-2.5">
                  <div className="text-[10.5px] text-[#8A9AB2]">Carryover biên trái</div>
                  <div className="truncate font-semibold text-[#CBD5E1]">
                    {activeReadiness.left_boundary_carryover_cols.length > 0
                      ? activeReadiness.left_boundary_carryover_cols.join(', ')
                      : 'Không cần mồi'}
                  </div>
                </div>
              </div>

              {activeReadiness.missing_or_sparse_covariates.length > 0 && (
                <div className="mt-3 rounded-xl border border-amber-500/40 bg-amber-500/15 p-2.5 text-[11px] text-amber-100">
                  <strong>Biến ngoại sinh thiếu/thưa (kích hoạt Univariate Fallback D=1, H=24):</strong>{' '}
                  <span className="font-mono-tabular">
                    {activeReadiness.missing_or_sparse_covariates.join(', ')}
                  </span>
                </div>
              )}

              {activeReadiness.errors.length > 0 && (
                <div className="mt-3 rounded-xl border border-red-500/35 bg-red-500/10 p-2.5 text-[11px] text-red-200">
                  {activeReadiness.errors.map((e) => (
                    <div key={e}>{e}</div>
                  ))}
                </div>
              )}
            </section>
          )}
        </div>
      )}

      {/* 3. Kết quả Suy luận CSV + Huy hiệu Feature Mode + Biểu đồ ECharts + Xuất CSV/JSON */}
      {forecastResult && (
        <section className="space-y-4">
          {/* Huy hiệu Feature Mode & Thanh Export */}
          <div className="obs-panel flex flex-wrap items-center justify-between gap-3 rounded-2xl p-4">
            <div className="flex flex-wrap items-center gap-2.5">
              {forecastResult.feature_mode === 'univariate_fallback' ||
              forecastResult.feature_mode === 'univariate' ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-400/50 bg-amber-500/20 px-3 py-1 text-xs font-semibold text-amber-100">
                  <ShieldWarning size={15} weight="fill" aria-hidden="true" />
                  Univariate Fallback (D=1, tự động khóa H=24 &amp; Pretrained)
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-400/45 bg-emerald-500/15 px-3 py-1 text-xs font-semibold text-emerald-200">
                  <ShieldCheck size={15} weight="fill" aria-hidden="true" />
                  Multivariate (D=31) · H={forecastResult.effective_horizon}h
                </span>
              )}

              <span className="font-mono-tabular text-xs text-[#94A3B8]">
                Nguồn: <strong className="text-[#F1F5F9]">{forecastResult.source_name}</strong> · Trạm{' '}
                <strong className="text-sky-300">{forecastResult.station}</strong> ·{' '}
                {formatShanghaiDisplay(forecastResult.origin_iso)} · Engine: {forecastResult.engine}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={handleDownloadCsv}
                className="obs-surface inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold text-sky-200 transition hover:border-sky-400/55"
              >
                <DownloadSimple size={14} aria-hidden="true" />
                Tải kết quả CSV
              </button>
              <button
                type="button"
                onClick={handleDownloadJson}
                className="obs-surface inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold text-emerald-200 transition hover:border-emerald-400/55"
              >
                <FileJs size={14} aria-hidden="true" />
                Tải kết quả JSON
              </button>
            </div>
          </div>

          {forecastResult.data_readiness.missing_or_sparse_covariates.length > 0 && (
            <div className="rounded-2xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-100">
              <strong>Danh sách biến ngoại sinh thiếu/thưa dẫn tới Univariate Fallback (D=1):</strong>{' '}
              <span className="font-mono-tabular text-amber-200">
                {forecastResult.data_readiness.missing_or_sparse_covariates.join(', ')}
              </span>
            </div>
          )}

          {/* Biểu đồ ECharts dùng lại ForecastChart */}
          <ForecastChart
            data={chartData}
            isLoading={forecastLoading}
            error={actionError}
            showGroundTruth={false}
            liveInferenceEnabled={liveInferenceEnabled}
            missingAssets={health?.missing_assets ?? []}
          />

          {/* Bảng tóm tắt theo từng mô hình */}
          <div className="obs-panel overflow-hidden rounded-2xl">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-2.5 text-xs">
              <span className="font-semibold text-[#F1F5F9]">
                Tóm tắt Chuỗi Dự báo ({forecastResult.forecasts.length} mô hình)
              </span>
              <span className="font-mono-tabular text-[#94A3B8]">
                {forecastResult.preprocessing_version}
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] text-left text-xs">
                <thead className="border-b border-slate-800 bg-[#070B14]/70 text-[11px] uppercase tracking-wide text-[#94A3B8]">
                  <tr>
                    <th className="px-4 py-2 font-medium">Mô hình</th>
                    <th className="px-4 py-2 font-medium">Biến thể phục vụ</th>
                    <th className="px-4 py-2 text-right font-medium">Độ trễ</th>
                    <th className="px-4 py-2 text-right font-medium">Đỉnh dự báo</th>
                    <th className="px-4 py-2 text-right font-medium">
                      Giờ ≥ 150 <span className="normal-case">µg/m³</span>
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {forecastResult.forecasts.map((s) => {
                    const mId = s.model as ModelId;
                    const color = MODEL_COLORS[mId] ?? '#38BDF8';
                    return (
                      <tr key={s.model_key} className="hover:bg-[#162238]/60">
                        <td className="px-4 py-2.5 font-semibold text-[#F1F5F9]">
                          <span className="inline-flex items-center gap-2">
                            <span
                              className="h-2.5 w-2.5 rounded-full"
                              style={{ backgroundColor: color }}
                            />
                            {MODEL_META[mId]?.label ?? s.model}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 font-mono-tabular text-[#CBD5E1]">
                          {s.serving_variant}
                        </td>
                        <td className="px-4 py-2.5 text-right font-mono-tabular text-[#CBD5E1]">
                          {s.latency_ms.toFixed(1)} ms
                        </td>
                        <td className="px-4 py-2.5 text-right font-mono-tabular">
                          <span className="font-semibold text-[#F1F5F9]">
                            {s.peak_pm25_ugm3 !== null
                              ? `${s.peak_pm25_ugm3.toFixed(1)} µg/m³`
                              : 'N/A'}
                          </span>
                          {s.peak_timestamp_iso && (
                            <div className="text-[10px] text-[#8A9AB2]">
                              {formatShanghaiShort(s.peak_timestamp_iso)}
                            </div>
                          )}
                        </td>
                        <td className="px-4 py-2.5 text-right font-mono-tabular text-[#CBD5E1]">
                          {s.smog_spike_hours}/{forecastResult.effective_horizon}h
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}

import type {
  ApiErrorDetail,
  ArenaMetricsResponse,
  CsvAuditResponse,
  CsvForecastResponse,
  EpisodeFramesResponse,
  ForecastHorizon,
  HealthResponse,
  MapFrameResponse,
  ModelVariant,
  SmogEpisodesResponse,
  StationForecastRequest,
  StationForecastResponse,
  StationInfoResponse,
  XAISummaryResponse,
} from '../types/observatory';

export interface CsvUploadParams {
  file: File;
  station?: string;
  originIso?: string;
  horizon?: ForecastHorizon;
  models?: string[];
  variant?: ModelVariant;
}

export interface CsvSampleParams {
  station?: string;
  originIso?: string;
  horizon?: ForecastHorizon;
  models?: string[];
  variant?: ModelVariant;
}

export interface ObservatoryErrorOptions {
  status: number;
  errorCode: string;
  userMessage: string;
  details?: Record<string, unknown>;
  blockedModels?: string[];
  missingAssets?: string[];
  overloadSource?: string | null;
  errorSource?: string | null;
  retryAfterSeconds?: number | null;
}

export class ObservatoryApiError extends Error {
  public readonly status: number;
  public readonly errorCode: string;
  public readonly userMessage: string;
  public readonly details: Record<string, unknown>;
  public readonly blockedModels: string[];
  public readonly missingAssets: string[];
  public readonly overloadSource: string | null;
  public readonly errorSource: string | null;
  public readonly retryAfterSeconds: number | null;

  constructor(options: ObservatoryErrorOptions) {
    super(options.userMessage);
    this.name = 'ObservatoryApiError';
    this.status = options.status;
    this.errorCode = options.errorCode;
    this.userMessage = options.userMessage;
    this.details = options.details ?? {};
    this.blockedModels = options.blockedModels ?? [];
    this.missingAssets = options.missingAssets ?? [];
    this.overloadSource = options.overloadSource ?? null;
    this.errorSource = options.errorSource ?? null;
    this.retryAfterSeconds = options.retryAfterSeconds ?? null;
  }
}

export const MAX_CSV_UPLOAD_BYTES = 5 * 1024 * 1024;

const RAW_API_BASE = import.meta.env.VITE_API_BASE_URL ?? '';
const API_BASE = RAW_API_BASE.replace(/\/+$/, '');

function buildUrl(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${API_BASE}${normalized}`;
}

function defaultStatusMessage(status: number): { code: string; message: string } {
  switch (status) {
    case 408:
      return {
        code: 'BODY_READ_TIMEOUT',
        message: 'Hết thời gian đọc dữ liệu tải lên (HTTP 408). Vui lòng thử lại với kết nối ổn định hơn.',
      };
    case 413:
      return {
        code: 'UPLOAD_TOO_LARGE',
        message: 'Tệp CSV vượt quá giới hạn dung lượng 5 MiB (HTTP 413). Vui lòng rút gọn phạm vi dữ liệu.',
      };
    case 422:
      return {
        code: 'VALIDATION_OR_READINESS_FAILED',
        message: 'Dữ liệu đầu vào hoặc tham số truy vấn chưa đạt chuẩn kiểm định nhân quả (HTTP 422).',
      };
    case 429:
      return {
        code: 'COMPUTE_QUEUE_BUSY',
        message: 'Hệ thống đang xử lý tác vụ khác hoặc hàng đợi tính toán đã đầy (HTTP 429). Vui lòng thử lại sau ít giây.',
      };
    case 503:
      return {
        code: 'SERVICE_UNAVAILABLE',
        message: 'Tài nguyên mô hình/dữ liệu chưa được gắn trên máy chủ hoặc mô hình bị chặn phát hành (HTTP 503).',
      };
    case 504:
      return {
        code: 'COMPUTE_TIMEOUT',
        message: 'Thời gian xử lý tính toán vượt quá giới hạn cho phép 30 giây (HTTP 504).',
      };
    default:
      return {
        code: `HTTP_${status}`,
        message: `Máy chủ phản hồi lỗi HTTP ${status}.`,
      };
  }
}

function isApiErrorDetail(payload: unknown): payload is Partial<ApiErrorDetail> {
  if (!payload || typeof payload !== 'object') return false;
  const candidate = payload as Record<string, unknown>;
  return (
    typeof candidate.error_code === 'string' ||
    typeof candidate.message === 'string'
  );
}

function parseFastApiValidationDetail(payload: unknown): string | null {
  if (!payload || typeof payload !== 'object') return null;
  const detail = (payload as Record<string, unknown>).detail;
  if (typeof detail === 'string' && detail.trim()) {
    return detail.trim();
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const first = detail[0];
    if (first && typeof first === 'object') {
      const rec = first as Record<string, unknown>;
      const loc = Array.isArray(rec.loc) ? rec.loc.join('.') : '';
      const msg = typeof rec.msg === 'string' ? rec.msg : '';
      if (msg) {
        return loc ? `${loc}: ${msg}` : msg;
      }
    }
  }
  return null;
}

async function parseErrorResponse(response: Response): Promise<ObservatoryApiError> {
  const status = response.status;
  const fallback = defaultStatusMessage(status);
  const overloadSource = response.headers.get('x-overload-source');
  const errorSource = response.headers.get('x-error-source');
  const retryRaw = response.headers.get('retry-after');
  const retryParsed = retryRaw ? Number.parseInt(retryRaw, 10) : Number.NaN;
  const retryAfterSeconds = Number.isFinite(retryParsed) ? retryParsed : null;

  let rawText = '';
  let parsedJson: unknown = null;
  try {
    rawText = await response.text();
    if (rawText.trim()) {
      parsedJson = JSON.parse(rawText);
    }
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    parsedJson = null;
  }

  if (isApiErrorDetail(parsedJson)) {
    const errorCode =
      typeof parsedJson.error_code === 'string' && parsedJson.error_code.trim()
        ? parsedJson.error_code.trim()
        : fallback.code;
    const message =
      typeof parsedJson.message === 'string' && parsedJson.message.trim()
        ? parsedJson.message.trim()
        : fallback.message;

    return new ObservatoryApiError({
      status,
      errorCode,
      userMessage: message,
      details:
        parsedJson.details && typeof parsedJson.details === 'object'
          ? (parsedJson.details as Record<string, unknown>)
          : {},
      blockedModels: Array.isArray(parsedJson.blocked_models)
        ? parsedJson.blocked_models.map((item) => String(item))
        : [],
      missingAssets: Array.isArray(parsedJson.missing_assets)
        ? parsedJson.missing_assets.map((item) => String(item))
        : [],
      overloadSource,
      errorSource,
      retryAfterSeconds,
    });
  }

  const fastapiDetail = parseFastApiValidationDetail(parsedJson);
  if (fastapiDetail) {
    return new ObservatoryApiError({
      status,
      errorCode: fallback.code,
      userMessage: fastapiDetail,
      overloadSource,
      errorSource,
      retryAfterSeconds,
    });
  }

  return new ObservatoryApiError({
    status,
    errorCode: fallback.code,
    userMessage: fallback.message,
    details: rawText.trim() ? { raw_excerpt: rawText.slice(0, 240) } : {},
    overloadSource,
    errorSource,
    retryAfterSeconds,
  });
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(buildUrl(path), init);
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ObservatoryApiError({
      status: 0,
      errorCode: 'NETWORK_UNREACHABLE',
      userMessage:
        'Không thể kết nối tới máy chủ API Beijing PM2.5 Observatory. Kiểm tra tiến trình FastAPI/Nginx.',
      details: {
        cause: err instanceof Error ? err.message : String(err),
      },
    });
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  try {
    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ObservatoryApiError({
      status: response.status,
      errorCode: 'INVALID_JSON_RESPONSE',
      userMessage: `Máy chủ trả về phản hồi không đúng định dạng JSON (HTTP ${response.status}).`,
      details: {
        cause: err instanceof Error ? err.message : String(err),
      },
    });
  }
}

function buildCsvFormData(params: CsvUploadParams): FormData {
  const formData = new FormData();
  formData.append('file', params.file);
  if (params.station && params.station.trim()) {
    formData.append('station', params.station.trim());
  }
  if (params.originIso && params.originIso.trim()) {
    formData.append('origin_iso', params.originIso.trim());
  }
  if (params.horizon !== undefined) {
    formData.append('horizon', String(params.horizon));
  }
  if (params.models && params.models.length > 0) {
    formData.append('models', params.models.join(','));
  }
  if (params.variant) {
    formData.append('variant', params.variant);
  }
  return formData;
}

export const observatoryApi = {
  getHealth(signal?: AbortSignal): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/api/health', { method: 'GET', signal });
  },

  getStations(signal?: AbortSignal): Promise<StationInfoResponse[]> {
    return requestJson<StationInfoResponse[]>('/api/stations', {
      method: 'GET',
      signal,
    });
  },

  getEpisodes(signal?: AbortSignal): Promise<SmogEpisodesResponse> {
    return requestJson<SmogEpisodesResponse>('/api/episodes', {
      method: 'GET',
      signal,
    });
  },

  getMapFrame(
    timestampIso: string,
    signal?: AbortSignal,
  ): Promise<MapFrameResponse> {
    const qs = new URLSearchParams({ timestamp: timestampIso });
    return requestJson<MapFrameResponse>(`/api/map/frame?${qs.toString()}`, {
      method: 'GET',
      signal,
    });
  },

  getEpisodeFrames(
    episodeId: string,
    signal?: AbortSignal,
  ): Promise<EpisodeFramesResponse> {
    return requestJson<EpisodeFramesResponse>(
      `/api/map/episode/${encodeURIComponent(episodeId)}`,
      { method: 'GET', signal },
    );
  },

  forecastStation(
    payload: StationForecastRequest,
    signal?: AbortSignal,
  ): Promise<StationForecastResponse> {
    return requestJson<StationForecastResponse>('/api/forecast/station', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
      signal,
    });
  },

  auditCsv(
    params: CsvUploadParams,
    signal?: AbortSignal,
  ): Promise<CsvAuditResponse> {
    return requestJson<CsvAuditResponse>('/api/csv/audit', {
      method: 'POST',
      body: buildCsvFormData(params),
      signal,
    });
  },

  forecastCsv(
    params: CsvUploadParams,
    signal?: AbortSignal,
  ): Promise<CsvForecastResponse> {
    return requestJson<CsvForecastResponse>('/api/forecast/csv', {
      method: 'POST',
      body: buildCsvFormData(params),
      signal,
    });
  },

  forecastCsvSample(
    params: CsvSampleParams = {},
    signal?: AbortSignal,
  ): Promise<CsvForecastResponse> {
    return requestJson<CsvForecastResponse>('/api/forecast/csv/sample', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        station: params.station,
        origin_iso: params.originIso,
        horizon: params.horizon ?? 24,
        models: params.models ?? ['patchtst'],
        variant: params.variant ?? 'pretrained',
      }),
      signal,
    });
  },

  getXaiSummary(signal?: AbortSignal): Promise<XAISummaryResponse> {
    return requestJson<XAISummaryResponse>('/api/xai/summary', {
      method: 'GET',
      signal,
    });
  },

  getXaiFigureUrl(filename: string): string {
    return buildUrl(`/api/xai/figures/${encodeURIComponent(filename)}`);
  },

  getArenaMetrics(signal?: AbortSignal): Promise<ArenaMetricsResponse> {
    return requestJson<ArenaMetricsResponse>('/api/arena/metrics', {
      method: 'GET',
      signal,
    });
  },
};

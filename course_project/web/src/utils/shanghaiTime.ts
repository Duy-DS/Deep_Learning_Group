import type { StationInfoResponse } from '../types/observatory';

const SHANGHAI_OFFSET_MS = 8 * 3600 * 1000;
const HOUR_MS = 3600 * 1000;
const LOOKBACK_ORIGIN_OFFSET_HOURS = 95;

function pad2(value: number): string {
  return String(value).padStart(2, '0');
}

/**
 * Phân tích chuỗi ISO hoặc chuỗi ngày giờ Asia/Shanghai (`YYYY-MM-DD HH:MM`) thành UTC epoch milliseconds.
 * Nếu chuỗi không có hậu tố múi giờ (`Z` hoặc `±HH:MM`), mặc định hiểu là `+08:00` (Asia/Shanghai).
 */
export function parseShanghaiIsoToUtcMs(raw: string | null | undefined): number | null {
  if (!raw || typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;

  // Chuẩn hóa khoảng trắng giữa ngày và giờ thành 'T'
  let normalized = trimmed.includes('T') ? trimmed : trimmed.replace(' ', 'T');

  // Nếu không có Z hoặc +HH:MM / -HH:MM ở cuối, gắn +08:00
  const hasZone = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(normalized);
  if (!hasZone) {
    // Bổ sung :00 giây nếu mới có YYYY-MM-DDTHH:MM
    if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$/.test(normalized)) {
      normalized = `${normalized}:00`;
    }
    normalized = `${normalized}+08:00`;
  }

  const parsed = Date.parse(normalized);
  return Number.isFinite(parsed) ? parsed : null;
}

/**
 * Định dạng UTC epoch milliseconds thành chuỗi ISO chuẩn `+08:00` (`YYYY-MM-DDTHH:MM:00+08:00`),
 * hoàn toàn độc lập với múi giờ hệ điều hành của trình duyệt.
 */
export function formatUtcMsToShanghaiIso(utcMs: number, snapToHour = true): string {
  const shifted = new Date(utcMs + SHANGHAI_OFFSET_MS);
  const year = shifted.getUTCFullYear();
  const month = pad2(shifted.getUTCMonth() + 1);
  const day = pad2(shifted.getUTCDate());
  const hour = pad2(shifted.getUTCHours());
  const minute = snapToHour ? '00' : pad2(shifted.getUTCMinutes());
  return `${year}-${month}-${day}T${hour}:${minute}:00+08:00`;
}

/**
 * Cộng/trừ số giờ cho một mốc ISO `+08:00` và trả về ISO `+08:00` chuẩn hóa theo giờ tròn.
 */
export function addHoursShanghaiIso(iso: string, deltaHours: number): string | null {
  const ms = parseShanghaiIsoToUtcMs(iso);
  if (ms === null) return null;
  return formatUtcMsToShanghaiIso(ms + deltaHours * HOUR_MS, true);
}

/**
 * Định dạng hiển thị đầy đủ theo giờ Bắc Kinh (`YYYY-MM-DD HH:MM (+08:00)`).
 */
export function formatShanghaiDisplay(iso: string | null | undefined): string {
  const ms = parseShanghaiIsoToUtcMs(iso);
  if (ms === null) return iso ? String(iso) : 'N/A';
  const shifted = new Date(ms + SHANGHAI_OFFSET_MS);
  const year = shifted.getUTCFullYear();
  const month = pad2(shifted.getUTCMonth() + 1);
  const day = pad2(shifted.getUTCDate());
  const hour = pad2(shifted.getUTCHours());
  const minute = pad2(shifted.getUTCMinutes());
  return `${year}-${month}-${day} ${hour}:${minute} (+08:00)`;
}

/**
 * Định dạng ngắn gọn dùng cho nhãn trục X và thẻ KPI (`DD/MM HH:MM`).
 */
export function formatShanghaiShort(iso: string | null | undefined): string {
  const ms = parseShanghaiIsoToUtcMs(iso);
  if (ms === null) return iso ? String(iso) : 'N/A';
  const shifted = new Date(ms + SHANGHAI_OFFSET_MS);
  const month = pad2(shifted.getUTCMonth() + 1);
  const day = pad2(shifted.getUTCDate());
  const hour = pad2(shifted.getUTCHours());
  const minute = pad2(shifted.getUTCMinutes());
  return `${day}/${month} ${hour}:${minute}`;
}

/**
 * Chuyển ISO `+08:00` sang giá trị cho `<input type="datetime-local">` (`YYYY-MM-DDTHH:MM`) theo giờ Bắc Kinh.
 */
export function toShanghaiDateTimeLocalValue(iso: string | null | undefined): string {
  const ms = parseShanghaiIsoToUtcMs(iso);
  if (ms === null) return '';
  const shifted = new Date(ms + SHANGHAI_OFFSET_MS);
  const year = shifted.getUTCFullYear();
  const month = pad2(shifted.getUTCMonth() + 1);
  const day = pad2(shifted.getUTCDate());
  const hour = pad2(shifted.getUTCHours());
  return `${year}-${month}-${day}T${hour}:00`;
}

/**
 * Đọc giá trị từ `<input type="datetime-local">` hoặc text ISO, ép về giờ tròn `+08:00`.
 */
export function parseShanghaiInputToIso(rawInput: string): string | null {
  const ms = parseShanghaiIsoToUtcMs(rawInput);
  if (ms === null) return null;
  // Làm tròn về đầu giờ gần nhất nếu người dùng chỉnh phút khác :00
  const snappedMs = Math.floor(ms / HOUR_MS) * HOUR_MS;
  return formatUtcMsToShanghaiIso(snappedMs, true);
}

/**
 * Tạo lưới mốc thời gian theo từng giờ liên tiếp `[startIso .. endIso]` ở múi giờ `+08:00`.
 */
export function buildHourlyTimelineIso(originIso: string, horizon: number, lookbackHours = 96): string[] {
  const originMs = parseShanghaiIsoToUtcMs(originIso);
  if (originMs === null) return [];
  const startMs = originMs - (lookbackHours - 1) * HOUR_MS;
  const totalSteps = lookbackHours + horizon;
  const result: string[] = [];
  for (let i = 0; i < totalSteps; i += 1) {
    result.push(formatUtcMsToShanghaiIso(startMs + i * HOUR_MS, true));
  }
  return result;
}

export interface OriginValidationResult {
  valid: boolean;
  reason?: string;
  minOriginIso: string | null;
  maxOriginIso: string | null;
}

/**
 * Tính biên hợp lệ `[test_start + 95h .. test_end]` của trạm và kiểm tra mốc `t₀`.
 */
export function validateOriginForStation(
  originIso: string | null | undefined,
  station: StationInfoResponse | undefined,
): OriginValidationResult {
  const testStartIso = station?.test_stats?.test_start_iso ?? null;
  const testEndIso = station?.test_stats?.test_end_iso ?? null;
  const testStartMs = parseShanghaiIsoToUtcMs(testStartIso);
  const testEndMs = parseShanghaiIsoToUtcMs(testEndIso);

  const minOriginMs = testStartMs !== null ? testStartMs + LOOKBACK_ORIGIN_OFFSET_HOURS * HOUR_MS : null;
  const minOriginIso = minOriginMs !== null ? formatUtcMsToShanghaiIso(minOriginMs, true) : null;
  const maxOriginIso = testEndMs !== null ? formatUtcMsToShanghaiIso(testEndMs, true) : null;

  if (!originIso || !originIso.trim()) {
    return {
      valid: false,
      reason: 'Chưa chọn mốc thời gian phát dự báo t₀.',
      minOriginIso,
      maxOriginIso,
    };
  }

  const originMs = parseShanghaiIsoToUtcMs(originIso);
  if (originMs === null) {
    return {
      valid: false,
      reason: 'Định dạng thời gian t₀ không hợp lệ (cần YYYY-MM-DD HH:MM hoặc ISO +08:00).',
      minOriginIso,
      maxOriginIso,
    };
  }

  if (minOriginMs !== null && originMs < minOriginMs) {
    return {
      valid: false,
      reason: `Mốc t₀ phải >= ${formatShanghaiDisplay(minOriginIso)} (test_start + 95h để đủ 96 giờ lịch sử).`,
      minOriginIso,
      maxOriginIso,
    };
  }

  if (testEndMs !== null && originMs > testEndMs) {
    return {
      valid: false,
      reason: `Mốc t₀ phải <= ${formatShanghaiDisplay(maxOriginIso)} (biên cuối test_end).`,
      minOriginIso,
      maxOriginIso,
    };
  }

  return {
    valid: true,
    minOriginIso,
    maxOriginIso,
  };
}

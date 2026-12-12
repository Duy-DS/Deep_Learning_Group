/**
 * Escape các ký tự HTML đặc biệt trước khi nội suy chuỗi nguồn ngoài/API vào tooltip HTML của ECharts.
 */
export function escapeHtml(value: unknown): string {
  const text = value === null || value === undefined ? '' : String(value);
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

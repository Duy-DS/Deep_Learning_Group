/**
 * Hệ quy chiếu bản đồ khí quyển Bắc Kinh (Equirectangular Projection với hiệu chỉnh vĩ độ `cos(40.05°)`)
 * và lớp nền đường đồng mức sơ đồ tham khảo (`schematic_reference_contours`).
 *
 * Lưu ý trung thực khoa học:
 * - Khung chiếu bao phủ [39.75°N–40.45°N, 116.05°E–116.80°E] chứa trọn 12 trạm PRSA.
 * - Toàn bộ đường địa hình dãy Yên Sơn (Yanshan), Tây Sơn (Xishan) và các vành đai đô thị
 *   là ĐƯỜNG SƠ ĐỒ THAM KHẢO (`schematic_reference_contours`), KHÔNG phải ranh giới GIS đo đạc.
 */

export interface LatLonPoint {
  lat: number;
  lon: number;
}

export interface ProjectedPoint {
  x: number;
  y: number;
}

export interface BasemapBounds {
  latMin: number;
  latMax: number;
  lonMin: number;
  lonMax: number;
  refLatDeg: number;
  cosLatCorrection: number;
}

export interface BasemapViewport {
  width: number;
  height: number;
  padding: number;
  scale: number;
  drawWidth: number;
  drawHeight: number;
  offsetX: number;
  offsetY: number;
  pixelsPerKm: number;
}

export interface SchematicContour {
  id: string;
  labelVi: string;
  contourType: 'schematic_reference_contours';
  elevationBandLabel?: string;
  points: readonly LatLonPoint[];
}

export interface SchematicRingRoad {
  id: string;
  labelVi: string;
  contourType: 'schematic_reference_contours';
  closed: boolean;
  points: readonly LatLonPoint[];
}

export interface BeijingBasemapData {
  contourType: 'schematic_reference_contours';
  isSurveyedGisBoundary: false;
  provenanceNoteVi: string;
  provenanceNoteEn: string;
  bounds: BasemapBounds;
  urbanCenter: LatLonPoint & { labelVi: string };
  mountainContours: readonly SchematicContour[];
  ringRoads: readonly SchematicRingRoad[];
  waterwayAxes: readonly SchematicContour[];
}

const REF_LAT_DEG = 40.05;
const COS_LAT_40_05 = Math.cos((REF_LAT_DEG * Math.PI) / 180);
const KM_PER_DEG_LAT = 111.32;

const BOUNDS: BasemapBounds = {
  latMin: 39.75,
  latMax: 40.45,
  lonMin: 116.05,
  lonMax: 116.8,
  refLatDeg: REF_LAT_DEG,
  cosLatCorrection: COS_LAT_40_05,
};

const URBAN_CORE_LAT = 39.908;
const URBAN_CORE_LON = 116.397;

/**
 * Tạo đa giác elip khép kín quanh tâm nội đô Bắc Kinh ở khoảng cách km thực tế,
 * phục vụ các vòng vành đai sơ đồ tham khảo.
 */
function buildSchematicRing(
  radiusEastKm: number,
  radiusNorthKm: number,
  vertices = 48,
  squaringExponent = 0.86,
): LatLonPoint[] {
  const kmPerDegLon = KM_PER_DEG_LAT * COS_LAT_40_05;
  const pts: LatLonPoint[] = [];
  for (let i = 0; i < vertices; i += 1) {
    const theta = (2 * Math.PI * i) / vertices;
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    // Superellipse nhẹ giúp vành đai Bắc Kinh sát cấu trúc ô bàn cờ đô thị hơn
    const shapedX =
      Math.sign(cosT) * Math.pow(Math.abs(cosT), squaringExponent) * radiusEastKm;
    const shapedY =
      Math.sign(sinT) * Math.pow(Math.abs(sinT), squaringExponent) * radiusNorthKm;
    pts.push({
      lat: Number((URBAN_CORE_LAT + shapedY / KM_PER_DEG_LAT).toFixed(4)),
      lon: Number((URBAN_CORE_LON + shapedX / kmPerDegLon).toFixed(4)),
    });
  }
  return pts;
}

export const BEIJING_BASEMAP: BeijingBasemapData = {
  contourType: 'schematic_reference_contours',
  isSurveyedGisBoundary: false,
  provenanceNoteVi:
    'Đường đồng mức địa hình Yên Sơn/Tây Sơn và các đường vành đai là đường sơ đồ tham khảo (schematic_reference_contours), không phải ranh giới GIS đo đạc chính thức.',
  provenanceNoteEn:
    'Topographic Yanshan/Xishan contours and urban ring roads are schematic_reference_contours for atmospheric context only, not surveyed GIS boundaries.',
  bounds: BOUNDS,
  urbanCenter: {
    lat: URBAN_CORE_LAT,
    lon: URBAN_CORE_LON,
    labelVi: 'Nội đô Trung tâm (Thiên An Môn)',
  },
  mountainContours: [
    {
      id: 'yanshan-high-ridge',
      labelVi: 'Sườn cao Dãy Yên Sơn (Yanshan)',
      contourType: 'schematic_reference_contours',
      elevationBandLabel: '> 600 m (sơ đồ)',
      points: [
        { lat: 40.44, lon: 116.07 },
        { lat: 40.41, lon: 116.18 },
        { lat: 40.38, lon: 116.31 },
        { lat: 40.4, lon: 116.45 },
        { lat: 40.43, lon: 116.6 },
        { lat: 40.44, lon: 116.77 },
      ],
    },
    {
      id: 'yanshan-foothills',
      labelVi: 'Chân núi Yên Sơn (Chắn gió Bắc - Đông Bắc)',
      contourType: 'schematic_reference_contours',
      elevationBandLabel: '200–600 m (sơ đồ)',
      points: [
        { lat: 40.34, lon: 116.06 },
        { lat: 40.33, lon: 116.17 },
        { lat: 40.31, lon: 116.29 },
        { lat: 40.28, lon: 116.41 },
        { lat: 40.31, lon: 116.54 },
        { lat: 40.36, lon: 116.68 },
        { lat: 40.37, lon: 116.79 },
      ],
    },
    {
      id: 'xishan-high-ridge',
      labelVi: 'Sườn cao Dãy Tây Sơn (Xishan)',
      contourType: 'schematic_reference_contours',
      elevationBandLabel: '> 500 m (sơ đồ)',
      points: [
        { lat: 40.32, lon: 116.06 },
        { lat: 40.22, lon: 116.08 },
        { lat: 40.1, lon: 116.09 },
        { lat: 39.98, lon: 116.07 },
        { lat: 39.86, lon: 116.06 },
        { lat: 39.77, lon: 116.08 },
      ],
    },
    {
      id: 'xishan-piedmont',
      labelVi: 'Chân núi Tây Sơn (Chắn gió Tây - Tây Bắc)',
      contourType: 'schematic_reference_contours',
      elevationBandLabel: '150–500 m (sơ đồ)',
      points: [
        { lat: 40.3, lon: 116.13 },
        { lat: 40.21, lon: 116.15 },
        { lat: 40.11, lon: 116.17 },
        { lat: 40.0, lon: 116.15 },
        { lat: 39.91, lon: 116.13 },
        { lat: 39.82, lon: 116.12 },
        { lat: 39.76, lon: 116.14 },
      ],
    },
  ],
  ringRoads: [
    {
      id: 'ring-2',
      labelVi: 'Vành đai 2 (sơ đồ)',
      contourType: 'schematic_reference_contours',
      closed: true,
      points: buildSchematicRing(4.2, 3.3, 32, 0.72),
    },
    {
      id: 'ring-3',
      labelVi: 'Vành đai 3 (sơ đồ)',
      contourType: 'schematic_reference_contours',
      closed: true,
      points: buildSchematicRing(7.4, 6.1, 36, 0.76),
    },
    {
      id: 'ring-4',
      labelVi: 'Vành đai 4 (sơ đồ)',
      contourType: 'schematic_reference_contours',
      closed: true,
      points: buildSchematicRing(11.2, 9.2, 40, 0.8),
    },
    {
      id: 'ring-5',
      labelVi: 'Vành đai 5 (sơ đồ)',
      contourType: 'schematic_reference_contours',
      closed: true,
      points: buildSchematicRing(16.8, 13.0, 44, 0.84),
    },
    {
      id: 'ring-6',
      labelVi: 'Vành đai 6 (sơ đồ)',
      contourType: 'schematic_reference_contours',
      closed: true,
      points: buildSchematicRing(24.5, 16.8, 48, 0.88),
    },
  ],
  waterwayAxes: [
    {
      id: 'yongding-axis',
      labelVi: 'Trục sông Vĩnh Định (sơ đồ)',
      contourType: 'schematic_reference_contours',
      points: [
        { lat: 40.02, lon: 116.11 },
        { lat: 39.94, lon: 116.16 },
        { lat: 39.86, lon: 116.21 },
        { lat: 39.77, lon: 116.27 },
      ],
    },
    {
      id: 'chaobai-axis',
      labelVi: 'Trục sông Triều Bạch (sơ đồ)',
      contourType: 'schematic_reference_contours',
      points: [
        { lat: 40.36, lon: 116.66 },
        { lat: 40.23, lon: 116.69 },
        { lat: 40.09, lon: 116.71 },
        { lat: 39.95, lon: 116.73 },
      ],
    },
  ],
};

/**
 * Tính thông số khung chiếu Equirectangular giữ đúng tỷ lệ vật lý 1:1 theo km
 * nhờ hệ số hiệu chỉnh vĩ độ `cos(40.05°)`.
 */
export function getBasemapViewport(
  width: number,
  height: number,
  padding = 24,
): BasemapViewport {
  const safeW = Math.max(width, 1);
  const safeH = Math.max(height, 1);
  const safePad = Math.max(0, Math.min(padding, Math.min(safeW, safeH) * 0.25));

  const physLonSpan = (BOUNDS.lonMax - BOUNDS.lonMin) * BOUNDS.cosLatCorrection;
  const physLatSpan = BOUNDS.latMax - BOUNDS.latMin;

  const usableW = Math.max(safeW - 2 * safePad, 1);
  const usableH = Math.max(safeH - 2 * safePad, 1);

  const scale = Math.min(usableW / physLonSpan, usableH / physLatSpan);
  const drawWidth = physLonSpan * scale;
  const drawHeight = physLatSpan * scale;
  const offsetX = (safeW - drawWidth) / 2;
  const offsetY = (safeH - drawHeight) / 2;

  return {
    width: safeW,
    height: safeH,
    padding: safePad,
    scale,
    drawWidth,
    drawHeight,
    offsetX,
    offsetY,
    pixelsPerKm: scale / KM_PER_DEG_LAT,
  };
}

/**
 * Chiếu tọa độ WGS84 (lat, lon) sang tọa độ pixel (x, y) trên khung bản đồ (width × height)
 * bằng phép chiếu Equirectangular có hiệu chỉnh `cos(40.05°)`.
 */
export function projectLatLon(
  lat: number,
  lon: number,
  width: number,
  height: number,
  padding = 24,
): ProjectedPoint {
  const vp = getBasemapViewport(width, height, padding);
  const x = vp.offsetX + (lon - BOUNDS.lonMin) * BOUNDS.cosLatCorrection * vp.scale;
  const y = vp.offsetY + (BOUNDS.latMax - lat) * vp.scale;
  return { x, y };
}

/**
 * Kiểm tra tọa độ có nằm trong khung chuẩn `[39.75°N–40.45°N, 116.05°E–116.80°E]` hay không.
 */
export function isWithinBasemapBounds(lat: number, lon: number): boolean {
  return (
    lat >= BOUNDS.latMin &&
    lat <= BOUNDS.latMax &&
    lon >= BOUNDS.lonMin &&
    lon <= BOUNDS.lonMax
  );
}

/**
 * Chuyển chuỗi điểm WGS84 thành chuỗi SVG path (`M ... L ... Z`) sử dụng `projectLatLon`.
 */
export function projectPolylineToSvgPath(
  points: readonly LatLonPoint[],
  width: number,
  height: number,
  closed = false,
  padding = 24,
): string {
  if (points.length === 0) return '';
  const segments = points.map((pt, idx) => {
    const { x, y } = projectLatLon(pt.lat, pt.lon, width, height, padding);
    const cmd = idx === 0 ? 'M' : 'L';
    return `${cmd}${x.toFixed(2)},${y.toFixed(2)}`;
  });
  if (closed) {
    segments.push('Z');
  }
  return segments.join(' ');
}

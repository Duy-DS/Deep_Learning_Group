import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
} from 'react';
import {
  ArrowClockwise,
  CalendarBlank,
  CaretLeft,
  CaretRight,
  Compass,
  Crosshair,
  Info,
  MapPin,
  Pause,
  Play,
  ShieldWarning,
  SpinnerGap,
  WarningCircle,
  Wind,
} from '@phosphor-icons/react';
import { ObservatoryApiError, observatoryApi } from '../api/client';
import {
  BEIJING_BASEMAP,
  getBasemapViewport,
  projectLatLon,
  projectPolylineToSvgPath,
} from '../data/beijingBasemap';
import {
  classifyPm25SeverityBand,
  getPm25SeverityMeta,
  PM25_SEVERITY_BANDS,
  type CapabilitiesSchema,
  type EpisodeFramesResponse,
  type MapFrameResponse,
  type MapStationPoint,
  type SmogEpisodesResponse,
  type SmogEpisodeSummary,
  type StationInfoResponse,
} from '../types/observatory';
import {
  formatShanghaiDisplay,
  formatShanghaiShort,
  parseShanghaiInputToIso,
  parseShanghaiIsoToUtcMs,
  type OriginValidationResult,
} from '../utils/shanghaiTime';

const PARTICLE_COUNT = 180;
const MAP_PADDING = 28;
const LAT_GRID_LINES = [39.8, 40.0, 40.2, 40.4] as const;
const LON_GRID_LINES = [116.2, 116.4, 116.6] as const;

type ReplaySpeed = 0.5 | 1 | 2;
type LabelAnchor = 'start' | 'middle' | 'end';

interface LabelOffsetConfig {
  dx: number;
  dy: number;
  anchor: LabelAnchor;
}

const STATION_LABEL_OFFSETS: Record<string, LabelOffsetConfig> = {
  Dingling: { dx: 0, dy: -16, anchor: 'middle' },
  Huairou: { dx: 0, dy: -16, anchor: 'middle' },
  Changping: { dx: 0, dy: 17, anchor: 'middle' },
  Shunyi: { dx: 0, dy: 17, anchor: 'middle' },
  Wanliu: { dx: -11, dy: -11, anchor: 'end' },
  Aotizhongxin: { dx: 4, dy: -16, anchor: 'middle' },
  Gucheng: { dx: 0, dy: 17, anchor: 'middle' },
  Guanyuan: { dx: -10, dy: -12, anchor: 'end' },
  Dongsi: { dx: 12, dy: 11, anchor: 'start' },
  Nongzhanguan: { dx: 12, dy: -12, anchor: 'start' },
  Wanshouxigong: { dx: -11, dy: 14, anchor: 'end' },
  Tiantan: { dx: 12, dy: 14, anchor: 'start' },
};

function getStationLabelPlacement(stationId: string): {
  labelCenterXOffset: number;
  labelCenterYOffset: number;
  boxWidth: number;
} {
  const cfg = STATION_LABEL_OFFSETS[stationId] ?? {
    dx: 0,
    dy: 16,
    anchor: 'middle' as const,
  };
  const boxWidth = Math.max(48, Math.round(stationId.length * 5.6 + 12));
  const labelCenterXOffset =
    cfg.anchor === 'middle'
      ? cfg.dx
      : cfg.anchor === 'start'
        ? cfg.dx + boxWidth / 2
        : cfg.dx - boxWidth / 2;
  return {
    labelCenterXOffset,
    labelCenterYOffset: cfg.dy,
    boxWidth,
  };
}

interface WindVectorPoint {
  stationId: string;
  x: number;
  y: number;
  u: number;
  v: number;
  wspm: number;
  flowDeg: number | null;
}

interface WindParticle {
  x: number;
  y: number;
  age: number;
  maxAge: number;
}

export interface BeijingAtmosphereMapProps {
  stations: StationInfoResponse[];
  selectedStationId: string;
  onSelectStation: (stationId: string) => void;
  capabilities: CapabilitiesSchema | undefined;
  isBootLoading?: boolean;
  missingAssets: string[];
  onApplyTimestampAsOrigin?: (timestampIso: string) => void;
  validateTimestampAsOrigin?: (timestampIso: string) => OriginValidationResult;
  onEpisodesReady?: (episodes: SmogEpisodeSummary[]) => void;
  onActiveFrameChange?: (frame: MapFrameResponse | null) => void;
}

function getPrefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function sampleWindIdw(
  x: number,
  y: number,
  windPoints: readonly WindVectorPoint[],
): { u: number; v: number } | null {
  if (windPoints.length === 0) return null;
  let sumW = 0;
  let sumU = 0;
  let sumV = 0;
  const softeningPx2 = 28;

  for (let i = 0; i < windPoints.length; i += 1) {
    const pt = windPoints[i];
    const dx = x - pt.x;
    const dy = y - pt.y;
    const d2 = dx * dx + dy * dy;
    if (d2 < 1) {
      return { u: pt.u, v: pt.v };
    }
    const weight = 1 / (d2 + softeningPx2);
    sumW += weight;
    sumU += weight * pt.u;
    sumV += weight * pt.v;
  }

  if (sumW <= 0) return null;
  return { u: sumU / sumW, v: sumV / sumW };
}

function formatOffsetFromPeak(frameIso: string, peakIso: string | undefined): string {
  if (!peakIso) return '';
  const frameMs = parseShanghaiIsoToUtcMs(frameIso);
  const peakMs = parseShanghaiIsoToUtcMs(peakIso);
  if (frameMs === null || peakMs === null) return '';
  const diffHours = Math.round((frameMs - peakMs) / 3_600_000);
  if (diffHours === 0) return 'Đỉnh t_peak';
  return diffHours > 0 ? `t_peak + ${diffHours}h` : `t_peak - ${Math.abs(diffHours)}h`;
}

function getObservationStatusMeta(isObserved: boolean | null | undefined): {
  label: string;
  badgeClass: string;
} {
  if (isObserved === true) {
    return {
      label: 'Quan trắc',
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
    label: 'Không rõ mask',
    badgeClass: 'border-slate-600/60 bg-slate-800/70 text-slate-300',
  };
}

export function BeijingAtmosphereMap({
  stations,
  selectedStationId,
  onSelectStation,
  capabilities,
  isBootLoading = false,
  missingAssets,
  onApplyTimestampAsOrigin,
  validateTimestampAsOrigin,
  onEpisodesReady,
  onActiveFrameChange,
}: BeijingAtmosphereMapProps) {
  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const episodeCacheRef = useRef<Map<string, EpisodeFramesResponse>>(new Map());

  const [mapSize, setMapSize] = useState<{ width: number; height: number }>({
    width: 680,
    height: 460,
  });

  // Trạng thái giảm chuyển động & tạm dừng gió
  const [prefersReducedMotion, setPrefersReducedMotion] = useState<boolean>(() =>
    getPrefersReducedMotion(),
  );
  const [isWindPaused, setIsWindPaused] = useState<boolean>(() =>
    getPrefersReducedMotion(),
  );

  // Dữ liệu replay đợt ô nhiễm
  const [episodesResp, setEpisodesResp] = useState<SmogEpisodesResponse | null>(null);
  const [episodesLoading, setEpisodesLoading] = useState<boolean>(false);
  const [episodesError, setEpisodesError] = useState<ObservatoryApiError | null>(null);
  const [episodesRetryNonce, setEpisodesRetryNonce] = useState<number>(0);

  const [selectedEpisodeId, setSelectedEpisodeId] = useState<string>('');
  const [episodeFramesData, setEpisodeFramesData] = useState<EpisodeFramesResponse | null>(null);
  const [framesLoading, setFramesLoading] = useState<boolean>(false);
  const [framesError, setFramesError] = useState<ObservatoryApiError | null>(null);

  const [frameIndex, setFrameIndex] = useState<number>(48);
  const [isReplayPlaying, setIsReplayPlaying] = useState<boolean>(false);
  const [replaySpeed, setReplaySpeed] = useState<ReplaySpeed>(1);

  // Fallback tra cứu khung giờ thủ công khi actual_episode_count === 0
  const [manualTimestampInput, setManualTimestampInput] = useState<string>('2017-01-28 02:00');
  const [manualFrame, setManualFrame] = useState<MapFrameResponse | null>(null);
  const [manualFrameLoading, setManualFrameLoading] = useState<boolean>(false);
  const [manualFrameError, setManualFrameError] = useState<string | null>(null);

  // Hover tooltip
  const [hoveredStationId, setHoveredStationId] = useState<string | null>(null);

  const canMapReplay = capabilities?.map_replay === true;

  // Đo kích thước khung bản đồ bằng ResizeObserver để SVG & Canvas khớp pixel 1:1
  useEffect(() => {
    const el = mapContainerRef.current;
    if (!el) return;

    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      const w = Math.max(280, Math.round(rect.width));
      const h = Math.max(320, Math.round(rect.height));
      setMapSize((prev) => (prev.width === w && prev.height === h ? prev : { width: w, height: h }));
    };

    updateSize();
    const observer = new ResizeObserver(() => updateSize());
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Lắng nghe prefers-reduced-motion của hệ điều hành
  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return;
    }
    const mediaQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
    const handleChange = (event: MediaQueryListEvent) => {
      setPrefersReducedMotion(event.matches);
      if (event.matches) {
        setIsWindPaused(true);
      }
    };
    mediaQuery.addEventListener('change', handleChange);
    return () => mediaQuery.removeEventListener('change', handleChange);
  }, []);

  const onEpisodesReadyRef = useRef(onEpisodesReady);
  onEpisodesReadyRef.current = onEpisodesReady;
  const onActiveFrameChangeRef = useRef(onActiveFrameChange);
  onActiveFrameChangeRef.current = onActiveFrameChange;

  // Tải danh sách đợt ô nhiễm khi capabilities.map_replay === true
  useEffect(() => {
    if (!canMapReplay) {
      setEpisodesResp(null);
      setEpisodeFramesData(null);
      setManualFrame(null);
      setIsReplayPlaying(false);
      return;
    }

    const controller = new AbortController();
    let cancelled = false;

    async function loadEpisodes() {
      setEpisodesLoading(true);
      setEpisodesError(null);
      try {
        const resp = await observatoryApi.getEpisodes(controller.signal);
        if (cancelled) return;
        setEpisodesResp(resp);
        onEpisodesReadyRef.current?.(resp.episodes);

        if (resp.actual_episode_count > 0 && resp.episodes.length > 0) {
          setSelectedEpisodeId((prev) =>
            prev && resp.episodes.some((ep) => ep.episode_id === prev)
              ? prev
              : resp.episodes[0].episode_id,
          );
        } else {
          setSelectedEpisodeId('');
        }
      } catch (err) {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        onEpisodesReadyRef.current?.([]);
        if (err instanceof ObservatoryApiError) {
          setEpisodesError(err);
        } else {
          setEpisodesError(
            new ObservatoryApiError({
              status: 0,
              errorCode: 'EPISODES_LOAD_ERROR',
              userMessage:
                err instanceof Error
                  ? err.message
                  : 'Không thể tải danh sách các đợt ô nhiễm Smog Spike.',
            }),
          );
        }
      } finally {
        if (!cancelled) {
          setEpisodesLoading(false);
        }
      }
    }

    void loadEpisodes();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [canMapReplay, episodesRetryNonce]);

  // Tải 73 khung hình cho episode đang chọn (có cache cục bộ)
  useEffect(() => {
    if (!canMapReplay || !selectedEpisodeId) {
      setEpisodeFramesData(null);
      return;
    }

    const cached = episodeCacheRef.current.get(selectedEpisodeId);
    if (cached) {
      setEpisodeFramesData(cached);
      setFramesError(null);
      setFramesLoading(false);
      const peakIdx = cached.frames.findIndex(
        (f) => f.timestamp_iso === cached.episode.peak_iso,
      );
      setFrameIndex(peakIdx >= 0 ? peakIdx : Math.min(48, Math.max(0, cached.frames.length - 1)));
      setIsReplayPlaying(false);
      return;
    }

    const controller = new AbortController();
    let cancelled = false;

    async function loadEpisodeFrames() {
      setFramesLoading(true);
      setFramesError(null);
      setIsReplayPlaying(false);
      try {
        const data = await observatoryApi.getEpisodeFrames(selectedEpisodeId, controller.signal);
        if (cancelled) return;
        episodeCacheRef.current.set(selectedEpisodeId, data);
        setEpisodeFramesData(data);
        const peakIdx = data.frames.findIndex(
          (f) => f.timestamp_iso === data.episode.peak_iso,
        );
        setFrameIndex(peakIdx >= 0 ? peakIdx : Math.min(48, Math.max(0, data.frames.length - 1)));
      } catch (err) {
        if (cancelled) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (err instanceof ObservatoryApiError) {
          setFramesError(err);
        } else {
          setFramesError(
            new ObservatoryApiError({
              status: 0,
              errorCode: 'EPISODE_FRAMES_ERROR',
              userMessage:
                err instanceof Error
                  ? err.message
                  : 'Không thể tải chuỗi 73 khung giờ của đợt ô nhiễm.',
            }),
          );
        }
      } finally {
        if (!cancelled) {
          setFramesLoading(false);
        }
      }
    }

    void loadEpisodeFrames();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [canMapReplay, selectedEpisodeId]);

  const activeFrame: MapFrameResponse | null = useMemo(() => {
    if (!canMapReplay) return null;
    if (episodesResp && episodesResp.actual_episode_count > 0 && episodeFramesData) {
      const clampedIdx = Math.max(0, Math.min(frameIndex, episodeFramesData.frames.length - 1));
      return episodeFramesData.frames[clampedIdx] ?? null;
    }
    if (episodesResp && episodesResp.actual_episode_count === 0) {
      return manualFrame;
    }
    return null;
  }, [canMapReplay, episodesResp, episodeFramesData, frameIndex, manualFrame]);

  useEffect(() => {
    onActiveFrameChangeRef.current?.(activeFrame);
  }, [activeFrame]);

  // Vòng lặp tự động phát replay 73 khung hình (tạm dừng nếu tab ẩn)
  useEffect(() => {
    if (!isReplayPlaying || !episodeFramesData || episodeFramesData.frames.length <= 1) {
      return;
    }
    const intervalMs = Math.round(900 / replaySpeed);
    const total = episodeFramesData.frames.length;

    const timer = window.setInterval(() => {
      if (document.hidden) return;
      setFrameIndex((prev) => (prev + 1 < total ? prev + 1 : prev));
    }, intervalMs);

    return () => window.clearInterval(timer);
  }, [isReplayPlaying, replaySpeed, episodeFramesData]);

  // Tự động dừng replay khi chạm khung hình cuối cùng (tách khỏi hàm updater để giữ thuần khiết)
  useEffect(() => {
    const total = episodeFramesData?.frames.length ?? 0;
    if (isReplayPlaying && total > 1 && frameIndex >= total - 1) {
      setIsReplayPlaying(false);
    }
  }, [isReplayPlaying, frameIndex, episodeFramesData]);

  // Tải khung giờ thủ công khi actual_episode_count === 0
  const handleLoadManualFrame = useCallback(async () => {
    const parsedIso = parseShanghaiInputToIso(manualTimestampInput);
    if (!parsedIso) {
      setManualFrameError('Định dạng thời gian không hợp lệ. Ví dụ: 2017-01-28 02:00');
      return;
    }
    setManualFrameLoading(true);
    setManualFrameError(null);
    try {
      const frame = await observatoryApi.getMapFrame(parsedIso);
      setManualFrame(frame);
    } catch (err) {
      if (err instanceof ObservatoryApiError) {
        setManualFrameError(err.userMessage);
      } else {
        setManualFrameError(
          err instanceof Error ? err.message : 'Không thể tải khung giờ bản đồ.',
        );
      }
    } finally {
      setManualFrameLoading(false);
    }
  }, [manualTimestampInput]);

  // Khung chiếu bản đồ và các lớp nền SVG
  const viewport = useMemo(
    () => getBasemapViewport(mapSize.width, mapSize.height, MAP_PADDING),
    [mapSize.width, mapSize.height],
  );

  const svgBasemapGeometry = useMemo(() => {
    const { width, height } = mapSize;
    const mountains = BEIJING_BASEMAP.mountainContours.map((c) => {
      const midPt = c.points[Math.floor(c.points.length / 2)];
      const midProj = projectLatLon(midPt.lat, midPt.lon, width, height, MAP_PADDING);
      return {
        ...c,
        d: projectPolylineToSvgPath(c.points, width, height, false, MAP_PADDING),
        labelPos: midProj,
      };
    });
    const rings = BEIJING_BASEMAP.ringRoads.map((r) => ({
      ...r,
      d: projectPolylineToSvgPath(r.points, width, height, r.closed, MAP_PADDING),
      northPos: projectLatLon(r.points[Math.floor(r.points.length / 4)].lat, r.points[Math.floor(r.points.length / 4)].lon, width, height, MAP_PADDING),
    }));
    const waterways = BEIJING_BASEMAP.waterwayAxes.map((w) => ({
      ...w,
      d: projectPolylineToSvgPath(w.points, width, height, false, MAP_PADDING),
    }));
    const urbanPos = projectLatLon(
      BEIJING_BASEMAP.urbanCenter.lat,
      BEIJING_BASEMAP.urbanCenter.lon,
      width,
      height,
      MAP_PADDING,
    );
    return { mountains, rings, waterways, urbanPos };
  }, [mapSize]);

  // Ghép danh mục 12 trạm với dữ liệu khung giờ activeFrame
  const mergedStations = useMemo(() => {
    const frameMap = new Map<string, MapStationPoint>();
    if (activeFrame) {
      for (const pt of activeFrame.stations) {
        frameMap.set(pt.station_id, pt);
      }
    }

    const sourceList: Array<{
      meta: StationInfoResponse;
      point: MapStationPoint | null;
      x: number;
      y: number;
    }> = [];

    for (const meta of stations) {
      const pos = projectLatLon(meta.lat, meta.lon, mapSize.width, mapSize.height, MAP_PADDING);
      sourceList.push({
        meta,
        point: frameMap.get(meta.station_id) ?? null,
        x: pos.x,
        y: pos.y,
      });
    }
    return sourceList;
  }, [stations, activeFrame, mapSize.width, mapSize.height]);

  // Các trạm có vector gió (wind_u, wind_v) hữu hạn để nội suy IDW trên Canvas
  const windStations = useMemo<WindVectorPoint[]>(() => {
    const pts: WindVectorPoint[] = [];
    for (const item of mergedStations) {
      const p = item.point;
      if (
        p &&
        typeof p.wind_u === 'number' &&
        Number.isFinite(p.wind_u) &&
        typeof p.wind_v === 'number' &&
        Number.isFinite(p.wind_v)
      ) {
        pts.push({
          stationId: item.meta.station_id,
          x: item.x,
          y: item.y,
          u: p.wind_u,
          v: p.wind_v,
          wspm: typeof p.wspm_ms === 'number' && Number.isFinite(p.wspm_ms) ? p.wspm_ms : Math.hypot(p.wind_u, p.wind_v),
          flowDeg: p.wd_flow_deg ?? null,
        });
      }
    }
    return pts;
  }, [mergedStations]);

  const windStationsRef = useRef<WindVectorPoint[]>(windStations);
  useEffect(() => {
    windStationsRef.current = windStations;
  }, [windStations]);

  const hasWindStations = windStations.length > 0;

  // Vòng lặp Canvas hạt gió (~180 hạt nội suy IDW trên (u, v) Cartesian)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height } = mapSize;
    if (width < 40 || height < 40) return;

    const dpr = typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    if (isWindPaused || !hasWindStations) {
      return;
    }

    const particles: WindParticle[] = [];
    const spawnParticle = (randomizeAge: boolean): WindParticle => {
      const maxAge = 48 + Math.random() * 52;
      return {
        x: viewport.offsetX + Math.random() * viewport.drawWidth,
        y: viewport.offsetY + Math.random() * viewport.drawHeight,
        age: randomizeAge ? Math.random() * maxAge : 0,
        maxAge,
      };
    };

    for (let i = 0; i < PARTICLE_COUNT; i += 1) {
      particles.push(spawnParticle(true));
    }

    let rafId: number | null = null;
    let lastTimestamp = performance.now();
    let cancelled = false;
    const speedPxPerMs = Math.max(12, Math.min(26, viewport.drawWidth / 26));

    const tick = (now: number) => {
      if (cancelled || document.hidden) {
        rafId = null;
        return;
      }

      const dtSec = Math.min((now - lastTimestamp) / 1000, 0.05);
      lastTimestamp = now;

      // Làm mờ vệt gió cũ mà không che SVG nền bên dưới
      ctx.save();
      ctx.globalCompositeOperation = 'destination-out';
      ctx.fillStyle = 'rgba(0, 0, 0, 0.14)';
      ctx.fillRect(0, 0, width, height);
      ctx.restore();

      ctx.lineCap = 'round';
      const currentWindStations = windStationsRef.current;

      for (let i = 0; i < particles.length; i += 1) {
        const p = particles[i];
        p.age += 1;
        if (p.age >= p.maxAge) {
          particles[i] = spawnParticle(false);
          continue;
        }

        const vec = sampleWindIdw(p.x, p.y, currentWindStations);
        if (!vec) continue;

        const speed = Math.hypot(vec.u, vec.v);
        if (speed < 0.02) {
          particles[i] = spawnParticle(false);
          continue;
        }

        // Quy ước vật lý: +wind_u hướng Đông (+dx), +wind_v hướng Bắc (-dy trên Canvas)
        const nextX = p.x + vec.u * speedPxPerMs * dtSec;
        const nextY = p.y - vec.v * speedPxPerMs * dtSec;

        if (
          nextX < viewport.offsetX - 8 ||
          nextX > viewport.offsetX + viewport.drawWidth + 8 ||
          nextY < viewport.offsetY - 8 ||
          nextY > viewport.offsetY + viewport.drawHeight + 8
        ) {
          particles[i] = spawnParticle(false);
          continue;
        }

        const lifeProgress = p.age / p.maxAge;
        const envelope = Math.sin(Math.PI * lifeProgress);
        const speedAlpha = Math.min(0.88, 0.25 + speed * 0.11);
        const alpha = Math.max(0.06, envelope * speedAlpha);

        ctx.strokeStyle = speed >= 4.0
          ? `rgba(125, 211, 252, ${alpha.toFixed(3)})`
          : `rgba(56, 189, 248, ${alpha.toFixed(3)})`;
        ctx.lineWidth = speed >= 4.5 ? 1.8 : 1.35;

        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
        ctx.lineTo(nextX, nextY);
        ctx.stroke();

        p.x = nextX;
        p.y = nextY;
      }

      rafId = window.requestAnimationFrame(tick);
    };

    const startLoop = () => {
      if (cancelled || document.hidden || rafId !== null) return;
      lastTimestamp = performance.now();
      rafId = window.requestAnimationFrame(tick);
    };

    const handleVisibilityChange = () => {
      if (document.hidden) {
        if (rafId !== null) {
          window.cancelAnimationFrame(rafId);
          rafId = null;
        }
      } else {
        startLoop();
      }
    };

    document.addEventListener('visibilitychange', handleVisibilityChange);
    startLoop();

    return () => {
      cancelled = true;
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
      }
    };
  }, [isWindPaused, hasWindStations, mapSize, viewport]);

  // Thống kê xác minh tọa độ trạm
  const verificationSummary = useMemo(() => {
    const total = stations.length;
    if (total === 0) return 'Chưa có danh mục trạm.';
    const unverified = stations.filter(
      (s) => s.verification_status === 'unverified_approximate',
    ).length;
    const verified = total - unverified;
    const firstSource = stations[0]?.source_name ?? 'stations_wgs84.json';
    if (unverified === total) {
      return `${unverified}/${total} trạm đang dùng tọa độ tham khảo gần đúng (unverified_approximate) · Nguồn: ${firstSource}`;
    }
    if (unverified === 0) {
      return `${verified}/${total} trạm đã xác minh tọa độ sơ cấp (verified) · Nguồn: ${firstSource}`;
    }
    return `${verified}/${total} trạm đã xác minh (verified), ${unverified}/${total} trạm tọa độ tham khảo (unverified_approximate) · Nguồn: ${firstSource}`;
  }, [stations]);

  const hoveredItem = useMemo(
    () => mergedStations.find((item) => item.meta.station_id === hoveredStationId) ?? null,
    [mergedStations, hoveredStationId],
  );

  const selectedStationItem = useMemo(
    () => mergedStations.find((item) => item.meta.station_id === selectedStationId) ?? null,
    [mergedStations, selectedStationId],
  );

  const handleMarkerKeyDown = (e: KeyboardEvent<SVGGElement>, stationId: string) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      onSelectStation(stationId);
    }
  };

  // Kiểm tra điều kiện hợp lệ khi đồng bộ khung giờ replay làm t₀
  const originSyncValidation = useMemo(() => {
    if (!activeFrame || !validateTimestampAsOrigin) return null;
    return validateTimestampAsOrigin(activeFrame.timestamp_iso);
  }, [activeFrame, validateTimestampAsOrigin]);

  const regionalMissing =
    activeFrame !== null &&
    (activeFrame.regional_mean_pm25 === null || activeFrame.observed_station_count === 0);

  const regionalSeverityMeta = useMemo(() => {
    if (!activeFrame || activeFrame.regional_mean_pm25 === null) return null;
    return (
      getPm25SeverityMeta(activeFrame.regional_severity_band) ??
      getPm25SeverityMeta(classifyPm25SeverityBand(activeFrame.regional_mean_pm25))
    );
  }, [activeFrame]);

  const currentEpisode = episodeFramesData?.episode ?? null;
  const totalFrames = episodeFramesData?.frames.length ?? 0;
  const scaleBarKm = 10;
  const scaleBarPx = Math.max(24, Math.round(viewport.pixelsPerKm * scaleBarKm));

  return (
    <section className="obs-panel flex min-w-0 flex-col overflow-hidden rounded-2xl">
      {/* Header HUD của Bản đồ Khí quyển */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 px-4 py-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <MapPin size={18} weight="duotone" className="shrink-0 text-sky-400" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-[#F1F5F9] sm:text-base">
              Bản đồ Khí quyển 12 Trạm PRSA & Trường gió Bắc Kinh
            </h2>
            <span className="rounded border border-slate-700 bg-[#070B14] px-1.5 py-0.5 font-mono-tabular text-[10px] text-[#94A3B8]">
              EPSG:4326 · cos(40.05°)
            </span>
          </div>
          <p className="mt-0.5 text-xs text-[#94A3B8]">
            Nội suy IDW vector gió Descartes (u, v) · Nhấp trực tiếp lên trạm để chọn mục tiêu dự báo
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Nút Tạm dừng / Phát trường hạt gió */}
          <button
            type="button"
            onClick={() => setIsWindPaused((prev) => !prev)}
            disabled={!canMapReplay || windStations.length === 0}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
              isWindPaused
                ? 'border-amber-500/40 bg-amber-500/15 text-amber-200 hover:bg-amber-500/20'
                : 'border-sky-400/40 bg-sky-500/15 text-sky-200 hover:bg-sky-500/25'
            } disabled:cursor-not-allowed disabled:opacity-45`}
            title={
              prefersReducedMotion
                ? 'Đã tự động tạm dừng theo tùy chọn prefers-reduced-motion của hệ điều hành'
                : 'Bật hoặc tạm dừng hiệu ứng hạt gió Canvas'
            }
          >
            {isWindPaused ? (
              <Play size={14} weight="fill" aria-hidden="true" />
            ) : (
              <Pause size={14} weight="fill" aria-hidden="true" />
            )}
            <span>{isWindPaused ? 'Phát gió' : 'Tạm dừng gió'}</span>
          </button>

          {prefersReducedMotion && isWindPaused && (
            <span className="rounded-lg border border-slate-700 bg-[#070B14] px-2 py-1 text-[10px] text-[#94A3B8]">
              Tự tạm dừng (reduced-motion)
            </span>
          )}
        </div>
      </div>

      {/* Thanh trạng thái khí quyển vùng tại khung giờ đang xem (min-h-[86px] ổn định tuyệt đối chiều cao trước/sau nạp ep01) */}
      <div className="flex min-h-[86px] flex-wrap content-center items-center justify-between gap-2 border-b border-slate-800/70 bg-[#070B14]/70 px-4 py-2 text-xs sm:min-h-[64px] xl:min-h-[86px]">
        {isBootLoading && !capabilities ? (
          <div className="flex items-center gap-2 text-[#94A3B8]">
            <SpinnerGap size={14} className="animate-spin text-sky-400" aria-hidden="true" />
            <span>Đang kiểm tra năng lực bản đồ & telemetry từ máy chủ...</span>
          </div>
        ) : !canMapReplay ? (
          <div className="flex items-center gap-2 text-amber-200">
            <ShieldWarning size={15} weight="fill" className="shrink-0 text-amber-400" aria-hidden="true" />
            <span>
              Chế độ Cấp 0 / Thiếu telemetry: bản đồ tĩnh 12 trạm vẫn khả dụng để chọn trạm & kiểm tra tọa độ.
            </span>
          </div>
        ) : activeFrame ? (
          <>
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="inline-flex items-center gap-1.5 font-mono-tabular font-semibold text-[#F1F5F9]">
                <CalendarBlank size={14} className="text-sky-400" aria-hidden="true" />
                {formatShanghaiDisplay(activeFrame.timestamp_iso)}
              </span>

              <span className="text-slate-600">|</span>

              {regionalMissing ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-500/15 px-2.5 py-0.5 font-medium text-amber-200">
                  <WarningCircle size={13} weight="fill" aria-hidden="true" />
                  Thiếu quan trắc (0/12 trạm có PM2.5 thật)
                </span>
              ) : (
                <span className="inline-flex flex-wrap items-center gap-2">
                  <span className="text-[#94A3B8]">TB vùng:</span>
                  <span className="font-mono-tabular font-semibold text-[#F1F5F9]">
                    {activeFrame.regional_mean_pm25?.toFixed(1)} µg/m³
                  </span>
                  {regionalSeverityMeta && (
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${regionalSeverityMeta.badgeClass}`}
                    >
                      {regionalSeverityMeta.shortLabelVi}
                    </span>
                  )}
                  <span className="font-mono-tabular text-[11px] text-[#94A3B8]">
                    ({activeFrame.observed_station_count}/12 trạm quan trắc)
                  </span>
                </span>
              )}
            </div>

            <div className="flex items-center gap-2 font-mono-tabular text-[11px] text-[#94A3B8]">
              <Wind size={14} className="text-sky-400" aria-hidden="true" />
              {activeFrame.mean_wind_speed_ms !== null &&
              activeFrame.mean_wind_flow_deg !== null ? (
                <span>
                  Gió TB: {activeFrame.mean_wind_speed_ms.toFixed(1)} m/s · dòng{' '}
                  {activeFrame.mean_wind_flow_deg.toFixed(0)}°
                </span>
              ) : (
                <span>Thiếu vector gió quan trắc</span>
              )}
            </div>
          </>
        ) : (
          <div className="flex items-center gap-2 text-[#94A3B8]">
            {(episodesLoading || framesLoading || manualFrameLoading) ? (
              <>
                <SpinnerGap size={14} className="animate-spin text-sky-400" aria-hidden="true" />
                <span>Đang nạp khung dữ liệu khí quyển 12 trạm...</span>
              </>
            ) : (
              <span>Chưa có khung giờ đang hiển thị.</span>
            )}
          </div>
        )}
      </div>

      {/* Vùng bản đồ SVG + Canvas trường hạt gió */}
      <div
        ref={mapContainerRef}
        className="relative h-[430px] w-full overflow-hidden bg-[#070B14] sm:h-[470px] lg:h-[510px]"
      >
        {/* Lớp SVG nền sơ đồ địa hình, lưới kinh vĩ độ, vành đai & 12 trạm */}
        <svg
          width={mapSize.width}
          height={mapSize.height}
          viewBox={`0 0 ${mapSize.width} ${mapSize.height}`}
          className="absolute inset-0 block h-full w-full select-none"
          role="img"
          aria-label="Bản đồ phân bố 12 trạm quan trắc PM2.5 tại lòng chảo Bắc Kinh"
        >
          <defs>
            <radialGradient id="obsBasinGlow" cx="50%" cy="56%" r="55%">
              <stop offset="0%" stopColor="#162238" stopOpacity="0.85" />
              <stop offset="65%" stopColor="#0B1322" stopOpacity="0.6" />
              <stop offset="100%" stopColor="#070B14" stopOpacity="0.95" />
            </radialGradient>
          </defs>

          <rect x={0} y={0} width={mapSize.width} height={mapSize.height} fill="url(#obsBasinGlow)" />

          {/* Khung ranh giới vùng chiếu WGS84 */}
          <rect
            x={viewport.offsetX}
            y={viewport.offsetY}
            width={viewport.drawWidth}
            height={viewport.drawHeight}
            fill="none"
            stroke="rgba(148, 163, 184, 0.14)"
            strokeWidth={1}
            rx={6}
          />

          {/* Lưới kinh vĩ độ */}
          {LAT_GRID_LINES.map((lat) => {
            const pLeft = projectLatLon(
              lat,
              BEIJING_BASEMAP.bounds.lonMin,
              mapSize.width,
              mapSize.height,
              MAP_PADDING,
            );
            const pRight = projectLatLon(
              lat,
              BEIJING_BASEMAP.bounds.lonMax,
              mapSize.width,
              mapSize.height,
              MAP_PADDING,
            );
            return (
              <g key={`lat-${lat}`}>
                <line
                  x1={pLeft.x}
                  y1={pLeft.y}
                  x2={pRight.x}
                  y2={pRight.y}
                  stroke="rgba(148, 163, 184, 0.08)"
                  strokeDasharray="3 4"
                />
                <text
                  x={pLeft.x + 4}
                  y={pLeft.y - 4}
                  fill="rgba(148, 163, 184, 0.48)"
                  fontSize={10}
                  className="font-mono-tabular"
                >
                  {lat.toFixed(1)}°N
                </text>
              </g>
            );
          })}

          {LON_GRID_LINES.map((lon) => {
            const pTop = projectLatLon(
              BEIJING_BASEMAP.bounds.latMax,
              lon,
              mapSize.width,
              mapSize.height,
              MAP_PADDING,
            );
            const pBottom = projectLatLon(
              BEIJING_BASEMAP.bounds.latMin,
              lon,
              mapSize.width,
              mapSize.height,
              MAP_PADDING,
            );
            return (
              <g key={`lon-${lon}`}>
                <line
                  x1={pTop.x}
                  y1={pTop.y}
                  x2={pBottom.x}
                  y2={pBottom.y}
                  stroke="rgba(148, 163, 184, 0.08)"
                  strokeDasharray="3 4"
                />
                <text
                  x={pBottom.x + 4}
                  y={pBottom.y - 5}
                  fill="rgba(148, 163, 184, 0.48)"
                  fontSize={10}
                  className="font-mono-tabular"
                >
                  {lon.toFixed(1)}°E
                </text>
              </g>
            );
          })}

          {/* Trục sông sơ đồ */}
          {svgBasemapGeometry.waterways.map((river) => (
            <path
              key={river.id}
              d={river.d}
              fill="none"
              stroke="rgba(56, 189, 248, 0.16)"
              strokeWidth={1.6}
              strokeDasharray="6 4"
            />
          ))}

          {/* Đường đồng mức địa hình sơ đồ Yên Sơn / Tây Sơn */}
          {svgBasemapGeometry.mountains.map((contour) => (
            <g key={contour.id}>
              <path
                d={contour.d}
                fill="none"
                stroke="rgba(148, 163, 184, 0.25)"
                strokeWidth={1.4}
                strokeDasharray="5 3"
              />
              {contour.id === 'yanshan-high-ridge' && (
                <text
                  x={contour.labelPos.x}
                  y={contour.labelPos.y - 6}
                  textAnchor="middle"
                  fill="rgba(148, 163, 184, 0.55)"
                  fontSize={10}
                >
                  Dãy Yên Sơn (sơ đồ)
                </text>
              )}
              {contour.id === 'xishan-high-ridge' && (
                <text
                  x={contour.labelPos.x + 8}
                  y={contour.labelPos.y}
                  fill="rgba(148, 163, 184, 0.55)"
                  fontSize={10}
                >
                  Tây Sơn (sơ đồ)
                </text>
              )}
            </g>
          ))}

          {/* Các đường vành đai đô thị sơ đồ */}
          {svgBasemapGeometry.rings.map((ring, idx) => (
            <g key={ring.id}>
              <path
                d={ring.d}
                fill="none"
                stroke={
                  idx >= 3
                    ? 'rgba(148, 163, 184, 0.14)'
                    : 'rgba(148, 163, 184, 0.21)'
                }
                strokeWidth={idx === 4 ? 1.25 : 0.9}
              />
              {(idx === 1 || idx === 4) && (
                <text
                  x={ring.northPos.x}
                  y={ring.northPos.y - 4}
                  textAnchor="middle"
                  fill="rgba(100, 116, 139, 0.72)"
                  fontSize={9}
                  className="font-mono-tabular"
                >
                  {idx === 1 ? 'VĐ3' : 'VĐ6 (sơ đồ)'}
                </text>
              )}
            </g>
          ))}

          {/* Tâm nội đô Thiên An Môn */}
          <g>
            <circle
              cx={svgBasemapGeometry.urbanPos.x}
              cy={svgBasemapGeometry.urbanPos.y}
              r={2.5}
              fill="rgba(148, 163, 184, 0.5)"
            />
            <text
              x={svgBasemapGeometry.urbanPos.x + 6}
              y={svgBasemapGeometry.urbanPos.y + 3}
              fill="rgba(148, 163, 184, 0.55)"
              fontSize={9}
            >
              Nội đô
            </text>
          </g>

          {/* Thanh tỷ lệ vật lý km (nhờ hệ số hiệu chỉnh cos(40.05°)) */}
          <g
            transform={`translate(${viewport.offsetX + 12}, ${viewport.offsetY + viewport.drawHeight - 16})`}
          >
            <line
              x1={0}
              y1={0}
              x2={scaleBarPx}
              y2={0}
              stroke="#94A3B8"
              strokeWidth={1.5}
            />
            <line x1={0} y1={-4} x2={0} y2={4} stroke="#94A3B8" strokeWidth={1.5} />
            <line
              x1={scaleBarPx}
              y1={-4}
              x2={scaleBarPx}
              y2={4}
              stroke="#94A3B8"
              strokeWidth={1.5}
            />
            <text
              x={scaleBarPx / 2}
              y={-6}
              textAnchor="middle"
              fill="#94A3B8"
              fontSize={10}
              className="font-mono-tabular"
            >
              {scaleBarKm} km
            </text>
          </g>

          {/* Kim chỉ hướng Bắc */}
          <g
            transform={`translate(${viewport.offsetX + viewport.drawWidth - 22}, ${viewport.offsetY + 22})`}
          >
            <circle
              cx={0}
              cy={0}
              r={13}
              fill="rgba(14, 22, 38, 0.85)"
              stroke="rgba(148, 163, 184, 0.25)"
            />
            <path d="M0,-8 L3.5,3 L0,0.5 L-3.5,3 Z" fill="#38BDF8" />
            <text
              x={0}
              y={10}
              textAnchor="middle"
              fill="#94A3B8"
              fontSize={7.5}
              fontWeight="600"
            >
              N
            </text>
          </g>
        </svg>

        {/* Lớp Canvas trường hạt gió (~180 hạt nội suy IDW) */}
        <canvas
          ref={canvasRef}
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 h-full w-full"
        />

        {/* Lớp SVG tương tác: Vector gió tĩnh (khi tạm dừng) + 12 điểm trạm phát sáng */}
        <svg
          width={mapSize.width}
          height={mapSize.height}
          viewBox={`0 0 ${mapSize.width} ${mapSize.height}`}
          className="absolute inset-0 block h-full w-full select-none"
        >
          {/* Hiển thị vector mũi tên dòng chảy gió tĩnh tại mỗi trạm khi hiệu ứng hạt gió tạm dừng */}
          {isWindPaused &&
            windStations.map((ws) => {
              const speed = Math.hypot(ws.u, ws.v);
              if (speed < 0.05) return null;
              const ux = ws.u / speed;
              const uy = -ws.v / speed; // -v do trục y SVG/Canvas hướng xuống
              const len = Math.min(34, Math.max(14, 12 + speed * 4.2));
              const endX = ws.x + ux * len;
              const endY = ws.y + uy * len;
              const angle = Math.atan2(uy, ux);
              const headLen = 6;
              const h1x = endX - headLen * Math.cos(angle - Math.PI / 6);
              const h1y = endY - headLen * Math.sin(angle - Math.PI / 6);
              const h2x = endX - headLen * Math.cos(angle + Math.PI / 6);
              const h2y = endY - headLen * Math.sin(angle + Math.PI / 6);
              return (
                <g key={`wind-vec-${ws.stationId}`} className="pointer-events-none">
                  <line
                    x1={ws.x}
                    y1={ws.y}
                    x2={endX}
                    y2={endY}
                    stroke="#38BDF8"
                    strokeOpacity={0.72}
                    strokeWidth={1.6}
                  />
                  <polygon
                    points={`${endX},${endY} ${h1x},${h1y} ${h2x},${h2y}`}
                    fill="#7DD3FC"
                    fillOpacity={0.85}
                  />
                </g>
              );
            })}

          {/* 12 Marker Trạm PRSA */}
          {mergedStations.map(({ meta, point, x, y }) => {
            const isSelected = meta.station_id === selectedStationId;
            const isHovered = meta.station_id === hoveredStationId;
            const pmVal = point?.pm25_ugm3 ?? null;
            const bandMeta =
              pmVal !== null
                ? getPm25SeverityMeta(point?.pm25_severity_band) ??
                  getPm25SeverityMeta(classifyPm25SeverityBand(pmVal))
                : null;
            const markerColor = bandMeta ? bandMeta.color : '#64748B';
            const isObserved = point?.pm25_is_observed;
            const isImputed = isObserved === false;

            return (
              <g
                key={meta.station_id}
                role="button"
                tabIndex={0}
                aria-label={`Chọn trạm ${meta.station_id} (${meta.zone})`}
                aria-pressed={isSelected}
                onClick={() => onSelectStation(meta.station_id)}
                onKeyDown={(e) => handleMarkerKeyDown(e, meta.station_id)}
                onMouseEnter={() => setHoveredStationId(meta.station_id)}
                onMouseLeave={() =>
                  setHoveredStationId((curr) => (curr === meta.station_id ? null : curr))
                }
                onFocus={() => setHoveredStationId(meta.station_id)}
                onBlur={() =>
                  setHoveredStationId((curr) => (curr === meta.station_id ? null : curr))
                }
                className="cursor-pointer outline-none"
              >
                {/* Vùng chạm vô hình rộng rãi */}
                <circle cx={x} cy={y} r={18} fill="transparent" />

                {/* Quầng sáng nồng độ PM2.5 */}
                <circle
                  cx={x}
                  cy={y}
                  r={isSelected ? 16 : isHovered ? 14 : 11}
                  fill={markerColor}
                  fillOpacity={pmVal !== null ? (isImputed ? 0.14 : 0.24) : 0.1}
                />

                {/* Vòng chọn trạm hiện hành */}
                {isSelected && (
                  <circle
                    cx={x}
                    cy={y}
                    r={12}
                    fill="none"
                    stroke="#F8FAFC"
                    strokeWidth={2}
                  />
                )}

                {/* Thân điểm trạm (nét đứt nếu điền khuyết, đặc nếu quan trắc thật) */}
                <circle
                  cx={x}
                  cy={y}
                  r={isSelected ? 7.5 : 6.2}
                  fill={markerColor}
                  fillOpacity={isImputed ? 0.38 : 0.95}
                  stroke={isSelected ? '#070B14' : markerColor}
                  strokeWidth={isImputed ? 1.8 : 1.5}
                  strokeDasharray={isImputed ? '2.5 2' : undefined}
                />

                {/* Nhãn tên trạm bố trí hướng thông minh tránh đè nhãn vùng nội đô */}
                {(() => {
                  const placement = getStationLabelPlacement(meta.station_id);
                  return (
                    <g
                      transform={`translate(${x + placement.labelCenterXOffset}, ${y + placement.labelCenterYOffset})`}
                    >
                      <rect
                        x={-placement.boxWidth / 2}
                        y={-7}
                        width={placement.boxWidth}
                        height={14}
                        rx={4}
                        fill={isSelected ? 'rgba(14, 22, 38, 0.95)' : 'rgba(7, 11, 20, 0.82)'}
                        stroke={
                          isSelected
                            ? 'rgba(56, 189, 248, 0.7)'
                            : 'rgba(148, 163, 184, 0.2)'
                        }
                        strokeWidth={0.8}
                      />
                      <text
                        x={0}
                        y={3}
                        textAnchor="middle"
                        fill={isSelected ? '#F8FAFC' : '#CBD5E1'}
                        fontSize={9.5}
                        fontWeight={isSelected ? '600' : '500'}
                      >
                        {meta.station_id}
                      </text>
                    </g>
                  );
                })()}
              </g>
            );
          })}
        </svg>

        {/* Chú giải thang phân mức PM2.5 nổi gọn góc dưới phải */}
        <div className="pointer-events-none absolute bottom-2.5 right-2.5 hidden rounded-xl border border-slate-800/90 bg-[#0E1626]/90 px-2.5 py-2 text-[10px] backdrop-blur-sm sm:block">
          <div className="mb-1 font-medium text-[#94A3B8]">PM2.5 theo giờ (µg/m³)</div>
          <div className="flex flex-wrap items-center gap-2">
            {PM25_SEVERITY_BANDS.map((band) => (
              <span key={band.band} className="inline-flex items-center gap-1 text-[#CBD5E1]">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: band.color }}
                />
                {band.rangeLabel}
              </span>
            ))}
          </div>
          <div className="mt-1 flex items-center gap-3 border-t border-slate-800/80 pt-1 text-[9.5px] text-[#94A3B8]">
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-sky-400" />
              Tròn đặc: Quan trắc
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full border border-dashed border-amber-300 bg-amber-300/25" />
              Vòng đứt: Điền khuyết
            </span>
          </div>
        </div>

        {/* Tooltip động khi rê chuột / focus vào trạm */}
        {hoveredItem && (() => {
          const { meta, point, x, y } = hoveredItem;
          const placeLeft = x > mapSize.width * 0.56;
          const placeBelow = y < mapSize.height * 0.4;
          const leftPx = placeLeft ? Math.max(8, x - 246) : Math.min(mapSize.width - 246, x + 16);
          const topPx = placeBelow ? Math.min(mapSize.height - 175, y + 14) : Math.max(8, y - 165);
          const obsMeta = getObservationStatusMeta(point?.pm25_is_observed);
          const pmBand =
            point?.pm25_ugm3 !== null && point?.pm25_ugm3 !== undefined
              ? getPm25SeverityMeta(point.pm25_severity_band) ??
                getPm25SeverityMeta(classifyPm25SeverityBand(point.pm25_ugm3))
              : null;

          return (
            <div
              role="tooltip"
              style={{ left: `${leftPx}px`, top: `${topPx}px` }}
              className="pointer-events-none absolute z-30 w-[238px] rounded-xl border border-slate-700/90 bg-[#0E1626]/95 p-3 text-xs shadow-2xl backdrop-blur-md"
            >
              <div className="flex items-start justify-between gap-2 border-b border-slate-800 pb-1.5">
                <div className="min-w-0">
                  <div className="truncate font-semibold text-[#F1F5F9]">
                    {meta.station_id}
                  </div>
                  <div className="truncate text-[10px] text-[#94A3B8]">{meta.zone}</div>
                </div>
                <span
                  className={`shrink-0 rounded-full border px-1.5 py-0.5 text-[9.5px] font-medium ${obsMeta.badgeClass}`}
                >
                  {obsMeta.label}
                </span>
              </div>

              <div className="mt-2 flex items-baseline justify-between">
                <span className="text-[11px] text-[#94A3B8]">PM2.5</span>
                <div className="flex items-center gap-1.5">
                  <span
                    className="font-mono-tabular text-sm font-bold"
                    style={{ color: pmBand?.color ?? '#94A3B8' }}
                  >
                    {point?.pm25_ugm3 !== null && point?.pm25_ugm3 !== undefined
                      ? `${point.pm25_ugm3.toFixed(1)} µg/m³`
                      : 'N/A'}
                  </span>
                </div>
              </div>

              <div className="mt-2 grid grid-cols-2 gap-x-2.5 gap-y-1 border-t border-slate-800/80 pt-1.5 font-mono-tabular text-[10.5px]">
                <div className="flex justify-between">
                  <span className="text-[#8A9AB2]">TEMP</span>
                  <span className="text-[#F1F5F9]">
                    {point?.temp_c !== null && point?.temp_c !== undefined
                      ? `${point.temp_c.toFixed(1)}°C`
                      : 'N/A'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#8A9AB2]">DEWP</span>
                  <span className="text-[#F1F5F9]">
                    {point?.dewp_c !== null && point?.dewp_c !== undefined
                      ? `${point.dewp_c.toFixed(1)}°C`
                      : 'N/A'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#8A9AB2]">PRES</span>
                  <span className="text-[#F1F5F9]">
                    {point?.pres_hpa !== null && point?.pres_hpa !== undefined
                      ? `${point.pres_hpa.toFixed(0)} hPa`
                      : 'N/A'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#8A9AB2]">WSPM</span>
                  <span className="text-[#F1F5F9]">
                    {point?.wspm_ms !== null && point?.wspm_ms !== undefined
                      ? `${point.wspm_ms.toFixed(1)} m/s`
                      : 'N/A'}
                  </span>
                </div>
                <div className="col-span-2 flex justify-between">
                  <span className="text-[#8A9AB2]">Hướng gió (wd)</span>
                  <span className="text-[#F1F5F9]">
                    {point?.wd
                      ? `${point.wd}${
                          point.wd_flow_deg !== null && point.wd_flow_deg !== undefined
                            ? ` (dòng ${point.wd_flow_deg.toFixed(0)}°)`
                            : ''
                        }`
                      : 'N/A'}
                  </span>
                </div>
              </div>

              <div className="mt-2 border-t border-slate-800/80 pt-1 text-[10px] text-sky-300">
                Nhấp để chọn trạm cho Studio dự báo
              </div>
            </div>
          );
        })()}
      </div>

      {/* Thẻ thông số trạm đang chọn (min-h-[38px] giữ ổn định chiều cao ngay từ lúc boot) */}
      <div className="flex min-h-[38px] flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 bg-[#0E1626]/90 px-4 py-2 text-xs">
        {selectedStationItem ? (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-sky-300">
                Trạm đang chọn: {selectedStationItem.meta.station_id}
              </span>
              <span className="text-[#94A3B8]">({selectedStationItem.meta.zone})</span>
              <span className="font-mono-tabular text-[11px] text-[#8A9AB2]">
                {selectedStationItem.meta.lat.toFixed(3)}°N, {selectedStationItem.meta.lon.toFixed(3)}°E
              </span>
            </div>
            {selectedStationItem.point && (
              <div className="flex flex-wrap items-center gap-3 font-mono-tabular text-[11px] text-[#CBD5E1]">
                <span>
                  PM2.5:{' '}
                  <strong className="text-[#F1F5F9]">
                    {selectedStationItem.point.pm25_ugm3 !== null
                      ? `${selectedStationItem.point.pm25_ugm3.toFixed(1)} µg/m³`
                      : 'N/A'}
                  </strong>
                </span>
                <span>
                  TEMP:{' '}
                  {selectedStationItem.point.temp_c !== null
                    ? `${selectedStationItem.point.temp_c.toFixed(1)}°C`
                    : 'N/A'}
                </span>
                <span>
                  WSPM:{' '}
                  {selectedStationItem.point.wspm_ms !== null
                    ? `${selectedStationItem.point.wspm_ms.toFixed(1)} m/s`
                    : 'N/A'}
                </span>
                <span>wd: {selectedStationItem.point.wd ?? 'N/A'}</span>
              </div>
            )}
          </>
        ) : (
          <span className="text-[#8A9AB2]">Đang tải thông tin trạm quan trắc...</span>
        )}
      </div>

      {/* Thanh Phát lại Đợt Ô nhiễm (Smog Episode Replay Bar — min-h-[142px] chống giật bố cục) */}
      <div className="min-h-[142px] border-t border-slate-800/80 bg-[#0B1220] px-4 py-3">
        {isBootLoading && !capabilities ? (
          <div className="flex items-center gap-2 py-1 text-xs text-[#94A3B8]">
            <SpinnerGap size={14} className="animate-spin text-sky-400" aria-hidden="true" />
            <span>Đang đồng bộ danh sách đợt ô nhiễm Smog Spike...</span>
          </div>
        ) : !canMapReplay ? (
          <div className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-100">
            <div className="space-y-1">
              <div className="font-semibold text-amber-200">
                Phát lại Smog Episode (73 khung giờ) chưa khả dụng ở Cấp 0
              </div>
              <p className="text-amber-100/90">
                Cần mount <code className="text-amber-200">telemetry_test.parquet</code> (hoặc{' '}
                <code className="text-amber-200">test.csv + raw</code>) để bật phát lại bản đồ và trường hạt gió.
              </p>
              {missingAssets.length > 0 && (
                <div className="font-mono text-[10.5px] text-amber-200/80">
                  Thiếu: {missingAssets.join(', ')}
                </div>
              )}
            </div>
          </div>
        ) : episodesError ? (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-red-500/35 bg-red-500/10 px-3 py-2.5 text-xs text-red-100">
            <div className="flex items-center gap-2">
              <WarningCircle size={16} weight="fill" className="text-red-400" aria-hidden="true" />
              <span>{episodesError.userMessage}</span>
            </div>
            <button
              type="button"
              onClick={() => setEpisodesRetryNonce((n) => n + 1)}
              className="inline-flex items-center gap-1 rounded-lg border border-red-400/40 bg-red-500/20 px-2.5 py-1 text-[11px] font-medium hover:bg-red-500/30"
            >
              <ArrowClockwise size={13} aria-hidden="true" />
              Thử lại
            </button>
          </div>
        ) : episodesResp && episodesResp.actual_episode_count === 0 ? (
          /* Fallback khi actual_episode_count === 0: cho phép nhập mốc thời gian thủ công */
          <div className="space-y-2.5">
            <div className="flex items-center gap-2 text-xs text-amber-200">
              <Info size={15} className="shrink-0 text-amber-400" aria-hidden="true" />
              <span>
                Không có đợt Smog Spike tự động thỏa ngưỡng &ge; 9/12 trạm (actual_episode_count = 0). Chọn khung giờ thủ công (+08:00):
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={manualTimestampInput}
                onChange={(e) => setManualTimestampInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    void handleLoadManualFrame();
                  }
                }}
                placeholder="YYYY-MM-DD HH:MM hoặc ISO +08:00"
                aria-label="Mốc thời gian bản đồ (+08:00)"
                className="obs-surface w-60 rounded-xl px-3 py-1.5 font-mono-tabular text-xs text-[#F1F5F9] placeholder-[#8A9AB2]"
              />
              <button
                type="button"
                onClick={() => void handleLoadManualFrame()}
                disabled={manualFrameLoading}
                className="inline-flex items-center gap-1.5 rounded-xl border border-sky-400/40 bg-sky-500/20 px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:bg-sky-500/30 disabled:opacity-50"
              >
                {manualFrameLoading ? (
                  <SpinnerGap size={14} className="animate-spin" aria-hidden="true" />
                ) : (
                  <Crosshair size={14} aria-hidden="true" />
                )}
                Tải khung giờ
              </button>
              {activeFrame && onApplyTimestampAsOrigin && (
                <button
                  type="button"
                  disabled={originSyncValidation !== null && !originSyncValidation.valid}
                  onClick={() => onApplyTimestampAsOrigin(activeFrame.timestamp_iso)}
                  title={originSyncValidation?.reason ?? 'Đặt mốc này làm t₀ dự báo'}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200 transition hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-45"
                >
                  Dùng khung giờ này làm t₀
                </button>
              )}
            </div>
            {manualFrameError && (
              <p className="text-xs text-red-300">{manualFrameError}</p>
            )}
          </div>
        ) : (
          <div className="space-y-3">
            {/* Hàng 1: Bộ chọn Episode & nút 1-click dùng khung giờ làm t₀ */}
            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
                <label
                  htmlFor="smog-episode-select"
                  className="shrink-0 text-xs font-medium text-[#94A3B8]"
                >
                  Đợt Smog Spike ({episodesResp?.actual_episode_count ?? 0}):
                </label>
                <select
                  id="smog-episode-select"
                  value={selectedEpisodeId}
                  onChange={(e) => setSelectedEpisodeId(e.target.value)}
                  disabled={episodesLoading || !episodesResp || episodesResp.episodes.length === 0}
                  className="obs-surface w-full min-w-0 max-w-full flex-1 rounded-xl px-3 py-1.5 text-xs text-[#F1F5F9] sm:max-w-[440px]"
                >
                  {episodesResp?.episodes.map((ep) => (
                    <option key={ep.episode_id} value={ep.episode_id}>
                      {ep.episode_id.toUpperCase()} · {ep.title}
                      {ep.dominant_wind_direction ? ` · Gió ${ep.dominant_wind_direction}` : ''}
                    </option>
                  ))}
                </select>
              </div>

              {activeFrame && onApplyTimestampAsOrigin && (
                <button
                  type="button"
                  disabled={originSyncValidation !== null && !originSyncValidation.valid}
                  onClick={() => onApplyTimestampAsOrigin(activeFrame.timestamp_iso)}
                  title={
                    originSyncValidation && !originSyncValidation.valid
                      ? originSyncValidation.reason
                      : `Đồng bộ t₀ = ${formatShanghaiDisplay(activeFrame.timestamp_iso)}`
                  }
                  className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-45"
                >
                  <Crosshair size={14} weight="bold" aria-hidden="true" />
                  Dùng khung giờ này làm t₀
                </button>
              )}
            </div>

            {framesError ? (
              <div className="rounded-xl border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-200">
                {framesError.userMessage}
              </div>
            ) : episodeFramesData && totalFrames > 0 ? (
              <>
                {/* Hàng 2: Điều khiển Play/Pause, Bước -1h/+1h, Về đỉnh, Tốc độ */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        if (!isReplayPlaying && frameIndex >= totalFrames - 1) {
                          setFrameIndex(0);
                        }
                        setIsReplayPlaying((prev) => !prev);
                      }}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-sky-400/40 bg-sky-500/20 px-2.5 py-1 text-xs font-medium text-sky-100 transition hover:bg-sky-500/30"
                    >
                      {isReplayPlaying ? (
                        <Pause size={13} weight="fill" aria-hidden="true" />
                      ) : (
                        <Play size={13} weight="fill" aria-hidden="true" />
                      )}
                      {isReplayPlaying ? 'Tạm dừng' : 'Phát replay'}
                    </button>

                    <button
                      type="button"
                      onClick={() => {
                        setIsReplayPlaying(false);
                        setFrameIndex((i) => Math.max(0, i - 1));
                      }}
                      disabled={frameIndex <= 0}
                      title="Lùi 1 giờ"
                      className="obs-surface inline-flex h-8 w-8 items-center justify-center rounded-lg text-[#CBD5E1] hover:text-[#F1F5F9] disabled:opacity-40"
                    >
                      <CaretLeft size={14} aria-hidden="true" />
                      <span className="sr-only">Lùi 1 giờ</span>
                    </button>

                    <button
                      type="button"
                      onClick={() => {
                        setIsReplayPlaying(false);
                        setFrameIndex((i) => Math.min(totalFrames - 1, i + 1));
                      }}
                      disabled={frameIndex >= totalFrames - 1}
                      title="Tiến 1 giờ"
                      className="obs-surface inline-flex h-8 w-8 items-center justify-center rounded-lg text-[#CBD5E1] hover:text-[#F1F5F9] disabled:opacity-40"
                    >
                      <CaretRight size={14} aria-hidden="true" />
                      <span className="sr-only">Tiến 1 giờ</span>
                    </button>

                    {currentEpisode && (
                      <button
                        type="button"
                        onClick={() => {
                          setIsReplayPlaying(false);
                          const peakIdx = episodeFramesData.frames.findIndex(
                            (f) => f.timestamp_iso === currentEpisode.peak_iso,
                          );
                          if (peakIdx >= 0) setFrameIndex(peakIdx);
                        }}
                        className="obs-surface rounded-lg px-2.5 py-1.5 text-[11px] font-medium text-[#CBD5E1] transition hover:border-pink-400/40 hover:text-pink-200"
                      >
                        Về đỉnh t_peak
                      </button>
                    )}
                  </div>

                  {/* Tốc độ phát & vị trí khung giờ */}
                  <div className="flex flex-wrap items-center gap-2">
                    <div
                      className="inline-flex rounded-lg border border-slate-700/80 bg-[#070B14] p-0.5 text-[11px]"
                      role="group"
                      aria-label="Tốc độ phát replay"
                    >
                      {([0.5, 1, 2] as const).map((spd) => (
                        <button
                          key={spd}
                          type="button"
                          onClick={() => setReplaySpeed(spd)}
                          className={`rounded-md px-2.5 py-1 font-mono-tabular transition ${
                            replaySpeed === spd
                              ? 'bg-sky-500/25 font-semibold text-sky-200'
                              : 'text-[#94A3B8] hover:text-[#F1F5F9]'
                          }`}
                        >
                          {spd}x
                        </button>
                      ))}
                    </div>

                    <span className="font-mono-tabular text-[11px] text-[#94A3B8]">
                      Khung {frameIndex + 1}/{totalFrames}
                      {activeFrame && currentEpisode
                        ? ` · ${formatOffsetFromPeak(activeFrame.timestamp_iso, currentEpisode.peak_iso)}`
                        : ''}
                    </span>
                  </div>
                </div>

                {/* Hàng 3: Thanh trượt 73 khung giờ */}
                <div className="space-y-1">
                  <input
                    type="range"
                    min={0}
                    max={totalFrames - 1}
                    step={1}
                    value={frameIndex}
                    onChange={(e) => {
                      setIsReplayPlaying(false);
                      setFrameIndex(Number(e.target.value));
                    }}
                    aria-label="Thanh trượt khung giờ đợt ô nhiễm 73 giờ"
                    className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-slate-700 accent-sky-400"
                  />
                  {currentEpisode && (
                    <div className="flex items-center justify-between font-mono-tabular text-[10px] text-[#8A9AB2]">
                      <span>{formatShanghaiShort(currentEpisode.start_iso)} (-48h)</span>
                      <span className="text-pink-300/90">
                        Đỉnh: {formatShanghaiShort(currentEpisode.peak_iso)} ({currentEpisode.max_station_id})
                      </span>
                      <span>{formatShanghaiShort(currentEpisode.end_iso)} (+24h)</span>
                    </div>
                  )}
                </div>

                {originSyncValidation && !originSyncValidation.valid && (
                  <p className="text-[11px] text-amber-300">
                    Lưu ý đồng bộ t₀ cho {selectedStationId}: {originSyncValidation.reason}
                  </p>
                )}
              </>
            ) : (
              <div className="flex items-center gap-2 py-1 text-xs text-[#94A3B8]">
                <SpinnerGap size={14} className="animate-spin text-sky-400" aria-hidden="true" />
                <span>Đang nạp 73 khung hình đợt ô nhiễm...</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Chú thích trung thực khoa học: đường đồng mức sơ đồ & trạng thái tọa độ trạm */}
      <div className="space-y-1 border-t border-slate-800/80 bg-[#070B14]/85 px-4 py-2.5 text-[11px] leading-relaxed text-[#94A3B8]">
        <div className="flex items-start gap-2">
          <Info size={14} className="mt-0.5 shrink-0 text-sky-400" aria-hidden="true" />
          <span>{BEIJING_BASEMAP.provenanceNoteVi}</span>
        </div>
        <div className="flex items-start gap-2">
          <Compass size={14} className="mt-0.5 shrink-0 text-amber-400" aria-hidden="true" />
          <span>{verificationSummary}</span>
        </div>
      </div>
    </section>
  );
}

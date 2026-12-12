/**
 * Hợp đồng kiểu TypeScript ánh xạ 1-1 với các Pydantic v2 schemas tại `src/app/schemas.py`,
 * `SmogEpisodesResponse` tại `src/app/data_repository.py`,
 * `ValidationReport` tại `src/app/csv_validator.py`,
 * và các hằng số thiết kế Atmospheric Observatory.
 */

export type ObservatoryTabId =
  | 'map-forecast'
  | 'xai-lab'
  | 'model-arena'
  | 'csv-sandbox';

export type ModelId = 'patchtst' | 'informer' | 'dlinear' | 'lstm';
export type ForecastHorizon = 24 | 48 | 96 | 192;
export type ModelVariant = 'pretrained' | 'finetuned';
export type FeatureMode = 'multivariate' | 'univariate';

export type OperationalTier =
  | 'tier_0_zero_mount'
  | 'tier_1_onnx_runtime'
  | 'tier_2_pytorch_fallback'
  | (string & {});

export type InferenceEngineName = 'onnx' | 'pytorch' | 'none' | (string & {});

export type Pm25SeverityBand =
  | 'good'
  | 'moderate'
  | 'elevated'
  | 'high'
  | 'smog_spike'
  | 'severe_spike';

export type StationVerificationStatus = 'verified' | 'unverified_approximate';

export type KpiUnavailableReason =
  | 'observed_mask_source_unavailable'
  | 'no_observed_ground_truth_in_window';

export type InferenceReadinessFeatureMode =
  | 'multivariate'
  | 'univariate_fallback'
  | 'blocked';

// ============================================================================
// Design System Lookup Constants (Fixed 4-Model Colors & Half-Open Severity Bands)
// ============================================================================

export const MODEL_IDS: readonly ModelId[] = [
  'patchtst',
  'informer',
  'dlinear',
  'lstm',
] as const;

export const MODEL_COLORS: Record<ModelId, string> = {
  patchtst: '#38BDF8',
  informer: '#A78BFA',
  dlinear: '#34D399',
  lstm: '#FB923C',
};

export interface ModelDisplayMeta {
  id: ModelId;
  label: string;
  family: string;
  color: string;
}

export const MODEL_META: Record<ModelId, ModelDisplayMeta> = {
  patchtst: {
    id: 'patchtst',
    label: 'PatchTST',
    family: 'SOTA Transformer',
    color: MODEL_COLORS.patchtst,
  },
  informer: {
    id: 'informer',
    label: 'Informer',
    family: 'ProbSparse Transformer',
    color: MODEL_COLORS.informer,
  },
  dlinear: {
    id: 'dlinear',
    label: 'DLinear',
    family: 'Baseline Tuyến tính',
    color: MODEL_COLORS.dlinear,
  },
  lstm: {
    id: 'lstm',
    label: 'LSTM',
    family: 'Baseline Hồi quy',
    color: MODEL_COLORS.lstm,
  },
};

export interface Pm25SeverityMeta {
  band: Pm25SeverityBand;
  labelVi: string;
  shortLabelVi: string;
  rangeLabel: string;
  minInclusive: number;
  maxExclusive: number | null;
  color: string;
  badgeClass: string;
}

/**
 * Thang phân mức PM2.5 theo giờ (µg/m³) bằng các khoảng nửa mở [a, b),
 * khớp tuyệt đối với `ObservatoryConfig.classify_pm25_severity_band` ở backend.
 */
export const PM25_SEVERITY_BANDS: readonly Pm25SeverityMeta[] = [
  {
    band: 'good',
    labelVi: 'Tốt',
    shortLabelVi: 'Tốt',
    rangeLabel: '[0, 35)',
    minInclusive: 0,
    maxExclusive: 35,
    color: '#22C55E',
    badgeClass: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35',
  },
  {
    band: 'moderate',
    labelVi: 'Trung bình',
    shortLabelVi: 'TB',
    rangeLabel: '[35, 75)',
    minInclusive: 35,
    maxExclusive: 75,
    color: '#EAB308',
    badgeClass: 'bg-yellow-500/15 text-yellow-300 border-yellow-500/35',
  },
  {
    band: 'elevated',
    labelVi: 'Cao nhẹ',
    shortLabelVi: 'Cao nhẹ',
    rangeLabel: '[75, 115)',
    minInclusive: 75,
    maxExclusive: 115,
    color: '#F97316',
    badgeClass: 'bg-orange-500/15 text-orange-300 border-orange-500/35',
  },
  {
    band: 'high',
    labelVi: 'Ô nhiễm cao',
    shortLabelVi: 'Cao',
    rangeLabel: '[115, 150)',
    minInclusive: 115,
    maxExclusive: 150,
    color: '#EF4444',
    badgeClass: 'bg-red-500/15 text-red-300 border-red-500/35',
  },
  {
    band: 'smog_spike',
    labelVi: 'Đỉnh khói mù (Smog Spike)',
    shortLabelVi: 'Smog Spike',
    rangeLabel: '[150, 250)',
    minInclusive: 150,
    maxExclusive: 250,
    color: '#EC4899',
    badgeClass: 'bg-pink-500/15 text-pink-300 border-pink-500/35',
  },
  {
    band: 'severe_spike',
    labelVi: 'Cực đoan nghiêm trọng',
    shortLabelVi: 'Cực đoan',
    rangeLabel: '[250, +∞)',
    minInclusive: 250,
    maxExclusive: null,
    color: '#C026D3',
    badgeClass: 'bg-fuchsia-500/15 text-fuchsia-300 border-fuchsia-500/35',
  },
] as const;

export const PM25_SEVERITY_MAP: Record<Pm25SeverityBand, Pm25SeverityMeta> = {
  good: PM25_SEVERITY_BANDS[0],
  moderate: PM25_SEVERITY_BANDS[1],
  elevated: PM25_SEVERITY_BANDS[2],
  high: PM25_SEVERITY_BANDS[3],
  smog_spike: PM25_SEVERITY_BANDS[4],
  severe_spike: PM25_SEVERITY_BANDS[5],
};

export function classifyPm25SeverityBand(
  value: number | null | undefined,
): Pm25SeverityBand | null {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return null;
  }
  const clamped = Math.max(0, value);
  if (clamped < 35) return 'good';
  if (clamped < 75) return 'moderate';
  if (clamped < 115) return 'elevated';
  if (clamped < 150) return 'high';
  if (clamped < 250) return 'smog_spike';
  return 'severe_spike';
}

export function getPm25SeverityMeta(
  band: string | null | undefined,
): Pm25SeverityMeta | null {
  if (!band) return null;
  if (band in PM25_SEVERITY_MAP) {
    return PM25_SEVERITY_MAP[band as Pm25SeverityBand];
  }
  return null;
}

// ============================================================================
// Health & Capabilities (`GET /api/health`)
// ============================================================================

export interface CapabilitiesSchema {
  map_replay: boolean;
  live_inference: boolean;
  observed_gt_kpi: boolean;
  xai_archived_summary: boolean;
  xai_interactive_matrix: boolean;
  arena_metrics: boolean;
  csv_audit: boolean;
  csv_sample_available: boolean;
}

export interface HealthResponse {
  status: string;
  engine: InferenceEngineName;
  tier: OperationalTier;
  manifest_verified: boolean;
  capabilities: CapabilitiesSchema;
  missing_assets: string[];
  servable_models_count: number;
  available_models_count?: number;
  rss_mib?: number;
  informer_release_blocked: boolean | null;
  selected_informer_adapter: string | null;
}

// ============================================================================
// Stations (`GET /api/stations`)
// ============================================================================

export interface StationMetadata {
  station_id: string;
  lat: number;
  lon: number;
  crs: 'EPSG:4326' | (string & {});
  zone: string;
  verification_status: StationVerificationStatus;
  source_name: string;
  source_record_id: string;
  verified_date: string | null;
}

export interface StationTestStats {
  total_hours: number;
  observed_pm25_hours: number;
  observed_pm25_rate: number;
  mean_pm25_ugm3: number | null;
  max_pm25_ugm3: number | null;
  smog_spike_hours: number;
  test_start_iso: string | null;
  test_end_iso: string | null;
}

export interface StationInfoResponse {
  station_id: string;
  lat: number;
  lon: number;
  crs: string;
  zone: string;
  verification_status: StationVerificationStatus;
  source_name: string;
  source_record_id: string;
  verified_date: string | null;
  test_stats: StationTestStats | null;
}

// ============================================================================
// Map Replay & Smog Episodes (`GET /api/episodes`, `/api/map/frame`, `/api/map/episode/{id}`)
// ============================================================================

export interface SmogEpisodeSummary {
  episode_id: string;
  title: string;
  peak_iso: string;
  start_iso: string;
  end_iso: string;
  frame_count: number;
  regional_mean_pm25: number;
  max_station_id: string;
  max_station_pm25: number;
  observed_station_count_at_peak: number;
  dominant_wind_direction: string | null;
}

export interface SmogEpisodesResponse {
  target_episode_count: number;
  actual_episode_count: number;
  min_peak_separation_hours: number;
  window_hours_before_peak: number;
  window_hours_after_peak: number;
  frame_count_per_episode: number;
  episodes: SmogEpisodeSummary[];
}

export interface MapStationPoint {
  station_id: string;
  lat: number;
  lon: number;
  zone: string;
  pm25_ugm3: number | null;
  pm25_is_observed: boolean | null;
  pm25_severity_band: Pm25SeverityBand | (string & {}) | null;
  temp_c: number | null;
  dewp_c: number | null;
  pres_hpa: number | null;
  rain_mm: number | null;
  wspm_ms: number | null;
  wd: string | null;
  wd_source_deg: number | null;
  wd_flow_deg: number | null;
  wind_u: number | null;
  wind_v: number | null;
}

export interface MeanWindSummary {
  u: number;
  v: number;
  speed_ms: number;
  flow_deg: number;
  source_deg: number;
}

export interface MapFrameResponse {
  timestamp_iso: string;
  observed_station_count: number;
  regional_mean_pm25: number | null;
  regional_severity_band: Pm25SeverityBand | (string & {}) | null;
  mean_wind_u: number | null;
  mean_wind_v: number | null;
  mean_wind_speed_ms: number | null;
  mean_wind_flow_deg: number | null;
  mean_wind: MeanWindSummary | Record<string, unknown> | null;
  stations: MapStationPoint[];
}

export interface EpisodeFramesResponse {
  episode: SmogEpisodeSummary;
  frames: MapFrameResponse[];
}

// ============================================================================
// Station Multi-Model Forecast (`POST /api/forecast/station`)
// ============================================================================

export interface ForecastPoint {
  step: number;
  timestamp_iso: string;
  pm25_ugm3: number;
  severity_band: Pm25SeverityBand | (string & {});
}

export interface GroundTruthPoint {
  timestamp_iso: string;
  pm25_ugm3: number | null;
  is_observed: boolean | null;
  severity_band: Pm25SeverityBand | (string & {}) | null;
}

export interface ModelForecastSeries {
  model: ModelId | (string & {});
  model_key: string;
  serving_variant: string;
  latency_ms: number;
  points: ForecastPoint[];
  mae: number | null;
  rmse: number | null;
  peak_pm25_ugm3: number | null;
  peak_timestamp_iso: string | null;
  smog_spike_hours: number;
}

export interface MeteorologyAtOrigin {
  timestamp_iso?: string;
  pm25_ugm3?: number | null;
  pm25_is_observed?: boolean | null;
  temp_c?: number | null;
  dewp_c?: number | null;
  pres_hpa?: number | null;
  rain_mm?: number | null;
  wspm_ms?: number | null;
  wd?: string | null;
  wd_source_deg?: number | null;
  wd_flow_deg?: number | null;
  wind_u?: number | null;
  wind_v?: number | null;
  [key: string]: unknown;
}

export interface StationForecastRequest {
  station: string;
  origin_iso: string;
  horizon: ForecastHorizon;
  models: string[];
  variant: ModelVariant;
  feature_mode: FeatureMode;
}

export interface StationForecastResponse {
  station: string;
  origin_iso: string;
  horizon: number;
  variant: string;
  feature_mode: string;
  engine: string;
  history: GroundTruthPoint[];
  forecasts: ModelForecastSeries[];
  ground_truth: GroundTruthPoint[];
  observed_mask_available: boolean;
  observed_gt_count: number | null;
  mae: number | null;
  rmse: number | null;
  kpi_unavailable_reason: KpiUnavailableReason | null;
  meteorology_at_origin: MeteorologyAtOrigin | null;
}

// ============================================================================
// CSV Audit & Causal Upload Forecast (`POST /api/csv/audit`, `/api/forecast/csv*`)
// ============================================================================

export interface ValidationReport {
  is_valid: boolean;
  source_name: string;
  encoding_used: string;
  row_count: number;
  stations: string[];
  start_time: string | null;
  end_time: string | null;
  duplicate_count: number;
  invalid_timestamp_count: number;
  hourly_gap_count: number;
  missing_rates: Record<string, number>;
  column_mapping: Record<string, string>;
  timezone_note: string;
  errors: string[];
  warnings: string[];
}

export interface InferenceReadinessReport {
  inference_ready: boolean;
  station: string;
  origin_iso: string;
  requested_horizon: number;
  effective_horizon: number;
  feature_mode: InferenceReadinessFeatureMode;
  preprocessing_version: string;
  error_code: string | null;
  observed_pm25_hours: number;
  max_consecutive_pm25_gap_hours: number;
  pm25_observed_at_origin: boolean;
  pre_boundary_non_finite_excluded_count: number;
  left_boundary_carryover_cols: string[];
  missing_or_sparse_covariates: string[];
  errors: string[];
  warnings: string[];
}

export interface CsvAuditResponse {
  audit_valid: boolean;
  audit_report: ValidationReport;
  data_readiness: InferenceReadinessReport;
  runtime_inference_available: boolean;
  valid_origins: string[];
  stations: string[];
}

export interface CsvForecastResponse {
  source_name: string;
  station: string;
  origin_iso: string;
  requested_horizon: number;
  effective_horizon: number;
  feature_mode: string;
  preprocessing_version: string;
  engine: string;
  audit_report: ValidationReport;
  data_readiness: InferenceReadinessReport;
  history: GroundTruthPoint[];
  forecasts: ModelForecastSeries[];
  meteorology_at_origin: MeteorologyAtOrigin | null;
  warnings: string[];
}

// ============================================================================
// XAI Glass-Box Lab (`GET /api/xai/summary`)
// ============================================================================

export interface XAIArchivedProvenance {
  validation_status: string;
  warning_banner: string;
  wp04_checkpoint_path: string;
  wp04_checkpoint_sha256: string;
  wp04_seed: number;
  serving_canonical_patchtst_h24_seed: number;
  serving_canonical_patchtst_h24_sha256: string;
  preprocessing_version: string;
  target_horizon_idx: number;
  convergence_delta_raw: number;
  convergence_delta_note: string;
  ig_cohort_definition: string;
  rq3_cohort_definition: string;
}

export interface XAIReconstructionProvenance {
  is_reconstructed: boolean;
  reconstruction_label: string;
  input_test_csv_sha256: string;
  checkpoint_sha256: string;
  python_version: string;
  torch_version: string;
  captum_version: string;
  device: string;
  seed: number;
  stride: number;
  num_samples: number;
  n_steps: number;
  sample_idx: number;
  sample_station: string;
  window_start_iso: string;
  window_end_iso: string;
  target_first_hour_iso: string;
  time_origin_definition: string;
  aggregation: string;
  feature_names_top15: string[];
  vmax_p98: number;
  input_scaled?: boolean;
  serialization_self_check_max_diff: number;
  aggregate_30_vs_archived_json_max_abs_diff: number;
  parity_passed?: boolean;
  provenance_mismatch_reason?: string | null;
}

export interface ShapGlobalPayload {
  num_samples: number;
  lookback: number;
  num_features: number;
  global_feature_importance: Record<string, number>;
  top_features: Record<string, number>;
  [key: string]: unknown;
}

export interface IgSmogSpikesPayload {
  num_samples: number;
  lookback: number;
  num_features: number;
  mean_convergence_delta: number;
  top_attributions: Record<string, number>;
  all_attributions: Record<string, number>;
  [key: string]: unknown;
}

export interface Rq3SmogSpikeRow {
  horizon: number;
  horizon_hours: number;
  horizon_label: string;
  multivariate_mae: number;
  univariate_mae: number;
  mae_improvement_pct: number;
  mae_improvement_str: string;
  multivariate_rmse: number;
  univariate_rmse: number;
  rmse_improvement_pct: number;
  rmse_improvement_str: string;
  mechanism_note: string;
  raw_mechanism_markdown: string;
}

export interface XAIHeatmapSample {
  sample_idx: number;
  top_k: number;
  shape: number[];
  feature_names_top15: string[];
  lookback_lags: string[];
  lookback_hours_offset: number[];
  values_signed: number[][];
  vmax_p98: number;
  vmin_p98: number;
  sample_station: string;
  window_start_iso: string;
  window_end_iso: string;
  target_first_hour_iso: string;
  time_origin_definition: string;
  aggregation: string;
  reconstructed_aggregate_30?: IgSmogSpikesPayload;
}

export interface XAIInteractiveMatrixPayload {
  heatmap_sample_0?: XAIHeatmapSample;
  [key: string]: unknown;
}

export interface XAISummaryResponse {
  archived_provenance: XAIArchivedProvenance;
  shap_global: ShapGlobalPayload;
  ig_smog_spikes: IgSmogSpikesPayload;
  rq3_smog_spikes_table: Rq3SmogSpikeRow[];
  whitelisted_figures: string[];
  interactive_matrix: XAIInteractiveMatrixPayload | null;
  reconstruction_provenance: XAIReconstructionProvenance | null;
}

// ============================================================================
// Model Arena (`GET /api/arena/metrics`)
// ============================================================================

export interface ArenaSeriesMetadata {
  series_id: string;
  label: string;
  model_variant: string;
  feature_mode: string;
  unit: string;
  physical_unit: string;
  mse_physical_unit: string;
  scaler_ref: string;
  target_scale_ugm3: number;
  n_seeds: number;
  seeds: number[];
  supports_error_bars: boolean;
  source_csv: string;
  rows: Array<Record<string, unknown>>;
}

export interface ArenaMetricGroup {
  group_key: string;
  title: string;
  description: string;
  split: string;
  series: ArenaSeriesMetadata[];
}

export interface ArenaMetricsResponse {
  ablation1_multivar_vs_univar: ArenaMetricGroup;
  ablation2_multi_horizon: ArenaMetricGroup;
  ablation3_probsparse_vs_full: ArenaMetricGroup;
  finetune_by_model: ArenaMetricGroup;
  finetune_by_station: ArenaMetricGroup;
}

// ============================================================================
// Standardized Error Contract (`ApiErrorDetail`)
// ============================================================================

export interface ApiErrorDetail {
  error_code: string;
  message: string;
  details: Record<string, unknown>;
  blocked_models: string[];
  missing_assets: string[];
}

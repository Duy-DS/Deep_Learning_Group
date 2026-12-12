# Beijing PM2.5 Atmospheric Observatory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the legacy Streamlit prototype in `course_project/` with **Beijing PM2.5 Atmospheric Observatory** — a React + TypeScript + ECharts + FastAPI + ONNX/PyTorch web application serving real multi-model PM2.5 forecasts, Beijing 12-station wind-flow replay, archived WP04 XAI views, WP03/T0601 Model Arena, and causal CSV inference — packaged in a 3-tier multi-stage `Dockerfile` (`T0503`) and deployed live to `https://pm25.joiboi.app` (`20.48.29.172`).

**Architecture:** Offline script `scripts/prepare_observatory_assets.py` runs the 17/17 Informer `dev.csv` drift gate, exports canonical PyTorch checkpoints to ONNX (`opset=17`), builds a SHA-256 manifest, compact test telemetry parquet with raw `pm25_is_observed` masks, WP01 train imputation statistics, and reconstructed XAI heatmap JSON. At runtime, a torch-free FastAPI backend behind a pure-ASGI single-slot `ComputeAdmissionMiddleware` + single-worker `ThreadPoolExecutor(max_workers=1)` serves `/api/*` using evict-before-load ONNX sessions (`maxsize=2` on VPS) with a lazy-loaded PyTorch fallback for Docker Tier 2, while Nginx (on VPS) or FastAPI static mount (in Docker) serves the compiled React SPA.

**Tech Stack:** Python 3.12, FastAPI, Uvicorn, Pydantic v2, ONNX Runtime (CPU), PyTorch (local export & Docker Tier 2 only), NumPy, Pandas, PyArrow, scikit-learn, joblib, Captum (offline XAI reconstruction only); React 19, TypeScript, Vite, Tailwind CSS v4, Apache ECharts, `@phosphor-icons/react`; Docker (multi-stage Node 20 + Python 3.12), Nginx + Certbot + systemd on Ubuntu 24.04 VPS.

**Spec:** [2026-11-24-beijing-pm25-observatory-design.md](../specs/2026-11-24-beijing-pm25-observatory-design.md) (`v3.4`, SHA-256 `2b03aabf0fcabc91027c1f5ab0ce22aa797b5fbf040b46f6a61ff4de8e2641e7`, Codex APPROVED in [T0501_261125_0952.md](../../reports/T0501_261125_0952.md)).

## Global Constraints

- **Repo & Ownership Boundaries:** All new Python code lives inside `course_project/src/app/`, `course_project/scripts/`, and `course_project/tests/`; **NEVER modify** `AGENTS.md`, `src/data_pipeline/`, `src/models/`, `src/xai/`, `training_loop.py`, `train_baseline.py`, `fine_tune.py`, `outputs/reports/*`, `outputs/ablation/*`, or `docs/reports/WP04_Summary_261123_2140.md`.
- **OOP & Vietnamese Docstrings:** 100% of new Python code in `src/app/` and `scripts/` must be OOP (classes & methods) with Vietnamese Google/NumPy docstrings and inline comments per `AGENTS.md`.
- **Git Hygiene:** NEVER commit `*.pt`, `*.pth`, `*.onnx`, `outputs/onnx/`, `outputs/web_cache/`, `data/raw/*`, `data/preprocess/*.csv`, `web/node_modules/`, `web/dist/`, `.venv/`, or untracked `BTL02/`. Branch: `feat/BPM25_T0501_T0502_T0504_streamlit-dashboard`; commit prefix: `[BPM25_<TaskID>] <type>(<scope>): <description>`.
- **Torch-Free VPS Runtime:** `engine_base.py`, `onnx_engine.py`, `engine_factory.py`, and `api.py` must have zero `import torch`; verified in a clean Python 3.12 venv without `torch` (`assert "torch" not in sys.modules`).
- **Dual-Scaler & Imputation Contract:** `s1` (`standard_scaler.pkl`, 30 non-target cols, compass `wd_N..wd_NNW`), `s2` (`scaler_12stations_multivariate.joblib`, 31 cols, `pm2.5` mean=`82.1941994449807`, scale=`80.6958469228471`, alphabetical `wd_E..wd_WSW`), `s2_uni` (exact equal mean/scale). Raw upload preprocessing (`prep_v1_wp01_causal_upload`) applies `timestamp <= t₀` filter BEFORE readiness checks, excludes pre-boundary `±Infinity` from `ffill`, and uses `station_medians.fillna(global_medians)` + `'NW'` fallback. Zero `assert` statements in production runtime paths.
- **Informer Serving Gate (`V1`):** All 17 Informer checkpoints evaluated on `dev.csv` ONLY (`K=10`, `orig_seeds=101..110`, estimand `E_mse_orig`, threshold `<= +2.0%`). Cross-fail blocks all 17 Informer (`informer_release_blocked=True`) and halts before VPS go-live for owner decision. `V1` checks `set(passed_keys) == set(expected_release_keys)` (locked before export/parity), parity `< 1e-4` z-score (`< 0.00807 µg/m³`).
- **Memory & Concurrency (`V6`):** Upload cap `5 MiB` (`413`), post-parse cap `50,000 rows × 40 cols × 64 chars` (`422`), `max_active=1`, `max_waiting=4` (`429`, `X-Overload-Source: app-compute-gate`), `wait_timeout=15s`, `body_read_timeout=10s`, `compute_timeout=30s` (`504`), slot held until worker `finally` cleanup completes; ONNX LRU `maxsize=2` on VPS with evict-before-load + `enable_cpu_mem_arena=False`; `process_peak_rss_mib <= 240 MiB` AND `cgroup_memory_peak_mib <= 240 MiB` (`MemoryHigh=220M`, `MemoryMax=256M`); Nginx `proxy_http_version 1.1`, `proxy_request_buffering off`, `proxy_read_timeout 60s`.
- **VPS Safety:** Co-hosted `cpa.joiboi.app` (`:8317`) and `monitor.joiboi.app` (`:8090`) on `20.48.29.172` must remain untouched; DNS `pm25.joiboi.app -> 20.48.29.172` is already live (verified 2026-11-25).

## Review Focus

1. **Chunked CSV upload exceeding `5 MiB` with NO `Content-Length` header** — streaming body reader must abort at `5 MiB + 1 byte`, return `HTTP 413`, free partial bytes, and release the compute slot cleanly (pinned in Task 6).
2. **CSV with UTF-8 BOM (`\ufeff`), mixed-case column names (`Pm2.5`, `WD`), and `\r\n` CRLF endings** — must normalize cleanly through `PRSAValidator` and `InferenceReadinessGate` without falsely triggering missing-covariate Univariate fallback (pinned in Task 3).
3. **Origin `t₀` at exact boundary (`test_start + 95h` and `test_end`) of `test.csv`** — start boundary produces exact 96h history without off-by-one error; end boundary returns `ground_truth: []`, `observed_gt_count: 0`, `mae: null`, `rmse: null`, `kpi_unavailable_reason: "no_observed_ground_truth_in_window"` (pinned in Task 2 & Task 6).
4. **4-model `H=192` request when `OBSERVATORY_MAX_CACHED_SESSIONS = 2`** — forces 2 evictions within one request; must run strictly sequentially with evict-before-load and no lingering session references (pinned in Task 4 & Task 6).
5. **Path traversal on `GET /api/xai/figures/{filename}` (`../../configs/default.yaml`, `%2e%2e%2f`)** — strict 10-filename whitelist must reject with `HTTP 404` before constructing any filesystem path (pinned in Task 2 & Task 6).

---

### Task 1: Dependencies, `.gitignore`, Station WGS84 Registry, Core Config & Pydantic Schemas

**Files:**
- Delete (legacy Streamlit): `course_project/src/app/main.py`, `course_project/src/app/theme.py`, `course_project/src/app/chart_builder.py`, `course_project/src/app/fixture_provider.py`, `course_project/.streamlit/config.toml`, `course_project/tests/test_app_streamlit.py`
- Keep untouched: `course_project/src/app/csv_validator.py`, `course_project/tests/test_app_csv_validator.py`
- Create: `course_project/requirements-runtime.txt`, `course_project/configs/stations_wgs84.json`, `course_project/src/app/schemas.py`, `course_project/tests/test_config_and_schemas.py`
- Modify: `course_project/requirements.txt`, `course_project/.gitignore`, `course_project/src/app/config.py`, `course_project/src/app/__init__.py`

**Interfaces:**
- Consumes: `course_project/configs/default.yaml` (12 station IDs, horizons `[24, 48, 96, 192]`, lookback `96`).
- Produces:
  - `ObservatoryConfig` (`src/app/config.py`): path settings, `LOOKBACK_HOURS = 96`, `HORIZONS = (24, 48, 96, 192)`, `MAX_UPLOAD_BYTES = 5 * 1024 * 1024`, `MAX_ROWS = 50_000`, `MAX_COLS = 40`, `MAX_CELL_CHARS = 64`, `classify_pm25_severity_band(value: float) -> str`, `wind_direction_to_degrees(wd: str) -> Tuple[float, float]`, `wind_to_uv(wspm: float, wd_flow_deg: float) -> Tuple[float, float]`, `load_station_registry(path: Path) -> List[StationMetadata]`.
  - Pydantic v2 contracts in `src/app/schemas.py`: `CapabilitiesSchema`, `HealthResponse`, `StationMetadata`, `StationTestStats`, `StationInfoResponse`, `SmogEpisodeSummary`, `MapStationPoint`, `MapFrameResponse`, `EpisodeFramesResponse`, `ForecastPoint`, `GroundTruthPoint`, `ModelForecastSeries`, `StationForecastRequest`, `StationForecastResponse`, `InferenceReadinessReport`, `CsvAuditResponse`, `CsvForecastResponse`, `XAIArchivedProvenance`, `XAIReconstructionProvenance`, `XAISummaryResponse`, `ArenaSeriesMetadata`, `ArenaMetricGroup`, `ArenaMetricsResponse`, `ApiErrorDetail`.

- [ ] **Step 1: Set up Python 3.12 local environments (`course_project/.venv` & torch-free `course_project/.venv-runtime`) and update dependency manifests + `.gitignore`**

Write `course_project/requirements-runtime.txt` (pinned compatible ranges: `fastapi`, `uvicorn[standard]`, `python-multipart`, `onnxruntime`, `numpy`, `pandas`, `scikit-learn`, `joblib`, `pydantic>=2.6`, `pyyaml`, `pyarrow`), `course_project/requirements.txt` (`-r requirements-runtime.txt` plus `torch`, `onnx`, `onnxscript`, `captum`, `shap`, `matplotlib`, `seaborn`, `pytest`, `httpx`), and append `outputs/onnx/`, `outputs/web_cache/`, `web/node_modules/`, `web/dist/`, `.venv-runtime/` to `course_project/.gitignore`.
Run `uv venv --python 3.12 course_project/.venv && uv pip install --python course_project/.venv/Scripts/python.exe -r course_project/requirements.txt` and `uv venv --python 3.12 course_project/.venv-runtime && uv pip install --python course_project/.venv-runtime/Scripts/python.exe -r course_project/requirements-runtime.txt pytest httpx`.
Verify `course_project/.venv-runtime/Scripts/python.exe -c "import importlib.util; assert importlib.util.find_spec('torch') is None"`.

- [ ] **Step 2: Remove legacy Streamlit files while preserving `csv_validator.py` and its tests**

Remove `src/app/main.py`, `theme.py`, `chart_builder.py`, `fixture_provider.py`, `.streamlit/config.toml`, `tests/test_app_streamlit.py`. Run `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_app_csv_validator.py -v` — Expected: 5 PASSED (after updating `config.py` to keep `AppConstants` compatibility alias used by `csv_validator.py`).

- [ ] **Step 3: Write failing tests in `course_project/tests/test_config_and_schemas.py`**

Assert:
- `configs/stations_wgs84.json` has exact 12 stations matching `configs/default.yaml`, `crs == "EPSG:4326"`, every `lat` in `[39.4, 41.1]`, every `lon` in `[115.4, 117.5]`, and non-empty `verification_status`, `source_name`, `source_record_id`.
- `classify_pm25_severity_band` half-open boundaries: `0.0 -> "good"`, `34.99 -> "good"`, `35.0 -> "moderate"`, `75.0 -> "elevated"`, `115.0 -> "high"`, `150.0 -> "smog_spike"`, `250.0 -> "severe_spike"`.
- `wind_direction_to_degrees("NW") == (315.0, 135.0)` (`wd_source_deg`, `wd_flow_deg`); `wind_to_uv(2.0, 135.0)` gives positive `u` (`+sqrt(2)`), negative `v` (`-sqrt(2)`), and averaging `359°` + `1°` via `(u, v)` yields flow near `0°` (NOT `180°`).
- `HealthResponse` validates `CapabilitiesSchema` with all 8 boolean flags (`map_replay`, `live_inference`, `observed_gt_kpi`, `xai_archived_summary`, `xai_interactive_matrix`, `arena_metrics`, `csv_audit`, `csv_sample_available`); `StationForecastResponse` accepts `observed_mask_available=False`, `observed_gt_count=None`, `mae=None`, `kpi_unavailable_reason="observed_mask_source_unavailable"`.

- [ ] **Step 4: Run failing test to confirm failure**

Run: `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_config_and_schemas.py -v`
Expected: FAIL (`ModuleNotFoundError` / missing file).

- [ ] **Step 5: Author `configs/stations_wgs84.json` (with verified per-station CNEMC/PRSA provenance), `src/app/config.py`, and `src/app/schemas.py`**

Verify primary coordinates for each of the 12 Beijing CNEMC/PRSA stations (recording exact `source_name`, `source_record_id`, `verified_date` where confirmed via traceable citation, or `"unverified_approximate"` otherwise). Keep `AppConstants` compatibility attributes (`LOOKBACK_HOURS`, `PRSA_STATIONS`, `RAW_DATA_DIR`, `list_raw_csv_files`) in `src/app/config.py` so untouched `src/app/csv_validator.py` continues passing 5/5 tests.

- [ ] **Step 6: Run tests and verify pass**

Run: `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_app_csv_validator.py course_project/tests/test_config_and_schemas.py -v`
Expected: ALL PASS.

- [ ] **Step 7: Commit**

```bash
git add course_project/.gitignore course_project/requirements.txt course_project/requirements-runtime.txt course_project/configs/stations_wgs84.json course_project/src/app/__init__.py course_project/src/app/config.py course_project/src/app/schemas.py course_project/tests/test_config_and_schemas.py
git commit -m "[BPM25_T0501] feat(app): khoi tao config, schemas Pydantic v2, toa do 12 tram va moi truong runtime"
```

---

### Task 2: Asset Registry & Data Repositories (Telemetry, Episodes, Arena, Archived XAI)

**Files:**
- Create: `course_project/src/app/asset_registry.py`, `course_project/src/app/data_repository.py`, `course_project/tests/test_repositories.py`

**Interfaces:**
- Consumes: `ObservatoryConfig`, `schemas.py` models, `configs/stations_wgs84.json`, `outputs/ablation/*.csv`, `outputs/reports/*.csv|json|png`, `docs/reports/WP04_Summary_261123_2140.md`, optional `outputs/onnx/onnx_manifest.json`, `outputs/web_cache/*`, `data/preprocess/test.csv`, `data/raw/PRSA_Data_*.csv`.
- Produces:
  - `AssetRegistry(config: ObservatoryConfig)`: `.resolve_paths() -> ResolvedAssetPaths`, `.verify_manifest() -> ManifestStatus`, `.load_scalers() -> ScalerBundle`, `.compute_capabilities() -> Tuple[CapabilitiesSchema, List[str]]`, `.is_model_servable(model: str, mode: str, horizon: int, variant: str, station: Optional[str]) -> Tuple[bool, Optional[str]]`.
  - `TelemetryRepository(registry: AssetRegistry)`: `.get_station_test_stats() -> Optional[Dict[str, StationTestStats]]`, `.get_frame(timestamp_iso: str) -> MapFrameResponse`, `.get_episode_frames(episode_id: str) -> EpisodeFramesResponse`, `.get_station_window_and_gt(station: str, origin_iso: str, horizon: int) -> StationWindowBundle` (returns `observed_mask_available`, `history`, `scaled_input_31`, `ground_truth`, `meteorology_at_origin`).
  - `SmogEpisodeCatalog(registry: AssetRegistry)`: `.list_episodes() -> SmogEpisodesResponse`, `@staticmethod select_episodes_from_df(df: pd.DataFrame, target_count: int = 6) -> Dict[str, Any]`.
  - `ArenaMetricsRepository(registry: AssetRegistry)`: `.get_metrics() -> ArenaMetricsResponse` (5 fixed keys with per-series metadata, exact `(µg/m³)²` MSE units, `supports_error_bars` only when `n_seeds >= 2`).
  - `XAIRepository(registry: AssetRegistry)`: `.get_summary() -> XAISummaryResponse`, `.resolve_whitelisted_figure(filename: str) -> Path` (raises `KeyError` on non-whitelisted/traversal names).

- [ ] **Step 1: Write failing tests in `course_project/tests/test_repositories.py`**

Include tests for:
- **Zero-mount Tier 0 simulation** (`tmp_path` without `onnx/`, `web_cache/`, `scalers/`): `compute_capabilities()` returns `csv_audit=True`, `arena_metrics=True`, `xai_archived_summary=True`, `map_replay=False`, `live_inference=False`, `observed_gt_kpi=False`, `xai_interactive_matrix=False`, `csv_sample_available=False`.
- **Manifest integrity & allowlist:** tampered SHA-256 fails `verify_manifest()`; blocked Informer entry returns `is_model_servable(...) == (False, "blocked_no_common_adapter")`.
- **Episode selection edge cases:** `< 9/12` observed stations excluded; tie-break picks earlier timestamp; `t_peak < test_start + 144h` and `t_peak > test_end - 24h` excluded; `73` frames `[t_peak - 48h .. t_peak + 24h]`; synthetic dataset with only 2 valid peaks returns `actual_episode_count == 2`, `target_episode_count == 6`; hour with `0/12` observed returns `regional_mean_pm25 is None`, `mean_wind is None`.
- **Boundary origins (Review Focus #3):** `test_start + 95h` yields 96 history points; `test_end` yields `ground_truth == []`, `observed_gt_count == 0`, `observed_mask_available == True`.
- **Tier 2 missing-mask honesty:** when `telemetry_test.parquet` and `data/raw/` are absent (only `test.csv` mounted), `get_station_window_and_gt()` returns `observed_mask_available == False`, every `ground_truth[i].is_observed is None`.
- **Arena metadata:** all 5 REST keys present; `ablation1` has distinct `multivariate` (`s2`) and `univariate` (`s2_uni`) series; `ablation3` separates `wp03_stochastic_probsparse_training` vs `wp03_full_attention_training`; `mse` physical unit == `"(µg/m³)²"`; `finetune_by_model` & `finetune_by_station` have `n_seeds == 1`, `supports_error_bars == False`.
- **XAI & Path Traversal (Review Focus #5):** parses 4-row RQ3 table (`H=1,6,12,24`, `+2.75%` at `H=12h`) directly from `docs/reports/WP04_Summary_261123_2140.md`; `archived_provenance.validation_status == "archived_wp04_input_mismatch"`; `resolve_whitelisted_figure("../../configs/default.yaml")` and `resolve_whitelisted_figure("%2e%2e/default.yaml")` raise `KeyError`.

- [ ] **Step 2: Run failing tests**

Run: `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_repositories.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/app/asset_registry.py` and `src/app/data_repository.py`**

Resolve paths with precedence `OBSERVATORY_ASSETS_DIR` → repo layout (`/app/outputs` + `/app/data`). Verify `s1.feature_names_in_` (30 compass), `s2.feature_names_in_` (31 alphabetical `wd_*`), `s2_uni.feature_names_in_` (1). Keep `TelemetryRepository` memory footprint minimal (`float32` columns, indexed by `(station, timestamp)`). Parse WP04 RQ3 markdown table deterministically from `docs/reports/WP04_Summary_261123_2140.md`.

- [ ] **Step 4: Run tests and verify pass**

Run: `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_repositories.py -v`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add course_project/src/app/asset_registry.py course_project/src/app/data_repository.py course_project/tests/test_repositories.py
git commit -m "[BPM25_T0501] feat(app): them AssetRegistry va cac repository du lieu Telemetry, Arena, XAI"
```

---

### Task 3: CSV Inference Readiness Gate & Causal Preprocessor (`prep_v1_wp01_causal_upload`, `V2`)

**Files:**
- Create: `course_project/src/app/preprocessing_service.py`, `course_project/tests/test_inference_readiness.py`
- Keep untouched: `course_project/src/app/csv_validator.py`, `course_project/tests/test_app_csv_validator.py`

**Interfaces:**
- Consumes: `PRSAValidator` (`src/app/csv_validator.py`), `ScalerBundle` (`src/app/asset_registry.py`), `imputation_stats_wp01.json` (`station_medians`, `global_medians`, `station_wd_mode`).
- Produces:
  - `PreprocessingContractError(ValueError)` with `error_code: str` and `details: Dict[str, Any]` (zero `assert` statements!).
  - `InferenceReadinessGate`: `.evaluate(df: pd.DataFrame, station: str, origin_iso: str, requested_horizon: int) -> Tuple[InferenceReadinessReport, pd.DataFrame]` (filters `timestamp <= t₀` FIRST in `Asia/Shanghai` before every check!).
  - `CausalInferencePreprocessor(scalers: ScalerBundle, imputation_stats: Dict[str, Any])`: `.build_inference_tensor(df_le_t0: pd.DataFrame, readiness: InferenceReadinessReport, station: str, origin_iso: str) -> PreparedInferenceWindow` (contains `tensor: np.ndarray` `[1, 96, 31]` or `[1, 96, 1]`, `history_timestamps`, `history_pm25_raw`, `meteorology_at_origin`, `feature_mode`, `effective_horizon`, `preprocessing_version = "prep_v1_wp01_causal_upload"`).

- [ ] **Step 1: Write failing tests in `course_project/tests/test_inference_readiness.py`**

Cover all mandatory `V2` & Review Focus #2 assertions:
- **4 Codex counterexamples:** (1) 1 row/day (96 rows, fails `observed_pm25_hours < 72`); (2) 1 row/15-min (`INVALID_HOURLY_CADENCE`); (3) all-`NaN` `PM2.5`; (4) all-`Infinity` `PM2.5` (`NON_FINITE_IN_WINDOW`).
- **Off-grid timestamp (`:30`) `<= t₀`** → `inference_ready == False`, `error_code == "INVALID_HOURLY_CADENCE"`.
- **Invalid `wd` token (`"UNKNOWN_WIND"`) `<= t₀`** → strictly rejected (`inference_ready == False`, `error_code == "INVALID_WIND_TOKEN"` — NO fallback to Univariate!).
- **Pre-boundary `±Infinity` isolation:** `t₀ - 96h = +inf`, `t₀ - 95h = NaN`, `t₀ - 97h = 42.0` → carries `42.0` (NOT `inf`!), `pre_boundary_non_finite_excluded_count == 1`, output tensor 100% finite.
- **Left-boundary carry-over:** valid observation at `t₀ - 96h` fills missing `t₀ - 95h` via pre-slice `ffill()` before slicing 96h.
- **Unknown external station fallback:** uses `global_medians` and exact `"NW"` wind mode (matching WP01 `preprocess.py:126`).
- **Perturbation invariance with fixed `t₀`:** adding off-grid `:30`, duplicate timestamps, `Inf`, and invalid `wd` strictly **after `t₀`** leaves **BOTH `InferenceReadinessReport` AND `[1, 96, 31]` / `[1, 96, 1]` tensor bit-identical**!
- **Univariate fallback path:** CSV with only `PM2.5` + timestamps + 4 missing cells `<= t₀` → `feature_mode == "univariate_fallback"`, `effective_horizon == 24`, tensor shape `(1, 96, 1)` finite, imputed via causal `ffill()` + WP01 `pm2.5` train median.
- **BOM + mixed-case + CRLF CSV (Review Focus #2):** `\ufeffYear,Month,Day,Hour,Pm2.5,Pm10,...,WD\r\n` parses cleanly as `multivariate` `D=31`.
- **No `assert` in production code:** AST scan of `src/app/preprocessing_service.py` asserts `0` `ast.Assert` nodes.

- [ ] **Step 2: Run failing tests**

Run: `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_inference_readiness.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/app/preprocessing_service.py`**

Implement `InferenceReadinessGate` and `CausalInferencePreprocessor` adhering strictly to the spec §3.4 order: parse timestamps to `Asia/Shanghai` → select station & filter `<= t₀` → cadence/off-grid/duplicate/wd/in-window-Inf checks → raw 96h grid coverage check (`pm2.5` at `t₀`, `>= 72/96`, max gap `<= 12h`) → isolate pre-boundary `±Infinity` → extract left-boundary carry-over → reindex 96h & `ffill` → WP01 `station_medians.fillna(global_medians)` & `station_wd_mode.get(st, "NW")` → cyclic/one-hot encode → `s1 -> s2` (or `s2_uni`) → explicit `np.isfinite` guard raising `PreprocessingContractError`.

- [ ] **Step 4: Run tests and verify pass**

Run: `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_app_csv_validator.py course_project/tests/test_inference_readiness.py -v`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add course_project/src/app/preprocessing_service.py course_project/tests/test_inference_readiness.py
git commit -m "[BPM25_T0501] feat(app): cai dat InferenceReadinessGate va CausalInferencePreprocessor chong leakage"
```

---

### Task 4: Torch-Free Inference Engine Architecture (`engine_base`, `onnx_engine`, `pytorch_engine`, `engine_factory`)

**Files:**
- Create: `course_project/src/app/engine_base.py`, `course_project/src/app/onnx_engine.py`, `course_project/src/app/pytorch_engine.py`, `course_project/src/app/engine_factory.py`, `course_project/tests/test_torch_free_import.py`

**Interfaces:**
- Consumes: `AssetRegistry`, `ScalerBundle`.
- Produces:
  - `InferenceOutputError(RuntimeError)` & `ModelNotServableError(RuntimeError)` (`engine_base.py`).
  - `BaseForecastEngine(ABC)`: `.engine_name: str`, `.predict(model: str, mode: str, horizon: int, variant: str, station: Optional[str], x_scaled: np.ndarray) -> ForecastExecutionResult` (`values_ugm3: List[float]`, `values_z: np.ndarray`, `serving_variant: str`, `latency_ms: float`), `.loaded_keys() -> List[str]`.
  - `OnnxForecastEngine(BaseForecastEngine)`: zero `torch`, `threading.Lock`, LRU `maxsize = int(os.getenv("OBSERVATORY_MAX_CACHED_SESSIONS", "2"))`, **evict + `del` + `gc.collect()` BEFORE instantiating new `ort.InferenceSession`**, `SessionOptions(intra_op=2, inter_op=1, ORT_SEQUENTIAL, enable_cpu_mem_arena=False, enable_mem_pattern=False)`.
  - `FixedIndexProbSparseAttention(nn.Module)` & `FullKeyEq4ProbSparseAttention(nn.Module)` & `patch_informer_deterministic(model: nn.Module, adapter_name: str) -> nn.Module` & `PyTorchForecastEngine(BaseForecastEngine)` (`pytorch_engine.py`, lazy-imported only).
  - `ForecastEngineFactory.create(registry: AssetRegistry, engine_mode: str = "auto") -> Optional[BaseForecastEngine]`.

- [ ] **Step 1: Write failing tests in `course_project/tests/test_torch_free_import.py`**

Assert:
- Importing `engine_base`, `onnx_engine`, `engine_factory` and constructing `ForecastEngineFactory.create(registry, engine_mode="onnx")` leaves `"torch" not in sys.modules`.
- Evict-before-load invariant (Review Focus #4): mock `ort.InferenceSession` constructor with a live-session counter and `maxsize=2`; sequentially invoking 4 distinct model keys asserts `peak_live_sessions <= 2` (old session deleted BEFORE new constructor runs!).
- Non-finite model output raises `InferenceOutputError` (`NON_FINITE_MODEL_OUTPUT`) with zero `assert` nodes in `onnx_engine.py` and `pytorch_engine.py`.
- Requesting a model key with `servable == False` raises `ModelNotServableError` on BOTH `OnnxForecastEngine` and `PyTorchForecastEngine`.

- [ ] **Step 2: Run failing tests**

Run: `course_project/.venv-runtime/Scripts/python.exe -m pytest course_project/tests/test_torch_free_import.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `engine_base.py`, `onnx_engine.py`, `pytorch_engine.py`, and `engine_factory.py`**

In `pytorch_engine.py`, implement both `FixedIndexProbSparseAttention` (fixed `seed=42` `index_sample` buffer of shape `(L_Q, U_part)`, `M = max - sum/L_K`, `topk(u, sorted=True)`, `torch.gather` + `torch.scatter`) and `FullKeyEq4ProbSparseAttention` (full `Q @ K^T`, `M = max - mean`, `topk(u, sorted=True)`, `gather` + `scatter`), replacing ONLY encoder `ProbSparseAttention` modules in-place after `load_state_dict(..., strict=True)`. Inverse-transform `y_ugm3 = np.clip(y_z * scale + mean, 0.0, None)` after verifying `np.isfinite(y_z).all()`.

- [ ] **Step 4: Run tests in BOTH `.venv-runtime` (torch-free!) and `.venv` (full)**

Run: `course_project/.venv-runtime/Scripts/python.exe -m pytest course_project/tests/test_torch_free_import.py -v && course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_torch_free_import.py -v`
Expected: ALL PASS in both environments.

- [ ] **Step 5: Commit**

```bash
git add course_project/src/app/engine_base.py course_project/src/app/onnx_engine.py course_project/src/app/pytorch_engine.py course_project/src/app/engine_factory.py course_project/tests/test_torch_free_import.py
git commit -m "[BPM25_T0502] feat(app): tach engine suy luan ONNX khong torch va PyTorch fallback co LRU evict-before-load"
```

---

### Task 5: Offline Asset Preparation, 17/17 Informer Drift Gate & Release Gate (`V1`, `V3`)

**Files:**
- Create: `course_project/scripts/prepare_observatory_assets.py`, `course_project/tests/test_inference_parity.py`
- Generated (gitignored): `course_project/outputs/onnx/*.onnx`, `course_project/outputs/onnx/onnx_manifest.json`, `course_project/outputs/web_cache/telemetry_test.parquet`, `smog_episodes.json`, `imputation_stats_wp01.json`, `xai_interactive.json`

**Interfaces:**
- Consumes: `src/app/pytorch_engine.py`, `src/app/onnx_engine.py`, `src/app/data_repository.py`, `src/xai/ig_explainer.py`, `data/raw/PRSA_Data_*.csv`, `data/preprocess/{dev,test}.csv`, `outputs/checkpoints/{global,stations}/*`, `outputs/reports/ig_smog_spikes_attribution.json`.
- Produces:
  - `ObservatoryAssetBuilder` (`scripts/prepare_observatory_assets.py`):
    - `.evaluate_informer_drift_gate() -> InformerDriftGateResult` (evaluates BOTH Candidate A & B on all 17 Informer checkpoints using `dev.csv` ONLY, `N_eval=256` global / `128` station, `K=10`, `orig_seeds=101..110`, estimand `E_mse_orig`, fail-closed cross-fail rule).
    - `.select_informer_adapter(per_ckpt_results: Dict[str, Dict[str, float]]) -> AdapterSelectionDecision` (pure function testable with synthetic cross-fail & tie-break fixtures!).
    - `.evaluate_release_gate(expected_keys: List[str], records: Dict[str, CheckpointManifestEntry]) -> ReleaseGateSummary` (pure function: V1 passes iff `set(passed_keys) == set(expected_keys)` and zero `failed`/`missing`/`skipped`!).
    - `.export_and_verify_onnx()` (exports `expected_release_keys`, checks parity `< 1e-4` z-score on 3 profiles + separate Encoder/Decoder check, computes SHA-256).
    - `.build_imputation_stats_wp01()`, `.build_telemetry_and_episodes()`, `.build_reconstructed_xai_json()` (with full V3 provenance & honest checks).

- [ ] **Step 1: Write failing tests in `course_project/tests/test_inference_parity.py`**

Include:
- **Pure logic tests (run fast):**
  - Cross-fail A/B fixture (A fails X / passes Y; B passes X / fails Y) → `informer_release_blocked == True`, `selected_informer_adapter is None`, all 17 Informer `servable == False`.
  - Tie-break fixture (A & B both `<= +2.0%`, equal `mean(|drift_pct|)`) → selects `"FixedIndexProbSparse"`.
  - V1 vacuous-denominator regression fixtures: (a) 1 key in `expected_release_keys` missing/export-failed while all remaining published keys pass → `release_gate.passed == False`; (b) 1 key has `parity_status == "failed"` or `"skipped"` while all `servable == True` pass → `release_gate.passed == False`.
- **Live artifact integration tests (after running `prepare_observatory_assets.py`):**
  - Verifies `onnx_manifest.json` `release_gate_summary.passed == True`, `set(passed_keys) == set(expected_release_keys)`, `failed_keys == missing_keys == skipped_keys == []`.
  - Runs 100% of `expected_release_keys` across 3 profiles (`dev.csv`, imputed missingness, extreme `> 300 µg/m³`), asserting `max(|y_pt - y_onnx|) < 1e-4` z-score (`< 0.00807 µg/m³`) and repeat diff `== 0.0`.
  - Verifies Informer Encoder adapter & Decoder ONNX export separately across `H ∈ {24, 48, 96, 192}` (when Informer is not blocked).
  - Verifies V3 XAI reconstruction JSON: `heatmap_sample_0.values_signed` shape `(15, 96)`, finite, signed, `aggregate_30_vs_archived_json_max_abs_diff < 1e-3`, `is_reconstructed == True`.

- [ ] **Step 2: Run failing pure-logic tests**

Run: `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_inference_parity.py -k "cross_fail or tie_break or vacuous" -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `course_project/scripts/prepare_observatory_assets.py`**

Implement `ObservatoryAssetBuilder` in clean Vietnamese-documented OOP. Record complete per-checkpoint drift table (`E_mse_orig`, `mse_of_mean_orig`, `dev_mse_drift_pct_a`, `dev_mse_drift_pct_b`, `mean_abs_diff_ugm3`, `max_abs_diff_ugm3`) in `onnx_manifest.json`. Ensure `xai_interactive.json` records `input_test_csv_sha256`, `checkpoint_sha256`, `python_version`, `torch_version`, `captum_version`, `device`, `sample_station`, `window_start_iso`, `window_end_iso`, `target_first_hour_iso`, `is_reconstructed: True`.

- [ ] **Step 4: Run `prepare_observatory_assets.py` on real local artifacts and inspect `Informer` drift gate outcome**

Run: `course_project/.venv/Scripts/python.exe course_project/scripts/prepare_observatory_assets.py`
Check `onnx_manifest.json`:
- If `informer_release_blocked == True`: **PAUSE per spec §3.2 Nhánh 2** and report per-checkpoint A/B drift numbers to the user before proceeding to VPS go-live!
- If `informer_release_blocked == False` (68/68 expected keys exported & passed): verify `release_gate_summary.passed == True`.

- [ ] **Step 5: Run full `tests/test_inference_parity.py`**

Run: `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_inference_parity.py -v`
Expected: ALL PASS (`V1` + `V3` verified).

- [ ] **Step 6: Commit**

```bash
git add course_project/scripts/prepare_observatory_assets.py course_project/tests/test_inference_parity.py
git commit -m "[BPM25_T0502] feat(scripts): bo xuat ONNX, cong drift 17 Informer, parity V1 va cache XAI V3"
```

---

### Task 6: Bounded Concurrency ASGI Middleware & FastAPI Application (`V6` App-Layer Invariants)

**Files:**
- Create: `course_project/src/app/concurrency.py`, `course_project/src/app/api.py`, `course_project/tests/test_api_endpoints.py`

**Interfaces:**
- Consumes: `ObservatoryConfig`, `schemas.py`, `AssetRegistry`, `TelemetryRepository`, `SmogEpisodeCatalog`, `ArenaMetricsRepository`, `XAIRepository`, `PRSAValidator`, `InferenceReadinessGate`, `CausalInferencePreprocessor`, `ForecastEngineFactory`.
- Produces:
  - `BoundedComputeGate(max_waiting=4, wait_timeout=15.0, body_read_timeout=10.0, compute_timeout=30.0, max_upload_bytes=5*1024*1024)` + `SingleWorkerComputeExecutor` (`ThreadPoolExecutor(max_workers=1)`) + `ComputeAdmissionMiddleware` (Pure ASGI middleware wrapping `/api/forecast/*` and `/api/csv/audit`).
  - `ObservatoryAppFactory.create_app(config: Optional[ObservatoryConfig] = None) -> FastAPI` and module-level `app = ObservatoryAppFactory.create_app()`.
  - All 12 REST endpoints per spec §3.5 + SPA fallback serving `web/dist/` when present.

- [ ] **Step 1: Write failing tests in `course_project/tests/test_api_endpoints.py`**

Include tests for:
- **All 12 endpoints happy path** (with real local assets): `/api/health`, `/api/stations`, `/api/episodes`, `/api/map/frame`, `/api/map/episode/{id}`, `/api/forecast/station` (including boundary `test_end` → `observed_gt_count=0`, `mae=None`, `kpi_unavailable_reason="no_observed_ground_truth_in_window"`, Review Focus #3), `/api/csv/audit`, `/api/forecast/csv` (multivariate + univariate fallback), `/api/forecast/csv/sample`, `/api/xai/summary`, `/api/xai/figures/shap_global_importance.png` (200) & traversal `../../configs/default.yaml` (404, Review Focus #5), `/api/arena/metrics`.
- **Upload caps (Review Focus #1):** `Content-Length > 5 MiB` → `413` before `receive()`; **chunked upload with NO `Content-Length` exceeding `5 MiB`** → aborted during stream with `413` and slot freed cleanly; `> 50,000` rows → `422`.
- **Tier 0 zero-mount & Tier 2 missing-mask (`V4(d)`):** zero-mount returns `200` on `/api/health`, `/api/stations` (`test_stats: null`), `/api/csv/audit` (`runtime_inference_available: false`), `/api/xai/summary` (`interactive_matrix: null`), `/api/arena/metrics`, and `503` on `/api/forecast/*`; Tier 2 without parquet & without `data/raw/` returns `200` on `/api/forecast/station` with `observed_mask_available: false`, `ground_truth[i].is_observed: null`, `observed_gt_count: null`, `mae: null`, `rmse: null`, `kpi_unavailable_reason: "observed_mask_source_unavailable"`.
- **Allowlist blocking:** direct request for blocked `"informer"` returns `503` (`MODEL_NOT_SERVABLE`) in both ONNX and PyTorch modes.
- **V6 Positive-Synchronization Barrier Tests (with explicit wait timeouts & `finally` barrier cleanup per Codex's note!):**
  - (a) Timeout/disconnect during body read → buffer freed, slot released, next request succeeds.
  - (b) Queue overflow (`> 4` waiting) & `wait_timeout` expiry → `429` (`X-Overload-Source: app-compute-gate`).
  - (c) Native phase `504` timeout AND `http.disconnect` with monotonic event log (`A_timeout_or_disconnect_entered`, `A_cleanup_entered`, `A_cleanup_done`, `B_admission_waiting`, `B_first_receive`, `B_worker_submitted`): hold A in cleanup barrier, `await asyncio.wait_for(B_admission_waiting.wait(), timeout=2.0)`, assert `B_receive_called == False`, `B_worker_submitted == False`, `peak_active_work == 1`; for disconnect also assert `cancel_event.is_set() == True` before `compute_timeout` and no `504` emitted to A; release barrier in `finally` → assert `A_cleanup_done < B_first_receive` and `A_cleanup_done < B_worker_submitted`.
  - (d) **Mutation self-check test:** deliberately run a buggy gate that releases the slot in the timeout handler before `A_cleanup_done`, wrapped with bounded timeouts so it never hangs if B passes straight through without emitting `B_admission_waiting` → assert the barrier check FAILS as expected!
- **Torch-free API smoke test** (run inside `.venv-runtime`): import `src.app.api`, hit `GET /api/health`, assert `"torch" not in sys.modules`.

- [ ] **Step 2: Run failing tests**

Run: `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_api_endpoints.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `src/app/concurrency.py` and `src/app/api.py`**

Key implementation details pinned by spec §3.3:
- `ComputeAdmissionMiddleware` intercepts `/api/forecast/` and `/api/csv/audit` at pure ASGI layer BEFORE FastAPI parses multipart/body.
- Reads body in `64 KiB` chunks inside the held compute slot with `body_read_timeout = 10s` and hard `5 MiB` cap, then feeds the bounded in-memory bytes via a replay `receive` wrapper to the downstream FastAPI app while keeping `disconnect_watcher` listening on the real ASGI `receive()` for `http.disconnect` during native execution.
- Native work executes inside `SingleWorkerComputeExecutor` (`ThreadPoolExecutor(max_workers=1)`) checking `cancel_event` between parse, preprocess, and each sequential model; slot releases ONLY inside `work_task`'s `finally` AFTER worker returns + `del` + `gc.collect()`.

- [ ] **Step 4: Run tests in BOTH `.venv` and torch-free `.venv-runtime`**

Run: `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/test_api_endpoints.py -v && course_project/.venv-runtime/Scripts/python.exe -m pytest course_project/tests/test_api_endpoints.py -k "not pytorch" -v`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add course_project/src/app/concurrency.py course_project/src/app/api.py course_project/tests/test_api_endpoints.py
git commit -m "[BPM25_T0501] feat(api): xay dung FastAPI REST API va ComputeAdmissionMiddleware bao toan slot RAM"
```

---

### Task 7: Frontend Scaffold, Atmospheric Design System & Typed API Client

**Files:**
- Create: `course_project/web/package.json`, `course_project/web/tsconfig.json`, `course_project/web/vite.config.ts`, `course_project/web/index.html`, `course_project/web/src/index.css`, `course_project/web/src/types/observatory.ts`, `course_project/web/src/api/client.ts`, `course_project/web/src/data/beijingBasemap.ts`, `course_project/web/src/components/TopNav.tsx`, `course_project/web/src/App.tsx`, `course_project/web/src/main.tsx`

**Interfaces:**
- Consumes: REST API `/api/*` from Task 6 (Vite dev proxy `/api -> http://127.0.0.1:8501`).
- Produces:
  - TypeScript interfaces in `web/src/types/observatory.ts` mirroring `src/app/schemas.py` 1-to-1.
  - Typed `observatoryApi` client (`web/src/api/client.ts`) with clean error parsing (`413`, `422`, `429`, `503`, `504`).
  - `BEIJING_BASEMAP` (`web/src/data/beijingBasemap.ts`): Equirectangular projection helper `projectLatLon(lat, lon, width, height)` over `[39.75°N–40.45°N, 116.05°E–116.80°E]` with `cos(40.05°)` correction, plus schematic Yanshan/Xishan mountain contours & urban ring roads explicitly labeled as schematic reference contours.
  - CSS design tokens in `web/src/index.css` (`#070B14`, `#0E1626`, `#162238`, `Be Vietnam Pro`, `IBM Plex Mono`, `tabular-nums`, half-open `pm25_severity_band` palette, fixed 4-model colors).

- [ ] **Step 1: Initialize Vite + React 19 + TypeScript + Tailwind CSS v4 + ECharts + Phosphor Icons in `course_project/web/`**

Create `package.json`, install dependencies via `npm install` (`react`, `react-dom`, `echarts`, `@phosphor-icons/react`, `tailwindcss`, `@tailwindcss/vite`, `typescript`, `vite`, `@vitejs/plugin-react`), configure Google Fonts or local font faces (`Be Vietnam Pro` + `IBM Plex Mono`) in `index.html`/`index.css`, and configure `vite.config.ts` proxy `/api -> http://127.0.0.1:8501`.

- [ ] **Step 2: Implement `types/observatory.ts`, `api/client.ts`, `data/beijingBasemap.ts`, `TopNav.tsx`, and `App.tsx` shell**

`App.tsx` fetches `/api/health` and `/api/stations` on mount, renders a crisp top navigation bar with 4 workspace tabs (`Map & Forecast`, `XAI Lab`, `Model Arena`, `CSV Sandbox`), live engine/capability status pill, and graceful empty/loading/error states.

- [ ] **Step 3: Verify TypeScript compilation and production build**

Run: `cd course_project/web && npx tsc --noEmit && npm run build`
Expected: `0` TypeScript errors, clean `web/dist/` bundle emitted.

- [ ] **Step 4: Commit**

```bash
git add course_project/web/package.json course_project/web/package-lock.json course_project/web/tsconfig.json course_project/web/vite.config.ts course_project/web/index.html course_project/web/src/
git commit -m "[BPM25_T0501] feat(web): khoi tao React Vite Tailwind ECharts Observatory shell va API client"
```

---

### Task 8: Tab 1 — Beijing Atmospheric Map (Canvas Wind Field + Replay) & Multi-Model Forecast Studio (`T0502`)

**Files:**
- Create: `course_project/web/src/components/BeijingAtmosphereMap.tsx`, `course_project/web/src/components/ForecastChart.tsx`, `course_project/web/src/components/KpiStrip.tsx`, `course_project/web/src/views/MapForecastView.tsx`
- Modify: `course_project/web/src/App.tsx`

**Interfaces:**
- Consumes: `observatoryApi.getEpisodes()`, `getEpisodeFrames()`, `getMapFrame()`, `forecastStation()`, `projectLatLon()`, `BEIJING_BASEMAP`.
- Produces: Complete interactive Tab 1 workspace fulfilling `T0502`.

- [ ] **Step 1: Implement `BeijingAtmosphereMap.tsx`**

Build:
- Layered SVG schematic Beijing basin basemap (ring roads, Yanshan/Xishan mountain contours, schematic footnote, and coordinate verification footnote from `StationMetadata.verification_status`).
- Overlaid HTML5 Canvas wind particle field (~180 particles interpolated via IDW on Cartesian `(u, v)` vectors from stations with observed wind) with explicit **Pause/Resume Wind** button, automatic pause under `prefers-reduced-motion: reduce`, and clean `requestAnimationFrame` teardown when unmounted or hidden.
- 12 clickable glowing station markers colored by `pm25_severity_band` (with clear "Thiếu quan trắc" state when `regional_mean_pm25 == null`), hover tooltip (`PM2.5`, `TEMP`, `DEWP`, `WSPM`, `wd`), and **Smog Episode Replay Bar** (`ep01..ep0k`, Play/Pause, `0.5x / 1x / 2x`, 73-frame slider, manual timestamp picker fallback if `actual_episode_count == 0`).

- [ ] **Step 2: Implement `ForecastChart.tsx` and `KpiStrip.tsx`**

Build:
- Multi-series Apache ECharts line chart: 96h history (`#F8FAFC` solid), vertical `t₀` markLine, soft background markArea above `150 µg/m³` Smog Spike threshold (explicitly labeled as hourly PM2.5 threshold, NOT 24h AQI), up to 4 overlaid forecast models (`PatchTST #38BDF8`, `Informer #A78BFA`, `DLinear #34D399`, `LSTM #FB923C`), optional Ground Truth (`#94A3B8` dotted), interactive `dataZoom` & rich tooltip.
- `KpiStrip`: PM2.5 at `t₀`, peak predicted PM2.5 & timestamp, predicted hours `>= 150 µg/m³`, meteorology card (`TEMP`, `DEWP`, `PRES`, `WSPM`, `wd`), and MAE/RMSE card that distinguishes:
  - `observed_mask_available && observed_gt_count > 0` → shows numeric MAE/RMSE + `(observed_gt_count / H giờ quan trắc thật)`
  - `kpi_unavailable_reason === "no_observed_ground_truth_in_window"` → `"N/A (0 giờ quan trắc thật)"`
  - `kpi_unavailable_reason === "observed_mask_source_unavailable"` → `"N/A (Thiếu nguồn mặt nạ quan trắc thô)"`
- Serving variant badge clarifying `Informer_DeterministicServing` (and locked/disabled state with reason if `Informer` is blocked by manifest).

- [ ] **Step 3: Wire `MapForecastView.tsx` into `App.tsx` (including Tier 0 graceful mount hint when `capabilities.map_replay == false`)**

Controls: station selector (synced with map click), `t₀` selector, horizon pills (`24 | 48 | 96 | 192`), 4-model multi-select, `Global Pretrained` vs `Station Fine-Tuned` toggle (disabled with tooltip when `H > 24`), `Show Ground Truth` toggle.

- [ ] **Step 4: Build and verify zero TypeScript/Vite errors**

Run: `cd course_project/web && npx tsc --noEmit && npm run build`
Expected: `0` errors.

- [ ] **Step 5: Commit**

```bash
git add course_project/web/src/
git commit -m "[BPM25_T0502] feat(web): hoan thien Tab 1 Ban do Khi quyen Bac Kinh va Bieu do Du bao da mo hinh"
```

---

### Task 9: Tab 2 (XAI Glass-Box Lab), Tab 3 (Model Arena), Tab 4 (CSV Sandbox) & Browser QA (`T0501`, `T0504`, `V5`)

**Files:**
- Create: `course_project/web/src/components/XaiWindRose.tsx`, `course_project/web/src/components/XaiHeatmap.tsx`, `course_project/web/src/views/XaiLabView.tsx`, `course_project/web/src/views/ModelArenaView.tsx`, `course_project/web/src/views/CsvSandboxView.tsx`
- Modify: `course_project/web/src/App.tsx`

**Interfaces:**
- Consumes: `observatoryApi.getXaiSummary()`, `getArenaMetrics()`, `auditCsv()`, `forecastCsv()`, `forecastCsvSample()`.
- Produces: Complete 4-tab Observatory frontend passing `V5` visual verification on Desktop & Mobile.

- [ ] **Step 1: Implement Tab 2 (`XaiWindRose.tsx`, `XaiHeatmap.tsx`, `XaiLabView.tsx`)**

Include:
- Prominent **Archived WP04 Provenance & Audit Banner** displaying `warning_banner`, `wp04_seed (42)` vs `serving_canonical_patchtst_h24_seed (1024)`, `preprocessing_version`, `checkpoint_sha256`, and `convergence_delta_note`.
- `XaiWindRose.tsx`: Interactive 16-direction ECharts Polar Bar switching between `IG Smog Spikes` and `SHAP Global`.
- `XaiHeatmap.tsx`: Signed `[15, 96]` ECharts Heatmap (`RdBu_r` diverging scale, X-axis `t-96h..t-1h`), explicitly tagged as *Bản tái lập tương tác từ `run_t0402_pipeline`* with reconstruction provenance metadata (and hidden gracefully with clear notice when `interactive_matrix == null` in Tier 0).
- SHAP Top-15 bar + 4 domain groups + 96h temporal curve + explicit Cohort-A (`30 mẫu IG, y[:,0]>150`) vs Cohort-B (`1,021 mẫu RQ3, any(y[0:24]>150)`) separation + Lightbox modal for all 10 original WP04 PNGs (`/api/xai/figures/{filename}`).

- [ ] **Step 2: Implement Tab 3 (`ModelArenaView.tsx`)**

Include:
- Display unit switch (`Chuẩn hóa (z-score)` vs `Vật lý (µg/m³)` — displaying exact `(µg/m³)²` for MSE!).
- Panel RQ1 (`ablation2_multi_horizon`): multi-horizon degradation curves (`H=24..192`) with error bars (`n_seeds=3`, `supports_error_bars=true`).
- Panel RQ2 (`ablation3_probsparse_vs_full`): Pareto scatter (`Train Time` vs `MSE`, bubble = `Peak VRAM`) + ProbSparse vs Full comparison labeled explicitly `wp03_stochastic_probsparse_training` vs `wp03_full_attention_training`.
- Panel RQ2 (`finetune_by_model` & `finetune_by_station`): 12-station × 4-model MSE improvement heatmap (`PatchTST 12/12`, `Informer 9/12`) with **zero error bars** (`n_seeds=1`, `supports_error_bars=false`).
- Panel RQ3 (`ablation1_multivar_vs_univar`): grouped bar contrasting `multivariate (s2)` vs `univariate (s2_uni)` at `H=24`.

- [ ] **Step 3: Implement Tab 4 (`CsvSandboxView.tsx`)**

Include:
- Drag-and-drop `.csv` upload (client-side pre-check `<= 5 MiB`) + 1-click **Dùng mẫu PRSA thực tế (chỉ đọc)** button (enabled iff `capabilities.csv_sample_available`).
- Immediate `POST /api/csv/audit` rendering `ValidationReport` (`audit_valid`) + `InferenceReadinessReport` (`data_readiness.inference_ready` separated clearly from `runtime_inference_available`).
- Run real forecast via `POST /api/forecast/csv` → renders ECharts 96h + forecast chart, prominent badge for `Multivariate D=31` vs `Univariate Fallback D=1 (H=24)` (listing `missing_or_sparse_covariates`), structured handling of `413`/`422`/`429`/`503`/`504`, and CSV/JSON result download buttons.

- [ ] **Step 4: Build & perform live local Browser Visual Verification (`V5`)**

Run `cd course_project/web && npx tsc --noEmit && npm run build`. Start local backend (`course_project/.venv-runtime/Scripts/python.exe -m uvicorn src.app.api:app --app-dir course_project --host 127.0.0.1 --port 8501`) and inspect all 4 tabs on Desktop (`1440×900`) and Mobile (`390×844`) — verify zero console errors, contrast readability, wind pause / `prefers-reduced-motion`, KPI `N/A` states, and XAI Lightbox.

- [ ] **Step 5: Commit**

```bash
git add course_project/web/src/
git commit -m "[BPM25_T0504] feat(web): hoan thien Tab 2 XAI Glass-Box, Tab 3 Model Arena va Tab 4 CSV Sandbox"
```

---

### Task 10: Multi-Stage Docker Packaging (`T0503`) & 3-Tier Verification (`V4`)

**Files:**
- Create: `course_project/Dockerfile`, `course_project/.dockerignore`

**Interfaces:**
- Consumes: `web/`, `requirements-runtime.txt`, `requirements.txt`, `src/`, `configs/`, `training_loop.py`, `train_baseline.py`, `utils_metrics.py`, `outputs/reports/`, `outputs/ablation/`, `docs/reports/WP04_Summary_261123_2140.md`.
- Produces: Standalone Docker image `beijing-pm25-deeplearning:latest` supporting `ARG ENGINE=onnx` (default) and `ARG ENGINE=pytorch`, passing `V4(a)(b)(c)(d)`.

- [ ] **Step 1: Write `course_project/.dockerignore` and multi-stage `course_project/Dockerfile`**

- Stage 1 (`node:20-alpine`): `npm ci && npm run build` inside `/build/web`.
- Stage 2 (`python:3.12-slim`): `ARG ENGINE=onnx`; installs `requirements-runtime.txt` when `ENGINE=onnx`, or installs CPU PyTorch wheel + `requirements-runtime.txt` when `ENGINE=pytorch`; copies `src/`, `configs/`, `training_loop.py`, `train_baseline.py`, `utils_metrics.py`, `docs/reports/WP04_Summary_261123_2140.md`, `outputs/reports/`, `outputs/ablation/`, and `/build/web/dist` → `/app/web/dist`; sets `ENV OBSERVATORY_ENGINE=${ENGINE}`, `EXPOSE 8501`, `HEALTHCHECK` on `http://127.0.0.1:8501/api/health`, `CMD ["uvicorn", "src.app.api:app", "--host", "0.0.0.0", "--port", "8501", "--workers", "1", "--limit-concurrency", "16"]`.

- [ ] **Step 2: Build and verify ALL 3 Docker tiers (`V4(b)(c)(d)`)** *(ensure Docker Desktop daemon is running)*

- **Build ONNX image:** `docker build -t beijing-pm25-deeplearning:latest course_project/`
- **Tier 0 (zero-mount):** `docker run -d --name obs-t0 -p 8501:8501 beijing-pm25-deeplearning:latest` → verify `GET /api/health` 200, `GET /api/stations` 200 (`test_stats: null`), `POST /api/csv/audit` 200 (`runtime_inference_available: false`), `GET /api/xai/summary` 200 (`interactive_matrix: null`), `GET /api/arena/metrics` 200, `POST /api/forecast/station` 503 → stop & remove `obs-t0`.
- **Tier 1 (ONNX full mount & corrupted manifest):** mount `-v .../outputs:/app/outputs -v .../data:/app/data` → verify `manifest_verified: true`, real `POST /api/forecast/station` & `POST /api/forecast/csv` returning finite `µg/m³`; test corrupted manifest hash → verify `manifest_verified: false` & `503` on forecast.
- **Tier 2 (`ENGINE=pytorch` full mount & degraded missing-mask `V4(d)`):** `docker build --build-arg ENGINE=pytorch -t beijing-pm25-deeplearning:pytorch course_project/`; test full mount → `engine == "pytorch"` + real forecast; test degraded mount (`.pt` + `onnx_manifest.json` + 3 scalers + `data/preprocess/test.csv`, **omitting `telemetry_test.parquet` and `data/raw/`**) → call `POST /api/forecast/station` → assert `HTTP 200`, `observed_mask_available == False`, `ground_truth[i].is_observed is None`, `observed_gt_count is None`, `mae is None`, `rmse is None`, `kpi_unavailable_reason == "observed_mask_source_unavailable"`, and `/api/health` reports `map_replay: false`, `observed_gt_kpi: false`, `live_inference: true`.

- [ ] **Step 3: Commit**

```bash
git add course_project/Dockerfile course_project/.dockerignore
git commit -m "[BPM25_T0503] feat(docker): dong goi multi-stage Dockerfile ho tro ONNX/PyTorch va 3 cap khoi dong"
```

---

### Task 11: Linux Runtime Benchmark & Live VPS Deployment on `https://pm25.joiboi.app` (`V6`)

**Files:**
- Create: `course_project/deploy/nginx-pm25.conf`, `course_project/deploy/pm25-observatory.service`, `course_project/scripts/benchmark_runtime.py`, `course_project/scripts/deploy_vps.sh`

**Interfaces:**
- Consumes: built `web/dist/`, Python `src/app/`, `outputs/onnx/`, `outputs/web_cache/`, 3 scalers (`s1`, `s2`, `s2_uni`), 1 read-only sample CSV (`PRSA_Data_Dongsi_20130301-20170228.csv`), VPS SSH (`ssh -i "D:\Misc\vps\cpa_key.pem" azureuser@20.48.29.172`).
- Produces: Live HTTPS service at `https://pm25.joiboi.app` passing full `V6` Linux + real-Nginx benchmark with zero impact on `cpa.joiboi.app` & `monitor.joiboi.app`.

- [ ] **Step 1: Author `deploy/nginx-pm25.conf`, `deploy/pm25-observatory.service`, `scripts/benchmark_runtime.py`, and `scripts/deploy_vps.sh`**

Pin exact directives from spec v3.4:
- `nginx-pm25.conf`: `server_name pm25.joiboi.app;`, static `root /opt/beijing-pm25-observatory/web_dist;`, `location /api/` with `proxy_http_version 1.1;`, `proxy_request_buffering off;`, `client_max_body_size 5M;`, `client_body_timeout 15s;`, `proxy_connect_timeout 5s;`, `proxy_send_timeout 15s;`, `proxy_read_timeout 60s;`, `proxy_pass http://127.0.0.1:8501;`.
- `pm25-observatory.service`: `MemoryHigh=220M`, `MemoryMax=256M`, `OBSERVATORY_ENGINE=onnx`, `OBSERVATORY_MAX_CACHED_SESSIONS=2`, `OBSERVATORY_ASSETS_DIR=/opt/beijing-pm25-observatory/assets`, `--workers 1 --limit-concurrency 16 --timeout-keep-alive 5`.
- `benchmark_runtime.py`: runs cold-start, 4-model `H=192`, 6-station cache churn, `~4.8 MiB` slow/chunked CSV upload, and 6-client mixed concurrent stress (directly and through live Nginx), reporting `process_peak_rss_mib` (`VmHWM`), `cgroup_memory_peak_mib` (`memory.peak`), Nginx worker RSS delta, host `MemAvailable`/`SwapUsed`, `p95_latency_ms`, and counts of `200` / `429` (`X-Overload-Source: app-compute-gate`) / `502`/`503`.

- [ ] **Step 2: Check `Informer` release gate & pre-flight VPS health before deploying**

Verify `onnx_manifest.json` `release_gate_summary.passed == True` (and if `informer_release_blocked == True`, confirm owner approval first!). Confirm `cpa.joiboi.app` and `monitor.joiboi.app` are healthy and `pm25.joiboi.app` resolves to `20.48.29.172`.

- [ ] **Step 3: Deploy to `/opt/beijing-pm25-observatory/` on VPS, enable systemd & Nginx, and run Certbot HTTPS**

Upload `app/`, `web_dist/`, `assets/{onnx,web_cache,scalers,samples}/`; create Python 3.12 `.venv` installing ONLY `requirements-runtime.txt` (verify `"torch"` absent); install systemd unit (`systemctl daemon-reload && systemctl enable --now pm25-observatory`); install `/etc/nginx/sites-available/pm25` symlink; run `sudo nginx -t && sudo systemctl reload nginx`; run `sudo certbot --nginx -d pm25.joiboi.app --non-interactive --agree-tos --register-unsafely-without-email --redirect` (or email if existing cert uses one). Immediately verify `curl -I https://cpa.joiboi.app` and `curl -I https://monitor.joiboi.app` are unaffected.

- [ ] **Step 4: Execute full `V6` benchmark on live VPS (through real Nginx HTTPS)**

Run `benchmark_runtime.py` against `https://pm25.joiboi.app` and capture systemd `memory.peak`, `/proc/<pid>/status` `VmHWM`, Nginx worker RSS, and `free -m`:
- Assert **`process_peak_rss_mib <= 240 MiB`** AND **`cgroup_memory_peak_mib <= 240 MiB`**.
- Assert `0` server `502/503` errors and clean `HTTP 429` (`X-Overload-Source: app-compute-gate`) under 6-client burst.
- Verify live `https://pm25.joiboi.app` in real browser (all 4 tabs + sample CSV forecast).

- [ ] **Step 5: Commit deployment scripts & templates**

```bash
git add course_project/deploy/ course_project/scripts/benchmark_runtime.py course_project/scripts/deploy_vps.sh
git commit -m "[BPM25_T0503] feat(deploy): bo sung cau hinh Nginx, systemd, script benchmark V6 va deploy VPS"
```

---

### Task 12: WP05 & WP06 Acceptance Evidence, Dev Logs & README Sync (`T0501`–`T0504`, `T0602`–`T0604`, `V7`)

**Files:**
- Modify: `course_project/README.md`
- Create: `course_project/docs/reports/T0501_<YYMMDD>_<HHMM>.md`, `T0502_<YYMMDD>_<HHMM>.md`, `T0503_<YYMMDD>_<HHMM>.md`, `T0504_<YYMMDD>_<HHMM>.md`, `T0602_T0603_T0604_<YYMMDD>_<HHMM>.md`, `course_project/docs/dev-logs/<YYMMDD>_<HHMM>.md`

**Interfaces:**
- Consumes: real verification outputs from `V1`–`V6` (pytest logs, `onnx_manifest.json` summary, Docker 3-tier logs, live VPS `V6` benchmark measurements, `https://pm25.joiboi.app` status).
- Produces: complete `Evidence-First` documentation complying with `AGENTS.md` §III.8 and clean `git status` (`V7`).

- [ ] **Step 1: Update `course_project/README.md` (`T0602`–`T0604`)**

Update architecture diagram, repository structure, Quickstart commands (`prepare_observatory_assets.py`, FastAPI + React dev/prod, Docker `T0503` 3-tier commands), live demo link (`https://pm25.joiboi.app`), and RQ1–RQ3 summary table grounded strictly in verified WP03/WP04/WP05 outputs.

- [ ] **Step 2: Author execution reports (`T0501`, `T0502`, `T0503`, `T0504`, `T0602`–`T0604`) and dev log using project templates**

Populate each report with real command logs, exact SHA-256 hashes, DoD verification tables, live VPS benchmark numbers, and file lists.

- [ ] **Step 3: Run final full verification & Git cleanliness check (`V7`)**

Run:
- `course_project/.venv/Scripts/python.exe -m pytest course_project/tests/ -v`
- `course_project/.venv-runtime/Scripts/python.exe -m pytest course_project/tests/test_torch_free_import.py course_project/tests/test_app_csv_validator.py course_project/tests/test_config_and_schemas.py -v`
- `git status --short` — verify ZERO `.pt`, `.onnx`, `.parquet`, `data/raw/*`, `web/node_modules/`, `web/dist/`, or `BTL02/` files are staged.

- [ ] **Step 4: Commit evidence reports & README**

```bash
git add course_project/README.md course_project/docs/reports/ course_project/docs/dev-logs/
git commit -m "[BPM25_T0604] docs(reports): hoan thien bao cao nghiem thu WP05-WP06 va dong bo README"
```

# URBANMIND Architecture

URBANMIND is a self-hosted, open-source satellite change-detection application. It provides geospatial validation, pair alignment, cloud/shadow/water/nodata masking, tiled Siamese U-Net inference, metric area calculation, quality-control reporting, and exportable GeoTIFF, GeoJSON, and PDF artifacts.

> **Scope & Terminology Note**: All outputs represent automated **predicted change** with **model-predicted probability** — never "confirmed construction" or "confidence". Automated image-change detection does not establish the cause of each change.

---

## 1. Module Boundaries

The repository enforces strict separation across three layers:

1. **`ml/` (Independent Geospatial ML Package)**
   - Owns dataset loaders, preprocessing, alignment, tiling, Siamese U-Net models, training/evaluation scripts, Colab notebook (`ml/notebooks/train_colab.ipynb`), and tiled inference (`ml.inference`).
   - Must never import `backend/`.
   - LEVIR-CD (RGB) and OSCD (Sentinel-2 multi-band) configs, band mappings, and checkpoints are kept strictly separate.
2. **`backend/` (FastAPI + SQLite + Alembic Service)**
   - Owns HTTP API endpoints (`/api/v1/*`), upload validation, SQLite persistence, job orchestration, tile/overlay serving, and report/export generation.
   - Calls ML logic **only** through the public `ml.inference` interface (wired in D4–D5).
   - Must never import `ml` training/dataset internals directly.
3. **`frontend/` (React + TypeScript Strict + Vite + Tailwind SPA)**
   - Contains **four pages only**:
     1. `New Analysis` (`/`)
     2. `Results` (`/results`, including QC tab)
     3. `History` (`/history`)
     4. `Dashboard` (`/dashboard`)
   - Communicates exclusively with `/api/v1/*` JSON/binary endpoints.

---

## 2. Database Schema (SQLite + Alembic)

MVP uses SQLite with Alembic migrations (`backend/alembic/`). PostGIS is explicitly out of scope; detected change geometries are stored as GeoJSON/WKT text.

Initial tables (`0001_initial_schema`):
- **`models`**: Index of validated registered models (`id`, `name`, `version`, `dataset`, `checkpoint_sha256`, `card_path`, `supported_bands_json`, `min_resolution_m`, `max_resolution_m`, `metrics_json`, `is_active`, `created_at`).
- **`images`**: Validated GeoTIFF upload metadata (`id`, `stored_filename`, `storage_path`, `content_type`, `file_size_bytes`, `width`, `height`, `band_count`, `dtype`, `crs`, `resolution_x`, `resolution_y`, `bounds_json`, `nodata_value`, `acquisition_date`, `created_at`).
- **`analyses`**: Change-detection jobs (`id`, `project_name`, `region_name`, `image_a_id`, `image_b_id`, `model_id`, `status`, `config_snapshot_json`, `error_message`, `started_at`, `completed_at`, `created_at`).
- **`results`**: Quantitative summary and artifact paths per analysis (`id`, `analysis_id`, `changed_ha`, `valid_area_ha`, `percent_change`, `mean_changed_probability`, `mean_valid_probability`, `prob_raster_path`, `binary_raster_path`, `qc_json_path`, `warnings_json`, `created_at`).
- **`polygons`**: Extracted change polygons per analysis (`id`, `analysis_id`, `geometry_geojson`, `geometry_wkt`, `area_ha`, `mean_probability`, `created_at`).

---

## 3. Model Registry & Colab Handoff

Model training runs on Google Colab (T4 GPU) and hands off artifacts back to the local application:

1. Training produces `best.pt`, `metrics.json`, and `config.yaml`, which are placed under `artifacts/checkpoints/<model_name>/`.
2. `scripts/register_model.py <model_name>` computes the SHA-256 digest of `best.pt`, validates bands, resolution range, and required fields, and writes the **model card JSON**.
3. **Canonical Source of Truth**: The validated model card JSON on disk is the canonical source of model artifact metadata. The SQLite `models` table acts as an indexed cache synchronized from validated cards.
4. **Integrity Clarification**: SHA-256 checksums verify file integrity against corruption or unintended modification; they do **not** provide cryptographic digital signatures.
5. The application refuses to load any checkpoint lacking a valid registered model card.

---

## 4. API Surface (`/api/v1`)

### Implemented in D1
- `GET /api/v1/health` — Returns service status, version, environment, and verifies SQLite connectivity (`SELECT 1`).

### Implemented in D5–D7
- `POST /api/v1/uploads`
- `GET /api/v1/uploads/{image_id}`
- `POST /api/v1/analyses`
- `GET /api/v1/analyses`
- `GET /api/v1/analyses/{id}`
- `GET /api/v1/analyses/{id}/results`
- `GET /api/v1/analyses/{id}/qc`
- `GET /api/v1/analyses/{id}/tiles/{layer}/{z}/{x}/{y}.png`
- `GET /api/v1/analyses/{id}/report` — Generates and returns the PDF report (ReportLab).
- `GET /api/v1/analyses/{id}/export/geotiff?kind=probability` — Exports probability raster GeoTIFF (CRS, transform, and nodata preserved).
- `GET /api/v1/analyses/{id}/export/geotiff?kind=binary` — Exports binary change mask GeoTIFF (CRS, transform, and nodata preserved).
- `GET /api/v1/analyses/{id}/export/geojson` — Exports change polygons GeoJSON with `area_ha` and `mean_probability`.
- `GET /api/v1/models` — Lists validated registered models from synchronized model cards.

For `/export/geotiff`, only `kind=probability` and `kind=binary` are valid; unsupported values are rejected with a validation error.

---

## 5. Security & Runtime Architecture

- **Hostile-input assumption**: GeoTIFF uploads are triple-validated (extension, MIME type, GDAL header), bounded in size/dimensions/bands/decompression ratio, and assigned server-generated random filenames (implemented in D2/D5).
- **Safe API responses**: Typed domain exceptions map to structured error payloads (`code`, `message`, `hint`) without exposing raw filesystem paths or stack traces.
- **HTTP hardening**: Strict CORS allowlist, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, and `Cache-Control: no-store` on `/api/*`.
- **Containerized deployment**: `docker-compose.yml` runs non-root `backend` (Python 3.11 + Uvicorn) and `frontend` (Node build -> Nginx static + `/api/` reverse proxy) services. Isolated inference worker resource limits will be added in D5 and documented in `docs/threat_model.md`.

---

## 6. Chennai Demo Data Flow (D8)

The qualitative Chennai demo is human-run on free Copernicus Sentinel-2 L2A imagery and
never fabricates accuracy metrics:

1. `scripts/acquire_sentinel.py --aoi <aoi> --start-date ... --end-date ... --max-cloud 10`
   queries the public Earth Search STAC API for low-cloud dry-season scenes.
2. The same script with `--from-local-dir <date_dir> --output-tif ... --scl-output-tif ...`
   stacks `B02/B03/B04/B08` onto a 10 m UTM 44N grid and writes `SCL` separately with
   nearest-neighbour resampling. CRS, transform, and nodata are preserved.
3. `ml/notebooks/chennai_case_study.ipynb` validates both dates, runs
   `ml.inference.run_inference` through the verified `oscd_s2` model card, and passes
   both SCL rasters for cloud/shadow/cirrus/water masking.
4. `scripts/profile_inference.py` measures tiled-inference wall-clock time, CPU
   (`tracemalloc`) memory, CUDA peak memory, and measured valid/changed area.
5. Observations and evidence are recorded in `docs/failure_gallery.md`; the canonical
   limitations note and Copernicus attribution travel with every result.


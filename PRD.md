# URBANMIND: Product Requirements Document (v3, Final)

Secure, transparent satellite change detection: upload two GeoTIFFs, get
measured, explainable, exportable results. No GIS software needed.

Solo project. 8 weeks. Free and open-source only. Training on Google Colab.
Demo region: Chennai, Tamil Nadu, India.

---

## 1. POSITIONING (scope filter)

A feature is in the MVP only if it serves one of these pillars.

1. **Reliable geospatial processing**: strict CRS validation, alignment,
   cloud/shadow/water/nodata masking, correct area math.
2. **Model transparency**: probability heatmap, excluded-pixel masks, model
   metadata, real validation metrics.
3. **Security-first architecture**: safe GeoTIFF uploads, restricted raster
   processing, resource limits, malformed-file protection.
4. **Accessible workflow**: upload, process, visualize, export in one app.

Output means "detected image change", never "confirmed construction".

## 2. USER FLOW

1. Upload Image A (earlier) and Image B (later) as GeoTIFF.
2. App validates and aligns the pair; shows metadata and any problems.
3. User picks a compatible model and starts the analysis.
4. Background job runs; progress is shown.
5. Results page: swipe slider, change overlay, stats, QC tab.
6. Export PDF, GeoTIFF (probability and binary), GeoJSON.

## 3. SCOPE

In MVP: upload + validation, alignment, cloud/shadow/water/nodata masking,
Siamese U-Net inference (tiled), probability/binary rasters, polygons,
hectares and percent change, map UI, slider, QC panel with warnings, exports,
simple PDF, job queue, security hardening, Docker Compose, tests, README.

Out of scope: PostGIS, multi-user accounts, live feeds, mobile app,
building/land-cover/road models, LEVIR-to-Sentinel-2 transfer claims,
paper-style ablation matrices, extra pages beyond the four listed.

## 4. FUNCTIONAL REQUIREMENTS

### FR1 Upload and validation
- GeoTIFF only (extension, MIME type, and GDAL header all checked)
- Limits: max file size, max width/height, max bands (configurable)
- Reject: missing CRS, no georeferencing, all-nodata, NaN/inf-only,
  decompression-bomb-like files
- Server-generated random filenames; user filenames never used as paths
- Store metadata: dims, bands, dtype, CRS, resolution, bounds, nodata,
  acquisition date (user-provided or from metadata)

### FR2 Pair alignment
- Check CRS, compute overlap, reproject B onto A's grid, resample
- Reject: insufficient overlap (configurable, default under 60%), resolution
  or bands unsupported by the chosen model, large unexplained shift
- Never compare unaligned images silently

### FR3 Masking
- Sentinel-2 L2A: use SCL band to mask cloud, cloud shadow, cirrus, water,
  nodata
- Non-Sentinel inputs: nodata mask only, with a warning
- Masked pixels excluded from predictions and from the area denominator
- Save valid_mask.tif and per-reason excluded masks

### FR4 Normalization
- One fixed normalization applied identically to both dates
  (reflectance scaling, parameters stored in config)
- No per-date histogram stretching

### FR5 Inference
- 256x256 tiles, 64 px overlap, windowed reads, padded edges
- Batched FP16 inference when CUDA available; CPU fallback (slower)
- Overlap blending (Gaussian or linear weights); no tile seams
- Outputs: probability raster, binary raster, polygons

### FR6 Postprocessing
- Threshold from model config (chosen on validation data only)
- Remove regions below a documented minimum area
- Polygon extraction, geometry validation, light simplification
- Optional NDVI-difference filter, off by default

### FR7 Measurement
- Reproject to a suitable UTM CRS (UTM 44N for Chennai) before area math
- changed_ha = changed_m2 / 10000
- percent_change = changed_area / valid_analysed_area x 100
- Mean changed-pixel probability and mean valid-region probability, labeled
  "model-predicted probability", never "confidence"

### FR8 QC and transparency (per analysis)
- Show: Image A/B, change mask, probability heatmap, valid mask, excluded
  regions by reason (cloud, shadow, water, nodata), geographic metadata,
  model version and checkpoint hash, processing config snapshot
- Derived: valid coverage %, excluded % by reason, probability histogram,
  share of detections near the threshold
- Warnings (shown in UI and PDF): low valid coverage (default under 70%),
  high cloud exclusion, large date or season gap, out-of-range resolution or
  bands, many near-threshold detections
- Saved as qc.json plus mask rasters

### FR9 Exports
- GeoTIFF: probability and binary (CRS and transform preserved)
- GeoJSON: change polygons with area_ha and mean_probability
- PDF (ReportLab): project name, analysis ID, region, dates, input metadata,
  model name/version/metrics, config, before/after, change map, hectares,
  percent, mean probability, QC summary and warnings, duration, limitations
  note, data attribution. No placeholder numbers.

### FR10 Job system
- Single in-process worker, bounded queue, one GPU/CPU job at a time
- Status: queued, processing, completed, failed
- Per-job timeout and memory ceiling; failures stored with message

## 5. NON-FUNCTIONAL REQUIREMENTS

- **Security**: see section 8
- **Reproducibility**: every training run and analysis stores config, seed,
  versions, and checkpoint hash
- **Honesty**: no metric in UI, PDF, or README unless produced by a saved
  evaluation run
- **Performance**: stable over fast; memory-bounded tiled processing
- **Portability**: `docker compose up` runs the app; no paid services

## 6. DATA AND MODELS

### Datasets (official splits only; verify licenses in docs/dataset_cards.md)
- LEVIR-CD: 0.5 m RGB, building changes. Architecture sanity check and an
  RGB high-res model option.
- OSCD: Sentinel-2, 24 city pairs (14 train, 10 test). Sentinel-2 model.
- Sentinel-2 L2A (Copernicus Data Space): Chennai demo imagery.

### Models (same architecture, separate configs)
- **Model A (levir_rgb)**: Siamese U-Net, shared ResNet34 encoder
  (ImageNet-pretrained), RGB, high-res inputs only.
- **Model B (oscd_s2)**: same, stem adapted to selected bands (start B02,
  B03, B04, B08; optional B11, B12). Pretrained RGB stem weights replicated
  and rescaled for extra channels.
- Fusion: absolute difference + concatenation per scale.
- Loss: BCE + Dice. Threshold chosen on validation only.

### Small-data plan for OSCD (the hardest part)
- Paired augmentations (flips, 90-degree rotations, brightness jitter applied
  identically to both dates)
- Hold out validation cities from the train split; early stopping
- Try frozen early encoder layers and a lighter backbone if overfitting
- 3 seeds, report mean +/- std
- If results are weak, document honestly and continue; the app's value does
  not depend on a headline F1

### Metrics
Precision, recall, F1, IoU, confusion matrix per dataset. No cross-dataset
comparison without explaining resolution and annotation differences.

## 7. TRAINING ON GOOGLE COLAB

- Colab free GPU is typically a T4 (16 GB). Sessions are time-limited and can
  disconnect, so training must be resumable.
- Notebook: `ml/notebooks/train_colab.ipynb` (thin wrapper; all logic lives
  in the repo's `ml/` package, installed via git clone or pip -e)
- Flow: mount Drive, clone repo, install deps, link dataset from Drive,
  run `python -m ml.training.train --config ml/configs/<name>.yaml`
- Save to Drive every epoch: last.pt (model + optimizer + scheduler + epoch +
  RNG state), best.pt, metrics.csv, config.yaml, git commit hash
- `--resume` flag restores from last.pt
- Defaults: batch size 8 on T4 with AMP (drop to 4 on OOM), 256x256 patches,
  AdamW, 30-50 epochs, early stopping
- Cache prepared tiles on Drive (or local Colab disk copied from Drive) to
  avoid slow per-file Drive reads during training
- Final handoff: download best.pt + metrics.json + config.yaml, place in
  `artifacts/checkpoints/<model_name>/`, run `scripts/register_model.py`
  (computes hash, writes model card JSON used by the app)

## 8. SECURITY REQUIREMENTS

Write `docs/threat_model.md` and implement:
- Upload limits: size, pixel dimensions, band count, decompression ratio
  check before full read
- Triple validation: extension, MIME, GDAL header
- Random server-side filenames; no user-controlled paths (traversal-safe)
- Raster parsing and inference in a restricted worker: CPU/memory/time
  limits, no network (container or ulimit/cgroups)
- Rate limits and upload quotas per client
- Strict CORS, security headers, Pydantic schemas on every endpoint
- Optional API-key auth on write endpoints
- `pip-audit` and `npm audit` in CI
- Security tests: malformed TIFF, decompression bomb, oversized dimensions,
  traversal filenames, NaN/inf rasters, wrong content type, zero-overlap
  pair, excessive concurrent uploads

## 9. ARCHITECTURE

- **Frontend**: React + TypeScript (strict) + Vite + Tailwind + MapLibre GL
  JS + Recharts
- **Backend**: FastAPI + Pydantic + SQLAlchemy + Alembic + SQLite
- **ML**: PyTorch, torchvision, segmentation-models-pytorch
- **Geo**: rasterio/GDAL, GeoPandas, Shapely, PyProj, OpenCV
- **Reports**: ReportLab
- **Dev**: Docker Compose, pytest, Ruff, GitHub Actions
- **Map rasters**: PNG overlays or XYZ tiles served by a small
  rasterio-based endpoint (or TiTiler); browsers cannot render GeoTIFFs

### API (/api/v1)
- GET  /health
- POST /uploads
- GET  /uploads/{image_id}
- POST /analyses
- GET  /analyses
- GET  /analyses/{id}
- GET  /analyses/{id}/results
- GET  /analyses/{id}/qc
- GET  /analyses/{id}/tiles/{layer}/{z}/{x}/{y}.png
- GET  /analyses/{id}/report
- GET  /analyses/{id}/export/{geotiff|geojson}
- GET  /models  (name, version, hash, bands, resolution range, metrics)

### Tables
images, analyses, results, polygons (GeoJSON/WKT), models.

### Frontend pages (four only)
1. New Analysis  2. Results (with QC tab)  3. History  4. Dashboard (simple)

## 10. CHENNAI DEMO

- 2-3 areas with known development (e.g., OMR corridor, Sholinganallur,
  Perungudi/Pallikaranai edges)
- Same-season, low-cloud Sentinel-2 L2A pairs 1-3 years apart (avoid
  monsoon)
- Qualitative case study with failure gallery (clouds, water edges, paddy
  fields, sand, shadows, coastal changes)
- No aggregate accuracy claimed from the demo

## 11. MILESTONES

| Week | Focus | Exit criteria |
|---|---|---|
| 1 | Foundation | Repo, Docker Compose, FastAPI + React skeletons, SQLite, health endpoint, CI |
| 2 | Data | Validators, alignment, normalization, tiling, manifests, LEVIR/OSCD loaders, license notes |
| 3 | LEVIR baseline | Training code + Colab notebook, metrics, checkpoint, sample masks |
| 4 | OSCD model | Band config, augmentation, 3 seeds, saved results |
| 5 | Geospatial inference | Tiled inference, masks, QC artifacts, GeoTIFF/GeoJSON, area tests pass |
| 6 | App | Uploads, job queue, results API, tiles, map, slider, stats, QC tab |
| 7 | Hardening + reports | Security tests, PDF, exports, history/dashboard, limitations doc |
| 8 | Chennai + release | Case studies, failure gallery, profiling, E2E test, README |

If behind schedule, cut in this order: Dashboard page, NDVI filter, PDF
polish. Never cut security tests, area tests, or QC.

## 12. ACCEPTANCE CRITERIA

- [ ] Installs and runs from README via Docker Compose
- [ ] Both models train in Colab, resume after interruption, produce real metrics
- [ ] Bad pairs rejected with clear messages
- [ ] Synthetic raster with known changed area returns exact hectares
- [ ] Masked pixels excluded from the area denominator
- [ ] GeoTIFF/GeoJSON valid and correctly georeferenced (verified in QGIS)
- [ ] Map, slider, stats, QC tab show real outputs
- [ ] PDF generated from real outputs, includes QC and warnings
- [ ] Security test suite passes; threat model documented
- [ ] One E2E test covers upload to export
- [ ] Chennai demo and failure gallery documented
- [ ] No fabricated metrics; no paid services

## 13. RISKS

| Risk | Mitigation |
|---|---|
| OSCD too small, weak F1 | Augmentation, frozen layers, 3 seeds, honest reporting |
| Colab disconnects | Per-epoch Drive checkpoints, `--resume` |
| Slow Drive reads | Cache tiles on local Colab disk |
| Clouds in Chennai imagery | SCL masking, dry-season pairs, warnings |
| Scope creep | Section 1 filter; cut order in section 11 |
| Raster tile serving takes longer than planned | Start with PNG overlay + bounds, upgrade later |

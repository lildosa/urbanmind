# URBANMIND

Secure, transparent satellite change detection: upload two GeoTIFFs, get measured,
explainable, exportable results. No GIS software needed.

> **Terminology**: all outputs are **predicted change** with a **model-predicted
> probability**. URBANMIND never claims "confirmed construction" or "confidence".
> Automated image-change detection does not establish the cause of each change.

## Status

D1–D8 are implemented and tested: scaffolding, geospatial data pipeline,
training/evaluation code, tiled inference, backend, frontend, PDF/exports, and
Chennai demo support.

**D9 is in progress and blocked on real training runs.** This repository
intentionally contains **no trained checkpoints, no evaluation metrics, and no
result screenshots**. The app refuses to run an analysis until a model card is
registered. Results and screenshots will be added only after a saved training run
produces a real `metrics.json` and a Chennai pair is processed.

## What it does

1. Upload Image A (earlier) and Image B (later) as GeoTIFFs.
2. The backend validates metadata, CRS, overlap, dimensions, and resource limits.
3. A bounded single-worker queue aligns the pair, builds nodata masks, runs tiled
   Siamese U-Net inference, blends overlaps, thresholds, removes small regions,
   and extracts polygons.
4. Results include hectares, percent change, mean model-predicted probability, a
   QC report with warnings, map tiles, GeoTIFF/GeoJSON exports, and a PDF report.
5. Every result carries measured values and the limitations note. No placeholder
   metrics are generated.

## Stack

- **Frontend**: React + TypeScript (strict) + Vite + Tailwind + MapLibre GL
- **Backend**: FastAPI + Pydantic + SQLAlchemy + Alembic + SQLite
- **ML**: PyTorch, torchvision, segmentation-models-pytorch
- **Geo**: rasterio/GDAL, GeoPandas, Shapely, PyProj, OpenCV
- **Reports**: ReportLab
- **Dev**: Docker Compose, pytest, Ruff, GitHub Actions

See `docs/architecture.md` for module boundaries, API contracts, and the data flow.

## Quick start

### Prerequisites

- Python `3.11` (managed with `uv`)
- Node.js `22+` and `npm`
- Docker + Docker Compose (optional)

### Local development

```bash
cp .env.example .env
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev,geo,ml]"
.venv/bin/alembic -c backend/alembic.ini upgrade head
.venv/bin/uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Health check: `curl http://127.0.0.1:8000/api/v1/health`

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api/*` to `http://127.0.0.1:8000`.

### Docker Compose

```bash
docker compose up --build
```

- Frontend: `http://localhost:8080`
- Backend health: `http://localhost:8000/api/v1/health`

## Training and model handoff

Training is **human-run on Google Colab** (T4 GPU). The repository contains the
code, configs, and notebook; it does not bundle weights. This is the immediate
blocker for real results, screenshots, and the real-Sentinel E2E test.

### 1. Get the datasets

Review `docs/dataset_cards.md` first. Download the official archives from the
upstream sources, then let the scripts verify/extract them safely:

```bash
# LEVIR-CD: official train/val/test with A/, B/, label/ directories
python scripts/download_levir.py --archive /path/to/LEVIR-CD.zip --strict-counts

# OSCD: 24 official cities with images/ and labels/
python scripts/download_oscd.py --archive /path/to/OSCD.zip --strict-official
```

Both scripts refuse path-traversal archives and keep raw data out of Git.

### 2. Prepare tiles and manifests

```bash
python scripts/prepare_tiles.py --dataset levir_cd
python scripts/prepare_tiles.py --dataset oscd
```

This writes 256×256 tiles (64 px overlap) under `data/tiles/` and JSONL manifests
under `data/manifests/`. Validation cities are held out strictly from the official
OSCD training cities; test cities are never used for validation.

### 3. Train on Colab

1. Open `ml/notebooks/train_colab.ipynb`.
2. Set `REPO_URL`, `CONFIG_PATH` (`ml/configs/oscd_s2.yaml` or
   `ml/configs/levir_rgb.yaml`), `RUN_NAME`, and `RESUME`.
   The default `REPO_URL` is the **private** `lildosa/urbanmind` repo. Add a
   fine-grained read-only GitHub token as a Colab secret named `GITHUB_TOKEN`
   (Secrets panel, notebook access enabled), or make the repo public. Never paste
   the token directly into a cell or commit it.
3. Put `data/tiles/` and `data/manifests/` on Google Drive under
   `MyDrive/urbanmind/data/`; the notebook copies them to local Colab disk.
4. Run all cells. Checkpoints are written to Drive every epoch:
   `last.pt`, `best.pt`, `metrics.csv`, `config.yaml`, `run_meta.json`.
5. If Colab disconnects, set `RESUME = True` and re-run.

Local training is possible but slow without a GPU:

```bash
python -m ml.training.train --config ml/configs/oscd_s2.yaml \
  --output-dir runs/oscd_s2_seed42
# resume:
python -m ml.training.train --config ml/configs/oscd_s2.yaml \
  --output-dir runs/oscd_s2_seed42 --resume
```

The OSCD config uses 4 bands (`B02/B03/B04/B08`), 40 epochs, batch 8, AdamW,
AMP, early stopping, and paired augmentations. For the PRD's 3-seed request,
run the same config with different `seed` values and report mean ± std.

### 4. Evaluate on the test split

```bash
python -m ml.evaluation.evaluate --config ml/configs/oscd_s2.yaml \
  --checkpoint runs/oscd_s2_seed42/best.pt \
  --split test \
  --output runs/oscd_s2_seed42/metrics.json
```

The threshold is selected on validation data only; `metrics.json` records
precision, recall, F1, IoU, accuracy, the confusion matrix, dataset, split, seed,
and the checkpoint SHA-256.

### 5. Register the model card

```bash
mkdir -p artifacts/checkpoints/oscd_s2
cp runs/oscd_s2_seed42/best.pt runs/oscd_s2_seed42/metrics.json \
   runs/oscd_s2_seed42/config.yaml artifacts/checkpoints/oscd_s2/
python scripts/register_model.py oscd_s2
```

`register_model.py` validates bands/resolution, computes the checkpoint hash, and
writes `model_card.json`. `GET /api/v1/models` exposes it; the app refuses to load
a checkpoint without a valid card.

## Chennai demo

The demo uses free Copernicus Sentinel-2 L2A imagery over Chennai. It is
qualitative: **no aggregate accuracy is claimed**.

```bash
# Find low-cloud dry-season scenes
python scripts/acquire_sentinel.py --aoi omr_corridor \
  --start-date 2022-01-15 --end-date 2022-04-15 --max-cloud 10

# Stack downloaded B02/B03/B04/B08(+SCL) bands onto 10 m UTM 44N
python scripts/acquire_sentinel.py --from-local-dir data/raw/chennai/omr_2022 \
  --output-tif data/interim/chennai/omr_corridor_date_a.tif \
  --scl-output-tif data/interim/chennai/omr_corridor_scl_a.tif \
  --acquisition-date 2022-02-01

# Profile tiled inference latency and memory
python scripts/profile_inference.py --size 512 --bands 4 --batch-size 4
```

Then run `ml/notebooks/chennai_case_study.ipynb`. **Crop the pair to a practical
extent** (for example a few thousand pixels per side) before inference; full
Sentinel scenes are ~11000×11000 px and are not suitable for a timed CPU run.
Record observations in `docs/failure_gallery.md`; keep `TBD` values until a real
run produces them.

## Verification

```bash
# Backend + ML
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pytest
.venv/bin/pip-audit --skip-editable

# Frontend
cd frontend
npm run typecheck
npm run lint
npm test
npm run build
npm audit --audit-level=high
```

### Real-Sentinel E2E

The default test suite uses synthetic rasters. The opt-in real test runs the full
upload → analysis → tiles → exports → PDF path against a real Sentinel-2 pair and
a registered checkpoint:

```bash
export URBANMIND_E2E_IMAGE_A=/path/to/cropped_date_a.tif
export URBANMIND_E2E_IMAGE_B=/path/to/cropped_date_b.tif
export URBANMIND_E2E_MODEL_DIR=artifacts/checkpoints/oscd_s2
.venv/bin/pytest backend/tests/test_e2e_real_sentinel.py -v
```

It is skipped automatically when those variables are absent. Set
`URBANMIND_E2E_OUTPUT_DIR` to keep the PDF, GeoTIFFs, GeoJSON, results, and QC for
the README/screenshots.

## Results

**No evaluation run is recorded in this repository yet.** No precision, recall,
F1, IoU, hectare, or percent-change values are shown here until they come from a
saved training/evaluation run and a real Chennai pair. This is deliberate: the
project forbids fabricated metrics.

When the run exists, report the exact values from `metrics.json` (per dataset and
split, with resolution/annotation differences noted) and the real analysis
`results.json`/`qc.json` values. The failure gallery remains qualitative.

## Screenshots

Screenshots are not checked in yet. Capture them from a real Chennai run (New
Analysis, Results with slider, QC tab, History, Dashboard) after a model card is
registered, and add them here. Do not use synthetic or mock screenshots as demo
evidence.

## Known limitations

- **No bundled checkpoint**: analyses require a model card from a real training
  run. Until then, the API returns a "registered model" not-found error with a hint.
- **SCL in the web flow**: `ml.inference` and the case-study notebook mask
  cloud/shadow/cirrus/water with Sentinel-2 `SCL`. The current web upload flow
  accepts one GeoTIFF per date, so it applies nodata masking only and raises a
  `missing_scl` QC warning. Wiring optional SCL uploads is a known gap.
- **Domain separation**: `levir_rgb` (0.5 m RGB) and `oscd_s2` (10 m Sentinel-2)
  are separate models; do not claim transfer between them.
- **Environmental noise**: thin haze, seasonal vegetation/paddy cycles, water-level
  shifts, sand/moisture, shadows, and residual misregistration can cause false
  positives. See `docs/limitations.md`.
- **Demo scale**: full Sentinel scenes are large; crop before inference.

## Security

Uploads are treated as hostile: extension/MIME/GDAL-header checks, size,
dimension, band, and decompression-ratio limits, server-generated filenames,
optional API-key auth, rate limits, bounded queues, and a restricted subprocess
worker with CPU/file-size/time limits. See `docs/threat_model.md`.

## Documentation

- [PRD.md](PRD.md) — Product requirements
- [AGENT.md](AGENT.md) — Deliverable roadmap and engineering rules
- [docs/architecture.md](docs/architecture.md) — Architecture, API, Chennai data flow
- [docs/dataset_cards.md](docs/dataset_cards.md) — Licenses, splits, known biases
- [docs/threat_model.md](docs/threat_model.md) — Security threat model
- [docs/limitations.md](docs/limitations.md) — Limitations and responsible use
- [docs/failure_gallery.md](docs/failure_gallery.md) — Demo reproduction + failure gallery

## License and attribution

MIT License (see `LICENSE`). Sentinel-2 demo outputs must carry
`Contains modified Copernicus Sentinel data [Year]`. Dataset terms are summarized
in `docs/dataset_cards.md`.

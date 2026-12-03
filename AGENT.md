# AGENT.md: Build Instructions for the Coding Agent

You are building URBANMIND. Read `PRD.md` first; it is the source of truth.
Act as a senior geospatial ML + full-stack engineer working with a solo
developer (a cybersecurity student). Model training happens in Google Colab,
run by the human; you write the code and notebook.

## 1. RULES

1. Work one deliverable at a time. Stop after each and wait for approval.
2. Follow the folder structure and stack in PRD.md. No new dependencies
   without a stated reason; no paid services or APIs.
3. Never fabricate metrics, results, screenshots, or test output. If
   something was not run, say so.
4. Never assume two images are aligned. Never compute area in degrees.
5. Preserve CRS, transform, and nodata in every spatial output.
6. Keep LEVIR (RGB) and OSCD (Sentinel-2) configs, bands, and checkpoints
   strictly separate.
7. Never modify raw data. Keep datasets, rasters, checkpoints out of Git.
8. Treat every upload as hostile. Security tests ship with the feature.
9. Do not add post-MVP features. Ask first.
10. Do not mark incomplete work as done. List known issues honestly.
11. Type everything (Python type hints, TypeScript strict). Run Ruff and
    pytest before reporting done.
12. Keep functions small and modules independent: ML, backend, frontend do
    not import each other's internals. Backend calls ML through the
    `ml.inference` public API only.

## 2. REPO LAYOUT

urbanmind/
  PRD.md, AGENT.md, README.md, LICENSE, pyproject.toml, .env.example,
  docker-compose.yml
  frontend/src/{components,pages,services,hooks,types,utils}
  backend/app/{api/v1/routes,core,schemas,models,services,db}
  backend/tests/
  ml/{configs,datasets,models,training,preprocessing,inference,evaluation,
      notebooks,tests}
  data/{raw,interim,processed,tiles,manifests}      (git-ignored)
  artifacts/{checkpoints,predictions,geotiff,geojson,reports,logs}
  experiments/results/
  scripts/{download_levir.py,download_oscd.py,acquire_sentinel.py,
           prepare_tiles.py,validate_data.py,register_model.py}
  docs/{architecture.md,dataset_cards.md,threat_model.md,limitations.md}
  docker/

## 3. DELIVERABLES (in order)

D1. Scaffolding: repo, pyproject, Docker Compose, FastAPI + React skeletons,
    SQLite + Alembic, /health, CI (ruff, pytest, pip-audit, npm audit),
    docs/architecture.md.
D2. Data: download scripts, dataset_cards.md (license audit), GeoTIFF
    validators, alignment, normalization, 256 px tiling with 64 px overlap,
    manifests, official splits. Unit tests.
D3. Model and training: Siamese U-Net (shared ResNet34), fusion, BCE+Dice,
    AMP loop, metrics, resumable checkpoints, YAML configs, and
    `ml/notebooks/train_colab.ipynb`. Tests for output shapes and metrics.
D4. Inference: tiled blended inference, masking (SCL), QC artifacts,
    GeoTIFF/GeoJSON, area and percent math, qc.json. Tests including the
    known-area synthetic raster.
D5. Backend: upload pipeline with hardening, job queue, analyses/results/qc
    endpoints, model registry, tile endpoint, restricted worker. Security
    tests.
D6. Frontend: four pages, MapLibre map, swipe slider, stats, QC tab,
    warnings, layer toggles, export buttons. Frontend tests.
D7. PDF report, exports, history/dashboard polish.
D8. Chennai demo support: Sentinel-2 acquisition script, case-study
    notebook, failure gallery template, profiling script.
D9. README with real results and screenshots, final E2E test, limitations.

## 4. AFTER EACH DELIVERABLE, REPORT

- Files created or changed
- Short explanation of design decisions
- Exact commands to run it
- Real test output (pass/fail counts)
- Open problems and assumptions
- Exit criteria met or not met (checklist)
Then stop and wait.

## 5. COLAB WORKFLOW (agent writes, human runs)

The notebook `ml/notebooks/train_colab.ipynb` must be a thin wrapper:
1. Check GPU (`nvidia-smi`), print device
2. Mount Google Drive
3. `git clone` the repo (URL in a variable cell) and `pip install -e .`
4. Point to datasets on Drive; copy or tile to local Colab disk for speed
5. Run `python -m ml.training.train --config ml/configs/<name>.yaml
   --output-dir /content/drive/MyDrive/urbanmind/runs/<run_name> [--resume]`
6. Print final metrics and the Drive path of best.pt

Training code requirements:
- Save every epoch to the output dir: last.pt (model, optimizer, scheduler,
  scaler, epoch, RNG states), best.pt, metrics.csv, config.yaml, git commit
- `--resume` restores exactly from last.pt
- Config-driven: batch size, lr, weight decay, epochs, seed, bands, patience
- Handle CUDA OOM by logging a clear message suggesting a smaller batch size
- Log peak GPU memory and epoch time
- Seeds set for Python, NumPy, PyTorch; deterministic flags documented
- Evaluation script outputs `metrics.json` (precision, recall, F1, IoU,
  confusion matrix, dataset, split, seed, checkpoint hash)

Handoff back to the app: the human downloads best.pt, metrics.json,
config.yaml into `artifacts/checkpoints/<model_name>/`, then runs
`python scripts/register_model.py <model_name>`, which computes the SHA-256,
validates the bands/resolution metadata, and writes the model card JSON
exposed by `GET /api/v1/models`. The app must refuse to load a checkpoint
without a model card.

## 6. TESTING EXPECTATIONS

- Unit: metadata, CRS validation, overlap, alignment, normalization, tiling,
  masks, thresholding, polygon extraction, hectare and percent math, warning
  triggers, model output shape
- Known-answer: a synthetic raster pair with a 100 x 100 px change at 10 m
  must yield exactly 100 ha
- Security: malformed TIFF, decompression bomb, oversized dims, traversal
  filenames, NaN/inf raster, wrong MIME, zero overlap, queue flooding
- Integration: upload, analyze, results, qc, PDF, GeoTIFF, GeoJSON
- Frontend: upload validation, error states, status polling, slider, stats,
  QC tab
- E2E: one full run on real Sentinel-2 imagery

Do not skip failing tests. Fix them or report them.

## 7. CODE CONVENTIONS

- Python 3.11+, Ruff for lint and format, type hints everywhere, Pydantic
  models at API boundaries
- Config via YAML (ML) and environment variables (backend); no secrets in Git
- Structured JSON logging; no raw file paths or stack traces returned to
  clients
- Errors: typed exceptions mapped to clear, user-friendly messages with a
  fix hint
- TypeScript strict mode; API types mirror backend schemas
- Commits small and descriptive; one feature per commit

## 8. NAMING AND LANGUAGE

- Use "predicted change" and "model-predicted probability" in UI, reports, and
  docs. Never "confirmed construction" or "confidence".
- Every report and results page carries the limitations note: automated
  image-change detection that does not establish the cause of each change.

## 9. DEFINITION OF DONE (per deliverable)

- Code runs from the documented commands
- Tests written, executed, and results reported truthfully
- Ruff clean; types check
- Docs updated (architecture, dataset cards, threat model, limitations as
  relevant)
- No placeholder metrics anywhere
- Security implications of the change considered and stated

## 10. FIRST ACTION

Start with D1 only. Before writing code, reply with: the proposed file tree,
any questions or conflicts you found in PRD.md, and your D1 plan. Wait for
approval.

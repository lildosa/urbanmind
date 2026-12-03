# URBANMIND Limitations & Responsible Use

## 1. Automated Change Detection Is Not Cause Attribution

All URBANMIND outputs represent **predicted image change** and **model-predicted probability** between two GeoTIFF acquisitions. Automated image-change detection does not establish the cause of each change (e.g., whether a spectral change is new building construction, demolition, bare-soil clearing, seasonal vegetation shift, or surface moisture variation).

## 2. Sensor, Resolution, and Domain Boundaries

- **`levir_rgb` (0.5 m RGB)** and **`oscd_s2` (10 m Sentinel-2)** are strictly separate models. High-resolution RGB weights must never be claimed as transferable to 10 m Sentinel-2 imagery without domain-specific training and evaluation.
- **OSCD dataset size**: OSCD contains 14 training cities and 10 test cities. Generalization to unseen geographies (such as Chennai coastal/peri-urban zones) is subject to false positives from local land-cover patterns.

## 3. Environmental & Geospatial Failure Modes

- **Clouds, haze, shadows, and thin cirrus**: Sentinel-2 L2A `SCL` masking excludes flagged cloud/shadow/cirrus/water/nodata pixels from predictions and from the valid area denominator, but thin unflagged haze or cloud edges can still cause false detections.
- **Non-Sentinel inputs without `SCL`**: When no `SCL` band is supplied, only nodata masking is applied (surfaced as a QC warning).
- **Seasonal & phenological shifts**: Large day-of-year gaps between Image A and Image B introduce vegetation, paddy-field, and water-edge changes unrelated to urban development.
- **Coastal & wetland dynamics**: Tidal variation, sand movement, and marshland water-level fluctuations (e.g., Pallikaranai / coastal Chennai) frequently trigger spectral changes.
- **Registration & viewing geometry**: Residual sub-pixel misalignment or tall-building parallax/lean can produce edge artifacts around existing structures.

## 4. Model Performance Is Not Yet Established

This repository does not bundle trained weights or evaluation metrics. The training,
evaluation, and model-card handoff code is implemented, but **no precision, recall,
F1, IoU, or accuracy claim is valid until a saved run produces `metrics.json`**. The
Chennai gallery is qualitative and does not claim aggregate accuracy.

## 5. Known Gaps

- **SCL in the web upload flow**: The inference API and case-study notebook apply
  Sentinel-2 `SCL` masking. The web flow currently accepts one GeoTIFF per date, so
  it applies nodata masking only and raises a `missing_scl` QC warning. An optional
  SCL upload path is not yet wired through the backend/frontend.
- **Demo scale**: Full Sentinel-2 scenes are roughly 11000×11000 px. Crop pairs to a
  practical extent before timed CPU inference; the restricted worker has a 300 s
  default timeout.
- **Dashboard coverage**: The dashboard is implemented but not separately unit-tested;
  the D9 real-Sentinel E2E and future frontend tests should cover it.
- **Real-data E2E**: The opt-in test `backend/tests/test_e2e_real_sentinel.py` is
  skipped until a real pair and registered checkpoint are supplied.


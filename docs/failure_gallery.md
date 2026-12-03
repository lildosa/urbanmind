# Chennai Qualitative Failure Gallery (Template)

> **Important**: This gallery documents qualitative observations on Chennai Sentinel-2 L2A pairs. **No aggregate accuracy metrics are claimed from this demo.** Automated image-change detection does not establish the cause of each change.

---

## Reproducing the Demo

The demo is run by a human on real Copernicus Sentinel-2 L2A imagery. All commands
use free, open data only; see `docs/dataset_cards.md` for attribution and licensing.

1. **Find low-cloud, same-season scenes** over a preset AOI (`omr_corridor`,
   `sholinganallur`, or `perungudi_pallikaranai`):

   ```bash
   python scripts/acquire_sentinel.py --aoi omr_corridor \
       --start-date 2022-01-15 --end-date 2022-04-15 --max-cloud 10
   ```

   This prints matching scene IDs, acquisition datetimes, and scene cloud cover.
   Download `B02`, `B03`, `B04`, `B08`, and `SCL` for each date from Copernicus
   Data Space and save them as `<date_dir>/<BAND>.tif`.

2. **Stack each date onto the 10 m UTM 44N grid** (SCL is resampled with nearest
   neighbour and written to a separate mask raster):

   ```bash
   python scripts/acquire_sentinel.py --from-local-dir data/raw/chennai/omr_2022 \
       --output-tif data/interim/chennai/omr_corridor_date_a.tif \
       --scl-output-tif data/interim/chennai/omr_corridor_scl_a.tif \
       --acquisition-date 2022-02-01
   ```

   Repeat for the later date with a `date_b` / `scl_b` output.

3. **Run the case-study notebook** `ml/notebooks/chennai_case_study.ipynb`, which
   validates both dates and runs `ml.inference.run_inference` with the verified
   `oscd_s2` model card and both SCL rasters.

4. **Profile the inference pipeline** on synthetic or real inputs:

   ```bash
   python scripts/profile_inference.py --size 512 --bands 4 --batch-size 4
   ```

   The script reports wall-clock time, peak CPU (tracemalloc) and CUDA memory, and
   the measured valid/changed area.

Fill in the tables below from the real notebook outputs and QC artifacts. Leave
values as `TBD` until they come from an actual run.

---

## Demo Pair Inventory

| Area | Date A (Earlier) | Date B (Later) | Season / Cloud % | Model & Checkpoint SHA-256 | Notes |
|---|---|---|---|---|---|
| OMR Corridor | *TBD* | *TBD* | Dry season (Jan–Apr) | `oscd_s2` (*TBD*) | Rapid peri-urban corridor |
| Sholinganallur | *TBD* | *TBD* | Dry season (Jan–Apr) | `oscd_s2` (*TBD*) | Mixed urban + IT campus growth |
| Perungudi / Pallikaranai | *TBD* | *TBD* | Dry season (Jan–Apr) | `oscd_s2` (*TBD*) | Wetland + urban boundary |

---

## Failure Mode Cases

### 1. Clouds & Unflagged Thin Haze
- **Region / Coordinates**: *TBD*
- **Observed Predicted Change**: *TBD ha / mean model-predicted probability*
- **Actual Cause / Failure Mode**: Thin haze or cloud edges not captured by `SCL` classes `8/9/10`.
- **QC Warnings Triggered**: `high_cloud_exclusion` / `low_valid_coverage` (*TBD*)
- **Evidence**: *Attach before/after/probability/SCL screenshot path*

### 2. Water Edges & Wetland Fluctuations (Pallikaranai / Perungudi)
- **Region / Coordinates**: *TBD*
- **Observed Predicted Change**: *TBD*
- **Actual Cause / Failure Mode**: Seasonal water-level recession or shallow marsh boundary shifts missed by `SCL` water class `6`.
- **QC Warnings Triggered**: *TBD*
- **Evidence**: *Attach screenshot*

### 3. Paddy Fields & Agricultural Phenology
- **Region / Coordinates**: *TBD*
- **Observed Predicted Change**: *TBD*
- **Actual Cause / Failure Mode**: Crop harvest / flooding / fallow soil cycle between acquisitions.
- **QC Warnings Triggered**: `season_gap` (if > 60 day-of-year difference)
- **Evidence**: *Attach screenshot*

### 4. Sand & Bare-Soil Moisture Shifts
- **Region / Coordinates**: *TBD*
- **Observed Predicted Change**: *TBD*
- **Actual Cause / Failure Mode**: Brightness/moisture changes on sandy soil or cleared lots without permanent structures.
- **QC Warnings Triggered**: *TBD*
- **Evidence**: *Attach screenshot*

### 5. Cloud & Building Shadows
- **Region / Coordinates**: *TBD*
- **Observed Predicted Change**: *TBD*
- **Actual Cause / Failure Mode**: Sun-angle/shadow-length shift between dates.
- **QC Warnings Triggered**: *TBD*
- **Evidence**: *Attach screenshot*

### 6. Coastal Shoreline & Tidal Changes
- **Region / Coordinates**: *TBD*
- **Observed Predicted Change**: *TBD*
- **Actual Cause / Failure Mode**: Tidal state or surf-zone foam differences along East Coast Road / shoreline.
- **QC Warnings Triggered**: *TBD*
- **Evidence**: *Attach screenshot*

---

## Limitations Note

Automated image-change detection outputs represent model-predicted probability of
spectral/structural image change and do not establish the cause of each change.


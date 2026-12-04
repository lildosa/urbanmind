# URBANMIND Dataset Cards & License Audit

This document audits the datasets used by URBANMIND for model training, evaluation, and the Chennai demonstration. Only official dataset splits are used; cross-dataset metric comparisons must not be made without noting resolution, sensor, and annotation differences.

---

## 1. LEVIR-CD (LEarning, VIsion and Remote sensing — Change Detection)

- **Role in URBANMIND**: High-resolution RGB sanity-check benchmark and `levir_rgb` model option (strictly separate from Sentinel-2 `oscd_s2`).
- **Source & Citation**: Chen & Shi, *"A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection"*, Remote Sensing (2020), Beihang University LEVIR Lab.
- **Imagery & Resolution**: Bi-temporal Google Earth RGB pairs (`0.5 m/pixel`), `1024 x 1024` pixels per image pair, binary building change masks (`0` = no change, `255` or `1` = building change).
- **Official Split Counts (637 pairs total)**:
  - `train`: **445** pairs
  - `val`: **64** pairs
  - `test`: **128** pairs
- **License Audit**:
  - Distributed for **academic and non-commercial research** under the terms stated by the official LEVIR-CD repository (many community mirrors list CC0 or academic-research-only terms; the underlying imagery originates from Google Earth).
  - **Compliance rule for URBANMIND**: Raw LEVIR-CD imagery is **not** redistributed in this repository (`data/` is git-ignored). Users must verify and accept the upstream repository terms before downloading or using LEVIR-CD beyond non-commercial research.
- **Known Biases & Limitations**:
  - Focuses exclusively on building construction/demolition in 20 regions in Texas, USA; does not transfer directly to 10 m Sentinel-2 imagery or rural/agricultural land-cover change.

---

## 2. OSCD (Onera Satellite Change Detection)

- **Role in URBANMIND**: Primary Sentinel-2 multispectral model (`oscd_s2`).
- **Source & Citation**: Daudt et al., *"Urban Change Detection for Multispectral Earth Observation Using Convolutional Neural Networks"*, IGARSS (2018), ONERA.
- **Imagery & Resolution**: Multi-temporal Sentinel-2 Level-1C/multispectral 13-band pairs (`B01`–`B12`, `B8A`) at `10 m` (RGB+NIR), `20 m`, and `60 m` native resolutions, covering 24 urban areas globally (2015–2018).
- **Selected Bands in URBANMIND (`oscd_s2`)**:
  - Core 10 m bands: `B02` (Blue), `B03` (Green), `B04` (Red), `B08` (NIR).
  - Optional 20 m SWIR bands (resampled to 10 m grid): `B11`, `B12`.
- **Official Split Counts (24 cities total)**:
  - `train` (14 cities): `abudhabi`, `aguasclaras`, `beihai`, `beirut`, `bercy`, `bordeaux`, `cupertino`, `hongkong`, `mumbai`, `nantes`, `paris`, `pisa`, `rennes`, `saclay_e`.
  - `test` (10 cities): `brasilia`, `chongqing`, `dubai`, `lasvegas`, `milano`, `montpellier`, `norcia`, `rio`, `saclay_w`, `valencia`.
  - **Validation split rule**: Validation cities are held out strictly from the 14 `train` cities (default holdout: `beirut`, `cupertino`, `pisa`), never from the 10 `test` cities.
- **License Audit**:
  - Official OSCD mirrors (IEEE DataPort / ONERA / Hugging Face / Zenodo mirrors) distribute annotations under open-access terms (**CC BY 4.0** on primary ONERA/IEEE DataPort releases; verify the specific mirror's `LICENSE` file upon download, as some derivative mirrors use `CC BY-NC-SA`).
  - **Compliance rule for URBANMIND**: Keep `data/` git-ignored, cite Daudt et al. (2018), and attribute Copernicus Sentinel data where redistributed.
- **Known Biases & Limitations**:
  - **Label encoding**: the official `*-cm.tif` masks use `1 = unchanged, 2 = changed` (not `0/1`), despite the README text. The prep pipeline uses `label_mode="one_indexed"` for OSCD; treating `>0` as change would mark every pixel positive.
  - **Rectified products lack CRS**: the `imgs_*_rect` bands are already co-registered at 10 m but ship without CRS metadata. OSCD tiling therefore runs in pixel space; this is acceptable for training but means OSCD tiles have no georeferencing.
  - Very small dataset (14 training cities) with strong class imbalance (changed pixels are sparse), increasing overfitting risk.
  - Annotations focus on urban changes; seasonal vegetation, shadows, and sensor/registration jitter create false-positive pressure.
  - OSCD raw imagery does not include Sentinel-2 L2A `SCL` bands; `SCL` cloud/shadow/water masking applies to Sentinel-2 L2A inference inputs.

---

## 3. Sentinel-2 L2A (Copernicus Data Space — Chennai Demo)

- **Role in URBANMIND**: Qualitative Chennai demonstration pairs (e.g., OMR corridor, Sholinganallur, Perungudi/Pallikaranai edges) and real-world E2E inference testing. **No aggregate accuracy metrics are claimed from the demo.**
- **Source**: European Space Agency (ESA) Copernicus Sentinel-2 Level-2A (Bottom-of-Atmosphere surface reflectance + Scene Classification Layer `SCL`).
- **Bands & Resolution**:
  - `B02`, `B03`, `B04`, `B08` at `10 m`; `B11`, `B12`, `SCL` at `20 m` (resampled onto target 10 m grid).
- **License Audit**:
  - **Free, full, and open** under European Union Copernicus data policy (commercial and non-commercial use permitted, provided *as-is* without warranty).
  - **Mandatory Attribution**:
    - Unmodified data: `Copernicus Sentinel data [Year]`
    - Processed/derived outputs (including URBANMIND maps, exports, and PDF reports): `Contains modified Copernicus Sentinel data [Year]`
- **Known Biases & Limitations**:
  - Coastal/monsoon cloud cover, marshland water-level variations (e.g., Pallikaranai), paddy field phenology, sand, and shadow shifts can trigger spectral changes unrelated to construction.
  - Automated image-change detection does not establish the cause of each change.

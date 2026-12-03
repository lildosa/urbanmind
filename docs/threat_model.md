# URBANMIND Threat Model

This document summarizes the primary assets, trust boundaries, threats, and implemented security controls for URBANMIND.

---

## 1. Assets & Trust Boundaries

1. **Assets**:
   - Host filesystem (`data/`, `artifacts/`, SQLite database)
   - Model checkpoints (`artifacts/checkpoints/<model_name>/best.pt`) and model cards (`model_card.json`)
   - API availability (single-worker inference queue, CPU/RAM budget)
2. **Trust Boundaries**:
   - **Browser / API Client -> FastAPI (`POST /uploads`, `POST /analyses`)**: All uploaded GeoTIFFs, filenames, MIME headers, and form fields are treated as hostile.
   - **FastAPI API Process -> Restricted Raster Worker**: GDAL/rasterio parsing and PyTorch inference run in an isolated child process (`backend.app.services.worker_entrypoint`) with POSIX resource limits and sanitized environment variables.
   - **Checkpoint Artifacts -> Model Loader**: Checkpoints are never loaded without a valid `model_card.json` whose `checkpoint_sha256` matches `best.pt`.

---

## 2. Threat Matrix & Implemented Controls

| Threat | Impact | Implemented Mitigation |
|---|---|---|
| **Malformed TIFF / GDAL parser exploit** | Worker crash or memory corruption | Triple validation (extension, MIME, TIFF/BigTIFF magic + GDAL header) executed inside an isolated child process with `RLIMIT_CPU`, `RLIMIT_FSIZE`, and wall-clock timeout. |
| **Decompression bomb / oversized raster** | RAM exhaustion / DoS | Streaming upload byte cap (`max_upload_bytes`), header-only dimension/band caps (`max_width`, `max_height`, `max_bands`), and pre-read `uncompressed_bytes` + `max_decompression_ratio` check. |
| **Path traversal / symlink escape** | Arbitrary file read/write | Client filenames are validated (`validate_client_filename`) and **never** used as filesystem paths; server assigns `<uuid4>.tif`. `ensure_safe_path` blocks symlinks and escapes outside `uploads_dir`. Tile `{layer}` uses a strict allowlist. |
| **NaN / Inf / all-nodata rasters** | Corrupt inference or NaN propagation | Windowed pre-read pixel scan rejects `+/-Inf`, NaN-only, and all-nodata GeoTIFFs. |
| **Unaligned / zero-overlap pair comparison** | False area measurements | `align_image_pair` requires metric overlap `>= 60%`, matching band counts, and supported resolution range, reprojecting Image B onto Image A's grid. |
| **Queue flooding / upload abuse** | Disk or CPU exhaustion | Sliding-window per-client rate limiter, upload byte quota, concurrent upload cap (`max_concurrent_uploads`), and bounded FIFO job queue (`max_queue_size`, HTTP `429`). |
| **Unregistered or tampered checkpoint** | Untested or corrupted model execution | `load_verified_model_card` refuses missing/malformed `model_card.json` or SHA-256 mismatch against `best.pt`. (Note: SHA-256 verifies integrity, not a cryptographic digital signature.) |
| **Unauthorized write operations** | Unwanted uploads/jobs | Optional `X-API-Key` enforcement on write endpoints (`POST /uploads`, `POST /analyses`) using constant-time `hmac.compare_digest`. |
| **Information disclosure in errors** | Internal path / stack trace leak | Typed `UrbanMindError` handlers return `{code, message, hint}` only; raw tracebacks and server paths are never returned to clients. |
| **Cross-origin / MIME-sniffing attacks** | Browser security bypass | Strict CORS allowlist, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store`. |

---

## 3. Verification

- Security tests in `backend/tests/test_security.py` and `ml/tests/test_validators.py` exercise malformed TIFFs, decompression bombs, oversized dimensions, traversal filenames, NaN/Inf rasters, wrong MIME types, zero-overlap pairs, concurrent upload/queue flooding, and API-key rejection.
- CI executes `pip-audit` and `npm audit` on every push/PR.

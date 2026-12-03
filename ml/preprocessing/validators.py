"""Security-hardened GeoTIFF validation and metadata extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.errors import RasterioIOError
from rasterio.windows import Window

from ml.preprocessing.exceptions import GeospatialValidationError

TIFF_MAGIC_HEADERS: tuple[bytes, ...] = (
    b"II*\x00",  # Little-endian classic TIFF
    b"MM\x00*",  # Big-endian classic TIFF
    b"II+\x00",  # Little-endian BigTIFF
    b"MM\x00+",  # Big-endian BigTIFF
)


@dataclass(frozen=True)
class ValidationLimits:
    """Configurable security and resource bounds for GeoTIFF validation."""

    max_file_size_bytes: int = 512 * 1024 * 1024
    max_width: int = 20_000
    max_height: int = 20_000
    max_bands: int = 16
    max_uncompressed_bytes: int = 2 * 1024 * 1024 * 1024
    max_decompression_ratio: float = 100.0
    allowed_extensions: tuple[str, ...] = (".tif", ".tiff")
    allowed_mime_types: tuple[str, ...] = (
        "image/tiff",
        "image/x-tiff",
        "image/geotiff",
    )
    scan_chunk_size: int = 512


@dataclass(frozen=True)
class RasterMetadata:
    """Extracted geospatial and structural metadata from a validated GeoTIFF."""

    width: int
    height: int
    band_count: int
    dtype: str
    crs: str
    resolution_x: float
    resolution_y: float
    bounds: tuple[float, float, float, float]
    nodata_value: float | None
    acquisition_date: date | None
    file_size_bytes: int
    driver: str
    transform: tuple[float, float, float, float, float, float]


def validate_client_filename(
    filename: str,
    *,
    allowed_extensions: tuple[str, ...] = (".tif", ".tiff"),
) -> str:
    """Validate an untrusted client filename without ever using it as a filesystem path."""
    if not filename or "\x00" in filename:
        raise GeospatialValidationError(
            "Invalid upload filename.",
            hint="Provide a non-empty GeoTIFF filename ending in .tif or .tiff.",
        )
    if "/" in filename or "\\" in filename or ".." in filename:
        raise GeospatialValidationError(
            "Filename contains disallowed path characters.",
            hint="Upload a plain filename without directory separators or '..'.",
        )
    ext = Path(filename).suffix.lower()
    if ext not in allowed_extensions:
        raise GeospatialValidationError(
            f"Unsupported file extension '{ext or '(none)'}'.",
            hint="Only GeoTIFF files (.tif, .tiff) are supported.",
        )
    return ext


def ensure_safe_path(path: Path, *, base_dir: Path | None = None) -> Path:
    """Ensure path exists as a regular non-symlink file within base_dir if provided."""
    if path.is_symlink():
        raise GeospatialValidationError(
            "Symbolic links are not permitted for raster inputs.",
            hint="Provide a regular GeoTIFF file.",
        )
    resolved = path.resolve()
    if base_dir is not None:
        base_resolved = base_dir.resolve()
        if resolved != base_resolved and base_resolved not in resolved.parents:
            raise GeospatialValidationError(
                "Raster path resolves outside the allowed directory.",
                hint="Store input rasters inside the configured workspace directory.",
            )
    if not resolved.is_file():
        raise GeospatialValidationError(
            "Input raster file does not exist.",
            hint="Verify the uploaded or input file path exists.",
        )
    return resolved


def check_tiff_magic(path: Path) -> None:
    """Verify the file header matches TIFF or BigTIFF magic bytes."""
    with path.open("rb") as handle:
        header = handle.read(4)
    if header not in TIFF_MAGIC_HEADERS:
        raise GeospatialValidationError(
            "File header is not a valid TIFF/BigTIFF signature.",
            hint="Ensure the file is a valid GeoTIFF and not a renamed PNG/JPEG/text file.",
        )


def _parse_acquisition_date(tags: dict[str, str]) -> date | None:
    """Attempt to extract an acquisition date from GeoTIFF metadata tags."""
    candidates = ("ACQUISITION_DATE", "acquisition_date", "SENSING_TIME", "TIFFTAG_DATETIME")
    for key in candidates:
        raw = tags.get(key)
        if not raw:
            continue
        cleaned = raw.strip()
        for fmt in ("%Y-%m-%d", "%Y:%m:%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y%m%d"):
            try:
                return datetime.strptime(cleaned[:19], fmt).date()
            except ValueError:
                continue
    return None


def _scan_raster_values(src: rasterio.DatasetReader, chunk_size: int) -> None:
    """Scan raster in bounded windows to reject all-nodata, NaN-only, or Inf rasters."""
    nodata = src.nodata
    nodata_is_nan = nodata is not None and isinstance(nodata, float) and math.isnan(nodata)
    valid_finite_pixels = 0

    for row_off in range(0, src.height, chunk_size):
        win_h = min(chunk_size, src.height - row_off)
        for col_off in range(0, src.width, chunk_size):
            win_w = min(chunk_size, src.width - col_off)
            window = Window(col_off, row_off, win_w, win_h)
            chunk = src.read(window=window)

            if np.issubdtype(chunk.dtype, np.floating):
                if np.isinf(chunk).any():
                    raise GeospatialValidationError(
                        "Raster contains non-finite (+/-Inf) pixel values.",
                        hint="Clean or mask infinite values before uploading the GeoTIFF.",
                    )
                finite_mask = np.isfinite(chunk)
                if nodata is not None and not nodata_is_nan:
                    valid_mask = finite_mask & (chunk != nodata)
                else:
                    valid_mask = finite_mask
            else:
                if nodata is not None:
                    valid_mask = chunk != nodata
                else:
                    valid_mask = np.ones_like(chunk, dtype=bool)

            valid_finite_pixels += int(np.count_nonzero(valid_mask))

    if valid_finite_pixels == 0:
        raise GeospatialValidationError(
            "Raster contains no valid finite data (all nodata or NaN).",
            hint="Verify the GeoTIFF contains valid imagery pixels rather than only nodata/NaN.",
        )


def validate_geotiff(
    path: Path,
    *,
    limits: ValidationLimits | None = None,
    content_type: str | None = None,
    base_dir: Path | None = None,
) -> RasterMetadata:
    """Perform triple validation (extension, MIME, GDAL header) and spatial sanity checks."""
    cfg = limits or ValidationLimits()
    resolved = ensure_safe_path(path, base_dir=base_dir)

    ext = resolved.suffix.lower()
    if ext not in cfg.allowed_extensions:
        raise GeospatialValidationError(
            f"Unsupported file extension '{ext or '(none)'}'.",
            hint="Only GeoTIFF files (.tif, .tiff) are accepted.",
        )

    if content_type is not None:
        normalized_mime = content_type.split(";", 1)[0].strip().lower()
        if normalized_mime not in cfg.allowed_mime_types:
            raise GeospatialValidationError(
                f"Unsupported MIME content type '{normalized_mime}'.",
                hint="Upload the file with an image/tiff MIME type.",
            )

    file_size_bytes = resolved.stat().st_size
    if file_size_bytes <= 0:
        raise GeospatialValidationError(
            "Uploaded GeoTIFF file is empty.",
            hint="Provide a non-empty GeoTIFF file.",
        )
    if file_size_bytes > cfg.max_file_size_bytes:
        raise GeospatialValidationError(
            f"File exceeds maximum allowed size of {cfg.max_file_size_bytes} bytes.",
            hint="Crop the area of interest or split the scene before uploading.",
        )

    check_tiff_magic(resolved)

    try:
        with rasterio.open(resolved) as src:
            if src.driver != "GTiff":
                raise GeospatialValidationError(
                    f"Unsupported raster driver '{src.driver}'.",
                    hint="Only standard GeoTIFF (GTiff) rasters are supported.",
                )

            if src.width <= 0 or src.height <= 0 or src.count <= 0:
                raise GeospatialValidationError(
                    "Raster has invalid zero or negative dimensions.",
                    hint="Ensure the GeoTIFF has positive width, height, and band count.",
                )

            if src.width > cfg.max_width or src.height > cfg.max_height:
                raise GeospatialValidationError(
                    f"Raster dimensions {src.width}x{src.height} exceed limit "
                    f"{cfg.max_width}x{cfg.max_height}.",
                    hint="Clip the raster to a smaller spatial extent.",
                )

            if src.count > cfg.max_bands:
                raise GeospatialValidationError(
                    f"Raster has {src.count} bands, exceeding limit of {cfg.max_bands}.",
                    hint="Export only the required spectral bands.",
                )

            itemsize = np.dtype(src.dtypes[0]).itemsize
            uncompressed_bytes = src.width * src.height * src.count * itemsize
            if uncompressed_bytes > cfg.max_uncompressed_bytes:
                raise GeospatialValidationError(
                    "Uncompressed raster footprint exceeds configured memory ceiling.",
                    hint="Reduce raster dimensions or band count before uploading.",
                )

            compression_ratio = uncompressed_bytes / float(file_size_bytes)
            if compression_ratio > cfg.max_decompression_ratio:
                raise GeospatialValidationError(
                    "Raster compression ratio exceeds safety threshold "
                    "(possible decompression bomb).",
                    hint="Re-export the GeoTIFF with standard compression or smaller dimensions.",
                )

            if src.crs is None:
                raise GeospatialValidationError(
                    "GeoTIFF is missing a Coordinate Reference System (CRS).",
                    hint="Assign a valid CRS (e.g., EPSG:32644 or EPSG:4326) before uploading.",
                )

            transform = src.transform
            if transform == Affine.identity():
                raise GeospatialValidationError(
                    "GeoTIFF has no georeferencing transform.",
                    hint="Georeference the raster with an explicit affine transform and bounds.",
                )

            res_x, res_y = src.res
            if res_x <= 0 or res_y <= 0 or not (math.isfinite(res_x) and math.isfinite(res_y)):
                raise GeospatialValidationError(
                    "GeoTIFF has invalid pixel resolution.",
                    hint="Verify the raster affine transform has positive finite pixel spacing.",
                )

            bounds = (
                float(src.bounds.left),
                float(src.bounds.bottom),
                float(src.bounds.right),
                float(src.bounds.top),
            )
            if not all(math.isfinite(val) for val in bounds):
                raise GeospatialValidationError(
                    "GeoTIFF bounds contain non-finite coordinates.",
                    hint="Re-export the GeoTIFF with valid spatial bounds.",
                )

            _scan_raster_values(src, cfg.scan_chunk_size)

            nodata_val: float | None = None
            if src.nodata is not None and not (
                isinstance(src.nodata, float) and math.isnan(src.nodata)
            ):
                nodata_val = float(src.nodata)

            return RasterMetadata(
                width=int(src.width),
                height=int(src.height),
                band_count=int(src.count),
                dtype=str(src.dtypes[0]),
                crs=src.crs.to_string(),
                resolution_x=float(res_x),
                resolution_y=float(res_y),
                bounds=bounds,
                nodata_value=nodata_val,
                acquisition_date=_parse_acquisition_date(src.tags()),
                file_size_bytes=file_size_bytes,
                driver=str(src.driver),
                transform=(
                    float(transform.a),
                    float(transform.b),
                    float(transform.c),
                    float(transform.d),
                    float(transform.e),
                    float(transform.f),
                ),
            )
    except GeospatialValidationError:
        raise
    except RasterioIOError as exc:
        raise GeospatialValidationError(
            "Unable to decode GeoTIFF file (file may be malformed or corrupted).",
            hint="Verify the file opens cleanly in GDAL/QGIS and re-export as GeoTIFF.",
        ) from exc

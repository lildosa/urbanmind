"""On-the-fly XYZ PNG tile rendering from analysis GeoTIFF layers."""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image as PILImage
from pyproj import CRS
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

from backend.app.core.exceptions import ValidationFailedError

TILE_SIZE = 256
WEB_MERCATOR_HALF_WORLD = 20037508.342789244

ALLOWED_TILE_LAYERS: frozenset[str] = frozenset(
    {
        "image_a",
        "image_b",
        "probability",
        "binary",
        "valid_mask",
        "cloud_mask",
        "shadow_mask",
        "cirrus_mask",
        "water_mask",
        "nodata_mask",
    }
)

MASK_COLORS: dict[str, tuple[int, int, int, int]] = {
    "binary": (239, 68, 68, 180),
    "valid_mask": (34, 197, 94, 120),
    "cloud_mask": (248, 250, 252, 180),
    "shadow_mask": (100, 116, 139, 180),
    "cirrus_mask": (196, 181, 253, 180),
    "water_mask": (56, 189, 248, 180),
    "nodata_mask": (15, 23, 42, 200),
}


def _xyz_bounds_3857(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """Convert XYZ tile coordinates to EPSG:3857 bounding box (left, bottom, right, top)."""
    n = 2**z
    tile_span = (2.0 * WEB_MERCATOR_HALF_WORLD) / n
    left = -WEB_MERCATOR_HALF_WORLD + x * tile_span
    right = left + tile_span
    top = WEB_MERCATOR_HALF_WORLD - y * tile_span
    bottom = top - tile_span
    return left, bottom, right, top


def _encode_rgba_png(rgba: np.ndarray) -> bytes:
    """Encode (H, W, 4) uint8 array to PNG bytes."""
    buf = io.BytesIO()
    PILImage.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _transparent_tile_png() -> bytes:
    return _encode_rgba_png(np.zeros((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8))


def _colorize_probability(prob: np.ndarray, nodata: float | None) -> np.ndarray:
    rgba = np.zeros((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8)
    valid = np.isfinite(prob)
    if nodata is not None and not math.isnan(nodata):
        valid &= prob != nodata
    p = np.clip(np.where(valid, prob, 0.0), 0.0, 1.0)
    rgba[..., 0] = (255.0 * p).astype(np.uint8)
    rgba[..., 1] = (180.0 * (1.0 - np.abs(p - 0.5) * 2.0)).astype(np.uint8)
    rgba[..., 2] = (255.0 * (1.0 - p)).astype(np.uint8)
    rgba[..., 3] = np.where(valid, 190, 0).astype(np.uint8)
    return rgba


def _colorize_rgb_or_gray(bands: np.ndarray, nodata: float | None) -> np.ndarray:
    rgba = np.zeros((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8)
    if bands.shape[0] >= 3:
        rgb = bands[:3].astype(np.float32)
    else:
        rgb = np.repeat(bands[:1].astype(np.float32), 3, axis=0)

    valid = np.all(np.isfinite(rgb), axis=0)
    if nodata is not None and not math.isnan(nodata):
        valid &= np.all(bands[: rgb.shape[0]] != nodata, axis=0)

    max_val = float(np.max(rgb[:, valid])) if np.any(valid) else 1.0
    scale = 255.0 if max_val <= 255.0 else 3000.0
    scaled = np.clip(rgb / scale * 255.0, 0.0, 255.0).astype(np.uint8)
    rgba[..., :3] = np.moveaxis(scaled, 0, -1)
    rgba[..., 3] = np.where(valid, 255, 0).astype(np.uint8)
    return rgba


def render_xyz_tile(raster_path: Path, layer: str, z: int, x: int, y: int) -> bytes:
    """Render a 256x256 RGBA PNG tile for the requested layer and XYZ coordinates."""
    if layer not in ALLOWED_TILE_LAYERS:
        raise ValidationFailedError(
            f"Unsupported tile layer '{layer}'.",
            hint=f"Allowed layers: {', '.join(sorted(ALLOWED_TILE_LAYERS))}.",
        )
    if z < 0 or z > 22 or x < 0 or y < 0 or x >= (2**z) or y >= (2**z):
        raise ValidationFailedError(
            "Tile coordinates (z, x, y) are out of valid Web Mercator range.",
            hint="Ensure 0 <= z <= 22 and 0 <= x, y < 2**z.",
        )
    if not raster_path.is_file():
        return _transparent_tile_png()

    dst_crs = CRS.from_epsg(3857)
    left, bottom, right, top = _xyz_bounds_3857(z, x, y)
    dst_transform = from_bounds(left, bottom, right, top, TILE_SIZE, TILE_SIZE)

    with rasterio.open(raster_path) as src:
        band_count = min(3, src.count) if layer in {"image_a", "image_b"} else 1
        dst_arr = np.full(
            (band_count, TILE_SIZE, TILE_SIZE),
            src.nodata if src.nodata is not None else 0,
            dtype=src.dtypes[0],
        )
        resampling = (
            Resampling.bilinear
            if layer in {"image_a", "image_b", "probability"}
            else Resampling.nearest
        )
        for idx in range(1, band_count + 1):
            reproject(
                source=rasterio.band(src, idx),
                destination=dst_arr[idx - 1],
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=src.nodata,
                resampling=resampling,
            )

        if layer == "probability":
            rgba = _colorize_probability(dst_arr[0], src.nodata)
        elif layer in MASK_COLORS:
            rgba = np.zeros((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8)
            active = dst_arr[0] == 1
            rgba[active] = MASK_COLORS[layer]
        else:
            rgba = _colorize_rgb_or_gray(dst_arr, src.nodata)

    return _encode_rgba_png(rgba)

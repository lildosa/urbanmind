"""Sentinel-2 L2A SCL and nodata masking for valid-pixel and exclusion tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

# Sentinel-2 L2A Scene Classification Layer (SCL) exclusion classes
SCL_NODATA_CLASSES: tuple[int, ...] = (0, 1)  # 0=No data, 1=Saturated/defective
SCL_SHADOW_CLASSES: tuple[int, ...] = (3,)  # 3=Cloud shadows
SCL_WATER_CLASSES: tuple[int, ...] = (6,)  # 6=Water
SCL_CLOUD_CLASSES: tuple[int, ...] = (8, 9)  # 8=Cloud med prob, 9=Cloud high prob
SCL_CIRRUS_CLASSES: tuple[int, ...] = (10,)  # 10=Thin cirrus


@dataclass(frozen=True)
class MaskBundle:
    """Boolean masks (H, W) for valid pixels and per-reason exclusions."""

    valid_mask: np.ndarray
    nodata_mask: np.ndarray
    cloud_mask: np.ndarray
    shadow_mask: np.ndarray
    cirrus_mask: np.ndarray
    water_mask: np.ndarray
    has_scl: bool
    warnings: tuple[str, ...]


def _read_nodata_mask(src: rasterio.DatasetReader) -> np.ndarray:
    """Build (H, W) boolean mask where True indicates nodata or non-finite pixels."""
    data = src.read()
    invalid = np.zeros((src.height, src.width), dtype=bool)
    if np.issubdtype(data.dtype, np.floating):
        invalid |= ~np.all(np.isfinite(data), axis=0)
    if src.nodata is not None and not (isinstance(src.nodata, float) and np.isnan(src.nodata)):
        invalid |= np.any(data == src.nodata, axis=0)
    return invalid


def _read_aligned_scl(
    scl_path: Path, ref_src: rasterio.DatasetReader, band_index: int = 1
) -> np.ndarray:
    """Read and nearest-neighbor align an SCL raster onto ref_src's exact grid."""
    with rasterio.open(scl_path) as scl_src:
        if (
            scl_src.crs == ref_src.crs
            and scl_src.transform == ref_src.transform
            and scl_src.width == ref_src.width
            and scl_src.height == ref_src.height
        ):
            return scl_src.read(band_index)

        dst = np.zeros((ref_src.height, ref_src.width), dtype=scl_src.dtypes[0])
        reproject(
            source=rasterio.band(scl_src, band_index),
            destination=dst,
            src_transform=scl_src.transform,
            src_crs=scl_src.crs,
            src_nodata=scl_src.nodata,
            dst_transform=ref_src.transform,
            dst_crs=ref_src.crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )
        return dst


def build_pair_masks(
    image_a_path: Path,
    aligned_b_path: Path,
    *,
    scl_a_path: Path | None = None,
    scl_b_path: Path | None = None,
    scl_band_index: int = 1,
) -> MaskBundle:
    """Compute valid_mask and per-reason exclusion masks for an aligned pair."""
    warnings: list[str] = []

    with rasterio.open(image_a_path) as src_a, rasterio.open(aligned_b_path) as src_b:
        if (src_a.width, src_a.height) != (src_b.width, src_b.height):
            raise ValueError("Aligned pair dimensions must match before masking.")

        h, w = src_a.height, src_a.width
        nodata_mask = _read_nodata_mask(src_a) | _read_nodata_mask(src_b)
        cloud_mask = np.zeros((h, w), dtype=bool)
        shadow_mask = np.zeros((h, w), dtype=bool)
        cirrus_mask = np.zeros((h, w), dtype=bool)
        water_mask = np.zeros((h, w), dtype=bool)

        has_scl = scl_a_path is not None or scl_b_path is not None
        if not has_scl:
            warnings.append("No Sentinel-2 L2A SCL band provided; only nodata masking was applied.")
        else:
            for scl_path in (scl_a_path, scl_b_path):
                if scl_path is None:
                    continue
                scl = _read_aligned_scl(scl_path, src_a, band_index=scl_band_index)
                nodata_mask |= np.isin(scl, SCL_NODATA_CLASSES)
                shadow_mask |= np.isin(scl, SCL_SHADOW_CLASSES)
                water_mask |= np.isin(scl, SCL_WATER_CLASSES)
                cloud_mask |= np.isin(scl, SCL_CLOUD_CLASSES)
                cirrus_mask |= np.isin(scl, SCL_CIRRUS_CLASSES)

    excluded = nodata_mask | cloud_mask | shadow_mask | cirrus_mask | water_mask
    valid_mask = ~excluded
    return MaskBundle(
        valid_mask=valid_mask,
        nodata_mask=nodata_mask,
        cloud_mask=cloud_mask,
        shadow_mask=shadow_mask,
        cirrus_mask=cirrus_mask,
        water_mask=water_mask,
        has_scl=has_scl,
        warnings=tuple(warnings),
    )


def save_mask_rasters(
    masks: MaskBundle,
    reference_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    """Save valid_mask.tif and per-reason exclusion GeoTIFFs preserving CRS and transform."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    mask_items = {
        "valid_mask": masks.valid_mask,
        "nodata_mask": masks.nodata_mask,
        "cloud_mask": masks.cloud_mask,
        "shadow_mask": masks.shadow_mask,
        "cirrus_mask": masks.cirrus_mask,
        "water_mask": masks.water_mask,
    }

    with rasterio.open(reference_path) as ref:
        profile = ref.profile.copy()
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update(
            driver="GTiff",
            count=1,
            dtype="uint8",
            nodata=255,
            compress="lzw",
            tiled=ref.width >= 256 and ref.height >= 256,
        )
        if profile["tiled"]:
            profile.update(blockxsize=256, blockysize=256)

        for name, mask_arr in mask_items.items():
            out_path = output_dir / f"{name}.tif"
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(mask_arr.astype(np.uint8), 1)
            saved[name] = out_path

    return saved

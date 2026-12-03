"""Fixed, date-consistent normalization for LEVIR-CD (RGB) and OSCD (Sentinel-2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ml.preprocessing.exceptions import NormalizationError


@dataclass(frozen=True)
class NormalizationConfig:
    """Fixed normalization parameters applied identically to Image A and Image B."""

    mode: Literal["levir_rgb", "oscd_s2"]
    scale_factor: float
    clip_min: float = 0.0
    clip_max: float = 1.0
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None


LEVIR_RGB_NORMALIZATION = NormalizationConfig(
    mode="levir_rgb",
    scale_factor=255.0,
    clip_min=0.0,
    clip_max=1.0,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
)

OSCD_S2_NORMALIZATION = NormalizationConfig(
    mode="oscd_s2",
    scale_factor=10000.0,
    clip_min=0.0,
    clip_max=1.0,
    mean=None,
    std=None,
)


def normalize_array(
    array: np.ndarray,
    config: NormalizationConfig,
    *,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply identical fixed scaling/standardization to a (C, H, W) array."""
    if array.ndim != 3:
        raise NormalizationError(
            f"Expected 3D (C, H, W) array, got {array.ndim}D.",
            hint="Ensure raster arrays are shaped as (channels, height, width).",
        )
    if config.scale_factor <= 0:
        raise NormalizationError(
            "Normalization scale_factor must be strictly positive.",
            hint="Check the normalization configuration.",
        )

    channels = array.shape[0]
    out = array.astype(np.float32, copy=True)
    out = np.nan_to_num(out, nan=0.0, posinf=config.clip_max, neginf=config.clip_min)
    out /= np.float32(config.scale_factor)
    np.clip(out, config.clip_min, config.clip_max, out=out)

    if config.mean is not None or config.std is not None:
        if config.mean is None or config.std is None:
            raise NormalizationError(
                "Both mean and std must be provided together.",
                hint="Set both mean and std or leave both as None.",
            )
        if len(config.mean) != channels or len(config.std) != channels:
            raise NormalizationError(
                f"Mean/std length ({len(config.mean)}/{len(config.std)}) "
                f"does not match channel count ({channels}).",
                hint="Use the normalization preset matching your model's bands.",
            )
        if any(s <= 0 for s in config.std):
            raise NormalizationError(
                "Standard deviation values must be strictly positive.",
                hint="Verify channel std constants in normalization config.",
            )
        mean_arr = np.asarray(config.mean, dtype=np.float32)[:, None, None]
        std_arr = np.asarray(config.std, dtype=np.float32)[:, None, None]
        out = (out - mean_arr) / std_arr

    if valid_mask is not None:
        if valid_mask.shape != array.shape[1:]:
            raise NormalizationError(
                f"valid_mask shape {valid_mask.shape} does not match spatial shape "
                f"{array.shape[1:]}.",
                hint="Pass a 2D (H, W) boolean mask matching the raster tile.",
            )
        out[:, ~valid_mask] = 0.0

    return out


def normalize_pair(
    array_a: np.ndarray,
    array_b: np.ndarray,
    config: NormalizationConfig,
    *,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize both dates with the exact same fixed config (no per-date stretching)."""
    if array_a.shape != array_b.shape:
        raise NormalizationError(
            f"Aligned pair shapes differ: {array_a.shape} vs {array_b.shape}.",
            hint="Run pair alignment before normalization.",
        )
    return (
        normalize_array(array_a, config, valid_mask=valid_mask),
        normalize_array(array_b, config, valid_mask=valid_mask),
    )

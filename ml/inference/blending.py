"""Tiled, overlap-blended Siamese U-Net inference with CUDA AMP and CPU fallback."""

from __future__ import annotations

import numpy as np
import rasterio
import torch

from ml.models.siamese_unet import SiameseUNet
from ml.preprocessing.normalization import NormalizationConfig, normalize_pair
from ml.preprocessing.tiling import (
    DEFAULT_OVERLAP,
    DEFAULT_TILE_SIZE,
    TileSpec,
    compute_tile_grid,
    pad_mask_hw,
    read_padded_window,
)


def make_blend_window(
    tile_size: int = DEFAULT_TILE_SIZE, overlap: int = DEFAULT_OVERLAP
) -> np.ndarray:
    """Create a strictly positive 2D smooth blending kernel tapering across overlap edges."""
    if overlap <= 0:
        return np.ones((tile_size, tile_size), dtype=np.float32)

    ramp = np.ones(tile_size, dtype=np.float32)
    taper = 0.5 * (
        1.0 - np.cos(np.pi * np.arange(1, overlap + 1, dtype=np.float32) / (overlap + 1))
    )
    ramp[:overlap] = taper
    ramp[-overlap:] = taper[::-1]
    window_2d = np.outer(ramp, ramp).astype(np.float32)
    return np.clip(window_2d, 1e-3, 1.0)


@torch.no_grad()
def predict_tiled_probability(
    model: SiameseUNet,
    image_a_path,
    aligned_b_path,
    *,
    valid_mask: np.ndarray,
    norm_config: NormalizationConfig,
    device: torch.device,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    batch_size: int = 8,
    use_amp: bool = True,
) -> np.ndarray:
    """Run windowed, overlap-blended inference and return (H, W) float32 probability raster."""
    model.eval()
    model.to(device)
    amp_enabled = use_amp and device.type == "cuda"
    blend_kernel = make_blend_window(tile_size=tile_size, overlap=overlap)

    with rasterio.open(image_a_path) as src_a, rasterio.open(aligned_b_path) as src_b:
        height, width = src_a.height, src_a.width
        if valid_mask.shape != (height, width):
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} does not match raster {height}x{width}."
            )

        specs = compute_tile_grid(height, width, tile_size=tile_size, overlap=overlap)
        prob_sum = np.zeros((height, width), dtype=np.float64)
        weight_sum = np.zeros((height, width), dtype=np.float64)

        batch_a: list[np.ndarray] = []
        batch_b: list[np.ndarray] = []
        batch_specs: list[TileSpec] = []

        def _flush_batch() -> None:
            if not batch_specs:
                return
            tensor_a = torch.from_numpy(np.stack(batch_a, axis=0)).to(device)
            tensor_b = torch.from_numpy(np.stack(batch_b, axis=0)).to(device)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(tensor_a, tensor_b)
                probs = torch.sigmoid(logits).squeeze(1).float().cpu().numpy()

            for tile_prob, spec in zip(probs, batch_specs, strict=True):
                vh, vw = spec.valid_h, spec.valid_w
                w_slice = blend_kernel[:vh, :vw]
                prob_sum[spec.y_off : spec.y_off + vh, spec.x_off : spec.x_off + vw] += (
                    tile_prob[:vh, :vw] * w_slice
                )
                weight_sum[spec.y_off : spec.y_off + vh, spec.x_off : spec.x_off + vw] += w_slice

            batch_a.clear()
            batch_b.clear()
            batch_specs.clear()

        for spec in specs:
            raw_a = read_padded_window(src_a, spec)
            raw_b = read_padded_window(src_b, spec)

            tile_valid = np.zeros((tile_size, tile_size), dtype=bool)
            vm_slice = valid_mask[
                spec.y_off : spec.y_off + spec.valid_h,
                spec.x_off : spec.x_off + spec.valid_w,
            ]
            tile_valid[: spec.valid_h, : spec.valid_w] = vm_slice
            tile_valid = pad_mask_hw(tile_valid, tile_size, pad_value=False)

            norm_a, norm_b = normalize_pair(raw_a, raw_b, norm_config, valid_mask=tile_valid)
            batch_a.append(norm_a)
            batch_b.append(norm_b)
            batch_specs.append(spec)

            if len(batch_specs) >= batch_size:
                _flush_batch()

        _flush_batch()

    prob_map = np.full((height, width), np.nan, dtype=np.float32)
    valid_weights = valid_mask & (weight_sum > 0.0)
    prob_map[valid_weights] = (prob_sum[valid_weights] / weight_sum[valid_weights]).astype(
        np.float32
    )
    return prob_map

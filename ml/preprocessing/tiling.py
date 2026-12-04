"""Windowed 256x256 tiling with 64 px overlap and deterministic edge padding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.windows import Window

from ml.preprocessing.exceptions import TilingError
from ml.preprocessing.normalization import NormalizationConfig, normalize_pair

DEFAULT_TILE_SIZE = 256
DEFAULT_OVERLAP = 64


@dataclass(frozen=True)
class TileSpec:
    """Coordinates and padding metadata for a single raster tile."""

    tile_id: str
    row: int
    col: int
    y_off: int
    x_off: int
    valid_h: int
    valid_w: int
    tile_size: int
    overlap: int

    def to_dict(self) -> dict[str, Any]:
        """Convert tile specification to a JSON-serializable dict."""
        return asdict(self)


def _axis_offsets(length: int, tile_size: int, stride: int) -> list[int]:
    """Compute tile start offsets covering [0, length) with overlap."""
    if length <= tile_size:
        return [0]
    offsets = list(range(0, length - tile_size + 1, stride))
    last = offsets[-1]
    if last + tile_size < length:
        offsets.append(last + stride)
    return offsets


def compute_tile_grid(
    height: int,
    width: int,
    *,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[TileSpec]:
    """Compute deterministic 256x256 tile grid with 64 px overlap."""
    if height <= 0 or width <= 0:
        raise TilingError(
            f"Raster dimensions must be positive, got {height}x{width}.",
            hint="Verify input raster dimensions before tiling.",
        )
    if tile_size <= 0 or overlap < 0 or overlap >= tile_size:
        raise TilingError(
            f"Invalid tiling config: tile_size={tile_size}, overlap={overlap}.",
            hint="Require tile_size > 0 and 0 <= overlap < tile_size.",
        )

    stride = tile_size - overlap
    y_offsets = _axis_offsets(height, tile_size, stride)
    x_offsets = _axis_offsets(width, tile_size, stride)

    specs: list[TileSpec] = []
    for row_idx, y_off in enumerate(y_offsets):
        valid_h = min(tile_size, height - y_off)
        for col_idx, x_off in enumerate(x_offsets):
            valid_w = min(tile_size, width - x_off)
            specs.append(
                TileSpec(
                    tile_id=f"r{row_idx:04d}_c{col_idx:04d}",
                    row=row_idx,
                    col=col_idx,
                    y_off=y_off,
                    x_off=x_off,
                    valid_h=valid_h,
                    valid_w=valid_w,
                    tile_size=tile_size,
                    overlap=overlap,
                )
            )
    return specs


def pad_tile_chw(tile: np.ndarray, tile_size: int, *, pad_value: float = 0.0) -> np.ndarray:
    """Pad a (C, H, W) array on bottom/right edges to (C, tile_size, tile_size)."""
    if tile.ndim != 3:
        raise TilingError(
            f"Expected 3D (C, H, W) tile array, got {tile.ndim}D.",
            hint="Ensure windowed raster read returns (channels, height, width).",
        )
    _, h, w = tile.shape
    if h == tile_size and w == tile_size:
        return tile
    if h > tile_size or w > tile_size:
        raise TilingError(
            f"Tile slice {h}x{w} exceeds tile_size={tile_size}.",
            hint="Check tile window dimensions.",
        )
    pad_h = tile_size - h
    pad_w = tile_size - w
    return np.pad(
        tile,
        ((0, 0), (0, pad_h), (0, pad_w)),
        mode="constant",
        constant_values=pad_value,
    )


def pad_mask_hw(mask: np.ndarray, tile_size: int, *, pad_value: int | bool = 0) -> np.ndarray:
    """Pad a 2D (H, W) mask array on bottom/right edges to (tile_size, tile_size)."""
    if mask.ndim != 2:
        raise TilingError(
            f"Expected 2D (H, W) mask array, got {mask.ndim}D.",
            hint="Provide a 2D spatial mask.",
        )
    h, w = mask.shape
    if h == tile_size and w == tile_size:
        return mask
    pad_h = tile_size - h
    pad_w = tile_size - w
    return np.pad(
        mask,
        ((0, pad_h), (0, pad_w)),
        mode="constant",
        constant_values=pad_value,
    )


def read_padded_window(
    src: rasterio.DatasetReader,
    spec: TileSpec,
    *,
    band_indexes: list[int] | None = None,
    pad_value: float = 0.0,
) -> np.ndarray:
    """Read a single tile window from an open raster and edge-pad to tile_size."""
    window = Window(spec.x_off, spec.y_off, spec.valid_w, spec.valid_h)
    data = src.read(indexes=band_indexes, window=window)
    return pad_tile_chw(data, spec.tile_size, pad_value=pad_value)


def binarize_change_label(label: np.ndarray, *, mode: str = "nonzero") -> np.ndarray:
    """Convert a change-map label raster to a 0/1 uint8 mask.

    ``mode`` selects the dataset encoding:

    - ``"nonzero"``: any value above 0 means change (LEVIR-CD uses 0/255).
    - ``"one_indexed"``: 1 means unchanged and 2 means change (OSCD ``*-cm.tif``).

    Using the wrong mode silently flips the label distribution, so callers must
    pass the encoding documented for their dataset.
    """
    if mode == "nonzero":
        return (label > 0).astype(np.uint8)
    if mode == "one_indexed":
        return (label > 1).astype(np.uint8)
    raise TilingError(
        f"Unsupported label encoding mode: {mode!r}.",
        hint="Use 'nonzero' (0/255) or 'one_indexed' (1/2).",
    )


def tile_aligned_pair(
    image_a_path: Path,
    image_b_path: Path,
    output_dir: Path,
    *,
    pair_id: str,
    label_path: Path | None = None,
    band_indexes: list[int] | None = None,
    norm_config: NormalizationConfig | None = None,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    label_mode: str = "nonzero",
) -> list[dict[str, Any]]:
    """Read aligned GeoTIFF pair via windowed reads, optionally normalize, and save .npz tiles."""
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    with rasterio.open(image_a_path) as src_a, rasterio.open(image_b_path) as src_b:
        if src_a.width != src_b.width or src_a.height != src_b.height:
            raise TilingError(
                f"Aligned pair dimensions differ: {src_a.width}x{src_a.height} vs "
                f"{src_b.width}x{src_b.height}.",
                hint="Run align_image_pair before tiling.",
            )

        label_src = rasterio.open(label_path) if label_path is not None else None
        try:
            if label_src is not None and (
                label_src.width != src_a.width or label_src.height != src_a.height
            ):
                raise TilingError(
                    "Label dimensions do not match aligned image pair.",
                    hint="Ensure label mask matches the aligned pair grid.",
                )

            specs = compute_tile_grid(
                src_a.height,
                src_a.width,
                tile_size=tile_size,
                overlap=overlap,
            )

            for spec in specs:
                tile_a = read_padded_window(src_a, spec, band_indexes=band_indexes)
                tile_b = read_padded_window(src_b, spec, band_indexes=band_indexes)

                valid_mask = np.zeros((tile_size, tile_size), dtype=bool)
                valid_mask[: spec.valid_h, : spec.valid_w] = True
                if src_a.nodata is not None:
                    valid_mask &= np.all(tile_a != src_a.nodata, axis=0)
                if src_b.nodata is not None:
                    valid_mask &= np.all(tile_b != src_b.nodata, axis=0)

                if norm_config is not None:
                    tile_a, tile_b = normalize_pair(
                        tile_a,
                        tile_b,
                        norm_config,
                        valid_mask=valid_mask,
                    )

                tile_file = output_dir / f"{pair_id}_{spec.tile_id}.npz"
                save_payload: dict[str, np.ndarray] = {
                    "image_a": tile_a,
                    "image_b": tile_b,
                    "valid_mask": valid_mask,
                }
                if label_src is not None:
                    win = Window(spec.x_off, spec.y_off, spec.valid_w, spec.valid_h)
                    lbl_raw = label_src.read(1, window=win)
                    lbl_bin = binarize_change_label(lbl_raw, mode=label_mode)
                    save_payload["label"] = pad_mask_hw(lbl_bin, tile_size, pad_value=0)

                np.savez_compressed(tile_file, **save_payload)
                records.append(
                    {
                        "pair_id": pair_id,
                        "tile_path": str(tile_file),
                        **spec.to_dict(),
                        "valid_pixels": int(np.count_nonzero(valid_mask)),
                    }
                )
        finally:
            if label_src is not None:
                label_src.close()

    return records

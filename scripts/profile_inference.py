"""Profile latency and memory usage of the tiled ml.inference pipeline."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

from ml.inference import InferenceConfig, run_inference
from ml.models.siamese_unet import SiameseUNet, SiameseUNetConfig


def _write_synthetic_pair(tmp_dir: Path, size: int, bands: int) -> tuple[Path, Path]:
    rng = np.random.default_rng(42)
    arr_a = rng.integers(500, 2500, size=(bands, size, size), dtype=np.uint16)
    arr_b = arr_a.copy()
    arr_b[:, size // 4 : size // 2, size // 4 : size // 2] += 1200

    paths: list[Path] = []
    for name, arr in (("date_a.tif", arr_a), ("date_b.tif", arr_b)):
        out = tmp_dir / name
        with rasterio.open(
            out,
            "w",
            driver="GTiff",
            width=size,
            height=size,
            count=bands,
            dtype="uint16",
            crs="EPSG:32644",
            transform=from_origin(400000.0, 1450000.0, 10.0, 10.0),
            nodata=0,
        ) as dst:
            dst.write(arr)
        paths.append(out)
    return paths[0], paths[1]


def profile_pipeline(*, size: int = 512, bands: int = 4, batch_size: int = 4) -> dict[str, Any]:
    """Run tiled inference on a synthetic raster pair and measure runtime and memory."""
    band_names = ("R", "G", "B") if bands == 3 else ("B02", "B03", "B04", "B08")
    norm_mode = "levir_rgb" if bands == 3 else "oscd_s2"
    model = SiameseUNet(SiameseUNetConfig(in_channels=bands, pretrained=False))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        img_a, img_b = _write_synthetic_pair(tmp_dir, size, bands)
        out_dir = tmp_dir / "outputs"

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        tracemalloc.start()
        t0 = time.perf_counter()

        result = run_inference(
            img_a,
            img_b,
            out_dir,
            config=InferenceConfig(
                model_name=f"profile_{norm_mode}",
                model_version="0.1.0",
                normalization_mode=norm_mode,
                bands=band_names,
                batch_size=batch_size,
                use_amp=torch.cuda.is_available(),
            ),
            model=model,
        )

        elapsed_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_gpu_mb = (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            if torch.cuda.is_available()
            else 0.0
        )

    return {
        "raster_size": size,
        "bands": bands,
        "batch_size": batch_size,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "elapsed_seconds": round(elapsed_s, 3),
        "peak_tracemalloc_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
        "peak_gpu_mb": round(peak_gpu_mb, 2),
        "changed_ha": round(result.area_metrics.changed_ha, 4),
        "valid_area_ha": round(result.area_metrics.valid_area_ha, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Profile URBANMIND tiled inference latency/memory."
    )
    parser.add_argument("--size", type=int, default=512, help="Square raster width/height in px.")
    parser.add_argument("--bands", type=int, choices=(3, 4), default=4, help="Band count.")
    parser.add_argument("--batch-size", type=int, default=4, help="Tile batch size.")
    args = parser.parse_args()

    summary = profile_pipeline(size=args.size, bands=args.bands, batch_size=args.batch_size)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

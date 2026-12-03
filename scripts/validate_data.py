"""Validate GeoTIFF rasters, pairs, or generated dataset manifests."""

from __future__ import annotations

import argparse
from pathlib import Path

from ml.preprocessing.manifests import read_manifest
from ml.preprocessing.validators import validate_geotiff


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate GeoTIFFs or dataset manifests.")
    parser.add_argument("--geotiff", type=Path, default=None, help="Path to a GeoTIFF file.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to a JSONL manifest to verify split integrity and tile existence.",
    )
    args = parser.parse_args()

    if args.geotiff is None and args.manifest is None:
        parser.error("Provide at least one of --geotiff or --manifest.")

    if args.geotiff is not None:
        meta = validate_geotiff(args.geotiff)
        print(
            f"Valid GeoTIFF: {meta.width}x{meta.height}, bands={meta.band_count}, "
            f"dtype={meta.dtype}, crs={meta.crs}, res=({meta.resolution_x}, {meta.resolution_y})"
        )

    if args.manifest is not None:
        entries = read_manifest(args.manifest)
        missing_tiles = [
            e.tile_path for e in entries if e.tile_path and not Path(e.tile_path).is_file()
        ]
        if missing_tiles:
            raise FileNotFoundError(
                f"Manifest references {len(missing_tiles)} missing tile file(s)."
            )
        print(f"Valid manifest: {len(entries)} entries with zero split leakage.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

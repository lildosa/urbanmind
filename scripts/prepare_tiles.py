"""Prepare aligned, normalized 256x256 (64 px overlap) tiles and JSONL manifests."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import rasterio

from ml.datasets.levir import discover_levir_samples
from ml.datasets.oscd import (
    OSCD_CORE_BANDS,
    OSCD_EXTENDED_BANDS,
    discover_oscd_samples,
    stack_oscd_city_bands,
)
from ml.preprocessing.alignment import AlignmentConfig, align_image_pair
from ml.preprocessing.manifests import ManifestEntry, write_manifest
from ml.preprocessing.normalization import LEVIR_RGB_NORMALIZATION, OSCD_S2_NORMALIZATION
from ml.preprocessing.tiling import DEFAULT_OVERLAP, DEFAULT_TILE_SIZE, tile_aligned_pair


def prepare_levir_tiles(
    raw_dir: Path,
    tiles_dir: Path,
    manifest_path: Path,
    *,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> Path:
    """Tile LEVIR-CD official splits into 256x256 (64 px overlap) .npz tiles."""
    samples = discover_levir_samples(raw_dir)
    manifest_entries: list[ManifestEntry] = []

    for sample in samples:
        split_tile_dir = tiles_dir / "levir_cd" / sample.split
        records = tile_aligned_pair(
            Path(sample.image_a_path),
            Path(sample.image_b_path),
            split_tile_dir,
            pair_id=sample.sample_id,
            label_path=Path(sample.label_path) if sample.label_path else None,
            norm_config=LEVIR_RGB_NORMALIZATION,
            tile_size=tile_size,
            overlap=overlap,
        )
        for rec in records:
            manifest_entries.append(
                ManifestEntry(
                    dataset="levir_cd",
                    split=sample.split,
                    sample_id=f"{sample.sample_id}__tile_{rec['tile_id']}",
                    image_a_path=sample.image_a_path,
                    image_b_path=sample.image_b_path,
                    label_path=sample.label_path,
                    tile_path=rec["tile_path"],
                    resolution_m=0.5,
                    bands=sample.bands,
                    metadata=rec,
                )
            )

    return write_manifest(manifest_entries, manifest_path)


def prepare_oscd_tiles(
    raw_dir: Path,
    interim_dir: Path,
    tiles_dir: Path,
    manifest_path: Path,
    *,
    bands: tuple[str, ...] = OSCD_CORE_BANDS,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> Path:
    """Stack OSCD bands, align Date B onto Date A, normalize, and tile."""
    samples = discover_oscd_samples(raw_dir, bands=bands)
    manifest_entries: list[ManifestEntry] = []

    for sample in samples:
        city = sample.sample_id
        city_interim = interim_dir / "oscd" / city
        stacked_a = stack_oscd_city_bands(
            Path(sample.image_a_path),
            city_interim / "date_a.tif",
            bands=bands,
            allow_missing_crs=True,
        )
        stacked_b_raw = stack_oscd_city_bands(
            Path(sample.image_b_path),
            city_interim / "date_b_raw.tif",
            bands=bands,
            allow_missing_crs=True,
        )
        aligned_b = city_interim / "date_b_aligned.tif"
        with rasterio.open(stacked_a) as src_a:
            has_crs = src_a.crs is not None
            width, height = src_a.width, src_a.height
        if has_crs:
            report = align_image_pair(
                stacked_a,
                stacked_b_raw,
                aligned_b,
                config=AlignmentConfig(expected_bands=len(bands), min_overlap_ratio=0.60),
            )
            report_crs: str | None = report.crs
            report_res_m = report.resolution_m[0]
        else:
            # Official OSCD rect products are already co-registered at 10 m but
            # carry no CRS metadata, so tiling happens in pixel space.
            with rasterio.open(stacked_b_raw) as src_b:
                if (src_b.width, src_b.height) != (width, height):
                    raise ValueError(
                        f"OSCD city '{city}' rect dates differ in size: "
                        f"{width}x{height} vs {src_b.width}x{src_b.height}."
                    )
            shutil.copyfile(stacked_b_raw, aligned_b)
            report_crs = None
            report_res_m = 10.0

        split_tile_dir = tiles_dir / "oscd" / sample.split
        records = tile_aligned_pair(
            stacked_a,
            aligned_b,
            split_tile_dir,
            pair_id=city,
            label_path=Path(sample.label_path) if sample.label_path else None,
            norm_config=OSCD_S2_NORMALIZATION,
            tile_size=tile_size,
            overlap=overlap,
            label_mode="one_indexed",
        )
        for rec in records:
            manifest_entries.append(
                ManifestEntry(
                    dataset="oscd",
                    split=sample.split,
                    sample_id=f"{city}__tile_{rec['tile_id']}",
                    image_a_path=str(stacked_a),
                    image_b_path=str(aligned_b),
                    label_path=sample.label_path,
                    tile_path=rec["tile_path"],
                    crs=report_crs,
                    resolution_m=report_res_m,
                    bands=bands,
                    metadata=rec,
                )
            )

    return write_manifest(manifest_entries, manifest_path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare 256x256 (64 px overlap) tiles and manifests."
    )
    parser.add_argument("--dataset", choices=("levir_cd", "oscd"), required=True)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--tiles-dir", type=Path, default=Path("data/tiles"))
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--extended-bands", action="store_true", help="OSCD: include B11, B12.")
    args = parser.parse_args()

    if args.dataset == "levir_cd":
        raw_dir = args.raw_dir or Path("data/raw/levir_cd")
        manifest_path = args.manifest_path or Path("data/manifests/levir_cd.jsonl")
        out = prepare_levir_tiles(raw_dir, args.tiles_dir, manifest_path)
    else:
        raw_dir = args.raw_dir or Path("data/raw/oscd")
        manifest_path = args.manifest_path or Path("data/manifests/oscd.jsonl")
        bands = OSCD_EXTENDED_BANDS if args.extended_bands else OSCD_CORE_BANDS
        out = prepare_oscd_tiles(
            raw_dir,
            args.interim_dir,
            args.tiles_dir,
            manifest_path,
            bands=bands,
        )

    print(f"Wrote manifest to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""OSCD (Onera Satellite Change Detection) official split loader and band stacker."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

from ml.preprocessing.exceptions import GeospatialValidationError
from ml.preprocessing.manifests import ManifestEntry, SplitName

OSCD_OFFICIAL_TRAIN_CITIES: tuple[str, ...] = (
    "abudhabi",
    "aguasclaras",
    "beihai",
    "beirut",
    "bercy",
    "bordeaux",
    "cupertino",
    "hongkong",
    "mumbai",
    "nantes",
    "paris",
    "pisa",
    "rennes",
    "saclay_e",
)

OSCD_OFFICIAL_TEST_CITIES: tuple[str, ...] = (
    "brasilia",
    "chongqing",
    "dubai",
    "lasvegas",
    "milano",
    "montpellier",
    "norcia",
    "rio",
    "saclay_w",
    "valencia",
)

OSCD_DEFAULT_VAL_CITIES: tuple[str, ...] = ("beirut", "cupertino", "pisa")

OSCD_CORE_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08")
OSCD_EXTENDED_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08", "B11", "B12")


def resolve_oscd_splits(
    val_cities: tuple[str, ...] = OSCD_DEFAULT_VAL_CITIES,
) -> dict[str, SplitName]:
    """Map the 24 official OSCD cities to train/val/test without ever leaking test cities."""
    train_set = set(OSCD_OFFICIAL_TRAIN_CITIES)
    test_set = set(OSCD_OFFICIAL_TEST_CITIES)

    for city in val_cities:
        if city in test_set:
            raise GeospatialValidationError(
                f"City '{city}' belongs to the official OSCD test split and cannot be used "
                "for validation.",
                hint="Hold out validation cities strictly from the 14 official training cities.",
            )
        if city not in train_set:
            raise GeospatialValidationError(
                f"Unknown OSCD city '{city}' in validation holdout list.",
                hint="Choose validation cities from OSCD_OFFICIAL_TRAIN_CITIES.",
            )

    val_set = set(val_cities)
    mapping: dict[str, SplitName] = {}
    for city in OSCD_OFFICIAL_TRAIN_CITIES:
        mapping[city] = "val" if city in val_set else "train"
    for city in OSCD_OFFICIAL_TEST_CITIES:
        mapping[city] = "test"
    return mapping


def _find_city_dirs(root_dir: Path, city: str) -> tuple[Path, Path, Path] | None:
    """Locate (imgs_1_dir, imgs_2_dir, label_path) across standard OSCD extraction layouts."""
    candidate_bases = [root_dir / "images" / city, root_dir / city]
    city_img_dir = next((p for p in candidate_bases if p.is_dir()), None)
    if city_img_dir is None:
        return None

    date1_dir = next(
        (
            city_img_dir / name
            for name in ("imgs_1_rect", "imgs_1")
            if (city_img_dir / name).is_dir()
        ),
        None,
    )
    date2_dir = next(
        (
            city_img_dir / name
            for name in ("imgs_2_rect", "imgs_2")
            if (city_img_dir / name).is_dir()
        ),
        None,
    )
    if date1_dir is None or date2_dir is None:
        return None

    label_candidates = [
        root_dir / "labels" / city / "cm" / f"{city}-cm.tif",
        root_dir / "labels" / city / "cm" / "cm.png",
        city_img_dir / "cm" / f"{city}-cm.tif",
        city_img_dir / "cm" / "cm.png",
    ]
    label_path = next((p for p in label_candidates if p.is_file()), None)
    if label_path is None:
        return None

    return date1_dir, date2_dir, label_path


def _verify_official_split_files(root_dir: Path) -> None:
    """Validate train.txt and test.txt if present inside extracted OSCD directory."""
    for filename, expected in (
        ("train.txt", set(OSCD_OFFICIAL_TRAIN_CITIES)),
        ("test.txt", set(OSCD_OFFICIAL_TEST_CITIES)),
    ):
        split_file = root_dir / filename
        if not split_file.is_file():
            continue
        raw = split_file.read_text(encoding="utf-8")
        listed = {
            token.strip()
            for line in raw.splitlines()
            for token in line.replace(",", " ").split()
            if token.strip()
        }
        if listed != expected:
            raise GeospatialValidationError(
                f"OSCD {filename} does not match the official city split.",
                hint="Use only unmodified official OSCD split files.",
            )


def discover_oscd_samples(
    root_dir: Path,
    *,
    bands: tuple[str, ...] = OSCD_CORE_BANDS,
    val_cities: tuple[str, ...] = OSCD_DEFAULT_VAL_CITIES,
    strict_official_files: bool = False,
) -> list[ManifestEntry]:
    """Discover available OSCD city pairs and assign train/val/test splits cleanly."""
    if not root_dir.is_dir():
        raise GeospatialValidationError(
            f"OSCD directory does not exist: {root_dir}.",
            hint="Download or extract OSCD into data/raw/oscd first.",
        )

    _verify_official_split_files(root_dir)
    city_splits = resolve_oscd_splits(val_cities)
    entries: list[ManifestEntry] = []

    for city, split in city_splits.items():
        located = _find_city_dirs(root_dir, city)
        if located is None:
            if strict_official_files:
                raise GeospatialValidationError(
                    f"Missing OSCD city directory or label for '{city}'.",
                    hint="Ensure all 24 official OSCD cities and labels are extracted.",
                )
            continue

        date1_dir, date2_dir, label_path = located
        for band in bands:
            if (
                not (date1_dir / f"{band}.tif").is_file()
                or not (date2_dir / f"{band}.tif").is_file()
            ):
                raise GeospatialValidationError(
                    f"OSCD city '{city}' is missing required band '{band}.tif'.",
                    hint=(
                        "Verify the city imagery directory contains all selected Sentinel-2 bands."
                    ),
                )

        entries.append(
            ManifestEntry(
                dataset="oscd",
                split=split,
                sample_id=city,
                image_a_path=str(date1_dir),
                image_b_path=str(date2_dir),
                label_path=str(label_path),
                crs=None,
                resolution_m=10.0,
                bands=bands,
                metadata={
                    "official_split": "test" if city in OSCD_OFFICIAL_TEST_CITIES else "train",
                    "city": city,
                },
            )
        )

    if not entries:
        raise GeospatialValidationError(
            f"No valid OSCD city pairs found under {root_dir}.",
            hint="Verify the OSCD directory layout (images/<city>/imgs_1_rect, labels/<city>/cm).",
        )
    return entries


def stack_oscd_city_bands(
    band_dir: Path,
    output_tif: Path,
    *,
    bands: tuple[str, ...] = OSCD_CORE_BANDS,
    reference_band: str = "B02",
    allow_missing_crs: bool = False,
) -> Path:
    """Stack single-band OSCD GeoTIFFs onto the 10 m reference band grid, preserving CRS.

    The official ``imgs_*_rect`` products are resampled/cropped for ease of use
    and ship without CRS metadata. Pass ``allow_missing_crs=True`` to tile them
    in pixel space; non-reference bands must then already share the exact grid.
    """
    ref_path = band_dir / f"{reference_band}.tif"
    if not ref_path.is_file():
        raise GeospatialValidationError(
            f"Reference band '{reference_band}.tif' not found in {band_dir}.",
            hint="Ensure 10 m band B02.tif is present before stacking.",
        )

    output_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ref_path) as ref_src:
        if ref_src.crs is None and not allow_missing_crs:
            raise GeospatialValidationError(
                f"Reference band {ref_path.name} is missing CRS metadata.",
                hint="OSCD band GeoTIFFs must retain georeferencing.",
            )
        profile = ref_src.profile.copy()
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update(
            driver="GTiff",
            count=len(bands),
            compress="lzw",
            tiled=ref_src.width >= 256 and ref_src.height >= 256,
        )
        if profile["tiled"]:
            profile.update(blockxsize=256, blockysize=256)

        with rasterio.open(output_tif, "w", **profile) as dst:
            for idx, band_name in enumerate(bands, start=1):
                band_path = band_dir / f"{band_name}.tif"
                if not band_path.is_file():
                    raise GeospatialValidationError(
                        f"Missing band file '{band_name}.tif' in {band_dir}.",
                        hint="Verify all selected Sentinel-2 bands exist.",
                    )
                with rasterio.open(band_path) as src:
                    if (
                        src.transform == ref_src.transform
                        and src.width == ref_src.width
                        and src.height == ref_src.height
                        and (src.crs == ref_src.crs or ref_src.crs is None)
                    ):
                        arr = src.read(1)
                    elif ref_src.crs is None or src.crs is None:
                        raise GeospatialValidationError(
                            f"Band '{band_name}.tif' does not share the reference pixel grid "
                            "and cannot be reprojected without CRS metadata.",
                            hint="Use OSCD core 10 m bands or supply georeferenced imagery.",
                        )
                    else:
                        arr = np.empty((ref_src.height, ref_src.width), dtype=ref_src.dtypes[0])
                        reproject(
                            source=rasterio.band(src, 1),
                            destination=arr,
                            src_transform=src.transform,
                            src_crs=src.crs,
                            src_nodata=src.nodata,
                            dst_transform=ref_src.transform,
                            dst_crs=ref_src.crs,
                            dst_nodata=ref_src.nodata,
                            resampling=Resampling.bilinear,
                        )
                    dst.write(arr, idx)
            dst.descriptions = bands

    return output_tif

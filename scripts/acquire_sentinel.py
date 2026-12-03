"""Free, open-source Sentinel-2 L2A acquisition and UTM 44N stacking helper for Chennai."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import CRS
from rasterio.warp import Resampling, calculate_default_transform, reproject

EARTH_SEARCH_STAC_URL = "https://earth-search.aws.element84.com/v1/search"
SENTINEL_2_L2A_COLLECTION = "sentinel-2-l2a"

# Preset Chennai development demo areas (WGS84 lon/lat bounding boxes)
CHENNAI_AOIS: dict[str, tuple[float, float, float, float]] = {
    "omr_corridor": (80.215, 12.885, 80.255, 12.925),
    "sholinganallur": (80.210, 12.880, 80.245, 12.915),
    "perungudi_pallikaranai": (80.200, 12.935, 80.245, 12.975),
}

STAC_BAND_ASSET_MAP: dict[str, str] = {
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B08": "nir",
    "B11": "swir16",
    "B12": "swir22",
    "SCL": "scl",
}


def build_stac_search_payload(
    bbox: tuple[float, float, float, float],
    *,
    start_date: str,
    end_date: str,
    max_cloud_pct: float = 10.0,
    limit: int = 10,
) -> dict[str, Any]:
    """Build an Earth Search STAC search payload for low-cloud Sentinel-2 L2A scenes."""
    return {
        "collections": [SENTINEL_2_L2A_COLLECTION],
        "bbox": list(bbox),
        "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lte": max_cloud_pct}},
        "limit": limit,
        "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
    }


def search_stac_scenes(
    bbox: tuple[float, float, float, float],
    *,
    start_date: str,
    end_date: str,
    max_cloud_pct: float = 10.0,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Query public Earth Search STAC API (no API key or paid service required)."""
    payload = build_stac_search_payload(
        bbox,
        start_date=start_date,
        end_date=end_date,
        max_cloud_pct=max_cloud_pct,
        limit=limit,
    )
    req = urllib.request.Request(
        EARTH_SEARCH_STAC_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        body = json.loads(resp.read().decode("utf-8"))
    return list(body.get("features", []))


def stack_local_sentinel_bands(
    band_paths: dict[str, Path],
    output_tif: Path,
    *,
    bands: tuple[str, ...] = ("B02", "B03", "B04", "B08"),
    target_crs: str = "EPSG:32644",
    acquisition_date: str | None = None,
) -> Path:
    """Stack single-band Sentinel-2 L2A GeoTIFFs onto a 10 m UTM 44N reference grid."""
    if "B02" not in band_paths:
        raise FileNotFoundError("Reference band 'B02' is required for 10 m grid alignment.")

    ref_path = band_paths["B02"]
    if not ref_path.is_file():
        raise FileNotFoundError(f"Missing band file for 'B02' at {ref_path}.")
    dst_crs = CRS.from_user_input(target_crs)
    output_tif.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(ref_path) as ref_src:
        if ref_src.crs == dst_crs:
            dst_transform = ref_src.transform
            dst_width = ref_src.width
            dst_height = ref_src.height
        else:
            dst_transform, dst_width, dst_height = calculate_default_transform(
                ref_src.crs,
                dst_crs,
                ref_src.width,
                ref_src.height,
                *ref_src.bounds,
                resolution=10.0,
            )

        profile = ref_src.profile.copy()
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        output_dtype = "uint8" if set(bands) == {"SCL"} else ref_src.dtypes[0]
        profile.update(
            driver="GTiff",
            crs=dst_crs,
            transform=dst_transform,
            width=dst_width,
            height=dst_height,
            count=len(bands),
            dtype=output_dtype,
            compress="lzw",
            tiled=dst_width >= 256 and dst_height >= 256,
        )
        if profile["tiled"]:
            profile.update(blockxsize=256, blockysize=256)

        with rasterio.open(output_tif, "w", **profile) as dst:
            for idx, band_name in enumerate(bands, start=1):
                band_path = band_paths.get(band_name)
                if band_path is None or not band_path.is_file():
                    raise FileNotFoundError(f"Missing band file for '{band_name}'.")
                with rasterio.open(band_path) as src:
                    arr = np.empty((dst_height, dst_width), dtype=output_dtype)
                    resampling = Resampling.nearest if band_name == "SCL" else Resampling.bilinear
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=arr,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        src_nodata=src.nodata,
                        dst_transform=dst_transform,
                        dst_crs=dst_crs,
                        dst_nodata=ref_src.nodata,
                        resampling=resampling,
                    )
                    dst.write(arr, idx)
            dst.descriptions = bands
            if acquisition_date:
                dst.update_tags(ACQUISITION_DATE=acquisition_date)

    return output_tif


def stack_local_scl_band(
    scl_path: Path,
    reference_b02_path: Path,
    output_tif: Path,
    *,
    target_crs: str = "EPSG:32644",
    acquisition_date: str | None = None,
) -> Path:
    """Stack a single SCL band onto the same UTM 44N grid as the B02 reference band."""
    return stack_local_sentinel_bands(
        {"B02": reference_b02_path, "SCL": scl_path},
        output_tif,
        bands=("SCL",),
        target_crs=target_crs,
        acquisition_date=acquisition_date,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Search public Sentinel-2 L2A scenes or stack local bands for Chennai demo."
    )
    parser.add_argument(
        "--aoi",
        choices=tuple(CHENNAI_AOIS.keys()),
        default="omr_corridor",
        help="Preset Chennai demo AOI.",
    )
    parser.add_argument("--start-date", default="2023-01-15", help="Dry-season start YYYY-MM-DD.")
    parser.add_argument("--end-date", default="2023-04-15", help="Dry-season end YYYY-MM-DD.")
    parser.add_argument(
        "--max-cloud", type=float, default=10.0, help="Max scene cloud cover percentage."
    )
    parser.add_argument(
        "--from-local-dir",
        type=Path,
        default=None,
        help="Stack local <BAND>.tif files from this directory instead of querying STAC.",
    )
    parser.add_argument(
        "--output-tif",
        type=Path,
        default=Path("data/interim/chennai_demo/scene.tif"),
        help="Output stacked GeoTIFF path when using --from-local-dir.",
    )
    parser.add_argument(
        "--scl-output-tif",
        type=Path,
        default=None,
        help="When using --from-local-dir, also stack <dir>/SCL.tif onto the B02 grid here.",
    )
    parser.add_argument("--acquisition-date", default=None, help="Optional YYYY-MM-DD tag.")
    args = parser.parse_args()

    if args.from_local_dir is not None:
        bands = ("B02", "B03", "B04", "B08")
        band_paths = {b: args.from_local_dir / f"{b}.tif" for b in bands}
        out = stack_local_sentinel_bands(
            band_paths,
            args.output_tif,
            bands=bands,
            acquisition_date=args.acquisition_date,
        )
        print(f"Stacked UTM 44N GeoTIFF written to {out}")

        if args.scl_output_tif is not None:
            scl_out = stack_local_scl_band(
                args.from_local_dir / "SCL.tif",
                band_paths["B02"],
                args.scl_output_tif,
                acquisition_date=args.acquisition_date,
            )
            print(f"Stacked SCL GeoTIFF written to {scl_out}")
        return 0

    bbox = CHENNAI_AOIS[args.aoi]
    features = search_stac_scenes(
        bbox,
        start_date=args.start_date,
        end_date=args.end_date,
        max_cloud_pct=args.max_cloud,
    )
    print(f"Found {len(features)} Sentinel-2 L2A scene(s) for {args.aoi}:")
    for feat in features:
        props = feat.get("properties", {})
        print(
            f"  - {feat.get('id')} | datetime={props.get('datetime')} | "
            f"cloud={props.get('eo:cloud_cover')}%"
        )
    print("Attribution reminder: Contains modified Copernicus Sentinel data [Year].")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

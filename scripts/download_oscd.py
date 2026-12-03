"""Download or verify OSCD official 24-city dataset into data/raw/oscd/."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from ml.datasets.oscd import OSCD_CORE_BANDS, discover_oscd_samples


def safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    """Extract a ZIP archive while preventing Zip Slip path traversal."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe archive entry blocked: {member.filename}")
            target = (dest_resolved / member_path).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise ValueError(f"Archive entry escapes target directory: {member.filename}")
        zf.extractall(dest_resolved)


def download_file(url: str, destination: Path) -> None:
    """Download a file using HTTPS/HTTP only."""
    if not url.startswith(("https://", "http://")):
        raise ValueError("Only http:// or https:// URLs are permitted.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response, destination.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(response, out)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare or verify OSCD dataset (see docs/dataset_cards.md for license)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/oscd"),
        help="Target directory for raw OSCD dataset.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Optional local OSCD .zip archive to extract safely.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Optional mirror URL to download OSCD .zip archive.",
    )
    parser.add_argument(
        "--strict-official",
        action="store_true",
        help="Require all 24 official cities and official split files.",
    )
    args = parser.parse_args()

    print("License reminder: Review OSCD CC-BY terms in docs/dataset_cards.md before use.")
    if args.url and not args.archive:
        archive_path = args.output_dir.parent / "oscd.zip"
        print(f"Downloading archive to {archive_path}...")
        download_file(args.url, archive_path)
        safe_extract_zip(archive_path, args.output_dir)
    elif args.archive:
        print(f"Extracting {args.archive} to {args.output_dir}...")
        safe_extract_zip(args.archive, args.output_dir)

    entries = discover_oscd_samples(
        args.output_dir,
        bands=OSCD_CORE_BANDS,
        strict_official_files=args.strict_official,
    )
    print(f"Verified {len(entries)} OSCD city pairs in {args.output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

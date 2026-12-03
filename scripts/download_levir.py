"""Download or verify LEVIR-CD official splits into data/raw/levir_cd/."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from ml.datasets.levir import discover_levir_samples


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
        description="Prepare or verify LEVIR-CD dataset (see docs/dataset_cards.md for license)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/levir_cd"),
        help="Target directory for raw LEVIR-CD splits.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Optional local LEVIR-CD .zip archive to extract safely.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Optional mirror URL to download LEVIR-CD .zip archive.",
    )
    parser.add_argument(
        "--strict-counts",
        action="store_true",
        help="Require exact official counts (445 train / 64 val / 128 test).",
    )
    args = parser.parse_args()

    print("License reminder: Review LEVIR-CD terms in docs/dataset_cards.md before use.")
    if args.url and not args.archive:
        archive_path = args.output_dir.parent / "levir_cd.zip"
        print(f"Downloading archive to {archive_path}...")
        download_file(args.url, archive_path)
        safe_extract_zip(archive_path, args.output_dir)
    elif args.archive:
        print(f"Extracting {args.archive} to {args.output_dir}...")
        safe_extract_zip(args.archive, args.output_dir)

    entries = discover_levir_samples(args.output_dir, strict_counts=args.strict_counts)
    print(f"Verified {len(entries)} LEVIR-CD pairs in {args.output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

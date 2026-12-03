"""LEVIR-CD official split discovery and manifest generation (RGB, 0.5 m)."""

from __future__ import annotations

from pathlib import Path

from ml.preprocessing.exceptions import GeospatialValidationError
from ml.preprocessing.manifests import ManifestEntry, SplitName

LEVIR_OFFICIAL_SPLITS: tuple[SplitName, ...] = ("train", "val", "test")
LEVIR_EXPECTED_COUNTS: dict[SplitName, int] = {
    "train": 445,
    "val": 64,
    "test": 128,
}
LEVIR_BANDS: tuple[str, ...] = ("R", "G", "B")
LEVIR_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".tif", ".tiff")


def _find_matching_file(directory: Path, stem: str) -> Path | None:
    """Find a file matching stem with a supported image extension."""
    for ext in LEVIR_IMAGE_EXTENSIONS:
        candidate = directory / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def discover_levir_samples(
    root_dir: Path,
    *,
    splits: tuple[SplitName, ...] = LEVIR_OFFICIAL_SPLITS,
    strict_counts: bool = False,
) -> list[ManifestEntry]:
    """Discover LEVIR-CD image pairs and binary change labels using official splits only."""
    if not root_dir.is_dir():
        raise GeospatialValidationError(
            f"LEVIR-CD directory does not exist: {root_dir}.",
            hint="Download or extract LEVIR-CD into data/raw/levir_cd first.",
        )

    entries: list[ManifestEntry] = []
    for split in splits:
        split_dir = root_dir / split
        dir_a = split_dir / "A"
        dir_b = split_dir / "B"
        dir_label = split_dir / "label"

        if not (dir_a.is_dir() and dir_b.is_dir() and dir_label.is_dir()):
            raise GeospatialValidationError(
                f"LEVIR-CD split '{split}' is missing A/, B/, or label/ directories.",
                hint="Verify the official LEVIR-CD train/val/test directory structure.",
            )

        files_a = sorted(
            p for p in dir_a.iterdir() if p.is_file() and p.suffix.lower() in LEVIR_IMAGE_EXTENSIONS
        )
        if strict_counts and len(files_a) != LEVIR_EXPECTED_COUNTS[split]:
            raise GeospatialValidationError(
                f"LEVIR-CD split '{split}' has {len(files_a)} pairs, expected official count "
                f"{LEVIR_EXPECTED_COUNTS[split]}.",
                hint="Verify the complete official LEVIR-CD archive was extracted.",
            )

        for path_a in files_a:
            stem = path_a.stem
            path_b = _find_matching_file(dir_b, stem)
            path_label = _find_matching_file(dir_label, stem)
            if path_b is None or path_label is None:
                raise GeospatialValidationError(
                    f"LEVIR-CD sample '{split}/{stem}' is missing matching B or label file.",
                    hint="Ensure every sample has matching files in A/, B/, and label/.",
                )

            entries.append(
                ManifestEntry(
                    dataset="levir_cd",
                    split=split,
                    sample_id=f"{split}_{stem}",
                    image_a_path=str(path_a),
                    image_b_path=str(path_b),
                    label_path=str(path_label),
                    crs=None,
                    resolution_m=0.5,
                    bands=LEVIR_BANDS,
                    metadata={"official_split": split, "stem": stem},
                )
            )

    return entries

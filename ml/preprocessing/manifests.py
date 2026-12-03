"""Manifest serialization and official-split leakage verification."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from ml.preprocessing.exceptions import GeospatialValidationError

SplitName = Literal["train", "val", "test"]


@dataclass(frozen=True)
class ManifestEntry:
    """Single dataset sample or tile entry in a dataset manifest."""

    dataset: str
    split: SplitName
    sample_id: str
    image_a_path: str
    image_b_path: str
    label_path: str | None = None
    tile_path: str | None = None
    crs: str | None = None
    resolution_m: float | None = None
    bands: tuple[str, ...] = ()
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        payload = asdict(self)
        payload["bands"] = list(self.bands)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ManifestEntry:
        """Construct a ManifestEntry from a parsed dictionary."""
        return cls(
            dataset=str(payload["dataset"]),
            split=payload["split"],
            sample_id=str(payload["sample_id"]),
            image_a_path=str(payload["image_a_path"]),
            image_b_path=str(payload["image_b_path"]),
            label_path=payload.get("label_path"),
            tile_path=payload.get("tile_path"),
            crs=payload.get("crs"),
            resolution_m=payload.get("resolution_m"),
            bands=tuple(payload.get("bands") or ()),
            metadata=payload.get("metadata"),
        )


def verify_no_split_leakage(entries: list[ManifestEntry]) -> None:
    """Ensure sample/region IDs never appear across multiple splits."""
    seen_by_split: dict[SplitName, set[str]] = {"train": set(), "val": set(), "test": set()}
    for entry in entries:
        base_id = entry.sample_id.split("__tile_", 1)[0]
        seen_by_split[entry.split].add(base_id)

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = seen_by_split[left] & seen_by_split[right]
        if overlap:
            sample = sorted(overlap)[0]
            raise GeospatialValidationError(
                f"Split leakage detected between '{left}' and '{right}' for '{sample}'.",
                hint="Keep official train, val, and test splits strictly disjoint.",
            )


def write_manifest(entries: list[ManifestEntry], output_path: Path) -> Path:
    """Verify split integrity and write manifest entries to JSONL."""
    verify_no_split_leakage(entries)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry.to_dict(), ensure_ascii=True) + "\n")
    return output_path


def read_manifest(manifest_path: Path) -> list[ManifestEntry]:
    """Read manifest entries from a JSONL file and verify split integrity."""
    if not manifest_path.is_file():
        raise GeospatialValidationError(
            f"Manifest file not found: {manifest_path.name}.",
            hint="Generate the manifest with scripts/prepare_tiles.py first.",
        )
    entries: list[ManifestEntry] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                entries.append(ManifestEntry.from_dict(json.loads(stripped)))
    verify_no_split_leakage(entries)
    return entries

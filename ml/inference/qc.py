"""Quality-control (QC) metrics, transparent warnings, and qc.json writer."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from ml.inference.masking import MaskBundle

LIMITATIONS_NOTE = (
    "Automated image-change detection outputs represent model-predicted probability of "
    "spectral/structural image change and do not establish the cause of each change."
)


@dataclass(frozen=True)
class QCThresholds:
    """Configurable thresholds triggering QC warnings."""

    min_valid_coverage_pct: float = 70.0
    max_cloud_exclusion_pct: float = 20.0
    max_date_gap_days: int = 1095
    max_season_gap_days: int = 60
    near_threshold_margin: float = 0.10
    max_near_threshold_share: float = 0.30


@dataclass(frozen=True)
class QCWarning:
    """Structured QC warning surfaced in UI and PDF reports."""

    code: str
    severity: str
    message: str


def _season_day_gap(date_a: date, date_b: date) -> int:
    """Circular day-of-year distance between two acquisition dates (0..183)."""
    doy_a = date_a.timetuple().tm_yday
    doy_b = date_b.timetuple().tm_yday
    diff = abs(doy_a - doy_b)
    return min(diff, 365 - diff)


def build_qc_report(
    *,
    masks: MaskBundle,
    prob_map: np.ndarray,
    binary_mask: np.ndarray,
    threshold: float,
    model_name: str,
    model_version: str,
    checkpoint_sha256: str,
    config_snapshot: dict[str, Any],
    acquisition_date_a: date | None = None,
    acquisition_date_b: date | None = None,
    qc_thresholds: QCThresholds | None = None,
    extra_warnings: tuple[QCWarning, ...] = (),
) -> dict[str, Any]:
    """Compute QC statistics, warnings, and transparency metadata."""
    cfg = qc_thresholds or QCThresholds()
    total_pixels = int(masks.valid_mask.size)
    denom = float(max(1, total_pixels))

    valid_coverage_pct = float(np.count_nonzero(masks.valid_mask)) / denom * 100.0
    excluded_pct_by_reason = {
        "nodata": float(np.count_nonzero(masks.nodata_mask)) / denom * 100.0,
        "cloud": float(np.count_nonzero(masks.cloud_mask)) / denom * 100.0,
        "shadow": float(np.count_nonzero(masks.shadow_mask)) / denom * 100.0,
        "cirrus": float(np.count_nonzero(masks.cirrus_mask)) / denom * 100.0,
        "water": float(np.count_nonzero(masks.water_mask)) / denom * 100.0,
    }

    valid_probs = prob_map[masks.valid_mask & np.isfinite(prob_map)]
    hist_counts, bin_edges = np.histogram(valid_probs, bins=10, range=(0.0, 1.0))

    changed_valid = (binary_mask > 0) & masks.valid_mask & np.isfinite(prob_map)
    changed_count = int(np.count_nonzero(changed_valid))
    if changed_count > 0:
        near_mask = np.abs(prob_map[changed_valid] - threshold) <= cfg.near_threshold_margin
        near_threshold_share = float(np.count_nonzero(near_mask)) / float(changed_count)
    else:
        near_threshold_share = 0.0

    warnings: list[QCWarning] = list(extra_warnings)
    for msg in masks.warnings:
        warnings.append(QCWarning(code="missing_scl", severity="warning", message=msg))

    if valid_coverage_pct < cfg.min_valid_coverage_pct:
        warnings.append(
            QCWarning(
                code="low_valid_coverage",
                severity="warning",
                message=(
                    f"Valid analysed coverage is {valid_coverage_pct:.1f}%, below "
                    f"{cfg.min_valid_coverage_pct:.1f}%."
                ),
            )
        )

    cloud_total_pct = (
        excluded_pct_by_reason["cloud"]
        + excluded_pct_by_reason["cirrus"]
        + excluded_pct_by_reason["shadow"]
    )
    if cloud_total_pct > cfg.max_cloud_exclusion_pct:
        warnings.append(
            QCWarning(
                code="high_cloud_exclusion",
                severity="warning",
                message=(
                    f"Cloud/cirrus/shadow masking excluded {cloud_total_pct:.1f}% of pixels "
                    f"(threshold {cfg.max_cloud_exclusion_pct:.1f}%)."
                ),
            )
        )

    if acquisition_date_a is not None and acquisition_date_b is not None:
        date_gap = abs((acquisition_date_b - acquisition_date_a).days)
        if date_gap > cfg.max_date_gap_days:
            warnings.append(
                QCWarning(
                    code="large_date_gap",
                    severity="warning",
                    message=(
                        f"Acquisition gap is {date_gap} days "
                        f"(exceeds {cfg.max_date_gap_days} days)."
                    ),
                )
            )
        season_gap = _season_day_gap(acquisition_date_a, acquisition_date_b)
        if season_gap > cfg.max_season_gap_days:
            warnings.append(
                QCWarning(
                    code="season_gap",
                    severity="warning",
                    message=(
                        f"Seasonal day-of-year gap is {season_gap} days "
                        f"(exceeds {cfg.max_season_gap_days} days); "
                        "phenology differences may appear."
                    ),
                )
            )

    if near_threshold_share > cfg.max_near_threshold_share:
        warnings.append(
            QCWarning(
                code="many_near_threshold_detections",
                severity="info",
                message=(
                    f"{near_threshold_share * 100:.1f}% of detected pixels have model-predicted "
                    f"probability within +/-{cfg.near_threshold_margin:.2f} of threshold "
                    f"{threshold:.2f}."
                ),
            )
        )

    return {
        "valid_coverage_pct": round(valid_coverage_pct, 4),
        "excluded_pct_by_reason": {k: round(v, 4) for k, v in excluded_pct_by_reason.items()},
        "has_scl": masks.has_scl,
        "threshold": threshold,
        "near_threshold_share": round(near_threshold_share, 4),
        "probability_histogram": {
            "bin_edges": [round(float(x), 2) for x in bin_edges.tolist()],
            "counts": [int(c) for c in hist_counts.tolist()],
        },
        "model": {
            "name": model_name,
            "version": model_version,
            "checkpoint_sha256": checkpoint_sha256,
        },
        "config_snapshot": config_snapshot,
        "warnings": [asdict(w) for w in warnings],
        "limitations_note": LIMITATIONS_NOTE,
    }


def write_qc_json(qc_report: dict[str, Any], output_path: Path) -> Path:
    """Persist QC report as formatted qc.json."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(qc_report, indent=2), encoding="utf-8")
    return output_path

"""Public inference pipeline consumed by the backend via ml.inference."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch

from ml.evaluation.metrics import sha256_file
from ml.inference.blending import predict_tiled_probability
from ml.inference.masking import build_pair_masks, save_mask_rasters
from ml.inference.measurement import AreaMetrics, compute_area_metrics
from ml.inference.postprocessing import (
    PolygonFeature,
    apply_optional_ndvi_filter,
    extract_polygons,
    remove_small_regions,
    save_prediction_geotiffs,
)
from ml.inference.qc import QCThresholds, build_qc_report, write_qc_json
from ml.models.siamese_unet import SiameseUNet, SiameseUNetConfig
from ml.preprocessing.alignment import AlignmentConfig, AlignmentReport, align_image_pair
from ml.preprocessing.exceptions import GeospatialValidationError
from ml.preprocessing.normalization import (
    LEVIR_RGB_NORMALIZATION,
    OSCD_S2_NORMALIZATION,
    NormalizationConfig,
)
from ml.preprocessing.tiling import DEFAULT_OVERLAP, DEFAULT_TILE_SIZE
from ml.preprocessing.validators import ValidationLimits, validate_geotiff


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration for a single change-detection inference run."""

    model_name: str
    model_version: str
    normalization_mode: str = "oscd_s2"
    bands: tuple[str, ...] = ("B02", "B03", "B04", "B08")
    threshold: float = 0.5
    min_overlap_ratio: float = 0.60
    min_resolution_m: float | None = 5.0
    max_resolution_m: float | None = 20.0
    min_region_pixels: int = 4
    min_polygon_area_ha: float = 0.01
    simplify_tolerance_m: float = 2.0
    ndvi_filter_enabled: bool = False
    ndvi_min_drop: float = 0.15
    tile_size: int = DEFAULT_TILE_SIZE
    overlap: int = DEFAULT_OVERLAP
    batch_size: int = 8
    use_amp: bool = True

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["bands"] = list(self.bands)
        return payload


@dataclass(frozen=True)
class InferenceResult:
    """Complete artifacts and measurements produced by run_inference."""

    area_metrics: AreaMetrics
    alignment_report: AlignmentReport
    polygons: list[PolygonFeature]
    qc_report: dict[str, Any]
    probability_tif_path: Path
    binary_tif_path: Path
    geojson_path: Path
    qc_json_path: Path
    mask_paths: dict[str, Path]


def load_verified_model_card(model_card_path: Path) -> dict[str, Any]:
    """Load and verify a registered model card JSON and its checkpoint SHA-256."""
    if not model_card_path.is_file():
        raise GeospatialValidationError(
            "Model card JSON not found; refusing to load unregistered checkpoint.",
            hint="Run scripts/register_model.py <model_name> to generate a valid model card.",
        )

    try:
        card = json.loads(model_card_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GeospatialValidationError(
            "Model card JSON is malformed.",
            hint="Re-generate the model card with scripts/register_model.py.",
        ) from exc

    required = (
        "model_name",
        "version",
        "checkpoint_path",
        "checkpoint_sha256",
        "bands",
        "resolution_range_m",
    )
    missing = [key for key in required if key not in card]
    if missing:
        raise GeospatialValidationError(
            f"Model card is missing required field(s): {', '.join(missing)}.",
            hint="Re-generate the model card with scripts/register_model.py.",
        )

    ckpt_path = Path(card["checkpoint_path"])
    if not ckpt_path.is_absolute():
        ckpt_path = model_card_path.parent / ckpt_path.name
        if not ckpt_path.is_file():
            ckpt_path = Path(card["checkpoint_path"])

    if not ckpt_path.is_file():
        raise GeospatialValidationError(
            "Model checkpoint file referenced by model card does not exist.",
            hint="Place best.pt in artifacts/checkpoints/<model_name>/ and re-register.",
        )

    actual_sha = sha256_file(ckpt_path)
    if actual_sha != card["checkpoint_sha256"]:
        raise GeospatialValidationError(
            "Checkpoint SHA-256 does not match model card; refusing to load.",
            hint="Verify checkpoint integrity or re-run scripts/register_model.py.",
        )

    card["resolved_checkpoint_path"] = str(ckpt_path)
    return card


def load_model_from_card(
    model_card_path: Path,
    *,
    device: torch.device | None = None,
) -> tuple[SiameseUNet, dict[str, Any]]:
    """Instantiate SiameseUNet from a verified model card JSON."""
    card = load_verified_model_card(model_card_path)
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(
        card["resolved_checkpoint_path"],
        map_location=target_device,
        weights_only=False,
    )

    bands = tuple(card["bands"])
    arch = SiameseUNetConfig(
        encoder_name=str(card.get("encoder_name", "resnet34")),
        in_channels=len(bands),
        pretrained=False,
        freeze_encoder_stages=int(card.get("freeze_encoder_stages", 0)),
    )
    model = SiameseUNet(arch)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, card


def _resolve_normalization(mode: str) -> NormalizationConfig:
    if mode == "levir_rgb":
        return LEVIR_RGB_NORMALIZATION
    if mode == "oscd_s2":
        return OSCD_S2_NORMALIZATION
    raise GeospatialValidationError(
        f"Unsupported normalization mode '{mode}'.",
        hint="Use 'levir_rgb' or 'oscd_s2'.",
    )


def run_inference(
    image_a_path: Path,
    image_b_path: Path,
    output_dir: Path,
    *,
    config: InferenceConfig,
    model_card_path: Path | None = None,
    model: SiameseUNet | None = None,
    scl_a_path: Path | None = None,
    scl_b_path: Path | None = None,
    acquisition_date_a: date | None = None,
    acquisition_date_b: date | None = None,
    limits: ValidationLimits | None = None,
    qc_thresholds: QCThresholds | None = None,
) -> InferenceResult:
    """Run full validated geospatial change-detection inference pipeline."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_sha256 = "in-memory-model"
    if model is None:
        if model_card_path is None:
            raise GeospatialValidationError(
                "Either model_card_path or an in-memory model must be provided.",
                hint="Pass a verified model_card.json path.",
            )
        model, card = load_model_from_card(model_card_path, device=device)
        checkpoint_sha256 = str(card["checkpoint_sha256"])

    meta_a = validate_geotiff(image_a_path, limits=limits)
    meta_b = validate_geotiff(image_b_path, limits=limits)
    date_a = acquisition_date_a or meta_a.acquisition_date
    date_b = acquisition_date_b or meta_b.acquisition_date

    output_dir.mkdir(parents=True, exist_ok=True)
    aligned_b_path = output_dir / "aligned_b.tif"
    align_cfg = AlignmentConfig(
        min_overlap_ratio=config.min_overlap_ratio,
        expected_bands=len(config.bands),
        min_resolution_m=config.min_resolution_m,
        max_resolution_m=config.max_resolution_m,
    )
    alignment_report = align_image_pair(
        image_a_path,
        image_b_path,
        aligned_b_path,
        config=align_cfg,
        limits=limits,
    )

    masks = build_pair_masks(
        image_a_path,
        aligned_b_path,
        scl_a_path=scl_a_path,
        scl_b_path=scl_b_path,
    )
    mask_paths = save_mask_rasters(masks, image_a_path, output_dir / "masks")

    norm_config = _resolve_normalization(config.normalization_mode)
    prob_map = predict_tiled_probability(
        model,
        image_a_path,
        aligned_b_path,
        valid_mask=masks.valid_mask,
        norm_config=norm_config,
        device=device,
        tile_size=config.tile_size,
        overlap=config.overlap,
        batch_size=config.batch_size,
        use_amp=config.use_amp,
    )

    binary_raw = np.zeros(prob_map.shape, dtype=np.uint8)
    valid_finite = masks.valid_mask & np.isfinite(prob_map)
    binary_raw[valid_finite] = (prob_map[valid_finite] >= config.threshold).astype(np.uint8)
    binary_clean = remove_small_regions(binary_raw, min_pixels=config.min_region_pixels)

    if config.ndvi_filter_enabled:
        binary_clean = apply_optional_ndvi_filter(
            binary_clean,
            image_a_path,
            aligned_b_path,
            min_ndvi_drop=config.ndvi_min_drop,
        )

    with rasterio.open(image_a_path) as ref_src:
        ref_crs = ref_src.crs.to_string()
        ref_transform = ref_src.transform
        ref_bounds = (
            float(ref_src.bounds.left),
            float(ref_src.bounds.bottom),
            float(ref_src.bounds.right),
            float(ref_src.bounds.top),
        )

    area_metrics = compute_area_metrics(
        binary_clean,
        prob_map,
        masks.valid_mask,
        src_crs=ref_crs,
        src_transform=ref_transform,
        bounds=ref_bounds,
    )

    prob_tif_path, bin_tif_path = save_prediction_geotiffs(
        prob_map,
        binary_clean,
        masks.valid_mask,
        image_a_path,
        output_dir,
    )

    geojson_path = output_dir / "polygons.geojson"
    polygons = extract_polygons(
        binary_clean,
        prob_map,
        masks.valid_mask,
        src_crs=ref_crs,
        src_transform=ref_transform,
        bounds=ref_bounds,
        min_area_ha=config.min_polygon_area_ha,
        simplify_tolerance_m=config.simplify_tolerance_m,
        geojson_output_path=geojson_path,
    )

    qc_report = build_qc_report(
        masks=masks,
        prob_map=prob_map,
        binary_mask=binary_clean,
        threshold=config.threshold,
        model_name=config.model_name,
        model_version=config.model_version,
        checkpoint_sha256=checkpoint_sha256,
        config_snapshot=config.to_dict(),
        acquisition_date_a=date_a,
        acquisition_date_b=date_b,
        qc_thresholds=qc_thresholds,
    )
    qc_json_path = write_qc_json(qc_report, output_dir / "qc.json")

    return InferenceResult(
        area_metrics=area_metrics,
        alignment_report=alignment_report,
        polygons=polygons,
        qc_report=qc_report,
        probability_tif_path=prob_tif_path,
        binary_tif_path=bin_tif_path,
        geojson_path=geojson_path,
        qc_json_path=qc_json_path,
        mask_paths=mask_paths,
    )

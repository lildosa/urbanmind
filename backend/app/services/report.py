"""ReportLab PDF report generation from real analysis, QC, and raster outputs."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.app.models.analysis import Analysis
from backend.app.models.image import Image
from backend.app.models.model_record import ModelRecord
from backend.app.models.result import Result
from ml.inference import LIMITATIONS_NOTE


def _render_raster_thumbnail(raster_path: Path, *, mode: str) -> bytes | None:
    """Render a compact PNG thumbnail from a GeoTIFF for embedding in the PDF."""
    if not raster_path.is_file():
        return None
    with rasterio.open(raster_path) as src:
        max_dim = 320
        scale = min(1.0, max_dim / float(max(src.width, src.height)))
        out_h = max(1, int(round(src.height * scale)))
        out_w = max(1, int(round(src.width * scale)))

        if mode == "rgb":
            band_count = min(3, src.count)
            arr = src.read(list(range(1, band_count + 1)), out_shape=(band_count, out_h, out_w))
            if band_count < 3:
                arr = np.repeat(arr[:1], 3, axis=0)
            arr_f = arr.astype(np.float32)
            finite = arr_f[np.isfinite(arr_f)]
            max_val = float(np.max(finite)) if finite.size > 0 else 1.0
            denom = 255.0 if max_val <= 255.0 else 3000.0
            rgb = np.clip(np.moveaxis(arr_f, 0, -1) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
            img = PILImage.fromarray(rgb, mode="RGB")
        else:
            band = src.read(1, out_shape=(out_h, out_w)).astype(np.float32)
            rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            valid = np.isfinite(band) & (band != (src.nodata if src.nodata is not None else -9999))
            changed = valid & (band > 0.5 if mode == "prob" else band == 1)
            rgb[valid] = (20, 40, 60)
            rgb[changed] = (239, 68, 68)
            img = PILImage.fromarray(rgb, mode="RGB")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate_analysis_pdf(
    *,
    analysis: Analysis,
    image_a: Image,
    image_b: Image,
    model_rec: ModelRecord,
    result: Result,
    qc_data: dict[str, Any],
    output_pdf_path: Path,
) -> Path:
    """Generate a complete PDF report from real analysis results and save to output_pdf_path."""
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()

    duration_str = "N/A"
    if analysis.started_at is not None and analysis.completed_at is not None:
        secs = max(0.0, (analysis.completed_at - analysis.started_at).total_seconds())
        duration_str = f"{secs:.2f} s"

    model_metrics = json.loads(model_rec.metrics_json) if model_rec.metrics_json else None
    if isinstance(model_metrics, dict):
        metrics_str = (
            f"Precision: {model_metrics.get('precision', 'N/A'):.3f}, "
            f"Recall: {model_metrics.get('recall', 'N/A'):.3f}, "
            f"F1: {model_metrics.get('f1', 'N/A'):.3f}, "
            f"IoU: {model_metrics.get('iou', 'N/A'):.3f}"
            if all(
                isinstance(model_metrics.get(k), int | float)
                for k in ("precision", "recall", "f1", "iou")
            )
            else "Recorded metrics unavailable"
        )
    else:
        metrics_str = "No evaluation metrics recorded"

    story: list[Any] = []
    story.append(
        Paragraph(f"URBANMIND Change Detection Report: {analysis.project_name}", styles["Title"])
    )
    story.append(
        Paragraph(
            f"Analysis ID: {analysis.id} | Region: {analysis.region_name or 'Unspecified'} | "
            f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 0.4 * cm))

    # Summary Table
    story.append(Paragraph("Predicted Change Summary", styles["Heading2"]))
    mean_chg = (
        f"{result.mean_changed_probability:.3f}"
        if result.mean_changed_probability is not None
        else "N/A"
    )
    mean_val = (
        f"{result.mean_valid_probability:.3f}"
        if result.mean_valid_probability is not None
        else "N/A"
    )
    summary_rows = [
        ["Metric", "Value"],
        ["Predicted Change Area", f"{result.changed_ha:.2f} ha"],
        ["Valid Analysed Area (Denominator)", f"{result.valid_area_ha:.2f} ha"],
        ["Percent Predicted Change", f"{result.percent_change:.2f}%"],
        ["Mean Model-Predicted Probability (Changed)", mean_chg],
        ["Mean Model-Predicted Probability (Valid Region)", mean_val],
        ["Processing Duration", duration_str],
    ]
    summary_table = Table(summary_rows, colWidths=[9.5 * cm, 7.5 * cm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 0.4 * cm))

    # Input & Model Metadata
    story.append(Paragraph("Inputs, Model Card & Configuration", styles["Heading2"]))
    meta_rows = [
        [
            "Image A (Earlier)",
            f"{image_a.width}x{image_a.height} px, {image_a.band_count} bands, "
            f"{image_a.crs}, Date: {image_a.acquisition_date or 'N/A'}",
        ],
        [
            "Image B (Later)",
            f"{image_b.width}x{image_b.height} px, {image_b.band_count} bands, "
            f"{image_b.crs}, Date: {image_b.acquisition_date or 'N/A'}",
        ],
        ["Model", f"{model_rec.name} v{model_rec.version} ({model_rec.dataset})"],
        ["Checkpoint SHA-256", model_rec.checkpoint_sha256],
        ["Model Validation Metrics", metrics_str],
        ["Config Snapshot", json.dumps(qc_data.get("config_snapshot", {}))],
    ]
    meta_table = Table(meta_rows, colWidths=[4.5 * cm, 12.5 * cm])
    meta_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 0.4 * cm))

    # Thumbnails (Image A, Image B, Predicted Change)
    thumb_a = _render_raster_thumbnail(Path(image_a.storage_path), mode="rgb")
    thumb_b = _render_raster_thumbnail(Path(image_b.storage_path), mode="rgb")
    thumb_c = (
        _render_raster_thumbnail(Path(result.binary_raster_path), mode="binary")
        if result.binary_raster_path
        else None
    )
    thumbs: list[Any] = []
    labels: list[str] = []
    for lbl, raw in (
        ("Before (Image A)", thumb_a),
        ("After (Image B)", thumb_b),
        ("Predicted Change", thumb_c),
    ):
        if raw is not None:
            thumbs.append(RLImage(io.BytesIO(raw), width=5.0 * cm, height=5.0 * cm))
            labels.append(lbl)
    if thumbs:
        story.append(Paragraph("Visual Overview", styles["Heading2"]))
        img_table = Table([labels, thumbs], colWidths=[5.5 * cm] * len(thumbs))
        story.append(img_table)
        story.append(Spacer(1, 0.4 * cm))

    # QC Summary & Warnings
    story.append(Paragraph("Quality Control (QC) & Warnings", styles["Heading2"]))
    excl = qc_data.get("excluded_pct_by_reason", {})
    story.append(
        Paragraph(
            f"Valid coverage: {qc_data.get('valid_coverage_pct', 0.0):.1f}% | "
            f"Excluded — Cloud: {excl.get('cloud', 0.0):.1f}%, "
            f"Shadow: {excl.get('shadow', 0.0):.1f}%, "
            f"Cirrus: {excl.get('cirrus', 0.0):.1f}%, "
            f"Water: {excl.get('water', 0.0):.1f}%, "
            f"Nodata: {excl.get('nodata', 0.0):.1f}%",
            styles["Normal"],
        )
    )
    warnings = qc_data.get("warnings", [])
    if warnings:
        for warn in warnings:
            story.append(
                Paragraph(
                    f"• [{warn.get('code', 'warning')}] {warn.get('message', '')}", styles["Normal"]
                )
            )
    else:
        story.append(Paragraph("• No QC warnings triggered.", styles["Normal"]))

    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("Limitations & Data Attribution", styles["Heading2"]))
    story.append(Paragraph(LIMITATIONS_NOTE, styles["Normal"]))
    story.append(
        Paragraph(
            "Attribution: Contains modified Copernicus Sentinel data "
            "(where Sentinel-2 inputs are used) and/or user-provided GeoTIFF imagery.",
            styles["Normal"],
        )
    )

    doc = SimpleDocTemplate(str(output_pdf_path), pagesize=A4)
    doc.build(story)
    return output_pdf_path

"""Analyses, results, QC, and raster tile endpoints."""

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import NotFoundError, ValidationFailedError
from backend.app.core.security import get_client_ip, require_api_key, security_limiter
from backend.app.db.session import get_db
from backend.app.models.analysis import Analysis
from backend.app.models.image import Image
from backend.app.models.model_record import ModelRecord
from backend.app.models.polygon import Polygon
from backend.app.models.result import Result
from backend.app.schemas.analyses import (
    AnalysisCreateRequest,
    AnalysisResponse,
    AnalysisResultsResponse,
    PolygonResponse,
)
from backend.app.services.model_registry import sync_models_from_cards
from backend.app.services.report import generate_analysis_pdf
from backend.app.services.tiles import render_xyz_tile
from ml.inference import LIMITATIONS_NOTE

router = APIRouter(prefix="/analyses", tags=["analyses"])


def _to_analysis_response(row: Analysis) -> AnalysisResponse:
    return AnalysisResponse(
        id=row.id,
        project_name=row.project_name,
        region_name=row.region_name,
        image_a_id=row.image_a_id,
        image_b_id=row.image_b_id,
        model_id=row.model_id,
        status=row.status,  # type: ignore[arg-type]
        error_message=row.error_message,
        started_at=row.started_at,
        completed_at=row.completed_at,
        created_at=row.created_at,
    )


@router.post("", response_model=AnalysisResponse, status_code=202)
def create_analysis(
    payload: AnalysisCreateRequest,
    request: Request,
    _: None = Depends(require_api_key),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AnalysisResponse:
    """Validate inputs, create a queued analysis job, and enqueue it."""
    client_id = get_client_ip(request)
    security_limiter.check_rate_limit(
        client_id,
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )

    if payload.image_a_id == payload.image_b_id:
        raise ValidationFailedError(
            "Image A and Image B must be distinct uploads.",
            hint="Upload and select two different acquisition dates.",
        )

    img_a = db.get(Image, payload.image_a_id)
    img_b = db.get(Image, payload.image_b_id)
    if img_a is None or img_b is None:
        raise NotFoundError("Uploaded image", hint="Upload both GeoTIFFs before starting analysis.")

    sync_models_from_cards(db, settings.checkpoints_dir)
    model_rec = db.get(ModelRecord, payload.model_id)
    if model_rec is None or not model_rec.is_active:
        raise NotFoundError(
            "Registered model",
            hint="Select an active verified model from GET /api/v1/models.",
        )

    config_snapshot = {
        "min_overlap_ratio": payload.min_overlap_ratio,
        "min_region_pixels": payload.min_region_pixels,
        "min_polygon_area_ha": payload.min_polygon_area_ha,
        "ndvi_filter_enabled": payload.ndvi_filter_enabled,
    }
    analysis = Analysis(
        project_name=payload.project_name,
        region_name=payload.region_name,
        image_a_id=img_a.id,
        image_b_id=img_b.id,
        model_id=model_rec.id,
        status="queued",
        config_snapshot_json=json.dumps(config_snapshot),
    )
    db.add(analysis)
    db.commit()
    db.refresh(analysis)

    job_queue = request.app.state.job_queue
    job_queue.enqueue(analysis.id)
    return _to_analysis_response(analysis)


@router.get("", response_model=list[AnalysisResponse])
def list_analyses(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[AnalysisResponse]:
    """List analysis jobs ordered newest-first."""
    rows = db.scalars(
        select(Analysis).order_by(Analysis.created_at.desc()).offset(offset).limit(limit)
    ).all()
    return [_to_analysis_response(r) for r in rows]


@router.get("/{analysis_id}", response_model=AnalysisResponse)
def get_analysis(analysis_id: str, db: Session = Depends(get_db)) -> AnalysisResponse:
    """Get current status and metadata for an analysis job."""
    row = db.get(Analysis, analysis_id)
    if row is None:
        raise NotFoundError("Analysis")
    return _to_analysis_response(row)


@router.get("/{analysis_id}/results", response_model=AnalysisResultsResponse)
def get_analysis_results(
    analysis_id: str,
    db: Session = Depends(get_db),
) -> AnalysisResultsResponse:
    """Return quantitative results and change polygons for a completed analysis."""
    analysis = db.get(Analysis, analysis_id)
    if analysis is None:
        raise NotFoundError("Analysis")
    if analysis.status != "completed":
        raise ValidationFailedError(
            f"Analysis is currently '{analysis.status}'; results are not ready.",
            hint="Poll GET /api/v1/analyses/{id} until status is 'completed'.",
            status_code=409,
        )

    result_row = db.scalar(select(Result).where(Result.analysis_id == analysis_id))
    if result_row is None:
        raise NotFoundError("Analysis results")

    polygon_rows = db.scalars(select(Polygon).where(Polygon.analysis_id == analysis_id)).all()

    return AnalysisResultsResponse(
        analysis_id=analysis_id,
        changed_ha=result_row.changed_ha,
        valid_area_ha=result_row.valid_area_ha,
        percent_change=result_row.percent_change,
        mean_changed_probability=result_row.mean_changed_probability,
        mean_valid_probability=result_row.mean_valid_probability,
        warnings=json.loads(result_row.warnings_json) if result_row.warnings_json else [],
        polygons=[
            PolygonResponse(
                id=p.id,
                geometry=json.loads(p.geometry_geojson),
                area_ha=p.area_ha,
                mean_probability=p.mean_probability,
            )
            for p in polygon_rows
        ],
        limitations_note=LIMITATIONS_NOTE,
        created_at=result_row.created_at,
    )


@router.get("/{analysis_id}/qc")
def get_analysis_qc(analysis_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return qc.json transparency payload for a completed analysis."""
    analysis = db.get(Analysis, analysis_id)
    if analysis is None:
        raise NotFoundError("Analysis")
    if analysis.status != "completed":
        raise ValidationFailedError(
            f"Analysis is currently '{analysis.status}'; QC report is not ready.",
            hint="Wait until analysis status is 'completed'.",
            status_code=409,
        )

    result_row = db.scalar(select(Result).where(Result.analysis_id == analysis_id))
    if result_row is None or not result_row.qc_json_path:
        raise NotFoundError("QC report")

    qc_path = Path(result_row.qc_json_path)
    if not qc_path.is_file():
        raise NotFoundError("QC report file")
    return dict(json.loads(qc_path.read_text(encoding="utf-8")))


@router.get("/{analysis_id}/tiles/{layer}/{z}/{x}/{y}.png")
def get_analysis_tile(
    analysis_id: str,
    layer: str,
    z: int,
    x: int,
    y: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Serve a 256x256 RGBA PNG XYZ tile for an analysis raster layer."""
    analysis = db.get(Analysis, analysis_id)
    if analysis is None:
        raise NotFoundError("Analysis")

    if layer == "image_a":
        img_a = db.get(Image, analysis.image_a_id)
        if img_a is None:
            raise NotFoundError("Image A")
        raster_path = Path(img_a.storage_path)
    elif layer == "image_b":
        aligned_b = settings.predictions_dir / analysis.id / "aligned_b.tif"
        if aligned_b.is_file():
            raster_path = aligned_b
        else:
            img_b = db.get(Image, analysis.image_b_id)
            if img_b is None:
                raise NotFoundError("Image B")
            raster_path = Path(img_b.storage_path)
    elif layer == "probability":
        raster_path = settings.predictions_dir / analysis.id / "probability.tif"
    elif layer == "binary":
        raster_path = settings.predictions_dir / analysis.id / "binary.tif"
    else:
        raster_path = settings.predictions_dir / analysis.id / "masks" / f"{layer}.tif"

    png_bytes = render_xyz_tile(raster_path, layer, z, x, y)
    return Response(content=png_bytes, media_type="image/png")


def _require_completed_result(analysis_id: str, db: Session) -> tuple[Analysis, Result]:
    analysis = db.get(Analysis, analysis_id)
    if analysis is None:
        raise NotFoundError("Analysis")
    if analysis.status != "completed":
        raise ValidationFailedError(
            f"Analysis is currently '{analysis.status}'; export is available after completion.",
            hint="Wait until analysis status is 'completed'.",
            status_code=409,
        )
    result_row = db.scalar(select(Result).where(Result.analysis_id == analysis_id))
    if result_row is None:
        raise NotFoundError("Analysis results")
    return analysis, result_row


@router.get("/{analysis_id}/export/geotiff")
def export_geotiff(
    analysis_id: str,
    kind: Literal["probability", "binary"] = Query(...),
    db: Session = Depends(get_db),
) -> FileResponse:
    """Export probability or binary GeoTIFF preserving CRS, transform, and nodata."""
    _, result_row = _require_completed_result(analysis_id, db)
    raw_path = (
        result_row.prob_raster_path if kind == "probability" else result_row.binary_raster_path
    )
    if not raw_path:
        raise NotFoundError(f"{kind} GeoTIFF")
    file_path = Path(raw_path)
    if not file_path.is_file():
        raise NotFoundError(f"{kind} GeoTIFF file")

    return FileResponse(
        path=file_path,
        media_type="image/tiff",
        filename=f"urbanmind_{analysis_id}_{kind}.tif",
    )


@router.get("/{analysis_id}/export/geojson")
def export_geojson(
    analysis_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Export detected change polygons as GeoJSON FeatureCollection."""
    _require_completed_result(analysis_id, db)
    geojson_path = settings.predictions_dir / analysis_id / "polygons.geojson"
    if geojson_path.is_file():
        content = geojson_path.read_text(encoding="utf-8")
    else:
        polygon_rows = db.scalars(select(Polygon).where(Polygon.analysis_id == analysis_id)).all()
        collection = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": json.loads(p.geometry_geojson),
                    "properties": {
                        "area_ha": p.area_ha,
                        "mean_probability": p.mean_probability,
                    },
                }
                for p in polygon_rows
            ],
        }
        content = json.dumps(collection, indent=2)

    filename = f"urbanmind_{analysis_id}_polygons.geojson"
    return Response(
        content=content,
        media_type="application/geo+json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/{analysis_id}/report")
def export_pdf_report(
    analysis_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    """Generate and download a ReportLab PDF report from real analysis outputs."""
    analysis, result_row = _require_completed_result(analysis_id, db)
    img_a = db.get(Image, analysis.image_a_id)
    img_b = db.get(Image, analysis.image_b_id)
    model_rec = db.get(ModelRecord, analysis.model_id)
    if img_a is None or img_b is None or model_rec is None:
        raise NotFoundError("Analysis referenced metadata")

    qc_data: dict[str, Any] = {}
    if result_row.qc_json_path and Path(result_row.qc_json_path).is_file():
        qc_data = json.loads(Path(result_row.qc_json_path).read_text(encoding="utf-8"))

    pdf_path = settings.reports_dir / f"{analysis_id}.pdf"
    generate_analysis_pdf(
        analysis=analysis,
        image_a=img_a,
        image_b=img_b,
        model_rec=model_rec,
        result=result_row,
        qc_data=qc_data,
        output_pdf_path=pdf_path,
    )

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=f"urbanmind_{analysis_id}_report.pdf",
    )

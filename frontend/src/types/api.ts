export interface HealthResponse {
  status: "ok";
  database: "connected";
  app: string;
  version: string;
  environment: string;
}

export interface ApiErrorResponse {
  code: string;
  message: string;
  hint: string | null;
}

export interface ImageResponse {
  id: string;
  content_type: string;
  file_size_bytes: number;
  width: number;
  height: number;
  band_count: number;
  dtype: string;
  crs: string;
  resolution_x: number;
  resolution_y: number;
  bounds: number[];
  nodata_value: number | null;
  acquisition_date: string | null;
  created_at: string;
}

export interface ModelMetrics {
  precision: number;
  recall: number;
  f1: number;
  iou: number;
  confusion_matrix: {
    tp: number;
    fp: number;
    tn: number;
    fn: number;
  };
  split?: string;
  seed?: number | null;
}

export interface ModelResponse {
  id: string;
  name: string;
  version: string;
  dataset: string;
  checkpoint_sha256: string;
  supported_bands: string[];
  min_resolution_m: number | null;
  max_resolution_m: number | null;
  metrics: ModelMetrics | null;
  is_active: boolean;
  created_at: string;
}

export type AnalysisStatus = "queued" | "processing" | "completed" | "failed";

export interface AnalysisCreateRequest {
  project_name: string;
  region_name: string | null;
  image_a_id: string;
  image_b_id: string;
  model_id: string;
  min_overlap_ratio: number;
  min_region_pixels: number;
  min_polygon_area_ha: number;
  ndvi_filter_enabled: boolean;
}

export interface AnalysisResponse {
  id: string;
  project_name: string;
  region_name: string | null;
  image_a_id: string;
  image_b_id: string;
  model_id: string;
  status: AnalysisStatus;
  error_message: string | null;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
}

export interface QCWarning {
  code: string;
  severity: string;
  message: string;
}

export interface GeoJsonGeometry {
  type: string;
  coordinates: unknown;
}

export interface PolygonResponse {
  id: string;
  geometry: GeoJsonGeometry;
  area_ha: number;
  mean_probability: number;
}

export interface AnalysisResultsResponse {
  analysis_id: string;
  changed_ha: number;
  valid_area_ha: number;
  percent_change: number;
  mean_changed_probability: number | null;
  mean_valid_probability: number | null;
  warnings: QCWarning[];
  polygons: PolygonResponse[];
  limitations_note: string;
  created_at: string;
}

export interface QCReportResponse {
  valid_coverage_pct: number;
  excluded_pct_by_reason: Record<string, number>;
  has_scl: boolean;
  threshold: number;
  near_threshold_share: number;
  probability_histogram: {
    bin_edges: number[];
    counts: number[];
  };
  model: {
    name: string;
    version: string;
    checkpoint_sha256: string;
  };
  config_snapshot: Record<string, unknown>;
  warnings: QCWarning[];
  limitations_note: string;
}

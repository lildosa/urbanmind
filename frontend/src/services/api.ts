import type {
  AnalysisCreateRequest,
  AnalysisResponse,
  AnalysisResultsResponse,
  ApiErrorResponse,
  HealthResponse,
  ImageResponse,
  ModelResponse,
  QCReportResponse,
} from "../types/api";

const API_BASE = "/api/v1";

export class ApiClientError extends Error {
  readonly code: string;
  readonly hint: string | null;
  readonly status: number;

  constructor(status: number, payload: ApiErrorResponse) {
    super(payload.message);
    this.status = status;
    this.code = payload.code;
    this.hint = payload.hint;
  }
}

async function parseJsonOrThrow<T>(response: Response, fallbackMessage: string): Promise<T> {
  if (!response.ok) {
    let payload: ApiErrorResponse = {
      code: `http_${response.status}`,
      message: fallbackMessage,
      hint: null,
    };
    try {
      payload = (await response.json()) as ApiErrorResponse;
    } catch {
      // Keep fallback error payload when response body is not JSON.
    }
    throw new ApiClientError(response.status, payload);
  }
  return (await response.json()) as T;
}

function buildHeaders(apiKey?: string, includeJson = false): Record<string, string> {
  const headers: Record<string, string> = { Accept: "application/json" };
  if (includeJson) {
    headers["Content-Type"] = "application/json";
  }
  if (apiKey && apiKey.trim().length > 0) {
    headers["X-API-Key"] = apiKey.trim();
  }
  return headers;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE}/health`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  return parseJsonOrThrow<HealthResponse>(response, "Backend health check failed.");
}

export async function listModels(signal?: AbortSignal): Promise<ModelResponse[]> {
  const response = await fetch(`${API_BASE}/models`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  return parseJsonOrThrow<ModelResponse[]>(response, "Failed to load registered models.");
}

export async function uploadGeoTiff(
  file: File,
  acquisitionDate?: string,
  apiKey?: string
): Promise<ImageResponse> {
  const form = new FormData();
  form.append("file", file);
  if (acquisitionDate && acquisitionDate.trim().length > 0) {
    form.append("acquisition_date", acquisitionDate.trim());
  }

  const response = await fetch(`${API_BASE}/uploads`, {
    method: "POST",
    headers: buildHeaders(apiKey, false),
    body: form,
  });
  return parseJsonOrThrow<ImageResponse>(response, "GeoTIFF upload failed.");
}

export async function getUploadMetadata(
  imageId: string,
  signal?: AbortSignal
): Promise<ImageResponse> {
  const response = await fetch(`${API_BASE}/uploads/${encodeURIComponent(imageId)}`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  return parseJsonOrThrow<ImageResponse>(response, "Failed to fetch uploaded image metadata.");
}

export async function createAnalysis(
  payload: AnalysisCreateRequest,
  apiKey?: string
): Promise<AnalysisResponse> {
  const response = await fetch(`${API_BASE}/analyses`, {
    method: "POST",
    headers: buildHeaders(apiKey, true),
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<AnalysisResponse>(response, "Failed to start analysis.");
}

export async function listAnalyses(signal?: AbortSignal): Promise<AnalysisResponse[]> {
  const response = await fetch(`${API_BASE}/analyses`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  return parseJsonOrThrow<AnalysisResponse[]>(response, "Failed to load analysis history.");
}

export async function getAnalysis(
  analysisId: string,
  signal?: AbortSignal
): Promise<AnalysisResponse> {
  const response = await fetch(`${API_BASE}/analyses/${encodeURIComponent(analysisId)}`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  return parseJsonOrThrow<AnalysisResponse>(response, "Failed to fetch analysis status.");
}

export async function getAnalysisResults(
  analysisId: string,
  signal?: AbortSignal
): Promise<AnalysisResultsResponse> {
  const response = await fetch(`${API_BASE}/analyses/${encodeURIComponent(analysisId)}/results`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  return parseJsonOrThrow<AnalysisResultsResponse>(response, "Failed to fetch analysis results.");
}

export async function getAnalysisQc(
  analysisId: string,
  signal?: AbortSignal
): Promise<QCReportResponse> {
  const response = await fetch(`${API_BASE}/analyses/${encodeURIComponent(analysisId)}/qc`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
  });
  return parseJsonOrThrow<QCReportResponse>(response, "Failed to fetch QC report.");
}

export function getTileUrlTemplate(analysisId: string, layer: string): string {
  return `${API_BASE}/analyses/${encodeURIComponent(analysisId)}/tiles/${encodeURIComponent(layer)}/{z}/{x}/{y}.png`;
}

export function getExportUrl(
  analysisId: string,
  kind: "probability" | "binary" | "geojson" | "report"
): string {
  const encodedId = encodeURIComponent(analysisId);
  if (kind === "probability" || kind === "binary") {
    return `${API_BASE}/analyses/${encodedId}/export/geotiff?kind=${kind}`;
  }
  if (kind === "geojson") {
    return `${API_BASE}/analyses/${encodedId}/export/geojson`;
  }
  return `${API_BASE}/analyses/${encodedId}/report`;
}

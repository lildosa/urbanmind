import { useEffect, useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import {
  ApiClientError,
  createAnalysis,
  getAnalysis,
  listModels,
  uploadGeoTiff,
} from "../services/api";
import type { AnalysisResponse, ImageResponse, ModelResponse } from "../types/api";

function validateClientFile(file: File): string | null {
  const lower = file.name.toLowerCase();
  if (!lower.endsWith(".tif") && !lower.endsWith(".tiff")) {
    return "Only GeoTIFF files (.tif or .tiff) are supported.";
  }
  if (file.size === 0) {
    return "Selected file is empty.";
  }
  return null;
}

function ImageMetadataCard({ label, image }: { label: string; image: ImageResponse }) {
  return (
    <div className="rounded-md border border-slate-800 bg-slate-950/70 p-3 text-xs text-slate-300">
      <div className="mb-1 font-medium text-emerald-300">{label} Validated</div>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-1">
        <dt className="text-slate-400">Dimensions</dt>
        <dd>
          {image.width} x {image.height} px
        </dd>
        <dt className="text-slate-400">Bands / Type</dt>
        <dd>
          {image.band_count} ({image.dtype})
        </dd>
        <dt className="text-slate-400">CRS</dt>
        <dd>{image.crs}</dd>
        <dt className="text-slate-400">Resolution</dt>
        <dd>
          {image.resolution_x.toFixed(2)} x {image.resolution_y.toFixed(2)}
        </dd>
        <dt className="text-slate-400">Acquisition Date</dt>
        <dd>{image.acquisition_date ?? "Not specified"}</dd>
      </dl>
    </div>
  );
}

export function NewAnalysisPage() {
  const navigate = useNavigate();
  const [models, setModels] = useState<ModelResponse[]>([]);
  const [modelsError, setModelsError] = useState<string | null>(null);

  const [imageA, setImageA] = useState<ImageResponse | null>(null);
  const [imageB, setImageB] = useState<ImageResponse | null>(null);
  const [dateA, setDateA] = useState("");
  const [dateB, setDateB] = useState("");
  const [uploadingA, setUploadingA] = useState(false);
  const [uploadingB, setUploadingB] = useState(false);

  const [selectedModelId, setSelectedModelId] = useState("");
  const [projectName, setProjectName] = useState("Chennai Urban Change");
  const [regionName, setRegionName] = useState("Chennai, Tamil Nadu");
  const [apiKey, setApiKey] = useState("");
  const [minOverlapRatio, setMinOverlapRatio] = useState(0.6);
  const [minRegionPixels, setMinRegionPixels] = useState(4);
  const [minPolygonAreaHa, setMinPolygonAreaHa] = useState(0.01);
  const [ndviFilterEnabled, setNdviFilterEnabled] = useState(false);

  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [errorHint, setErrorHint] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<AnalysisResponse | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    listModels(controller.signal)
      .then((items) => {
        setModels(items);
        if (items[0]) {
          setSelectedModelId(items[0].id);
        }
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setModelsError(err instanceof Error ? err.message : "Could not load models.");
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!activeJob) {
      return;
    }
    if (activeJob.status === "completed") {
      navigate(`/results/${encodeURIComponent(activeJob.id)}`);
      return;
    }
    if (activeJob.status === "failed") {
      setErrorMessage(activeJob.error_message ?? "Analysis job failed.");
      setSubmitting(false);
      return;
    }

    const timer = window.setInterval(() => {
      getAnalysis(activeJob.id)
        .then((updated) => {
          setActiveJob(updated);
        })
        .catch(() => {
          // Keep polling on transient network glitch.
        });
    }, 1000);

    return () => window.clearInterval(timer);
  }, [activeJob, navigate]);

  async function handleFileUpload(slot: "A" | "B", file: File | undefined) {
    if (!file) {
      return;
    }
    const clientErr = validateClientFile(file);
    if (clientErr) {
      setErrorMessage(clientErr);
      setErrorHint("Select a valid GeoTIFF (.tif / .tiff) file.");
      return;
    }

    setErrorMessage(null);
    setErrorHint(null);
    if (slot === "A") {
      setUploadingA(true);
    } else {
      setUploadingB(true);
    }

    try {
      const result = await uploadGeoTiff(file, slot === "A" ? dateA : dateB, apiKey);
      if (slot === "A") {
        setImageA(result);
      } else {
        setImageB(result);
      }
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setErrorMessage(err.message);
        setErrorHint(err.hint);
      } else {
        setErrorMessage(err instanceof Error ? err.message : "Upload failed.");
      }
    } finally {
      if (slot === "A") {
        setUploadingA(false);
      } else {
        setUploadingB(false);
      }
    }
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!imageA || !imageB || !selectedModelId) {
      setErrorMessage("Upload both Image A and Image B and select a registered model.");
      return;
    }

    setErrorMessage(null);
    setErrorHint(null);
    setSubmitting(true);

    try {
      const created = await createAnalysis(
        {
          project_name: projectName.trim(),
          region_name: regionName.trim() || null,
          image_a_id: imageA.id,
          image_b_id: imageB.id,
          model_id: selectedModelId,
          min_overlap_ratio: minOverlapRatio,
          min_region_pixels: minRegionPixels,
          min_polygon_area_ha: minPolygonAreaHa,
          ndvi_filter_enabled: ndviFilterEnabled,
        },
        apiKey
      );
      setActiveJob(created);
    } catch (err: unknown) {
      setSubmitting(false);
      if (err instanceof ApiClientError) {
        setErrorMessage(err.message);
        setErrorHint(err.hint);
      } else {
        setErrorMessage(err instanceof Error ? err.message : "Failed to start analysis.");
      }
    }
  }

  return (
    <section className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-white">New Analysis</h1>
        <p className="mt-1 text-sm text-slate-300">
          Upload Image A (earlier) and Image B (later) as GeoTIFFs, inspect validation metadata,
          and run a registered change-detection model.
        </p>
      </div>

      {errorMessage && (
        <div
          role="alert"
          className="rounded-lg border border-rose-700/60 bg-rose-950/50 p-4 text-sm text-rose-200"
        >
          <p className="font-medium">{errorMessage}</p>
          {errorHint && <p className="mt-1 text-xs text-rose-300">{errorHint}</p>}
        </div>
      )}

      {activeJob && (activeJob.status === "queued" || activeJob.status === "processing") && (
        <div
          role="status"
          className="rounded-lg border border-amber-700/50 bg-amber-950/40 p-4 text-sm text-amber-200"
        >
          Analysis <span className="font-mono">{activeJob.id}</span> is{" "}
          <span className="font-semibold uppercase">{activeJob.status}</span>...
        </div>
      )}

      <form onSubmit={handleSubmit} className="space-y-6">
        <div className="grid gap-6 md:grid-cols-2">
          <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-900/60 p-5">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-200">
              Image A (Earlier)
            </h2>
            <label className="block text-xs text-slate-400">
              Acquisition Date (optional)
              <input
                type="date"
                value={dateA}
                onChange={(e) => setDateA(e.target.value)}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100"
              />
            </label>
            <label className="block text-xs text-slate-400">
              GeoTIFF File (.tif / .tiff)
              <input
                type="file"
                accept=".tif,.tiff,image/tiff"
                disabled={uploadingA}
                onChange={(e) => void handleFileUpload("A", e.target.files?.[0])}
                className="mt-1 block w-full text-sm text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-emerald-600 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-white hover:file:bg-emerald-500"
              />
            </label>
            {uploadingA && <p className="text-xs text-amber-300">Validating Image A...</p>}
            {imageA && <ImageMetadataCard label="Image A" image={imageA} />}
          </div>

          <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-900/60 p-5">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-200">
              Image B (Later)
            </h2>
            <label className="block text-xs text-slate-400">
              Acquisition Date (optional)
              <input
                type="date"
                value={dateB}
                onChange={(e) => setDateB(e.target.value)}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100"
              />
            </label>
            <label className="block text-xs text-slate-400">
              GeoTIFF File (.tif / .tiff)
              <input
                type="file"
                accept=".tif,.tiff,image/tiff"
                disabled={uploadingB}
                onChange={(e) => void handleFileUpload("B", e.target.files?.[0])}
                className="mt-1 block w-full text-sm text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-emerald-600 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-white hover:file:bg-emerald-500"
              />
            </label>
            {uploadingB && <p className="text-xs text-amber-300">Validating Image B...</p>}
            {imageB && <ImageMetadataCard label="Image B" image={imageB} />}
          </div>
        </div>

        <div className="grid gap-4 rounded-lg border border-slate-800 bg-slate-900/60 p-5 md:grid-cols-2">
          <label className="block text-xs text-slate-400">
            Project Name
            <input
              type="text"
              required
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            />
          </label>

          <label className="block text-xs text-slate-400">
            Region
            <input
              type="text"
              value={regionName}
              onChange={(e) => setRegionName(e.target.value)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            />
          </label>

          <label className="block text-xs text-slate-400">
            Registered Model
            <select
              value={selectedModelId}
              onChange={(e) => setSelectedModelId(e.target.value)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            >
              {models.length === 0 ? (
                <option value="">No registered models available</option>
              ) : (
                models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} v{m.version} ({m.supported_bands.join(", ")})
                  </option>
                ))
              )}
            </select>
            {modelsError && <span className="mt-1 block text-rose-300">{modelsError}</span>}
          </label>

          <label className="block text-xs text-slate-400">
            API Key (optional if auth enabled)
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="X-API-Key"
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            />
          </label>

          <label className="block text-xs text-slate-400">
            Min Overlap Ratio (0.1 - 1.0)
            <input
              type="number"
              step="0.05"
              min="0.1"
              max="1.0"
              value={minOverlapRatio}
              onChange={(e) => setMinOverlapRatio(Number(e.target.value))}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            />
          </label>

          <div className="grid grid-cols-2 gap-3">
            <label className="block text-xs text-slate-400">
              Min Region Pixels
              <input
                type="number"
                min="1"
                value={minRegionPixels}
                onChange={(e) => setMinRegionPixels(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              />
            </label>
            <label className="block text-xs text-slate-400">
              Min Polygon Area (ha)
              <input
                type="number"
                step="0.01"
                min="0"
                value={minPolygonAreaHa}
                onChange={(e) => setMinPolygonAreaHa(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              />
            </label>
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-300 md:col-span-2">
            <input
              type="checkbox"
              checked={ndviFilterEnabled}
              onChange={(e) => setNdviFilterEnabled(e.target.checked)}
              className="h-4 w-4 rounded border-slate-700 bg-slate-950"
            />
            Enable optional NDVI-difference filter (off by default)
          </label>
        </div>

        <button
          type="submit"
          disabled={submitting || !imageA || !imageB || !selectedModelId}
          className="rounded-md bg-emerald-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {submitting ? "Running Analysis..." : "Start Change Analysis"}
        </button>
      </form>
    </section>
  );
}

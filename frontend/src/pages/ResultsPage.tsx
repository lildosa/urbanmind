import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ChangeMap, type LayerToggles } from "../components/ChangeMap";
import {
  getAnalysis,
  getAnalysisQc,
  getAnalysisResults,
  getExportUrl,
  listAnalyses,
} from "../services/api";
import type {
  AnalysisResponse,
  AnalysisResultsResponse,
  QCReportResponse,
} from "../types/api";

const DEFAULT_LAYERS: LayerToggles = {
  probability: true,
  binary: false,
  polygons: true,
  valid_mask: false,
  cloud_mask: false,
  shadow_mask: false,
  cirrus_mask: false,
  water_mask: false,
  nodata_mask: false,
};

const LAYER_LABELS: { key: keyof LayerToggles; label: string }[] = [
  { key: "probability", label: "Probability Heatmap" },
  { key: "binary", label: "Binary Predicted Change" },
  { key: "polygons", label: "Change Polygons" },
  { key: "valid_mask", label: "Valid Mask" },
  { key: "cloud_mask", label: "Cloud Mask" },
  { key: "shadow_mask", label: "Shadow Mask" },
  { key: "cirrus_mask", label: "Cirrus Mask" },
  { key: "water_mask", label: "Water Mask" },
  { key: "nodata_mask", label: "Nodata Mask" },
];

export function ResultsPage() {
  const { analysisId: routeId } = useParams<{ analysisId?: string }>();
  const [resolvedId, setResolvedId] = useState<string | null>(routeId ?? null);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [results, setResults] = useState<AnalysisResultsResponse | null>(null);
  const [qc, setQc] = useState<QCReportResponse | null>(null);
  const [activeTab, setActiveTab] = useState<"results" | "qc">("results");
  const [layers, setLayers] = useState<LayerToggles>(DEFAULT_LAYERS);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (routeId) {
      setResolvedId(routeId);
      return;
    }
    const controller = new AbortController();
    listAnalyses(controller.signal)
      .then((items) => {
        const latestCompleted = items.find((item) => item.status === "completed") ?? items[0];
        if (latestCompleted) {
          setResolvedId(latestCompleted.id);
        } else {
          setLoading(false);
        }
      })
      .catch((err: unknown) => {
        if (!controller.signal.aborted) {
          setError(err instanceof Error ? err.message : "Failed to load analyses.");
          setLoading(false);
        }
      });
    return () => controller.abort();
  }, [routeId]);

  useEffect(() => {
    if (!resolvedId) {
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    getAnalysis(resolvedId, controller.signal)
      .then(async (meta) => {
        setAnalysis(meta);
        if (meta.status !== "completed") {
          setLoading(false);
          return;
        }
        const [resData, qcData] = await Promise.all([
          getAnalysisResults(resolvedId, controller.signal),
          getAnalysisQc(resolvedId, controller.signal),
        ]);
        setResults(resData);
        setQc(qcData);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (!controller.signal.aborted) {
          setError(err instanceof Error ? err.message : "Failed to load analysis results.");
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, [resolvedId]);

  if (loading) {
    return <p className="text-sm text-slate-400">Loading analysis results...</p>;
  }

  if (!resolvedId || !analysis) {
    return (
      <section className="space-y-3">
        <h1 className="text-2xl font-semibold text-white">Results &amp; QC</h1>
        <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-6 text-sm text-slate-400">
          No analysis selected yet. Upload a GeoTIFF pair on the New Analysis page or pick a run
          from History.
        </div>
      </section>
    );
  }

  const histogramData =
    qc?.probability_histogram.counts.map((count, idx) => {
      const start = qc.probability_histogram.bin_edges[idx] ?? idx * 0.1;
      const end = qc.probability_histogram.bin_edges[idx + 1] ?? (idx + 1) * 0.1;
      return {
        bin: `${start.toFixed(1)}-${end.toFixed(1)}`,
        count,
      };
    }) ?? [];

  const exclusionData = qc
    ? Object.entries(qc.excluded_pct_by_reason).map(([reason, pct]) => ({
        reason,
        pct,
      }))
    : [];

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-white">{analysis.project_name}</h1>
          <p className="text-xs text-slate-400">
            ID: <span className="font-mono">{analysis.id}</span> | Region:{" "}
            {analysis.region_name ?? "Unspecified"} | Status:{" "}
            <span className="uppercase text-emerald-300">{analysis.status}</span>
          </p>
        </div>

        <div className="flex gap-2" role="tablist" aria-label="Result sections">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "results"}
            onClick={() => setActiveTab("results")}
            className={`rounded-md px-3 py-1.5 text-sm font-medium ${
              activeTab === "results"
                ? "bg-emerald-600 text-white"
                : "bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
          >
            Map &amp; Stats
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "qc"}
            onClick={() => setActiveTab("qc")}
            className={`rounded-md px-3 py-1.5 text-sm font-medium ${
              activeTab === "qc"
                ? "bg-emerald-600 text-white"
                : "bg-slate-900 text-slate-300 hover:bg-slate-800"
            }`}
          >
            QC &amp; Transparency
          </button>
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded border border-rose-700/60 bg-rose-950/40 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {analysis.status !== "completed" || !results ? (
        <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-6 text-sm text-slate-300">
          Analysis status is <span className="font-semibold uppercase">{analysis.status}</span>.
          {analysis.error_message && (
            <p className="mt-2 text-rose-300">Reason: {analysis.error_message}</p>
          )}
        </div>
      ) : activeTab === "results" ? (
        <div className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
              <div className="text-xs text-slate-400">Predicted Change Area</div>
              <div className="mt-1 text-2xl font-semibold text-white">
                {results.changed_ha.toFixed(2)} ha
              </div>
              <div className="text-xs text-slate-400">
                Valid denominator: {results.valid_area_ha.toFixed(2)} ha
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
              <div className="text-xs text-slate-400">Percent Predicted Change</div>
              <div className="mt-1 text-2xl font-semibold text-emerald-400">
                {results.percent_change.toFixed(2)}%
              </div>
              <div className="text-xs text-slate-400">
                {results.polygons.length} extracted polygon(s)
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
              <div className="text-xs text-slate-400">Mean Model-Predicted Probability (Changed)</div>
              <div className="mt-1 text-2xl font-semibold text-white">
                {results.mean_changed_probability !== null
                  ? results.mean_changed_probability.toFixed(3)
                  : "—"}
              </div>
            </div>
            <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
              <div className="text-xs text-slate-400">Mean Model-Predicted Probability (Valid)</div>
              <div className="mt-1 text-2xl font-semibold text-white">
                {results.mean_valid_probability !== null
                  ? results.mean_valid_probability.toFixed(3)
                  : "—"}
              </div>
            </div>
          </div>

          {results.warnings.length > 0 && (
            <div className="space-y-2 rounded-lg border border-amber-700/50 bg-amber-950/30 p-4">
              <h2 className="text-xs font-semibold uppercase tracking-wide text-amber-300">
                QC Warnings ({results.warnings.length})
              </h2>
              <ul className="list-disc space-y-1 pl-5 text-xs text-amber-200">
                {results.warnings.map((w, idx) => (
                  <li key={`${w.code}-${idx}`}>{w.message}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="grid gap-6 lg:grid-cols-4">
            <div className="lg:col-span-3">
              <ChangeMap analysisId={results.analysis_id} polygons={results.polygons} layers={layers} />
            </div>

            <aside className="space-y-4 rounded-lg border border-slate-800 bg-slate-900/60 p-4">
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-300">
                  Layer Toggles
                </h2>
                <div className="mt-2 space-y-2">
                  {LAYER_LABELS.map(({ key, label }) => (
                    <label key={key} className="flex items-center gap-2 text-xs text-slate-200">
                      <input
                        type="checkbox"
                        checked={layers[key]}
                        onChange={(e) =>
                          setLayers((prev) => ({ ...prev, [key]: e.target.checked }))
                        }
                        className="h-3.5 w-3.5 rounded border-slate-700 bg-slate-950"
                      />
                      {label}
                    </label>
                  ))}
                </div>
              </div>

              <div className="border-t border-slate-800 pt-4">
                <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-300">
                  Exports
                </h2>
                <div className="mt-2 flex flex-col gap-2">
                  <a
                    href={getExportUrl(results.analysis_id, "probability")}
                    className="rounded bg-slate-800 px-3 py-1.5 text-center text-xs font-medium text-slate-200 hover:bg-slate-700"
                  >
                    Export Probability GeoTIFF
                  </a>
                  <a
                    href={getExportUrl(results.analysis_id, "binary")}
                    className="rounded bg-slate-800 px-3 py-1.5 text-center text-xs font-medium text-slate-200 hover:bg-slate-700"
                  >
                    Export Binary GeoTIFF
                  </a>
                  <a
                    href={getExportUrl(results.analysis_id, "geojson")}
                    className="rounded bg-slate-800 px-3 py-1.5 text-center text-xs font-medium text-slate-200 hover:bg-slate-700"
                  >
                    Export Polygons GeoJSON
                  </a>
                  <a
                    href={getExportUrl(results.analysis_id, "report")}
                    className="rounded bg-emerald-700 px-3 py-1.5 text-center text-xs font-medium text-white hover:bg-emerald-600"
                  >
                    Download PDF Report
                  </a>
                </div>
              </div>
            </aside>
          </div>

          <div className="rounded-lg border border-slate-800 bg-slate-900/40 p-4 text-xs text-slate-400">
            {results.limitations_note}
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          {qc && (
            <>
              <div className="grid gap-4 sm:grid-cols-3">
                <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
                  <div className="text-xs text-slate-400">Valid Analysed Coverage</div>
                  <div className="mt-1 text-2xl font-semibold text-emerald-400">
                    {qc.valid_coverage_pct.toFixed(1)}%
                  </div>
                  <div className="text-xs text-slate-400">
                    SCL masking: {qc.has_scl ? "Applied" : "Not available"}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
                  <div className="text-xs text-slate-400">Near-Threshold Detections</div>
                  <div className="mt-1 text-2xl font-semibold text-white">
                    {(qc.near_threshold_share * 100).toFixed(1)}%
                  </div>
                  <div className="text-xs text-slate-400">Threshold: {qc.threshold.toFixed(2)}</div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
                  <div className="text-xs text-slate-400">Model Card</div>
                  <div className="mt-1 text-sm font-semibold text-white">
                    {qc.model.name} v{qc.model.version}
                  </div>
                  <div className="mt-1 font-mono text-xs text-slate-400">
                    {qc.model.checkpoint_sha256.slice(0, 20)}...
                  </div>
                </div>
              </div>

              <div className="grid gap-6 md:grid-cols-2">
                <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
                  <h2 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-300">
                    Model-Predicted Probability Histogram
                  </h2>
                  <div className="h-56 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={histogramData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="bin" stroke="#94a3b8" fontSize={10} />
                        <YAxis stroke="#94a3b8" fontSize={10} />
                        <Tooltip />
                        <Bar dataKey="count" fill="#10b981" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
                  <h2 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-300">
                    Excluded Pixels by Reason (%)
                  </h2>
                  <div className="h-56 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={exclusionData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="reason" stroke="#94a3b8" fontSize={11} />
                        <YAxis stroke="#94a3b8" fontSize={11} />
                        <Tooltip />
                        <Bar dataKey="pct" fill="#f59e0b" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
                <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-300">
                  Processing Configuration Snapshot
                </h2>
                <pre className="overflow-x-auto text-xs text-slate-300">
                  {JSON.stringify(qc.config_snapshot, null, 2)}
                </pre>
              </div>

              <div className="rounded-lg border border-slate-800 bg-slate-900/40 p-4 text-xs text-slate-400">
                {qc.limitations_note}
              </div>
            </>
          )}
        </div>
      )}
    </section>
  );
}

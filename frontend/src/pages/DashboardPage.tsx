import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { listAnalyses, listModels } from "../services/api";
import type { AnalysisResponse, ModelResponse } from "../types/api";

export function DashboardPage() {
  const [models, setModels] = useState<ModelResponse[]>([]);
  const [analyses, setAnalyses] = useState<AnalysisResponse[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([listModels(controller.signal), listAnalyses(controller.signal)])
      .then(([loadedModels, loadedAnalyses]) => {
        setModels(loadedModels);
        setAnalyses(loadedAnalyses);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setError(err instanceof Error ? err.message : "Failed to load dashboard data.");
      });
    return () => controller.abort();
  }, []);

  const completed = analyses.filter((a) => a.status === "completed");
  const failed = analyses.filter((a) => a.status === "failed");
  const active = analyses.filter((a) => a.status === "queued" || a.status === "processing");

  return (
    <section className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-white">Dashboard</h1>
        <p className="mt-1 text-sm text-slate-300">
          Registered model inventory, run status summary, and recent completed analyses.
        </p>
      </div>

      {error && (
        <div role="alert" className="rounded border border-rose-700/60 bg-rose-950/40 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-4">
        <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
          <div className="text-xs text-slate-400">Total Analyses</div>
          <div className="mt-1 text-2xl font-semibold text-white">{analyses.length}</div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
          <div className="text-xs text-slate-400">Completed</div>
          <div className="mt-1 text-2xl font-semibold text-emerald-400">{completed.length}</div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
          <div className="text-xs text-slate-400">Active Queue</div>
          <div className="mt-1 text-2xl font-semibold text-amber-300">{active.length}</div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
          <div className="text-xs text-slate-400">Failed</div>
          <div className="mt-1 text-2xl font-semibold text-rose-400">{failed.length}</div>
        </div>
      </div>

      <div className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-300">
          Recent Completed Runs
        </h2>
        {completed.length === 0 ? (
          <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4 text-sm text-slate-400">
            No completed runs yet.
          </div>
        ) : (
          <div className="grid gap-3 md:grid-cols-3">
            {completed.slice(0, 6).map((run) => (
              <Link
                key={run.id}
                to={`/results/${encodeURIComponent(run.id)}`}
                className="rounded-lg border border-slate-800 bg-slate-900/60 p-4 text-sm transition hover:border-emerald-700"
              >
                <div className="font-medium text-white">{run.project_name}</div>
                <div className="mt-1 text-xs text-slate-400">
                  {run.region_name ?? "Unspecified"} · {new Date(run.created_at).toLocaleDateString()}
                </div>
              </Link>
            ))}
          </div>
        )}
      </div>

      <div className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-300">
          Registered Models
        </h2>
        {models.length === 0 ? (
          <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-5 text-sm text-slate-400">
            No verified model cards registered under artifacts/checkpoints/.
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            {models.map((model) => (
              <div
                key={model.id}
                className="rounded-lg border border-slate-800 bg-slate-900/60 p-4 text-sm"
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-white">
                    {model.name} v{model.version}
                  </span>
                  <span className="rounded bg-emerald-950/70 px-2 py-0.5 text-xs text-emerald-300">
                    {model.dataset}
                  </span>
                </div>
                <div className="mt-2 space-y-1 text-xs text-slate-300">
                  <div>Bands: {model.supported_bands.join(", ")}</div>
                  <div>
                    SHA-256: <span className="font-mono">{model.checkpoint_sha256.slice(0, 16)}...</span>
                  </div>
                  {model.metrics && (
                    <div>
                      Test F1: {model.metrics.f1.toFixed(3)} | IoU: {model.metrics.iou.toFixed(3)}
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}

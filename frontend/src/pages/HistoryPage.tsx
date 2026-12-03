import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { getExportUrl, listAnalyses } from "../services/api";
import type { AnalysisResponse, AnalysisStatus } from "../types/api";

const STATUS_STYLES: Record<AnalysisStatus, string> = {
  queued: "bg-slate-800 text-slate-300",
  processing: "bg-amber-950/70 text-amber-300",
  completed: "bg-emerald-950/70 text-emerald-300",
  failed: "bg-rose-950/70 text-rose-300",
};

export function HistoryPage() {
  const [analyses, setAnalyses] = useState<AnalysisResponse[]>([]);
  const [statusFilter, setStatusFilter] = useState<"all" | AnalysisStatus>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    listAnalyses(controller.signal)
      .then((items) => {
        setAnalyses(items);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        setError(err instanceof Error ? err.message : "Failed to load history.");
        setLoading(false);
      });
    return () => controller.abort();
  }, []);

  const normalizedQuery = searchQuery.trim().toLowerCase();
  const filtered = analyses.filter((item) => {
    if (statusFilter !== "all" && item.status !== statusFilter) {
      return false;
    }
    if (!normalizedQuery) {
      return true;
    }
    return (
      item.project_name.toLowerCase().includes(normalizedQuery) ||
      (item.region_name ?? "").toLowerCase().includes(normalizedQuery) ||
      item.id.toLowerCase().includes(normalizedQuery)
    );
  });

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-white">Analysis History</h1>
          <p className="text-sm text-slate-300">
            Browse submitted change-detection runs, filter by status, and download exports.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <input
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search project, region, or ID..."
            aria-label="Search analyses"
            className="rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100"
          />
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as "all" | AnalysisStatus)}
            aria-label="Filter by status"
            className="rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm text-slate-100"
          >
            <option value="all">All Statuses</option>
            <option value="completed">Completed</option>
            <option value="processing">Processing</option>
            <option value="queued">Queued</option>
            <option value="failed">Failed</option>
          </select>
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded border border-rose-700/60 bg-rose-950/40 p-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {loading ? (
        <p className="text-sm text-slate-400">Loading analysis history...</p>
      ) : filtered.length === 0 ? (
        <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-6 text-sm text-slate-400">
          No matching analyses found.
        </div>
      ) : (
        <div className="overflow-x-auto rounded-lg border border-slate-800">
          <table className="w-full text-left text-sm">
            <thead className="bg-slate-900 text-xs uppercase text-slate-400">
              <tr>
                <th className="px-4 py-3">Project</th>
                <th className="px-4 py-3">Region</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">Created</th>
                <th className="px-4 py-3">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800 bg-slate-950/60">
              {filtered.map((item) => (
                <tr key={item.id}>
                  <td className="px-4 py-3 font-medium text-slate-100">{item.project_name}</td>
                  <td className="px-4 py-3 text-slate-300">{item.region_name ?? "—"}</td>
                  <td className="px-4 py-3">
                    <span
                      className={`rounded-full px-2.5 py-0.5 text-xs font-medium uppercase ${STATUS_STYLES[item.status]}`}
                    >
                      {item.status}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-xs text-slate-400">
                    {new Date(item.created_at).toLocaleString()}
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex flex-wrap items-center gap-3 text-xs">
                      <Link
                        to={`/results/${encodeURIComponent(item.id)}`}
                        className="font-medium text-emerald-400 hover:text-emerald-300"
                      >
                        View Results
                      </Link>
                      {item.status === "completed" && (
                        <>
                          <a
                            href={getExportUrl(item.id, "report")}
                            className="text-slate-300 hover:text-white"
                          >
                            PDF
                          </a>
                          <a
                            href={getExportUrl(item.id, "geojson")}
                            className="text-slate-300 hover:text-white"
                          >
                            GeoJSON
                          </a>
                        </>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

import type { ReactNode } from "react";
import { NavLink } from "react-router-dom";
import { useBackendHealth } from "../hooks/useBackendHealth";

interface LayoutProps {
  children: ReactNode;
}

const NAV_ITEMS = [
  { to: "/", label: "New Analysis" },
  { to: "/results", label: "Results" },
  { to: "/history", label: "History" },
  { to: "/dashboard", label: "Dashboard" },
] as const;

export function Layout({ children }: LayoutProps) {
  const health = useBackendHealth();

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <span className="text-lg font-semibold tracking-tight text-emerald-400">
              URBANMIND
            </span>
            <span className="rounded bg-slate-800 px-2 py-0.5 text-xs text-slate-300">
              D1 Skeleton
            </span>
          </div>

          <nav aria-label="Primary" className="flex items-center gap-2">
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                className={({ isActive }) =>
                  `rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
                    isActive
                      ? "bg-emerald-500/20 text-emerald-300"
                      : "text-slate-300 hover:bg-slate-800 hover:text-white"
                  }`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div
            aria-label="Backend health status"
            className="flex items-center gap-2 rounded-full border border-slate-800 bg-slate-950 px-3 py-1 text-xs"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                health.status === "connected"
                  ? "bg-emerald-400"
                  : health.status === "error"
                    ? "bg-rose-400"
                    : "bg-amber-400"
              }`}
            />
            {health.status === "connected" && health.data ? (
              <span className="text-emerald-300">
                API: {health.data.status} (DB: {health.data.database})
              </span>
            ) : health.status === "error" ? (
              <span className="text-rose-300">API offline</span>
            ) : (
              <span className="text-amber-300">Checking API...</span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-8">{children}</main>
    </div>
  );
}

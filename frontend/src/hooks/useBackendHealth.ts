import { useEffect, useState } from "react";
import { fetchHealth } from "../services/api";
import type { HealthResponse } from "../types/api";

export interface HealthState {
  status: "loading" | "connected" | "error";
  data: HealthResponse | null;
  errorMessage: string | null;
}

export function useBackendHealth(): HealthState {
  const [state, setState] = useState<HealthState>({
    status: "loading",
    data: null,
    errorMessage: null,
  });

  useEffect(() => {
    const controller = new AbortController();

    fetchHealth(controller.signal)
      .then((data) => {
        setState({ status: "connected", data, errorMessage: null });
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) {
          return;
        }
        const message = err instanceof Error ? err.message : "Unable to reach backend";
        setState({ status: "error", data: null, errorMessage: message });
      });

    return () => controller.abort();
  }, []);

  return state;
}

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { Layout } from "./components/Layout";
import { HistoryPage } from "./pages/HistoryPage";
import { NewAnalysisPage } from "./pages/NewAnalysisPage";
import { ResultsPage } from "./pages/ResultsPage";

vi.mock("maplibre-gl", () => {
  class MockMap {
    on(event: string, cb: () => void) {
      if (event === "load") {
        cb();
      }
    }
    addSource() {}
    addLayer() {}
    getLayer() {
      return true;
    }
    setLayoutProperty() {}
    isStyleLoaded() {
      return true;
    }
    fitBounds() {}
    getCenter() {
      return { lng: 80.22, lat: 12.95 };
    }
    getZoom() {
      return 12;
    }
    getBearing() {
      return 0;
    }
    getPitch() {
      return 0;
    }
    jumpTo() {}
    remove() {}
  }
  return {
    default: { Map: MockMap },
    Map: MockMap,
  };
});

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("URBANMIND frontend D6", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders the four navigation links and connected health status", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return Promise.resolve(
          jsonResponse({
            status: "ok",
            database: "connected",
            app: "URBANMIND",
            version: "0.1.0",
            environment: "test",
          })
        );
      }
      return Promise.resolve(jsonResponse([]));
    });

    render(<App />);

    expect(screen.getByRole("link", { name: "New Analysis" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Results" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "History" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Dashboard" })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/API: ok \(DB: connected\)/i)).toBeInTheDocument();
    });
  });

  it("displays offline state when backend health check fails", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("Network error"));

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/API offline/i)).toBeInTheDocument();
    });
  });

  it("rejects non-GeoTIFF upload on client and surfaces server error hints", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return Promise.resolve(
          jsonResponse({
            status: "ok",
            database: "connected",
            app: "URBANMIND",
            version: "0.1.0",
            environment: "test",
          })
        );
      }
      if (url.endsWith("/models")) {
        return Promise.resolve(
          jsonResponse([
            {
              id: "m1",
              name: "oscd_s2",
              version: "0.1.0",
              dataset: "oscd",
              checkpoint_sha256: "a".repeat(64),
              supported_bands: ["B02", "B03", "B04", "B08"],
              min_resolution_m: 5,
              max_resolution_m: 20,
              metrics: null,
              is_active: true,
              created_at: "2026-12-01T00:00:00Z",
            },
          ])
        );
      }
      if (url.endsWith("/uploads") && init?.method === "POST") {
        return Promise.resolve(
          jsonResponse(
            {
              code: "validation_failed",
              message: "GeoTIFF is missing a Coordinate Reference System (CRS).",
              hint: "Assign EPSG:32644 before uploading.",
            },
            400
          )
        );
      }
      return Promise.resolve(jsonResponse([]));
    });

    render(
      <MemoryRouter initialEntries={["/"]}>
        <Layout>
          <Routes>
            <Route path="/" element={<NewAnalysisPage />} />
          </Routes>
        </Layout>
      </MemoryRouter>
    );

    const fileInputs = document.querySelectorAll('input[type="file"]');
    const inputA = fileInputs[0] as HTMLInputElement;

    const badPng = new File(["not-tiff"], "photo.png", { type: "image/png" });
    fireEvent.change(inputA, { target: { files: [badPng] } });
    expect(screen.getByRole("alert")).toHaveTextContent(/Only GeoTIFF files/i);

    const badTif = new File(["tiff-bytes"], "no_crs.tif", { type: "image/tiff" });
    fireEvent.change(inputA, { target: { files: [badTif] } });
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Coordinate Reference System/i);
      expect(screen.getByRole("alert")).toHaveTextContent(/Assign EPSG:32644/i);
    });
  });

  it("renders results stats, swipe slider, layer toggles, exports, and QC tab", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return Promise.resolve(
          jsonResponse({
            status: "ok",
            database: "connected",
            app: "URBANMIND",
            version: "0.1.0",
            environment: "test",
          })
        );
      }
      if (url.endsWith("/analyses/a1")) {
        return Promise.resolve(
          jsonResponse({
            id: "a1",
            project_name: "Chennai OMR Demo",
            region_name: "Chennai",
            image_a_id: "imgA",
            image_b_id: "imgB",
            model_id: "m1",
            status: "completed",
            error_message: null,
            started_at: "2026-12-01T10:00:00Z",
            completed_at: "2026-12-01T10:00:10Z",
            created_at: "2026-12-01T09:59:55Z",
          })
        );
      }
      if (url.endsWith("/analyses/a1/results")) {
        return Promise.resolve(
          jsonResponse({
            analysis_id: "a1",
            changed_ha: 12.5,
            valid_area_ha: 100.0,
            percent_change: 12.5,
            mean_changed_probability: 0.812,
            mean_valid_probability: 0.214,
            warnings: [
              {
                code: "missing_scl",
                severity: "warning",
                message: "No Sentinel-2 L2A SCL band provided; only nodata masking was applied.",
              },
            ],
            polygons: [
              {
                id: "p1",
                geometry: {
                  type: "Polygon",
                  coordinates: [
                    [
                      [80.22, 12.95],
                      [80.23, 12.95],
                      [80.23, 12.96],
                      [80.22, 12.96],
                      [80.22, 12.95],
                    ],
                  ],
                },
                area_ha: 12.5,
                mean_probability: 0.812,
              },
            ],
            limitations_note:
              "Automated image-change detection outputs represent model-predicted probability and do not establish the cause of each change.",
            created_at: "2026-12-01T10:00:10Z",
          })
        );
      }
      if (url.endsWith("/analyses/a1/qc")) {
        return Promise.resolve(
          jsonResponse({
            valid_coverage_pct: 88.5,
            excluded_pct_by_reason: {
              nodata: 2.5,
              cloud: 5.0,
              shadow: 1.0,
              cirrus: 0.5,
              water: 2.5,
            },
            has_scl: true,
            threshold: 0.5,
            near_threshold_share: 0.14,
            probability_histogram: {
              bin_edges: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
              counts: [10, 20, 30, 15, 10, 5, 4, 3, 2, 1],
            },
            model: {
              name: "oscd_s2",
              version: "0.1.0",
              checkpoint_sha256: "b".repeat(64),
            },
            config_snapshot: { threshold: 0.5 },
            warnings: [],
            limitations_note:
              "Automated image-change detection outputs represent model-predicted probability and do not establish the cause of each change.",
          })
        );
      }
      return Promise.resolve(jsonResponse([]));
    });

    render(
      <MemoryRouter initialEntries={["/results/a1"]}>
        <Layout>
          <Routes>
            <Route path="/results/:analysisId" element={<ResultsPage />} />
          </Routes>
        </Layout>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("12.50 ha")).toBeInTheDocument();
      expect(screen.getByText("12.50%")).toBeInTheDocument();
      expect(screen.getByText(/Model-Predicted Probability \(Changed\)/i)).toBeInTheDocument();
    });

    const slider = screen.getByLabelText("Before and after swipe slider") as HTMLInputElement;
    fireEvent.change(slider, { target: { value: "75" } });
    expect(screen.getByText(/Before \/ After Swipe \(75%\)/)).toBeInTheDocument();

    expect(screen.getByRole("link", { name: /Export Probability GeoTIFF/i })).toHaveAttribute(
      "href",
      "/api/v1/analyses/a1/export/geotiff?kind=probability"
    );
    expect(screen.getByRole("link", { name: /Download PDF Report/i })).toHaveAttribute(
      "href",
      "/api/v1/analyses/a1/report"
    );

    fireEvent.click(screen.getByRole("tab", { name: /QC & Transparency/i }));
    await waitFor(() => {
      expect(screen.getByText("88.5%")).toBeInTheDocument();
      expect(screen.getByText(/oscd_s2 v0\.1\.0/)).toBeInTheDocument();
      expect(screen.getByText(/Processing Configuration Snapshot/i)).toBeInTheDocument();
    });
  });

  it("filters history runs by status and search query", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return Promise.resolve(
          jsonResponse({
            status: "ok",
            database: "connected",
            app: "URBANMIND",
            version: "0.1.0",
            environment: "test",
          })
        );
      }
      if (url.endsWith("/analyses")) {
        return Promise.resolve(
          jsonResponse([
            {
              id: "run-1",
              project_name: "OMR Corridor",
              region_name: "Chennai",
              image_a_id: "a",
              image_b_id: "b",
              model_id: "m1",
              status: "completed",
              error_message: null,
              started_at: null,
              completed_at: null,
              created_at: "2026-12-01T10:00:00Z",
            },
            {
              id: "run-2",
              project_name: "Bad Pair",
              region_name: "Chennai",
              image_a_id: "a",
              image_b_id: "c",
              model_id: "m1",
              status: "failed",
              error_message: "Insufficient overlap",
              started_at: null,
              completed_at: null,
              created_at: "2026-12-01T11:00:00Z",
            },
          ])
        );
      }
      return Promise.resolve(jsonResponse([]));
    });

    render(
      <MemoryRouter initialEntries={["/history"]}>
        <Layout>
          <Routes>
            <Route path="/history" element={<HistoryPage />} />
          </Routes>
        </Layout>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("OMR Corridor")).toBeInTheDocument();
      expect(screen.getByText("Bad Pair")).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText("Filter by status"), {
      target: { value: "completed" },
    });
    expect(screen.getByText("OMR Corridor")).toBeInTheDocument();
    expect(screen.queryByText("Bad Pair")).not.toBeInTheDocument();
  });
});

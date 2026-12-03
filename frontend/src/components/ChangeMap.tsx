import "maplibre-gl/dist/maplibre-gl.css";
import { Map as MapLibreMap, type StyleSpecification } from "maplibre-gl";
import { useEffect, useRef, useState } from "react";
import { getTileUrlTemplate } from "../services/api";
import type { PolygonResponse } from "../types/api";

export interface LayerToggles {
  probability: boolean;
  binary: boolean;
  polygons: boolean;
  valid_mask: boolean;
  cloud_mask: boolean;
  shadow_mask: boolean;
  cirrus_mask: boolean;
  water_mask: boolean;
  nodata_mask: boolean;
}

interface ChangeMapProps {
  analysisId: string;
  polygons: PolygonResponse[];
  layers: LayerToggles;
}

const OVERLAY_LAYERS: (keyof Omit<LayerToggles, "polygons">)[] = [
  "probability",
  "binary",
  "valid_mask",
  "cloud_mask",
  "shadow_mask",
  "cirrus_mask",
  "water_mask",
  "nodata_mask",
];

function computePolygonCenterAndBounds(
  polygons: PolygonResponse[]
): { center: [number, number]; bounds: [[number, number], [number, number]] | null } {
  let minLon = Infinity;
  let minLat = Infinity;
  let maxLon = -Infinity;
  let maxLat = -Infinity;

  const visit = (coords: unknown): void => {
    if (!Array.isArray(coords)) {
      return;
    }
    if (
      coords.length >= 2 &&
      typeof coords[0] === "number" &&
      typeof coords[1] === "number"
    ) {
      minLon = Math.min(minLon, coords[0]);
      maxLon = Math.max(maxLon, coords[0]);
      minLat = Math.min(minLat, coords[1]);
      maxLat = Math.max(maxLat, coords[1]);
      return;
    }
    for (const child of coords) {
      visit(child);
    }
  };

  for (const poly of polygons) {
    visit(poly.geometry.coordinates);
  }

  if (!Number.isFinite(minLon) || !Number.isFinite(minLat)) {
    // Default to Chennai region when no polygons are present
    return { center: [80.22, 12.95], bounds: null };
  }

  return {
    center: [(minLon + maxLon) / 2, (minLat + maxLat) / 2],
    bounds: [
      [minLon, minLat],
      [maxLon, maxLat],
    ],
  };
}

function buildMapStyle(analysisId: string, baseLayer: "image_a" | "image_b"): StyleSpecification {
  return {
    version: 8,
    sources: {
      osm: {
        type: "raster",
        tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
        tileSize: 256,
        attribution: "OpenStreetMap contributors",
      },
      [baseLayer]: {
        type: "raster",
        tiles: [getTileUrlTemplate(analysisId, baseLayer)],
        tileSize: 256,
      },
    },
    layers: [
      { id: "osm-base", type: "raster", source: "osm" },
      { id: `${baseLayer}-layer`, type: "raster", source: baseLayer },
    ],
  };
}

export function ChangeMap({ analysisId, polygons, layers }: ChangeMapProps) {
  const beforeRef = useRef<HTMLDivElement | null>(null);
  const afterRef = useRef<HTMLDivElement | null>(null);
  const afterMapRef = useRef<MapLibreMap | null>(null);
  const [swipePct, setSwipePct] = useState(50);

  useEffect(() => {
    if (!beforeRef.current || !afterRef.current) {
      return;
    }

    const { center, bounds } = computePolygonCenterAndBounds(polygons);

    const beforeMap = new MapLibreMap({
      container: beforeRef.current,
      style: buildMapStyle(analysisId, "image_a"),
      center,
      zoom: 12,
    });

    const afterMap = new MapLibreMap({
      container: afterRef.current,
      style: buildMapStyle(analysisId, "image_b"),
      center,
      zoom: 12,
    });
    afterMapRef.current = afterMap;

    let syncing = false;
    const syncMaps = (source: MapLibreMap, target: MapLibreMap) => {
      if (syncing) {
        return;
      }
      syncing = true;
      target.jumpTo({
        center: source.getCenter(),
        zoom: source.getZoom(),
        bearing: source.getBearing(),
        pitch: source.getPitch(),
      });
      syncing = false;
    };

    beforeMap.on("move", () => syncMaps(beforeMap, afterMap));
    afterMap.on("move", () => syncMaps(afterMap, beforeMap));

    afterMap.on("load", () => {
      for (const layerName of OVERLAY_LAYERS) {
        afterMap.addSource(layerName, {
          type: "raster",
          tiles: [getTileUrlTemplate(analysisId, layerName)],
          tileSize: 256,
        });
        afterMap.addLayer({
          id: `${layerName}-layer`,
          type: "raster",
          source: layerName,
          layout: { visibility: layers[layerName] ? "visible" : "none" },
        });
      }

      afterMap.addSource("change-polygons", {
        type: "geojson",
        data: {
          type: "FeatureCollection",
          features: polygons.map((p) => ({
            type: "Feature" as const,
            geometry: p.geometry as unknown as GeoJSON.Geometry,
            properties: {
              area_ha: p.area_ha,
              mean_probability: p.mean_probability,
            },
          })),
        },
      });
      afterMap.addLayer({
        id: "change-polygons-outline",
        type: "line",
        source: "change-polygons",
        paint: {
          "line-color": "#facc15",
          "line-width": 2,
        },
        layout: { visibility: layers.polygons ? "visible" : "none" },
      });

      if (bounds) {
        beforeMap.fitBounds(bounds, { padding: 40, maxZoom: 15, duration: 0 });
        afterMap.fitBounds(bounds, { padding: 40, maxZoom: 15, duration: 0 });
      }
    });

    return () => {
      afterMapRef.current = null;
      beforeMap.remove();
      afterMap.remove();
    };
    // Re-initialize map when analysisId changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysisId]);

  useEffect(() => {
    const map = afterMapRef.current;
    if (!map || !map.isStyleLoaded()) {
      return;
    }
    for (const layerName of OVERLAY_LAYERS) {
      const id = `${layerName}-layer`;
      if (map.getLayer(id)) {
        map.setLayoutProperty(id, "visibility", layers[layerName] ? "visible" : "none");
      }
    }
    if (map.getLayer("change-polygons-outline")) {
      map.setLayoutProperty(
        "change-polygons-outline",
        "visibility",
        layers.polygons ? "visible" : "none"
      );
    }
  }, [layers]);

  return (
    <div className="space-y-3">
      <div className="relative h-96 w-full overflow-hidden rounded-lg border border-slate-800 bg-slate-900">
        <div ref={beforeRef} className="absolute inset-0 h-full w-full" aria-label="Before Image A Map" />
        <div
          ref={afterRef}
          className="absolute inset-0 h-full w-full"
          style={{ clipPath: `inset(0 0 0 ${swipePct}%)` }}
          aria-label="After Image B Map"
        />
        <div
          className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-emerald-400 shadow"
          style={{ left: `${swipePct}%` }}
        />
        <div className="pointer-events-none absolute top-3 left-3 rounded bg-slate-950/80 px-2 py-1 text-xs text-slate-200">
          Before (Image A)
        </div>
        <div className="pointer-events-none absolute top-3 right-3 rounded bg-slate-950/80 px-2 py-1 text-xs text-slate-200">
          After (Image B + Overlays)
        </div>
      </div>

      <label className="flex items-center gap-3 text-xs text-slate-300">
        <span className="whitespace-nowrap">Before / After Swipe ({swipePct}%)</span>
        <input
          type="range"
          min={0}
          max={100}
          value={swipePct}
          onChange={(e) => setSwipePct(Number(e.target.value))}
          aria-label="Before and after swipe slider"
          className="w-full accent-emerald-500"
        />
      </label>
    </div>
  );
}

/** Client for the FastAPI backend. */

import { ApiError } from "./apiError";
import { readMapStream } from "./forecastMap";
import type {
  Context,
  FieldHistory,
  Forecast,
  ForecastMap,
  Grid,
  MapProgress,
  ParcelCollection,
} from "./types";

const BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";

async function send(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });

  if (!response.ok) {
    // FastAPI puts the useful message in `detail`, and several of ours are
    // actionable ("zoom in", "widen the date range"), so surface it verbatim
    // rather than replacing it with a generic failure string.
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      /* response had no JSON body; the status line stands */
    }
    throw new ApiError(detail, response.status);
  }
  return response;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await send(path, init);
  return response.json() as Promise<T>;
}

export function fetchParcels(
  bbox: [number, number, number, number],
  year: number,
  signal?: AbortSignal,
): Promise<ParcelCollection> {
  const [minLon, minLat, maxLon, maxLat] = bbox;
  const params = new URLSearchParams({
    min_lon: String(minLon),
    min_lat: String(minLat),
    max_lon: String(maxLon),
    max_lat: String(maxLat),
    year: String(year),
  });
  return request<ParcelCollection>(`/api/parcels?${params}`, { signal });
}

export function fetchGrid(
  geometry: GeoJSON.Geometry,
  start: string,
  end: string,
  metrics: string[],
  cellSizeM = 10,
  edgeBufferM = 10,
  signal?: AbortSignal,
): Promise<Grid> {
  return request<Grid>("/api/grid", {
    method: "POST",
    body: JSON.stringify({
      geometry,
      start,
      end,
      cell_size_m: cellSizeM,
      edge_buffer_m: edgeBufferM,
      metrics,
    }),
    signal,
  });
}

export function fetchContext(
  lat: number,
  lon: number,
  year: number,
  signal?: AbortSignal,
): Promise<Context> {
  const params = new URLSearchParams({
    lat: String(lat),
    lon: String(lon),
    year: String(year),
  });
  return request<Context>(`/api/context?${params}`, { signal });
}

/** Years of the field's past the forecast reaches back to, when the history is in. */
export const HISTORY_YEARS = 4;

export function fetchHistory(
  lat: number,
  lon: number,
  start: string,
  end: string,
  metric: string,
  signal?: AbortSignal,
): Promise<FieldHistory> {
  const params = new URLSearchParams({
    lat: String(lat),
    lon: String(lon),
    start,
    end,
    years: String(HISTORY_YEARS),
    metric,
  });
  return request<FieldHistory>(`/api/history?${params}`, { signal });
}

export function fetchForecast(
  dates: string[],
  values: (number | null)[],
  metric: string,
  location: { lat: number; lon: number } | null,
  snarCode: string | null,
  useWeather = false,
  horizon = 0,
  freqDays = 5,
  signal?: AbortSignal,
  historyYears = 0,
  parcelId: string | null = null,
): Promise<Forecast> {
  return request<Forecast>("/api/forecast", {
    method: "POST",
    body: JSON.stringify({
      dates,
      values,
      metric,
      snar_code: snarCode,
      horizon,
      freq_days: freqDays,
      lat: location?.lat ?? null,
      lon: location?.lon ?? null,
      use_weather: useWeather,
      history_years: historyYears,
      parcel_id: parcelId,
    }),
    signal,
  });
}

/**
 * A season forecast for every interior pixel of the field. Minutes on a cold cache,
 * so the server streams its progress line by line; `onProgress` sees each line and
 * the promise resolves with the map, or rejects with the server's reason.
 */
export async function fetchForecastMap(
  geometry: GeoJSON.Geometry,
  forecastDate: string,
  snarCode: string | null,
  onProgress: (progress: MapProgress) => void,
  signal?: AbortSignal,
): Promise<ForecastMap> {
  const response = await send("/api/forecast-map", {
    method: "POST",
    body: JSON.stringify({
      geometry,
      forecast_date: forecastDate,
      snar_code: snarCode,
    }),
    signal,
  });
  if (!response.body) throw new ApiError("the map response had no body", 500);
  return readMapStream(response.body, onProgress);
}

export { ApiError };

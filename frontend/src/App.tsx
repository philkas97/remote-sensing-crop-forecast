/**
 * Field explorer.
 *
 * One filter row scoping everything below it, a map, and a panel. Selection is
 * linked in both directions: clicking a cell highlights its curve, and scrubbing the
 * chart or the timeline repaints the map.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  ApiError,
  HISTORY_YEARS,
  fetchContext,
  fetchForecast,
  fetchForecastMap,
  fetchGrid,
  fetchHistory,
  fetchParcels,
} from "./lib/api";
import {
  defaultMapDateIndex,
  mapForecastDate,
  pixelDepartures,
  pixelForecast,
  shownAttributions,
} from "./lib/forecastMap";
import {
  downloadCells,
  downloadCellsGeoJson,
  downloadFieldMean,
  downloadForecast,
  downloadWeather,
} from "./lib/download";
import {
  METRICS,
  absoluteDomain as computeDomain,
  defaultDateIndex,
  deviationExtent as computeExtent,
  metricInfo,
} from "./lib/scales";
import type {
  Cell,
  ColourMode,
  Context,
  FieldHistory,
  Forecast,
  Grid,
  MapPixel,
  Parcel,
  ParcelCollection,
} from "./lib/types";
import { CellTable } from "./components/CellTable";
import { ContextPanel } from "./components/ContextPanel";
import { FieldMap, MIN_PARCEL_ZOOM } from "./components/FieldMap";
import {
  ForecastMapPanel,
  type ForecastMapState,
} from "./components/ForecastMapPanel";
import { Legend } from "./components/Legend";
import { OutlookPanel } from "./components/OutlookPanel";
import { outlookAsOf } from "./lib/outlook";
import { Timeline } from "./components/Timeline";
import { TimeSeriesChart } from "./components/TimeSeriesChart";

const YEARS = [
  2026, 2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 2016, 2015,
];
const REQUESTED_METRICS = METRICS.map((m) => m.key);

/**
 * Cell sizes offered. 10 m is Sentinel-2's own resolution — one cell is one pixel and
 * nothing is averaged — at the cost of a bigger payload and a noisier picture.
 * Coarser sizes trade detail for a clearer pattern.
 */
const CELL_SIZES = [
  { value: 10, label: "10 m (native)" },
  { value: 20, label: "20 m" },
  { value: 30, label: "30 m" },
  { value: 50, label: "50 m" },
] as const;

/**
 * Boundary strip excluded from measurement. The parcel edge is a legal line, not the
 * edge of the crop: measured on a Marchfeld field, the first 10 m read 39% higher than
 * the interior with three times the scatter — trees, tracks and headlands.
 */
const EDGE_BUFFERS = [
  { value: 10, label: "10 m (1 pixel)" },
  { value: 20, label: "20 m" },
  { value: 0, label: "none" },
] as const;

/** Forecast horizons, in 5-day steps. 0 asks the server for the crop's season end. */
const HORIZONS = [
  { value: 0, label: "To end of season" },
  { value: 3, label: "15 days" },
  { value: 6, label: "30 days" },
  { value: 12, label: "60 days" },
  { value: 18, label: "90 days" },
] as const;

const CHART_HEIGHTS = [
  { value: 0, label: "Hidden" },
  { value: 220, label: "Small" },
  { value: 300, label: "Medium" },
  { value: 460, label: "Large" },
] as const;

type PanelTab = "field" | "context";

export default function App() {
  const [year, setYear] = useState(2024);
  const [metric, setMetric] = useState("lai");
  const [colourMode, setColourMode] = useState<ColourMode>("deviation");
  const [showTable, setShowTable] = useState(false);
  const [basemap, setBasemap] = useState<"ortho" | "street">("ortho");
  const [cellSize, setCellSize] = useState<number>(10);
  const [edgeBuffer, setEdgeBuffer] = useState<number>(10);
  const [tab, setTab] = useState<PanelTab>("field");
  const [useWeather, setUseWeather] = useState(false);
  const [horizon, setHorizon] = useState(0);
  const [chartHeight, setChartHeight] = useState<number>(300);
  const [range, setRange] = useState<{ start: string; end: string } | null>(
    null,
  );

  const [parcels, setParcels] = useState<ParcelCollection | null>(null);
  const [zoom, setZoom] = useState(14);
  const [selectedParcel, setSelectedParcel] = useState<Parcel | null>(null);
  const [grid, setGrid] = useState<Grid | null>(null);
  const [dateIndex, setDateIndex] = useState(0);
  const [selectedCell, setSelectedCell] = useState<Cell | null>(null);
  const [forecast, setForecast] = useState<Forecast | null>(null);
  const [context, setContext] = useState<Context | null>(null);
  const [loadingContext, setLoadingContext] = useState(false);
  // The field centre's earlier seasons, fetched in the background as soon as a field
  // is open: minutes on a cold cache, and the forecast only asks for them once in.
  const [history, setHistory] = useState<{
    key: string;
    status: "loading" | "ready" | "failed";
    data: FieldHistory | null;
  } | null>(null);

  const [loadingGrid, setLoadingGrid] = useState(false);
  const [loadingForecast, setLoadingForecast] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [forecastMap, setForecastMap] = useState<ForecastMapState | null>(
    null,
  );
  const [showForecastMap, setShowForecastMap] = useState(false);
  const [mapDateIndex, setMapDateIndex] = useState(0);
  const [selectedPixel, setSelectedPixel] = useState<MapPixel | null>(null);

  const parcelRequest = useRef<AbortController | null>(null);
  const gridRequest = useRef<AbortController | null>(null);
  const mapRequest = useRef<{ key: string; controller: AbortController } | null>(
    null,
  );

  const dropForecastMap = useCallback(() => {
    mapRequest.current?.controller.abort();
    mapRequest.current = null;
    setForecastMap(null);
    setShowForecastMap(false);
    setSelectedPixel(null);
  }, []);

  // An explicit range, not just a year. It also sets how much history the forecast
  // sees: the context is exactly the observations inside it, binned to 5 days.
  const season = useMemo(
    () => range ?? { start: `${year}-03-01`, end: `${year}-10-28` },
    [range, year],
  );

  const contextSteps = useMemo(() => {
    const days =
      (Date.parse(season.end) - Date.parse(season.start)) /
      (1000 * 60 * 60 * 24);
    return Math.max(0, Math.round(days / 5));
  }, [season]);

  const onViewportChange = useCallback(
    (bbox: [number, number, number, number], nextZoom: number) => {
      setZoom(nextZoom);
      if (nextZoom < MIN_PARCEL_ZOOM) {
        setParcels(null);
        return;
      }
      parcelRequest.current?.abort();
      const controller = new AbortController();
      parcelRequest.current = controller;
      fetchParcels(bbox, year, controller.signal)
        .then(setParcels)
        .catch((err) => {
          if (err.name !== "AbortError") setError(String(err.message ?? err));
        });
    },
    [year],
  );

  // Re-query parcels when the year changes, without waiting for a pan.
  useEffect(() => {
    setSelectedParcel(null);
    setGrid(null);
    setForecast(null);
    setSelectedCell(null);
    setRange(null);
    dropForecastMap();
  }, [year, dropForecastMap]);

  const onSelectParcel = useCallback((parcel: Parcel) => {
    setSelectedParcel(parcel);
  }, []);

  // Any change to a grid input re-evaluates the selected field: the date range, the
  // resolution, the edge buffer. Bands are cached server-side, so this is usually
  // fast even though it looks like a full recompute.
  //
  // It has to be an effect rather than a handler on each control. Otherwise the
  // header could show a range the grid was not built with — which it did: the
  // context-length readout followed the new dates while the observations were still
  // from the old ones.
  // The parcel is part of the key: picking another field with the same settings has
  // to load that field, not keep the previous one's grid under the new parcel's name.
  const parcelKey = useMemo(
    () =>
      selectedParcel
        ? (selectedParcel.properties.parcel_id ??
          JSON.stringify(selectedParcel.geometry))
        : "",
    [selectedParcel],
  );
  const reloadKey = `${parcelKey}|${season.start}|${season.end}|${cellSize}|${edgeBuffer}`;
  const loadedKey = useRef<string | null>(null);

  useEffect(() => {
    if (!selectedParcel) {
      loadedKey.current = null;
      return;
    }
    if (loadedKey.current === reloadKey) return;
    loadedKey.current = reloadKey;

    gridRequest.current?.abort();
    const controller = new AbortController();
    gridRequest.current = controller;

    setLoadingGrid(true);
    setError(null);
    setForecast(null);
    setSelectedCell(null);
    dropForecastMap();

    fetchGrid(
      selectedParcel.geometry,
      season.start,
      season.end,
      REQUESTED_METRICS,
      cellSize,
      edgeBuffer,
      controller.signal,
    )
      .then((result) => {
        setGrid(result);
        const observedAt = (index: number) => {
          if (result.cells.length === 0) return 0;
          const seen = result.cells.filter(
            (cell) => (cell.metrics[metric]?.[index] ?? null) !== null,
          ).length;
          return seen / result.cells.length;
        };
        setDateIndex(
          defaultDateIndex(result.field_mean[metric] ?? [], observedAt),
        );
      })
      .catch((err) => {
        if (err.name === "AbortError") return;
        setError(err instanceof ApiError ? err.message : String(err));
        setGrid(null);
      })
      .finally(() => setLoadingGrid(false));
    // `metric` only picks the opening date, so it deliberately does not force a reload.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedParcel, reloadKey, dropForecastMap]);

  const onSelectCell = useCallback(
    (cell: Cell | null) => {
      if (!cell || !grid) {
        setSelectedCell(null);
        return;
      }
      const full =
        grid.cells.find((c) => c.row === cell.row && c.col === cell.col) ??
        null;
      // Clicking the highlighted cell again clears it, which is the obvious way out.
      setSelectedCell((current) =>
        current && current.row === cell.row && current.col === cell.col
          ? null
          : full,
      );
      setSelectedPixel(null);
    },
    [grid],
  );

  const onSelectPixel = useCallback((pixel: MapPixel | null) => {
    // The chart shows one forecast: a pixel's fan replaces a cell's curve.
    setSelectedCell(null);
    setSelectedPixel((current) =>
      pixel && current?.row === pixel.row && current.col === pixel.col
        ? null
        : pixel,
    );
  }, []);

  /**
   * Ask for the forecast map once the field forecast is in, so the field answer comes
   * first. It streams its progress; minutes on a cold cache, about twenty for a field
   * never read before.
   */
  const requestForecastMap = useCallback(
    (fieldForecast: Forecast) => {
      if (!grid || !selectedParcel) return;
      const forecastDate = mapForecastDate(fieldForecast, grid.dates);
      if (forecastDate === null) return;
      const key = `${parcelKey}|${forecastDate}`;
      if (mapRequest.current?.key === key) return;
      mapRequest.current?.controller.abort();
      const controller = new AbortController();
      mapRequest.current = { key, controller };
      setSelectedPixel(null);
      setForecastMap({
        key,
        status: "loading",
        progress: null,
        startedAt: Date.now(),
        data: null,
        error: null,
      });
      const update = (change: Partial<ForecastMapState>) =>
        setForecastMap((current) =>
          current?.key === key ? { ...current, ...change } : current,
        );
      fetchForecastMap(
        selectedParcel.geometry,
        forecastDate,
        selectedParcel.properties.snar_code,
        (progress) => update({ progress }),
        controller.signal,
      )
        .then((data) => {
          update({ status: "ready", progress: null, data });
          setMapDateIndex(defaultMapDateIndex(data.dates, data.usual_peak));
          setShowForecastMap(true);
        })
        .catch((err) => {
          if (controller.signal.aborted) return;
          // A failed map may be asked for again with the next forecast.
          if (mapRequest.current?.key === key) mapRequest.current = null;
          update({
            status: "failed",
            progress: null,
            error: err instanceof ApiError ? err.message : String(err),
          });
        });
    },
    [grid, selectedParcel, parcelKey],
  );

  /** Field centre — the point weather, soil and rotation are fetched for. */
  const fieldCentre = useMemo(() => {
    if (!grid) return null;
    const [minLon, minLat, maxLon, maxLat] = grid.bounds;
    return { lat: (minLat + maxLat) / 2, lon: (minLon + maxLon) / 2 };
  }, [grid]);

  const historyKey = fieldCentre
    ? `${fieldCentre.lat.toFixed(5)}|${fieldCentre.lon.toFixed(5)}|${season.start}|${metric}`
    : null;
  useEffect(() => {
    if (!historyKey || !fieldCentre || !selectedParcel?.properties.snar_code) {
      setHistory(null);
      return;
    }
    const controller = new AbortController();
    setHistory({ key: historyKey, status: "loading", data: null });
    fetchHistory(
      fieldCentre.lat,
      fieldCentre.lon,
      season.start,
      season.end,
      metric,
      controller.signal,
    )
      .then((data) => setHistory({ key: historyKey, status: "ready", data }))
      .catch((err) => {
        if (controller.signal.aborted) return;
        setHistory({ key: historyKey, status: "failed", data: null });
        console.warn("field history unavailable", err);
      });
    return () => controller.abort();
  }, [
    historyKey,
    fieldCentre,
    selectedParcel,
    season.start,
    season.end,
    metric,
  ]);

  const historyReady =
    history?.key === historyKey &&
    history.status === "ready" &&
    (history.data?.dates.length ?? 0) > 0;

  const runForecast = useCallback(() => {
    if (!grid) return;
    const series = selectedCell
      ? (selectedCell.metrics[metric] ?? [])
      : (grid.field_mean[metric] ?? []);

    setLoadingForecast(true);
    setError(null);
    fetchForecast(
      grid.dates,
      series,
      metric,
      fieldCentre,
      selectedParcel?.properties.snar_code ?? null,
      useWeather,
      horizon,
      5,
      undefined,
      historyReady ? HISTORY_YEARS : 0,
      // The parcel id finds the field's weekly precomputed outlook. That outlook is
      // of the field mean, so a single cell's forecast goes without it.
      selectedCell ? null : (selectedParcel?.properties.parcel_id ?? null),
    )
      .then((result) => {
        setForecast(result);
        // The map is of LAI, in the crop's calendar, and of the field: a forecast
        // of one cell or another metric leaves it as it is.
        if (!selectedCell && metric === "lai" && result.crop_calendar !== null)
          requestForecastMap(result);
      })
      .catch((err) =>
        setError(err instanceof ApiError ? err.message : String(err)),
      )
      .finally(() => setLoadingForecast(false));
  }, [
    grid,
    metric,
    selectedCell,
    fieldCentre,
    selectedParcel,
    useWeather,
    horizon,
    historyReady,
    requestForecastMap,
  ]);

  // A forecast belongs to one metric and one selection; keeping a stale one on
  // screen after either changes would be showing a prediction of something else.
  useEffect(
    () => setForecast(null),
    [metric, selectedCell, useWeather, horizon],
  );

  const allSeries = useMemo(
    () => (grid ? grid.cells.map((cell) => cell.metrics[metric] ?? []) : []),
    [grid, metric],
  );
  const absoluteDomain = useMemo(
    () => computeDomain(allSeries, metricInfo(metric).fallbackDomain),
    [allSeries, metric],
  );

  // Context is fetched once per field and season, lazily — it is three more network
  // calls and most sessions never open the tab.
  useEffect(() => {
    if (tab !== "context" || !fieldCentre || context) return;
    setLoadingContext(true);
    fetchContext(fieldCentre.lat, fieldCentre.lon, year)
      .then(setContext)
      .catch((err) =>
        setError(err instanceof ApiError ? err.message : String(err)),
      )
      .finally(() => setLoadingContext(false));
  }, [tab, fieldCentre, context, year]);

  useEffect(() => setContext(null), [selectedParcel, year]);

  const fieldMeanOnDate = grid?.field_mean[metric]?.[dateIndex] ?? null;
  const deviationExtent = useMemo(() => {
    if (!grid || fieldMeanOnDate === null) return 1;
    const deviations: number[] = [];
    for (const cell of grid.cells) {
      const value = cell.metrics[metric]?.[dateIndex];
      if (value !== null && value !== undefined)
        deviations.push(value - fieldMeanOnDate);
    }
    return computeExtent(deviations);
  }, [grid, metric, dateIndex, fieldMeanOnDate]);

  const mapData = forecastMap?.status === "ready" ? forecastMap.data : null;
  const forecastMapShown = showForecastMap && mapData !== null;
  const mapExtent = useMemo(
    () =>
      mapData
        ? computeExtent(
            pixelDepartures(mapData, mapDateIndex).filter(
              (d): d is number => d !== null,
            ),
          )
        : 1,
    [mapData, mapDateIndex],
  );
  // A pixel's fan replaces the field forecast in the chart while the map is shown.
  const pixelChartForecast = useMemo(
    () =>
      mapData && forecastMapShown && selectedPixel && grid
        ? pixelForecast(mapData, selectedPixel, grid.dates)
        : null,
    [forecastMapShown, mapData, selectedPixel, grid],
  );

  const coverageAt = useCallback(
    (index: number) => {
      if (!grid || grid.cells.length === 0) return 0;
      const observed = grid.cells.filter(
        (cell) => (cell.metrics[metric]?.[index] ?? null) !== null,
      ).length;
      return observed / grid.cells.length;
    },
    [grid, metric],
  );

  return (
    <div className="explorer">
      <header
        style={{
          display: "flex",
          gap: 12,
          alignItems: "center",
          flexWrap: "wrap",
          padding: "10px 16px",
          background: "var(--surface-1)",
          borderBottom: "1px solid var(--border)",
        }}
      >
        <strong style={{ marginRight: 4 }}>Field explorer</strong>

        <Field label="Season">
          <select
            value={year}
            onChange={(e) => setYear(Number(e.target.value))}
          >
            {YEARS.map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </Field>

        <Field label="Metric">
          <select value={metric} onChange={(e) => setMetric(e.target.value)}>
            {METRICS.map((m) => (
              <option key={m.key} value={m.key}>
                {m.label}
              </option>
            ))}
          </select>
        </Field>

        <Field label="Colour">
          <select
            value={colourMode}
            onChange={(e) => setColourMode(e.target.value as ColourMode)}
          >
            <option value="deviation">Deviation from field mean</option>
            <option value="absolute">Absolute value</option>
          </select>
        </Field>

        <Field label="From">
          <input
            type="date"
            value={season.start}
            max={season.end}
            onChange={(e) =>
              setRange({ start: e.target.value, end: season.end })
            }
          />
        </Field>

        <Field label="To">
          <input
            type="date"
            value={season.end}
            min={season.start}
            onChange={(e) =>
              setRange({ start: season.start, end: e.target.value })
            }
          />
        </Field>

        <Field label="Edge buffer">
          <select
            value={edgeBuffer}
            onChange={(e) => setEdgeBuffer(Number(e.target.value))}
          >
            {EDGE_BUFFERS.map((buffer) => (
              <option key={buffer.value} value={buffer.value}>
                {buffer.label}
              </option>
            ))}
          </select>
        </Field>

        <Field label="Resolution">
          <select
            value={cellSize}
            onChange={(e) => setCellSize(Number(e.target.value))}
          >
            {CELL_SIZES.map((size) => (
              <option key={size.value} value={size.value}>
                {size.label}
              </option>
            ))}
          </select>
        </Field>

        <Field label="Basemap">
          <select
            value={basemap}
            onChange={(e) => setBasemap(e.target.value as "ortho" | "street")}
          >
            <option value="ortho">Orthophoto</option>
            <option value="street">Street map</option>
          </select>
        </Field>

        <span
          style={{
            marginLeft: "auto",
            fontSize: 12,
            color: "var(--text-secondary)",
          }}
        >
          {metricInfo(metric).description}
        </span>
      </header>

      <div className="explorer-body">
        <main className="explorer-map">
          <FieldMap
            parcels={parcels}
            selectedParcel={selectedParcel}
            grid={grid}
            dateIndex={dateIndex}
            metric={metric}
            colourMode={colourMode}
            absoluteDomain={absoluteDomain}
            deviationExtent={deviationExtent}
            fieldMeanOnDate={fieldMeanOnDate}
            selectedCell={selectedCell}
            basemap={basemap}
            forecastMap={mapData}
            showForecastMap={forecastMapShown}
            mapDateIndex={mapDateIndex}
            mapExtent={mapExtent}
            selectedPixel={selectedPixel}
            onSelectParcel={onSelectParcel}
            onSelectCell={onSelectCell}
            onSelectPixel={onSelectPixel}
            onViewportChange={onViewportChange}
          />

          {zoom < MIN_PARCEL_ZOOM && (
            <Overlay>Zoom in to load field parcels.</Overlay>
          )}
          {loadingGrid && (
            <Overlay>
              Reading Sentinel-2 for this field…
              <br />
              <span style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                Up to a minute on a cold cache, under a second once cached.
              </span>
            </Overlay>
          )}
        </main>

        <aside
          className="explorer-side"
          style={{
            padding: 16,
            background: "var(--surface-1)",
            display: "flex",
            flexDirection: "column",
            gap: 16,
          }}
        >
          {error && (
            <p
              role="alert"
              style={{
                margin: 0,
                padding: "8px 10px",
                borderRadius: 4,
                background: "var(--surface-sunken)",
                borderLeft: "3px solid var(--status-critical)",
              }}
            >
              {error}
            </p>
          )}

          {!selectedParcel && !grid && (
            <div>
              <h2 style={{ margin: "0 0 6px", fontSize: 15 }}>Pick a field</h2>
              <p style={{ margin: 0, color: "var(--text-secondary)" }}>
                Outlines are INVEKOS parcels for {year}. Click one to evaluate
                it on a 10×10 grid over the growing season.
              </p>
            </div>
          )}

          {selectedParcel && <ParcelSummary parcel={selectedParcel} />}

          {grid && (
            <div
              role="tablist"
              aria-label="Panel"
              style={{
                display: "flex",
                gap: 4,
                borderBottom: "1px solid var(--border)",
              }}
            >
              {(
                [
                  ["field", "Field"],
                  ["context", "Weather & site"],
                ] as [PanelTab, string][]
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  role="tab"
                  aria-selected={tab === key}
                  onClick={() => setTab(key)}
                  style={{
                    border: "none",
                    background: "none",
                    padding: "6px 10px",
                    cursor: "pointer",
                    borderBottom:
                      tab === key
                        ? "2px solid var(--series-1)"
                        : "2px solid transparent",
                    color:
                      tab === key
                        ? "var(--text-primary)"
                        : "var(--text-secondary)",
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
          )}

          {tab === "context" && grid && (
            <>
              {loadingContext && (
                <p style={{ color: "var(--text-secondary)", margin: 0 }}>
                  Loading weather, soil and rotation…
                </p>
              )}
              {context && (
                <button
                  type="button"
                  style={{ alignSelf: "flex-start" }}
                  onClick={() => downloadWeather(context, selectedParcel)}
                >
                  Download weather (CSV)
                </button>
              )}
              {context && (
                <ContextPanel
                  context={context}
                  markerDate={grid.dates[dateIndex] ?? null}
                />
              )}
            </>
          )}

          {tab === "field" && grid && grid.dates.length > 0 && (
            <ForecastMapPanel
              fieldForecast={forecast}
              state={forecastMap}
              shown={forecastMapShown}
              onShow={(show) => {
                setShowForecastMap(show);
                if (!show) setSelectedPixel(null);
              }}
              dateIndex={mapDateIndex}
              onDateIndex={setMapDateIndex}
              extent={mapExtent}
              selectedPixel={selectedPixel}
            />
          )}

          {tab === "field" && grid && grid.dates.length > 0 && (
            <>
              {!forecastMapShown && (
                <>
                  <Timeline
                    dates={grid.dates}
                    index={dateIndex}
                    coverage={coverageAt}
                    onChange={setDateIndex}
                  />

                  <Legend
                    mode={colourMode}
                    metric={metric}
                    domain={absoluteDomain}
                    extent={deviationExtent}
                  />
                </>
              )}

              <div
                style={{
                  display: "flex",
                  gap: 8,
                  alignItems: "center",
                  flexWrap: "wrap",
                }}
              >
                <button type="button" onClick={() => setShowTable((v) => !v)}>
                  {showTable ? "Hide table" : "Show table"}
                </button>
                {selectedCell && (
                  <button type="button" onClick={() => setSelectedCell(null)}>
                    Clear cell
                  </button>
                )}
              </div>

              {showTable && (
                <CellTable grid={grid} metric={metric} dateIndex={dateIndex} />
              )}

              <DownloadPanel
                onFieldMean={() =>
                  downloadFieldMean(
                    grid,
                    selectedParcel,
                    season.start,
                    season.end,
                  )
                }
                onCells={() =>
                  downloadCells(grid, selectedParcel, season.start, season.end)
                }
                onGeoJson={() =>
                  downloadCellsGeoJson(
                    grid,
                    selectedParcel,
                    dateIndex,
                    season.start,
                    season.end,
                  )
                }
                date={grid.dates[dateIndex] ?? ""}
              />

              <p
                style={{ margin: 0, fontSize: 12, color: "var(--text-muted)" }}
              >
                {grid.usable_scene_count} of {grid.scene_count} scenes had a
                usable pixel · {grid.cells.length} of {grid.rows * grid.cols}{" "}
                cells lie inside the field · {grid.cell_size_m} m cells
                {grid.edge_buffer_m > 0 && (
                  <>
                    {" "}
                    · {grid.edge_buffer_m} m edge buffer,{" "}
                    {grid.extrapolated_cells} rim cells extrapolated
                  </>
                )}
              </p>
            </>
          )}

          {tab === "field" && grid && grid.dates.length === 0 && (
            <p style={{ color: "var(--text-secondary)" }}>
              No cloud-free observation of this field in {year}. Try another
              season.
            </p>
          )}

          <footer
            style={{
              marginTop: "auto",
              paddingTop: 12,
              borderTop: "1px solid var(--border)",
              fontSize: 11,
              color: "var(--text-muted)",
            }}
          >
            {shownAttributions(
              grid?.attributions ?? parcels?.attributions ?? [],
              mapData,
            ).map((line) => (
              <div key={line}>{line}</div>
            ))}
          </footer>
        </aside>
      </div>

      {/* The growth curve gets its own full-width row rather than a column in the
          sidebar. It is the thing being predicted, and at 460 px wide the forecast
          band and the spread between cells were both unreadable. */}
      {grid && grid.dates.length > 0 && chartHeight > 0 && (
        <section
          className="explorer-chart"
          style={{
            borderTop: "1px solid var(--border)",
            background: "var(--surface-1)",
            padding: "10px 16px 12px",
          }}
        >
          <div
            style={{
              display: "flex",
              gap: 12,
              alignItems: "center",
              flexWrap: "wrap",
              marginBottom: 4,
            }}
          >
            <strong style={{ fontSize: 13 }}>
              {metricInfo(metric).label} over time
              {selectedCell
                ? ` · cell ${selectedCell.row}·${selectedCell.col}`
                : " · field mean"}
              {pixelChartForecast &&
                selectedPixel &&
                ` · forecast of map pixel ${selectedPixel.row}·${selectedPixel.col}`}
            </strong>

            <button
              type="button"
              onClick={runForecast}
              disabled={loadingForecast}
            >
              {loadingForecast ? "Forecasting…" : "Forecast"}
            </button>

            <Field label="Horizon">
              <select
                value={horizon}
                onChange={(e) => setHorizon(Number(e.target.value))}
              >
                {HORIZONS.map((h) => (
                  <option key={h.value} value={h.value}>
                    {h.label}
                  </option>
                ))}
              </select>
            </Field>

            <label
              style={{
                display: "flex",
                alignItems: "center",
                gap: 5,
                fontSize: 12,
              }}
            >
              <input
                type="checkbox"
                checked={useWeather}
                onChange={(e) => setUseWeather(e.target.checked)}
              />
              Weather covariates (raw model only)
            </label>

            <span
              style={{
                marginLeft: "auto",
                fontSize: 12,
                color: "var(--text-muted)",
              }}
            >
              history: {grid.dates.length} observations over {contextSteps}{" "}
              five-day steps
              {history?.key === historyKey &&
                (history.status === "loading"
                  ? " · loading earlier seasons…"
                  : history.status === "failed"
                    ? " · earlier seasons unavailable"
                    : ` · ${history.data?.seasons ?? 0} earlier season${
                        history.data?.seasons === 1 ? "" : "s"
                      } to compare`)}
            </span>

            <Field label="Size">
              <select
                value={chartHeight}
                onChange={(e) => setChartHeight(Number(e.target.value))}
              >
                {CHART_HEIGHTS.map((h) => (
                  <option key={h.value} value={h.value}>
                    {h.label}
                  </option>
                ))}
              </select>
            </Field>
          </div>

          <TimeSeriesChart
            grid={grid}
            metric={metric}
            selectedCell={selectedCell}
            forecast={pixelChartForecast ?? forecast}
            pixel={pixelChartForecast ? selectedPixel : null}
            dateIndex={dateIndex}
            onPickDate={setDateIndex}
            height={chartHeight}
          />

          {forecast && !pixelChartForecast && (
            <p
              style={{
                margin: "6px 0 0",
                fontSize: 12,
                color: "var(--text-secondary)",
              }}
            >
              <strong>{MODEL_LABELS[forecast.model]}</strong>
              {forecast.crop_label ? ` · ${forecast.crop_label}` : ""}.{" "}
              {forecast.covariates.length > 0 ? (
                <>
                  Covariates: <strong>{forecast.covariates.join(", ")}</strong>
                  .{" "}
                </>
              ) : null}
              {forecast.note}{" "}
              <button
                type="button"
                onClick={() =>
                  downloadForecast(
                    forecast,
                    metric,
                    selectedParcel,
                    grid.attributions,
                  )
                }
              >
                Download forecast (CSV)
              </button>
            </p>
          )}
          {pixelChartForecast && mapData && selectedPixel && (
            <p
              style={{
                margin: "6px 0 0",
                fontSize: 12,
                color: "var(--text-secondary)",
              }}
            >
              <strong>
                Pixel {selectedPixel.row}·{selectedPixel.col} of the forecast
                map
              </strong>{" "}
              · {mapData.crop_label}, from {mapData.forecast_date}: the season
              model on this pixel's own curve. Click it again on the map to go
              back to the field forecast.
              {forecast && " The outlook below is the field's."}
            </p>
          )}
          {forecast && (
            <OutlookPanel
              forecast={forecast}
              asOf={outlookAsOf(
                forecast,
                grid.dates,
                (selectedCell?.metrics ?? grid.field_mean)[metric] ?? [],
              )}
            />
          )}
        </section>
      )}

      {grid && grid.dates.length > 0 && chartHeight === 0 && (
        <button
          type="button"
          onClick={() => setChartHeight(300)}
          style={{
            borderTop: "1px solid var(--border)",
            borderLeft: "none",
            borderRight: "none",
            borderBottom: "none",
            background: "var(--surface-1)",
            padding: "6px 16px",
            textAlign: "left",
            cursor: "pointer",
            flexShrink: 0,
          }}
        >
          Show {metricInfo(metric).label} over time
        </button>
      )}
    </div>
  );
}

const MODEL_LABELS: Record<string, string> = {
  crop_season: "Season forecast: crop calendar corrected with TiRex-2",
  crop_calendar: "Season forecast: anchored crop calendar",
  tirex2: "TiRex-2 zero-shot",
};

function DownloadPanel({
  onFieldMean,
  onCells,
  onGeoJson,
  date,
}: {
  onFieldMean: () => void;
  onCells: () => void;
  onGeoJson: () => void;
  date: string;
}) {
  return (
    <section
      aria-label="Download"
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 6,
        padding: "10px 12px",
        borderRadius: 6,
        background: "var(--surface-sunken)",
      }}
    >
      <strong style={{ fontSize: 13 }}>Download</strong>
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        <button type="button" onClick={onFieldMean}>
          Field mean (CSV)
        </button>
        <button type="button" onClick={onCells}>
          All cells, all dates (CSV)
        </button>
        <button type="button" onClick={onGeoJson}>
          Cells on {date} (GeoJSON)
        </button>
      </div>
      <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
        Every metric, built from what is loaded — no new request. Files carry
        the licence notices; keep them when you pass the data on.
      </span>
    </section>
  );
}

function Field({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <label
      style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}
    >
      <span style={{ color: "var(--text-secondary)" }}>{label}</span>
      {children}
    </label>
  );
}

function Overlay({ children }: { children: React.ReactNode }) {
  return (
    <div
      style={{
        position: "absolute",
        left: "50%",
        top: 20,
        transform: "translateX(-50%)",
        padding: "10px 14px",
        borderRadius: 6,
        background: "var(--surface-1)",
        border: "1px solid var(--border)",
        boxShadow: "0 2px 12px rgba(0,0,0,0.18)",
        textAlign: "center",
        maxWidth: 380,
      }}
    >
      {children}
    </div>
  );
}

function ParcelSummary({ parcel }: { parcel: Parcel }) {
  const p = parcel.properties;
  return (
    <div>
      <h2 style={{ margin: "0 0 4px", fontSize: 15 }}>
        {p.crop_name ?? "Unknown crop"}
      </h2>
      <p style={{ margin: 0, fontSize: 12, color: "var(--text-secondary)" }}>
        SNAR {p.snar_code ?? "—"}
        {p.area_ha !== null && ` · ${p.area_ha.toFixed(2)} ha`}
        {p.organic && " · organic"}
      </p>
      {p.single_growth_curve === false && (
        <p
          style={{
            margin: "8px 0 0",
            padding: "6px 8px",
            fontSize: 12,
            borderRadius: 4,
            background: "var(--surface-sunken)",
            borderLeft: "3px solid var(--status-warning)",
          }}
        >
          <strong>Multi-cut or permanent crop.</strong> Its trace is a saw-tooth
          of repeated cuts, not one seasonal curve, so a growth-curve forecast
          will not fit it well.
        </p>
      )}
    </div>
  );
}

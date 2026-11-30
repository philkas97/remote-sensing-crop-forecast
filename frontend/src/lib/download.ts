/**
 * Downloads of what is on screen, built in the browser from data already loaded.
 *
 * Nothing here calls the backend: the grid, the forecast and the weather are all in
 * memory once they are shown, and fetching them again to serve a file would cost a
 * second Sentinel-2 extraction for no new information.
 *
 * Every file carries the licence notices. AMA crop data is CC BY 4.0 and the
 * Copernicus terms ask for a notice on derived products; a CSV that travels on
 * without them would break both.
 */

import type { Cell, Context, Forecast, Grid, Parcel } from './types'

/** Header lines for a CSV: `#`-prefixed, which pandas reads with `comment='#'`. */
function csvHeader(lines: string[]): string {
  return lines.map((line) => `# ${line}`).join('\n') + '\n'
}

function csvValue(value: unknown): string {
  if (value === null || value === undefined) return ''
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : ''
  const text = String(value)
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
}

function csvRows(columns: string[], rows: unknown[][]): string {
  return [columns.join(','), ...rows.map((row) => row.map(csvValue).join(','))].join('\n') + '\n'
}

function save(filename: string, content: string, type: string): void {
  const blob = new Blob([content], { type })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  // Revoked on the next tick: some browsers start the download asynchronously.
  setTimeout(() => URL.revokeObjectURL(url), 0)
}

function slug(parcel: Parcel | null, start: string, end: string): string {
  const id = parcel?.properties.parcel_id ?? 'field'
  return `${id}_${start}_${end}`
}

function describe(parcel: Parcel | null, grid: Grid): string[] {
  const p = parcel?.properties
  const [minLon, minLat, maxLon, maxLat] = grid.bounds
  return [
    `remote-sensing-crop-forecast field export`,
    `parcel ${p?.parcel_id ?? '?'} · ${p?.crop_name ?? 'unknown crop'} (SNAR ${p?.snar_code ?? '?'})`,
    `bounds ${minLon.toFixed(6)},${minLat.toFixed(6)},${maxLon.toFixed(6)},${maxLat.toFixed(6)} (EPSG:4326)`,
    `cell size ${grid.cell_size_m} m, edge buffer ${grid.edge_buffer_m} m, ` +
      `${grid.usable_scene_count}/${grid.scene_count} usable Sentinel-2 scenes`,
    ...grid.attributions,
  ]
}

/** Field mean of every metric, one row per acquisition date. */
export function downloadFieldMean(grid: Grid, parcel: Parcel | null, start: string, end: string) {
  const rows = grid.dates.map((date, i) => [
    date,
    ...grid.metrics.map((m) => grid.field_mean[m]?.[i] ?? null),
  ])
  save(
    `${slug(parcel, start, end)}_field_mean.csv`,
    csvHeader(describe(parcel, grid)) + csvRows(['date', ...grid.metrics], rows),
    'text/csv',
  )
}

/**
 * Every cell on every date, long format: one row per (date, cell). Long rather than
 * wide because a 10 m grid has thousands of cells, and a column per cell is a file
 * nothing opens comfortably.
 */
export function downloadCells(grid: Grid, parcel: Parcel | null, start: string, end: string) {
  const rows: unknown[][] = []
  for (const cell of grid.cells) {
    const [minLon, minLat, maxLon, maxLat] = cell.bounds
    const lon = (minLon + maxLon) / 2
    const lat = (minLat + maxLat) / 2
    grid.dates.forEach((date, i) => {
      const values = grid.metrics.map((m) => cell.metrics[m]?.[i] ?? null)
      if (values.every((v) => v === null)) return
      rows.push([
        date,
        cell.row,
        cell.col,
        lat.toFixed(6),
        lon.toFixed(6),
        cell.coverage,
        cell.extrapolated ? 1 : 0,
        ...values,
      ])
    })
  }
  save(
    `${slug(parcel, start, end)}_cells.csv`,
    csvHeader(describe(parcel, grid)) +
      csvRows(
        ['date', 'row', 'col', 'lat', 'lon', 'coverage', 'extrapolated', ...grid.metrics],
        rows,
      ),
    'text/csv',
  )
}

/** The clipped cells as polygons with every metric on one date, for a GIS. */
export function downloadCellsGeoJson(
  grid: Grid,
  parcel: Parcel | null,
  dateIndex: number,
  start: string,
  end: string,
) {
  const date = grid.dates[dateIndex]
  const features = grid.cells.map((cell: Cell) => ({
    type: 'Feature' as const,
    geometry: { type: 'Polygon' as const, coordinates: cell.polygon },
    properties: {
      row: cell.row,
      col: cell.col,
      date,
      coverage: cell.coverage,
      extrapolated: cell.extrapolated,
      ...Object.fromEntries(grid.metrics.map((m) => [m, cell.metrics[m]?.[dateIndex] ?? null])),
    },
  }))
  const collection = {
    type: 'FeatureCollection',
    features,
    properties: {
      parcel_id: parcel?.properties.parcel_id ?? null,
      crop_name: parcel?.properties.crop_name ?? null,
      snar_code: parcel?.properties.snar_code ?? null,
      date,
      cell_size_m: grid.cell_size_m,
      attributions: grid.attributions,
    },
  }
  save(
    `${slug(parcel, start, end)}_cells_${date}.geojson`,
    JSON.stringify(collection),
    'application/geo+json',
  )
}

/** The forecast with its band, the crop calendar and the persistence reference. */
export function downloadForecast(
  forecast: Forecast,
  metric: string,
  parcel: Parcel | null,
  attributions: string[],
) {
  const rows = forecast.dates.map((date, i) => [
    date,
    forecast.lower[i],
    forecast.median[i],
    forecast.upper[i],
    forecast.calendar_median?.[i] ?? null,
    forecast.baseline[i],
  ])
  const header = [
    `remote-sensing-crop-forecast forecast of ${metric}`,
    `model ${forecast.model}` +
      (forecast.crop_label ? ` · calendar ${forecast.crop_label}` : '') +
      (forecast.memory_seasons !== null
        ? ` · earlier seasons compared ${forecast.memory_seasons}`
        : ''),
    `parcel ${parcel?.properties.parcel_id ?? '?'} · ${parcel?.properties.crop_name ?? '?'}`,
    forecast.note,
    ...attributions,
  ]
  save(
    `${parcel?.properties.parcel_id ?? 'field'}_${metric}_forecast.csv`,
    csvHeader(header) +
      csvRows(['date', 'p10', 'p50', 'p90', 'crop_calendar_p50', 'persistence'], rows),
    'text/csv',
  )
}

/** Daily weather at the field centre, every source and variable side by side. */
export function downloadWeather(context: Context, parcel: Parcel | null) {
  const byDate = new Map<string, Record<string, number | null>>()
  const columns: string[] = []
  for (const series of context.weather) {
    for (const [name, values] of Object.entries(series.variables)) {
      const unit = series.units[name]
      const column = `${series.source}_${name}${unit ? ` [${unit}]` : ''}`
      columns.push(column)
      series.dates.forEach((date, i) => {
        const row = byDate.get(date) ?? {}
        row[column] = values[i] ?? null
        byDate.set(date, row)
      })
    }
  }
  const dates = [...byDate.keys()].sort()
  const rows = dates.map((date) => [date, ...columns.map((c) => byDate.get(date)?.[c] ?? null)])
  save(
    `${parcel?.properties.parcel_id ?? 'field'}_weather.csv`,
    csvHeader([
      `remote-sensing-crop-forecast weather at ${context.lat.toFixed(5)}, ${context.lon.toFixed(5)}`,
      ...context.attributions,
      'Weather: GeoSphere Austria (CC BY 4.0), Open-Meteo (CC BY 4.0)',
    ]) + csvRows(['date', ...columns], rows),
    'text/csv',
  )
}

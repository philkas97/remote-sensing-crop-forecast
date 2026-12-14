/**
 * The forecast map: a season forecast for every interior pixel of a field.
 *
 * The server forecasts the field mean (the v2 season model) and each pixel's relative
 * departure from it; a pixel's forecast is the field fan times one plus that
 * departure. Everything here is pure, so the map layer and the chart only draw.
 */

import { ApiError } from './apiError'
import type { Forecast, ForecastMap, MapPixel, MapProgress } from './types'

/** The stream's stages, in the order the server runs them. */
const STAGES: MapProgress['stage'][] = ['parcels', 'search', 'read', 'site', 'forecast']

/** "Step 3 of 5: Sentinel-2 scenes, 40 of 480" */
export function progressLine(progress: MapProgress): string {
  const step = STAGES.indexOf(progress.stage) + 1
  const count = progress.total > 1 ? `, ${progress.done} of ${progress.total}` : ''
  return `Step ${step} of ${STAGES.length}: ${progress.message}${count}`
}

/**
 * The day the map is made on: the field forecast's, so the map and the fan in the
 * chart start together — its hindcast date, else the last observation it saw.
 */
export function mapForecastDate(forecast: Forecast, observedDates: string[]): string {
  return forecast.hindcast_from ?? observedDates[observedDates.length - 1]
}

/**
 * Read the newline-delimited JSON of `/api/forecast-map`: progress lines, then the
 * map or the reason there is none. A line can arrive split across chunks.
 */
export async function readMapStream(
  body: ReadableStream<Uint8Array>,
  onProgress: (progress: MapProgress) => void,
): Promise<ForecastMap> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    buffer += decoder.decode(value, { stream: !done })
    const lines = buffer.split('\n')
    buffer = done ? '' : (lines.pop() ?? '')
    for (const line of lines) {
      if (!line.trim()) continue
      const event = JSON.parse(line) as
        | MapProgress
        | ForecastMap
        | { event: 'error'; status: number; detail: string }
      if (event.event === 'progress') onProgress(event)
      else if (event.event === 'error') throw new ApiError(event.detail, event.status)
      else return event
    }
    if (done) break
  }
  throw new ApiError('the forecast map stream ended before the map', 502)
}

/**
 * The map opens on the forecast date nearest the crop's usual peak: that is where a
 * canopy's differences are largest. A peak already past opens on the first date.
 */
export function defaultMapDateIndex(dates: string[], usualPeak: string): number {
  const peak = Date.parse(usualPeak)
  let best = 0
  for (let i = 1; i < dates.length; i += 1) {
    if (Math.abs(Date.parse(dates[i]) - peak) < Math.abs(Date.parse(dates[best]) - peak)) best = i
  }
  return best
}

/**
 * Each pixel's forecast departure from the forecast field mean on `dates[index]`, in
 * LAI, in the order of `map.pixels`; null on an edge pixel, which is not forecast.
 */
export function pixelDepartures(map: ForecastMap, index: number): (number | null)[] {
  const level = map.field.median[index]
  return map.pixels.map((pixel) => {
    const deviation = pixel.deviation?.[index]
    return deviation === undefined || !Number.isFinite(deviation) ? null : level * deviation
  })
}

/** A pixel's own fan: the field forecast times one plus its departure; null at the edge. */
export function pixelFan(
  map: ForecastMap,
  pixel: MapPixel,
): { median: number[]; lower: number[]; upper: number[] } | null {
  const deviation = pixel.deviation
  if (!pixel.interior || !deviation) return null
  const scale = (values: number[]) => values.map((v, i) => v * (1 + deviation[i]))
  return {
    median: scale(map.field.median),
    lower: scale(map.field.lower),
    upper: scale(map.field.upper),
  }
}

/**
 * A pixel's fan in the shape the chart draws a forecast in. When the field was
 * observed past the map date, it is a hindcast from that date, as the field one is.
 */
export function pixelForecast(
  map: ForecastMap,
  pixel: MapPixel,
  observedDates: string[],
): Forecast | null {
  const fan = pixelFan(map, pixel)
  if (!fan) return null
  const observedAfter = observedDates.some((d) => d > map.forecast_date)
  return {
    dates: map.dates,
    context_dates: [],
    context: [],
    ...fan,
    baseline: [],
    model: 'crop_season',
    covariates: [],
    forecast_covariates: [],
    crop_calendar: map.crop_calendar,
    crop_label: map.crop_label,
    calendar_median: map.calendar_median,
    memory_seasons: null,
    hindcast_from: observedAfter ? map.forecast_date : null,
    note: map.note,
  }
}

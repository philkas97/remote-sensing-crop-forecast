/**
 * The forecast map: a season forecast for every interior pixel of a field.
 *
 * The server runs the season model on every interior pixel's own curve, so each pixel has
 * its own fan (ADR-0017). Everything here is pure, so the map layer and the chart only
 * draw.
 */

import { ApiError } from './apiError'
import { longDate } from './outlook'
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
 * chart start together — its hindcast date, else the last observation it saw. None
 * after a harvest, when the season is over, and after a cut: the server refuses both
 * maps, and asking would read eight seasons first.
 */
export function mapForecastDate(forecast: Forecast, observedDates: string[]): string | null {
  if (forecast.season_ended || lastCut(forecast)) return null
  return forecast.hindcast_from ?? observedDates[observedDates.length - 1]
}

/** The day of the season's last cut the forecast restarted from, if there was one. */
function lastCut(forecast: Forecast | null): string | null {
  return forecast?.events?.filter((e) => e.reaction === 'restart').at(-1)?.occurred ?? null
}

/** The sources on screen: the field's, and with a map those its forecasts read. */
export function shownAttributions(field: string[], map: ForecastMap | null): string[] {
  return [...new Set([...field, ...(map?.attributions ?? [])])]
}

/** What the panel says while no map was asked for: how to get one, or why there is none. */
export function beforeMapLine(forecast: Forecast | null): string {
  if (forecast?.season_ended)
    return `No forecast map: the harvest on ${longDate(forecast.season_ended)} ended the season.`
  const cut = lastCut(forecast)
  if (cut)
    return (
      `No forecast map after the cut on ${longDate(cut)}: the field forecast starts again from ` +
      'the cut sward, but a forecast of every pixel after a cut has not been tested.'
    )
  return (
    'Forecast the field mean of LAI below; a forecast for every 10 m pixel of the field ' +
    'follows in the background.'
  )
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
 * Each pixel's forecast minus the mean of the pixel forecasts on `dates[index]`, in LAI,
 * in the order of `map.pixels`; null on a pixel without a forecast. The mean of the pixels
 * and not the field forecast, whose level can differ: against that one a whole field
 * could read as behind itself.
 */
export function pixelDepartures(map: ForecastMap, index: number): (number | null)[] {
  return map.pixels.map(({ fan }) => (fan ? fan.median[index] - map.pixel_mean[index] : null))
}

/** Why a pixel is drawn as it is: forecast, new to the field, or in the edge strip. */
export function pixelKind(pixel: MapPixel): 'forecast' | 'too-little-history' | 'edge' {
  if (!pixel.interior) return 'edge'
  return pixel.fan ? 'forecast' : 'too-little-history'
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
  const fan = pixel.fan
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
    // The outlook is the field's: the map forecasts pixels and reads no events in them.
    precomputed_at: null,
    events: null,
    crop_dates: null,
    alert: null,
    season_ended: null,
    scored_from: null,
    note: map.note,
  }
}

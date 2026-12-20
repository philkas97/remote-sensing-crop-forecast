/**
 * The forecast map's panel: its progress while it is computed, then the date slider,
 * the legend and what the map is (ADR-0017).
 *
 * The map is each interior pixel's own forecast minus the mean of the pixel forecasts.
 * It comes after the field forecast and in the background, because a field never read
 * before takes about twenty minutes: eight seasons of Sentinel-2 at 10 m.
 */

import { useEffect, useState } from 'react'

import { beforeMapLine, pixelDepartures, pixelKind, progressLine } from '../lib/forecastMap'
import { EDGE_FILL, NO_DATA_FILL } from '../lib/scales'
import type { Forecast, ForecastMap, MapPixel, MapProgress } from '../lib/types'
import { Legend } from './Legend'

export interface ForecastMapState {
  /** Field and forecast date: one map per pair. */
  key: string
  status: 'loading' | 'ready' | 'failed'
  progress: MapProgress | null
  startedAt: number
  data: ForecastMap | null
  error: string | null
}

interface Props {
  state: ForecastMapState | null
  /** The field forecast on screen: after a harvest there is no map to wait for. */
  fieldForecast: Forecast | null
  shown: boolean
  onShow: (show: boolean) => void
  dateIndex: number
  onDateIndex: (index: number) => void
  extent: number
  selectedPixel: MapPixel | null
}

export function ForecastMapPanel({
  state,
  fieldForecast,
  shown,
  onShow,
  dateIndex,
  onDateIndex,
  extent,
  selectedPixel,
}: Props) {
  return (
    <section
      aria-label="Forecast map"
      style={{
        display: 'flex',
        flexDirection: 'column',
        gap: 8,
        padding: '10px 12px',
        borderRadius: 6,
        background: 'var(--surface-sunken)',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
        <strong style={{ fontSize: 13 }}>Forecast map</strong>
        {state?.status === 'ready' && (
          <div role="group" aria-label="Map shows" style={{ marginLeft: 'auto', display: 'flex', gap: 4 }}>
            <button
              type="button"
              aria-pressed={!shown}
              onClick={() => onShow(false)}
              style={switchStyle(!shown)}
            >
              Observed
            </button>
            <button
              type="button"
              aria-pressed={shown}
              onClick={() => onShow(true)}
              style={switchStyle(shown)}
            >
              Forecast
            </button>
          </div>
        )}
      </div>

      {state === null && (
        <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
          {beforeMapLine(fieldForecast)}
        </span>
      )}

      {state?.status === 'loading' && <Loading state={state} />}

      {state?.status === 'failed' && (
        <span
          role="alert"
          style={{
            fontSize: 12,
            padding: '6px 8px',
            borderRadius: 4,
            background: 'var(--surface-1)',
            borderLeft: '3px solid var(--status-critical)',
          }}
        >
          No forecast map: {state.error}
        </span>
      )}

      {state?.status === 'ready' && state.data && shown && (
        <Ready
          map={state.data}
          dateIndex={dateIndex}
          onDateIndex={onDateIndex}
          extent={extent}
          selectedPixel={selectedPixel}
        />
      )}
    </section>
  )
}

/** The chosen side of the switch is underlined in the series colour, as the panel tabs are. */
function switchStyle(on: boolean): React.CSSProperties {
  return {
    borderBottom: on ? '2px solid var(--series-1)' : '2px solid transparent',
    color: on ? 'var(--text-primary)' : 'var(--text-secondary)',
  }
}

function Loading({ state }: { state: ForecastMapState }) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [])
  const seconds = Math.max(0, Math.round((now - state.startedAt) / 1000))
  const elapsed = seconds < 60 ? `${seconds} s` : `${Math.floor(seconds / 60)} min ${seconds % 60} s`
  const progress = state.progress

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 12 }}>
      <span>
        {progress ? progressLine(progress) : 'Starting…'}{' '}
        <span style={{ color: 'var(--text-muted)' }}>· {elapsed}</span>
      </span>
      <progress
        aria-label="Forecast map progress"
        value={progress && progress.total > 0 ? progress.done : undefined}
        max={progress && progress.total > 0 ? progress.total : undefined}
        style={{ width: '100%' }}
      />
      <span style={{ color: 'var(--text-secondary)' }}>
        A field never read before takes about 20 minutes: eight seasons of Sentinel-2 at 10 m,
        the pixels' history. Once read, a new forecast date takes a minute or two on a large
        field, because every pixel is forecast; the same date again comes at once. The field
        forecast below does not wait for it.
      </span>
    </div>
  )
}

function Ready({
  map,
  dateIndex,
  onDateIndex,
  extent,
  selectedPixel,
}: {
  map: ForecastMap
  dateIndex: number
  onDateIndex: (index: number) => void
  extent: number
  selectedPixel: MapPixel | null
}) {
  const date = map.dates[dateIndex] ?? ''
  const field = {
    median: map.field.median[dateIndex],
    lower: map.field.lower[dateIndex],
    upper: map.field.upper[dateIndex],
  }
  const pixelMean = map.pixel_mean[dateIndex]
  const selectedIndex = selectedPixel
    ? map.pixels.findIndex((p) => p.row === selectedPixel.row && p.col === selectedPixel.col)
    : -1
  const departure = selectedIndex >= 0 ? pixelDepartures(map, dateIndex)[selectedIndex] : null

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8, fontSize: 12 }}>
      <label style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
        <span style={{ color: 'var(--text-secondary)' }}>
          Forecast for <strong style={{ color: 'var(--text-primary)' }}>{date}</strong>, made on{' '}
          {map.forecast_date} · usual {map.crop_label.toLowerCase()} peak {map.usual_peak}
        </span>
        <input
          type="range"
          min={0}
          max={Math.max(0, map.dates.length - 1)}
          value={dateIndex}
          onChange={(e) => onDateIndex(Number(e.target.value))}
          aria-valuetext={date}
        />
      </label>

      <Legend
        mode="deviation"
        metric="lai"
        domain={[0, 1]}
        extent={extent}
        title="Forecast LAI minus mean of the pixel forecasts"
        note="Red falls behind the rest of the field, blue runs ahead."
      />
      <Swatch colour={EDGE_FILL}>
        {map.edge_buffer_m} m edge strip: headland and tracks, not forecast
      </Swatch>
      {map.n_forecast < map.n_interior && (
        <Swatch colour={NO_DATA_FILL}>
          {map.n_interior - map.n_forecast} pixels with too little history: not forecast
        </Swatch>
      )}

      <span style={{ fontVariantNumeric: 'tabular-nums' }}>
        Field forecast on {date}: LAI {field.median.toFixed(2)} ({field.lower.toFixed(2)}–
        {field.upper.toFixed(2)}) · mean of the pixel forecasts: {pixelMean.toFixed(2)}
      </span>
      {selectedPixel && (
        <span style={{ fontVariantNumeric: 'tabular-nums' }}>
          Pixel {selectedPixel.row}·{selectedPixel.col}:{' '}
          {selectedPixel.fan && departure !== null
            ? `LAI ${selectedPixel.fan.median[dateIndex].toFixed(2)} (${
                departure > 0 ? '+' : ''
              }${departure.toFixed(2)} against the mean of the pixels)`
            : pixelKind(selectedPixel) === 'too-little-history'
              ? 'too few clear readings of its own in earlier seasons, so no forecast.'
              : 'not forecast.'}
        </span>
      )}
      <span style={{ color: 'var(--text-secondary)' }}>
        {map.note} Click a pixel for its forecast in the chart.
      </span>
      <span style={{ color: 'var(--text-muted)' }}>
        {map.n_forecast} pixels forecast, {map.n_edge} at the edge · 10 m · {map.scene_count}{' '}
        scenes, seasons {map.seasons_read[0]}–{map.seasons_read[map.seasons_read.length - 1]}
      </span>
    </div>
  )
}

/** One line of the legend for pixels that carry no value. */
function Swatch({ colour, children }: { colour: string; children: React.ReactNode }) {
  return (
    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: 'var(--text-muted)' }}>
      <span
        aria-hidden="true"
        style={{ width: 12, height: 12, borderRadius: 2, background: colour, opacity: 0.8 }}
      />
      {children}
    </span>
  )
}

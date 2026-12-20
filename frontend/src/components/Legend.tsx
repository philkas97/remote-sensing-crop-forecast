/** Scale legend. A continuous colour encoding is unreadable without one. */

import { legendStops, metricInfo, precisionFor } from '../lib/scales'
import type { ColourMode } from '../lib/types'

interface Props {
  mode: ColourMode
  metric: string
  domain: [number, number]
  extent: number
  /** Overrides the scale's title, e.g. for the forecast map. */
  title?: string
  /** Overrides the line under a deviation ramp. */
  note?: string
}

export function Legend({ mode, metric, domain, extent, title, note }: Props) {
  const info = metricInfo(metric)
  const stops = legendStops(mode, domain, extent)
  // A deviation ramp can span a few hundredths late in the season; one decimal
  // collapses every step to "0.0" and the legend stops meaning anything.
  const digits = precisionFor(mode === 'absolute' ? domain[1] - domain[0] : 2 * extent)

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
      <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
        {title ??
          (mode === 'absolute'
            ? `${info.label}${info.unit ? ` (${info.unit})` : ''}`
            : `${info.label} minus field mean`)}
      </span>
      <div style={{ display: 'flex', gap: 2 }}>
        {stops.map((stop, i) => (
          <div key={i} style={{ flex: 1, textAlign: 'center' }}>
            <div
              style={{
                height: 12,
                background: stop.colour,
                borderRadius: i === 0 ? '2px 0 0 2px' : i === stops.length - 1 ? '0 2px 2px 0' : 0,
              }}
            />
            <span
              style={{
                fontSize: 10,
                color: 'var(--text-muted)',
                fontVariantNumeric: 'tabular-nums',
              }}
            >
              {mode === 'deviation' && stop.value > 0 ? '+' : ''}
              {stop.value.toFixed(digits)}
            </span>
          </div>
        ))}
      </div>
      {mode === 'deviation' && (
        <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
          {note ?? 'Red is below the field average — the pattern the seasonal signal hides.'}
        </span>
      )}
    </div>
  )
}

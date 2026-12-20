/**
 * Growth curve: every cell faintly, the field mean, the selected cell, and the
 * forecast with its uncertainty band.
 *
 * Written as plain SVG rather than pulled from a charting library, because the mark
 * specification here is exact — 2 px strokes, 8 px markers with a 2 px surface ring,
 * hairline recessive grid, a crosshair that snaps to observation dates — and fighting
 * a library's defaults to reach it costs more than drawing it.
 *
 * The faint per-cell lines are context, not identity, so they wear a muted ink rather
 * than a categorical hue. Their job is to show how much the field disagrees with
 * itself; picking any one of them out is the selected-cell series' job.
 *
 * With a season forecast the field outlook joins the curve: the events read in the
 * series as marked rules (a flag in the warning colour), the crop dates as range bars
 * along the top, and the departure alert as a tint from the scene it began on.
 */

import { useMemo, useState } from 'react'

import type { Cell, Forecast, Grid, OutlookEvent } from '../lib/types'
import { metricInfo } from '../lib/scales'
import { CROP_DATE_LABELS, EVENT_LABELS, EVENT_MARKS, indexOfDate, longDate } from '../lib/outlook'

const PADDING = { top: 16, right: 92, bottom: 34, left: 52 }

/** Beyond this the faint per-cell lines stop adding information and start costing. */
const MAX_SPAGHETTI_LINES = 250

interface Props {
  grid: Grid
  metric: string
  selectedCell: Cell | null
  forecast: Forecast | null
  /** Set when `forecast` is one pixel's fan from the forecast map, drawn in its own colour. */
  pixel?: { row: number; col: number } | null
  dateIndex: number
  onPickDate: (index: number) => void
  height?: number
}

export function TimeSeriesChart({
  grid,
  metric,
  selectedCell,
  forecast,
  pixel = null,
  dateIndex,
  onPickDate,
  height = 300,
}: Props) {
  const [width, setWidth] = useState(760)
  const [hover, setHover] = useState<number | null>(null)
  const info = metricInfo(metric)

  const model = useMemo(
    () => buildModel(grid, metric, selectedCell, forecast, width, height, pixel === null),
    [grid, metric, selectedCell, forecast, width, height, pixel],
  )

  if (!model) {
    return (
      <p style={{ color: 'var(--text-secondary)', margin: 0 }}>
        No observations for {info.label} in this period.
      </p>
    )
  }

  const { x, y, dates, cellPaths, meanPath, cellPath, band, medianPath, calendarPath, yTicks, xTicks } =
    model
  // The map's date indexes the full grid; past a hindcast's cut that index would
  // land on a forecast step, so the crosshair waits for a hover instead.
  const active = hover ?? (dateIndex < model.base ? dateIndex : -1)
  const forecastColour = pixel ? 'var(--series-2)' : 'var(--series-1)'

  return (
    <figure
      style={{ margin: 0 }}
      ref={(node) => {
        if (node) setWidth(node.clientWidth)
      }}
    >
      <svg
        width="100%"
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${info.label} over time for the selected field`}
        style={{ display: 'block', touchAction: 'pan-y' }}
        onMouseLeave={() => setHover(null)}
        onMouseMove={(event) => {
          const rect = event.currentTarget.getBoundingClientRect()
          const px = ((event.clientX - rect.left) / rect.width) * width
          setHover(nearestIndex(dates.length, x, px))
        }}
        onClick={() => hover !== null && hover < model.base && onPickDate(hover)}
      >
        {/* Recessive hairline grid: solid, one shade off the surface. */}
        {yTicks.map((tick) => (
          <g key={`y-${tick}`}>
            <line
              x1={PADDING.left}
              x2={width - PADDING.right}
              y1={y(tick)}
              y2={y(tick)}
              stroke="var(--gridline)"
              strokeWidth={1}
            />
            <text
              x={PADDING.left - 8}
              y={y(tick) + 4}
              textAnchor="end"
              fontSize={11}
              fill="var(--text-muted)"
              style={{ fontVariantNumeric: 'tabular-nums' }}
            >
              {formatTick(tick)}
            </text>
          </g>
        ))}

        {xTicks.map(({ index, label }) => (
          <text
            key={`x-${index}`}
            x={x(index)}
            y={height - PADDING.bottom + 18}
            textAnchor="middle"
            fontSize={11}
            fill="var(--text-muted)"
          >
            {label}
          </text>
        ))}

        {/* Where the forecast begins — the one place a dashed rule carries meaning. */}
        {forecast && forecast.dates.length > 0 && (
          <line
            x1={x(model.base - 1)}
            x2={x(model.base - 1)}
            y1={PADDING.top}
            y2={height - PADDING.bottom}
            stroke="var(--axis)"
            strokeWidth={1}
            strokeDasharray="3 3"
          />
        )}

        {/* The departure alert: from the first scene below the band to the last one. */}
        {model.alertSpan && (
          <rect
            x={model.alertSpan.x0}
            width={Math.max(2, model.alertSpan.x1 - model.alertSpan.x0)}
            y={PADDING.top}
            height={height - PADDING.top - PADDING.bottom}
            fill="var(--text-muted)"
            fillOpacity={0.12}
          >
            <title>Hint: below its forecast since {longDate(model.alertSpan.since)}</title>
          </rect>
        )}

        {/* Events on the curve: where they occurred, marked by type. */}
        {model.eventMarks.map((mark) => (
          <g key={mark.key}>
            <title>{mark.title}</title>
            <line
              x1={mark.x}
              x2={mark.x}
              y1={PADDING.top + 10}
              y2={height - PADDING.bottom}
              stroke={mark.colour}
              strokeWidth={1.5}
              strokeDasharray="2 3"
            />
            <circle cx={mark.x} cy={PADDING.top + 4} r={7} fill={mark.colour} />
            <text
              x={mark.x}
              y={PADDING.top + 8}
              textAnchor="middle"
              fontSize={10}
              fontWeight={700}
              fill="var(--surface-1)"
            >
              {mark.mark}
            </text>
          </g>
        ))}

        {/* Crop dates: the expected date and its 10–90 % range, along the top. */}
        {model.cropDateMarks.map((mark, row) => {
          const cy = PADDING.top + 20 + row * 12
          return (
            <g key={mark.key}>
              <title>{mark.title}</title>
              <line
                x1={mark.x0}
                x2={mark.x1}
                y1={cy}
                y2={cy}
                stroke="var(--text-secondary)"
                strokeWidth={2}
                strokeLinecap="round"
                strokeOpacity={0.6}
              />
              <rect
                x={mark.x - 3.5}
                y={cy - 3.5}
                width={7}
                height={7}
                transform={`rotate(45 ${mark.x} ${cy})`}
                fill="var(--text-primary)"
              />
              <text x={mark.x1 + 5} y={cy + 4} fontSize={10} fill="var(--text-secondary)">
                {mark.label}
              </text>
            </g>
          )
        })}

        {/* Every cell, faint. Context for how much the field disagrees with itself. */}
        {cellPaths.map((path, i) => (
          <path
            key={i}
            d={path}
            fill="none"
            stroke="var(--text-muted)"
            strokeWidth={1}
            strokeOpacity={0.18}
          />
        ))}

        {band && <path d={band} fill={forecastColour} fillOpacity={0.16} stroke="none" />}
        {/* What the crop usually does on these dates: the reference the forecast
            departs from, drawn quietly so it never reads as a second prediction. */}
        {calendarPath && (
          <path
            d={calendarPath}
            fill="none"
            stroke="var(--text-muted)"
            strokeWidth={1.5}
            strokeDasharray="1 4"
            strokeLinecap="round"
          />
        )}
        {medianPath && (
          <path
            d={medianPath}
            fill="none"
            stroke={forecastColour}
            strokeWidth={2}
            strokeDasharray="5 4"
            strokeLinecap="round"
          />
        )}

        {/* After a hindcast's date: what happened, which the forecast never saw. */}
        {model.after.map(({ cx, cy }, i) => (
          <path
            key={`after-${i}`}
            d={`M${cx - 3.5},${cy - 3.5}L${cx + 3.5},${cy + 3.5}M${cx - 3.5},${cy + 3.5}L${cx + 3.5},${cy - 3.5}`}
            stroke="var(--text-primary)"
            strokeWidth={1.5}
            strokeLinecap="round"
          />
        ))}

        <path
          d={meanPath}
          fill="none"
          stroke="var(--series-1)"
          strokeWidth={2}
          strokeLinejoin="round"
          strokeLinecap="round"
        />
        {cellPath && (
          <path
            d={cellPath}
            fill="none"
            stroke="var(--series-2)"
            strokeWidth={2}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}

        {/* Crosshair snapped to the nearest observation date. */}
        {active >= 0 && active < dates.length && (
          <line
            x1={x(active)}
            x2={x(active)}
            y1={PADDING.top}
            y2={height - PADDING.bottom}
            stroke="var(--text-secondary)"
            strokeWidth={1}
            strokeOpacity={0.5}
          />
        )}

        {/* Markers carry a surface ring so they stay legible over the lines. */}
        {active >= 0 &&
          model.markers(active).map((marker) => (
            <circle
              key={marker.key}
              cx={marker.cx}
              cy={marker.cy}
              r={4}
              fill={marker.colour}
              stroke="var(--surface-1)"
              strokeWidth={2}
            />
          ))}

        <line
          x1={PADDING.left}
          x2={width - PADDING.right}
          y1={height - PADDING.bottom}
          y2={height - PADDING.bottom}
          stroke="var(--axis)"
          strokeWidth={1}
        />

        {/* Direct labels at the line ends — selective, never a value on every point.
            Nudged apart when the two lines end close together, which they usually do
            once the canopy has senesced and every cell converges on bare soil. */}
        {labelPositions(model.meanEndY, model.cellEndY, cellPath !== null).map((label) => (
          <text
            key={label.key}
            x={width - PADDING.right + 8}
            y={label.y + 4}
            fontSize={11}
            fill="var(--text-secondary)"
          >
            {label.key === 'mean'
              ? 'Field mean'
              : `Cell ${selectedCell?.row}·${selectedCell?.col}`}
          </text>
        ))}
      </svg>

      <figcaption
        style={{
          display: 'flex',
          gap: 16,
          flexWrap: 'wrap',
          alignItems: 'center',
          marginTop: 8,
          fontSize: 12,
          color: 'var(--text-secondary)',
        }}
      >
        <LegendKey colour="var(--series-1)" label={`${info.label} field mean`} />
        {selectedCell && (
          <LegendKey
            colour="var(--series-2)"
            label={`Cell ${selectedCell.row}·${selectedCell.col}`}
          />
        )}
        {forecast && (
          <LegendKey
            colour={forecastColour}
            label={pixel ? `Pixel ${pixel.row}·${pixel.col} forecast, 10–90%` : 'Forecast, 10–90%'}
            dashed
          />
        )}
        {model.after.length > 0 && (
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <svg width={10} height={10} aria-hidden="true">
              <path
                d="M1.5,1.5L8.5,8.5M1.5,8.5L8.5,1.5"
                stroke="var(--text-primary)"
                strokeWidth={1.5}
                strokeLinecap="round"
              />
            </svg>
            {selectedCell ? `Cell ${selectedCell.row}·${selectedCell.col}` : 'Field mean'}{' '}
            observed after {forecast?.hindcast_from}
          </span>
        )}
        {model.eventMarks.length > 0 && (
          <span>
            Events: {[...new Set(model.eventMarks.map((m) => `${m.mark} ${EVENT_LABELS[m.type].toLowerCase()}`))].join(', ')}
          </span>
        )}
        {model.cropDateMarks.length > 0 && <span>◆ crop date, bar: 10–90 % range</span>}
        {model.alertSpan && (
          <span>
            Shaded (a hint): below its band since {longDate(model.alertSpan.since)}
          </span>
        )}
        {calendarPath && (
          <LegendKey
            colour="var(--text-muted)"
            label={`Usual ${forecast?.crop_label?.toLowerCase() ?? 'crop'} curve`}
            dashed
          />
        )}
        <LegendKey
          colour="var(--text-muted)"
          label={
            model.sampledFraction < 1
              ? `${cellPaths.length} of ${model.cellCount} cells`
              : 'Individual cells'
          }
          faint
        />
        <span style={{ marginLeft: 'auto', fontVariantNumeric: 'tabular-nums' }}>
          {readout(model, active, info.unit)}
        </span>
      </figcaption>
    </figure>
  )
}

/**
 * Keep the two end labels from overprinting.
 *
 * Late in a season every cell converges on bare soil, so the field mean and the
 * selected cell end within a pixel of each other and their labels turn to mush.
 */
function labelPositions(
  meanY: number,
  cellY: number | null,
  hasCell: boolean,
): { key: 'mean' | 'cell'; y: number }[] {
  if (!hasCell || cellY === null) return [{ key: 'mean', y: meanY }]

  const minimumGap = 13
  if (Math.abs(meanY - cellY) >= minimumGap) {
    return [
      { key: 'mean', y: meanY },
      { key: 'cell', y: cellY },
    ]
  }
  const midpoint = (meanY + cellY) / 2
  const meanFirst = meanY <= cellY
  return [
    { key: 'mean', y: midpoint + (meanFirst ? -minimumGap / 2 : minimumGap / 2) },
    { key: 'cell', y: midpoint + (meanFirst ? minimumGap / 2 : -minimumGap / 2) },
  ]
}

function LegendKey({
  colour,
  label,
  dashed,
  faint,
}: {
  colour: string
  label: string
  dashed?: boolean
  faint?: boolean
}) {
  return (
    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
      <svg width={18} height={8} aria-hidden="true">
        <line
          x1={0}
          x2={18}
          y1={4}
          y2={4}
          stroke={colour}
          strokeWidth={2}
          strokeDasharray={dashed ? '4 3' : undefined}
          strokeOpacity={faint ? 0.35 : 1}
        />
      </svg>
      {label}
    </span>
  )
}

interface Model {
  x: (index: number) => number
  y: (value: number) => number
  dates: string[]
  cellPaths: string[]
  meanPath: string
  cellPath: string | null
  band: string | null
  medianPath: string | null
  calendarPath: string | null
  yTicks: number[]
  xTicks: { index: number; label: string }[]
  meanEndY: number
  cellEndY: number | null
  values: {
    mean: (number | null)[]
    cell: (number | null)[] | null
    forecast: (number | null)[]
  }
  sampledFraction: number
  cellCount: number
  /** Index of the first forecast step: the grid dates before it are drawn as lines. */
  base: number
  /** Observations after a hindcast's forecast date, placed on the forecast dates. */
  after: { cx: number; cy: number }[]
  markers: (index: number) => { key: string; cx: number; cy: number; colour: string }[]
  eventMarks: {
    key: string
    x: number
    type: OutlookEvent['type']
    mark: string
    colour: string
    title: string
  }[]
  cropDateMarks: { key: string; x: number; x0: number; x1: number; label: string; title: string }[]
  alertSpan: { x0: number; x1: number; since: string } | null
}

function buildModel(
  grid: Grid,
  metric: string,
  selectedCell: Cell | null,
  forecast: Forecast | null,
  width: number,
  height: number,
  /** Join the forecast to the last observation; off for a map pixel, whose own
   * observed curve is not drawn: joining it to the field mean would be a false step. */
  anchored = true,
): Model | null {
  const fullMean = grid.field_mean[metric] ?? []
  if (fullMean.every((v) => v === null)) return null

  // A hindcast starts inside the range: the forecast was made on a past date with the
  // observations up to it. The x axis is by index, so the observations after that
  // date are cut from the lines and drawn as crosses on the forecast's dates instead,
  // where they read as "what happened".
  const hindcastFrom = forecast?.hindcast_from ?? null
  const base = hindcastFrom
    ? grid.dates.filter((d) => d <= hindcastFrom).length
    : grid.dates.length
  const forecastDates = forecast?.dates ?? []
  const dates = [...grid.dates.slice(0, base), ...forecastDates]
  const meanSeries = fullMean.slice(0, base)

  const fullCell = selectedCell
    ? (grid.cells.find((c) => c.row === selectedCell.row && c.col === selectedCell.col)
        ?.metrics[metric] ?? null)
    : null
  const cellSeries = fullCell ? fullCell.slice(0, base) : null

  // The forecast is of the selected cell when there is one (App clears it whenever
  // the selection changes), so its anchor and its "what happened" are that cell's.
  const forecastSource = fullCell ?? fullMean
  const after: { index: number; value: number }[] = []
  if (hindcastFrom && forecastDates.length > 0) {
    const forecastTimes = forecastDates.map((d) => Date.parse(d))
    for (let i = base; i < grid.dates.length; i += 1) {
      const value = forecastSource[i]
      if (value === null || value === undefined || !Number.isFinite(value)) continue
      const time = Date.parse(grid.dates[i])
      if (time > forecastTimes[forecastTimes.length - 1] + 3 * 86_400_000) break
      let nearest = 0
      for (let j = 1; j < forecastTimes.length; j += 1) {
        if (Math.abs(forecastTimes[j] - time) < Math.abs(forecastTimes[nearest] - time)) nearest = j
      }
      after.push({ index: base + nearest, value })
    }
  }

  // Accumulate the extent in a loop rather than spreading into Math.min/max. At 10 m
  // a field is thousands of cells times dozens of dates, and spreading a six-figure
  // array into a function call overflows the stack — which is how this first showed
  // up: a blank panel and "Maximum call stack size exceeded".
  let rawMin = Infinity
  let rawMax = -Infinity
  let seen = 0
  const observe = (value: number | null | undefined) => {
    if (value === null || value === undefined || !Number.isFinite(value)) return
    if (value < rawMin) rawMin = value
    if (value > rawMax) rawMax = value
    seen += 1
  }

  for (const value of meanSeries) observe(value)
  for (const cell of grid.cells) for (const value of cell.metrics[metric] ?? []) observe(value)
  if (forecast) {
    for (const value of forecast.lower) observe(value)
    for (const value of forecast.upper) observe(value)
    for (const value of forecast.calendar_median ?? []) observe(value)
  }
  if (seen === 0) return null
  const pad = (rawMax - rawMin) * 0.08 || 0.1
  const min = rawMin - pad
  const max = rawMax + pad

  const innerW = width - PADDING.left - PADDING.right
  const innerH = height - PADDING.top - PADDING.bottom
  const x = (i: number) => PADDING.left + (dates.length <= 1 ? 0 : (i / (dates.length - 1)) * innerW)
  const y = (v: number) => PADDING.top + innerH - ((v - min) / (max - min)) * innerH

  const line = (series: (number | null)[], offset = 0) => {
    let path = ''
    let pen = false
    series.forEach((value, i) => {
      if (value === null || !Number.isFinite(value)) {
        // Break the line across a gap rather than bridging it. A bridged gap looks
        // like a measurement that never happened.
        pen = false
        return
      }
      path += `${pen ? 'L' : 'M'}${x(i + offset).toFixed(1)},${y(value).toFixed(1)}`
      pen = true
    })
    return path
  }

  // Draw a sample of the cells, not all of them. At 10 m a field has thousands, and
  // past a couple of hundred overlapping faint lines the band stops getting darker —
  // the reader learns nothing more while the browser draws four thousand paths. The
  // sample is evenly spaced across the grid, so it stays representative.
  const stride = Math.max(1, Math.ceil(grid.cells.length / MAX_SPAGHETTI_LINES))
  const sampled = grid.cells.filter((_, index) => index % stride === 0)
  const cellPaths = sampled
    .map((cell) => line((cell.metrics[metric] ?? []).slice(0, base)))
    .filter((p) => p.length > 0)
  const sampledFraction = grid.cells.length > 0 ? sampled.length / grid.cells.length : 1

  let band: string | null = null
  let medianPath: string | null = null
  let calendarPath: string | null = null
  if (forecast && forecast.dates.length > 0) {
    const lastMean = anchored ? lastFinite(cellSeries ?? meanSeries) : null
    const upper = forecast.upper.map((v, i) => `${x(base + i)},${y(v)}`)
    const lower = forecast.lower.map((v, i) => `${x(base + i)},${y(v)}`).reverse()
    band = `M${upper.join('L')}L${lower.join('L')}Z`
    // Anchor the median to the last observation so the forecast reads as a
    // continuation rather than a detached fragment.
    const anchor = lastMean === null ? '' : `M${x(base - 1)},${y(lastMean)}L`
    medianPath = `${anchor}${forecast.median.map((v, i) => `${x(base + i)},${y(v)}`).join('L')}`
    if (!anchor) medianPath = `M${medianPath}`
    if (forecast.calendar_median) calendarPath = line(forecast.calendar_median, base) || null
  }

  // The outlook on the same index axis. Its dates are on the server's 5-day grid,
  // the axis on scene dates, so each lands between its two neighbouring ticks.
  const at = (iso: string) => {
    const index = indexOfDate(dates, iso)
    return index === null ? null : x(index)
  }
  const atClamped = (iso: string) =>
    at(iso) ?? (Date.parse(iso) < Date.parse(dates[0]) ? x(0) : x(dates.length - 1))
  const eventMarks = (forecast?.events ?? []).flatMap((event) => {
    const ex = at(event.occurred)
    if (ex === null) return []
    return [
      {
        key: `${event.type}-${event.occurred}`,
        x: ex,
        type: event.type,
        mark: EVENT_MARKS[event.type],
        colour: event.reaction === 'flag' ? 'var(--status-warning)' : 'var(--text-secondary)',
        title: `${EVENT_LABELS[event.type]} on ${longDate(event.occurred)}, seen ${longDate(event.detected)}`,
      },
    ]
  })
  const cropDateMarks = (forecast?.crop_dates ?? []).flatMap((cropDate) => {
    const cx = at(cropDate.expected)
    if (cx === null) return []
    const label = CROP_DATE_LABELS[cropDate.name]
    return [
      {
        key: cropDate.name,
        x: cx,
        x0: atClamped(cropDate.earliest),
        x1: atClamped(cropDate.latest),
        label,
        title: `${label} ${longDate(cropDate.expected)} (${longDate(cropDate.earliest)} – ${longDate(cropDate.latest)})`,
      },
    ]
  })
  const alert = forecast?.alert
  const alertStart = alert?.active && alert.since ? at(alert.since) : null
  const alertSpan =
    alert?.since && alertStart !== null
      ? { x0: alertStart, x1: x(base - 1), since: alert.since }
      : null

  const yTicks = niceTicks(min, max, 4)
  const step = Math.max(1, Math.ceil(dates.length / 6))
  const xTicks = dates
    .map((d, index) => ({ index, label: shortDate(d) }))
    .filter((_, index) => index % step === 0)

  const meanEnd = lastFinite(meanSeries)
  const cellEnd = cellSeries ? lastFinite(cellSeries) : null

  const forecastPadded: (number | null)[] = [
    ...meanSeries.map(() => null),
    ...(forecast?.median ?? []),
  ]

  return {
    x,
    y,
    dates,
    cellPaths,
    meanPath: line(meanSeries),
    cellPath: cellSeries ? line(cellSeries) : null,
    band,
    medianPath,
    calendarPath,
    yTicks,
    xTicks,
    meanEndY: meanEnd === null ? PADDING.top : y(meanEnd),
    cellEndY: cellEnd === null ? null : y(cellEnd),
    values: { mean: meanSeries, cell: cellSeries, forecast: forecastPadded },
    sampledFraction,
    cellCount: grid.cells.length,
    base,
    after: after.map(({ index, value }) => ({ cx: x(index), cy: y(value) })),
    eventMarks,
    cropDateMarks,
    alertSpan,
    markers: (index: number) => {
      const out: { key: string; cx: number; cy: number; colour: string }[] = []
      const mean = meanSeries[index]
      if (mean !== undefined && mean !== null) {
        out.push({ key: 'mean', cx: x(index), cy: y(mean), colour: 'var(--series-1)' })
      }
      const cell = cellSeries?.[index]
      if (cell !== undefined && cell !== null) {
        out.push({ key: 'cell', cx: x(index), cy: y(cell), colour: 'var(--series-2)' })
      }
      const predicted = forecastPadded[index]
      if (predicted !== undefined && predicted !== null) {
        out.push({ key: 'forecast', cx: x(index), cy: y(predicted), colour: 'var(--series-1)' })
      }
      return out
    },
  }
}

function readout(model: Model, index: number, unit: string): string {
  if (index < 0 || index >= model.dates.length) return ''
  const parts = [model.dates[index]]
  const mean = model.values.mean[index]
  if (mean !== undefined && mean !== null) parts.push(`mean ${mean.toFixed(2)}${unit ? ' ' + unit : ''}`)
  const cell = model.values.cell?.[index]
  if (cell !== undefined && cell !== null) parts.push(`cell ${cell.toFixed(2)}`)
  const predicted = model.values.forecast[index]
  if (predicted !== undefined && predicted !== null) parts.push(`forecast ${predicted.toFixed(2)}`)
  return parts.join(' · ')
}

function lastFinite(series: (number | null)[]): number | null {
  for (let i = series.length - 1; i >= 0; i -= 1) {
    const value = series[i]
    if (value !== null && Number.isFinite(value)) return value
  }
  return null
}

function nearestIndex(count: number, x: (i: number) => number, px: number): number {
  let best = 0
  let bestDistance = Infinity
  for (let i = 0; i < count; i += 1) {
    const distance = Math.abs(x(i) - px)
    if (distance < bestDistance) {
      bestDistance = distance
      best = i
    }
  }
  return best
}

function niceTicks(min: number, max: number, count: number): number[] {
  const raw = (max - min) / count
  const magnitude = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => s >= raw) ?? magnitude * 10
  const ticks: number[] = []
  for (let t = Math.ceil(min / step) * step; t <= max; t += step) ticks.push(t)
  return ticks
}

function formatTick(value: number): string {
  return Math.abs(value) >= 10 ? value.toFixed(0) : value.toFixed(1)
}

function shortDate(iso: string): string {
  const [, month, day] = iso.split('-')
  return `${day}.${month}.`
}

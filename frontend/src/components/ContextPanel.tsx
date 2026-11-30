/**
 * Weather, soil and crop rotation for the field's location.
 *
 * Three charts sharing one x axis rather than one chart with several y scales. A
 * dual-axis plot would let the reader see a correlation between temperature and
 * rainfall that is an artefact of how the two scales happen to be aligned; stacked
 * small multiples make the comparison honest, because each panel keeps its own units
 * and only the time axis is shared.
 *
 * The cumulative growing-degree-day curve is here because phenology follows
 * accumulated warmth, not elapsed days — it is the axis the crop actually lives on.
 */

import { useMemo, useState } from 'react'

import type { Context } from '../lib/types'

const PADDING = { top: 8, right: 12, bottom: 18, left: 44 }
const PANEL_HEIGHT = 92

interface Props {
  context: Context
  /** Highlighted date, kept in step with the map and the growth curve. */
  markerDate: string | null
}

export function ContextPanel({ context, markerDate }: Props) {
  const [hover, setHover] = useState<number | null>(null)
  const geosphere = context.weather.find((w) => w.source === 'geosphere')
  const openMeteo = context.weather.find((w) => w.source === 'open_meteo')

  if (!geosphere) {
    return (
      <p style={{ color: 'var(--text-secondary)', margin: 0 }}>
        No weather available for this location.
        {Object.entries(context.errors).map(([source, message]) => (
          <span key={source} style={{ display: 'block', fontSize: 12 }}>
            {source}: {message}
          </span>
        ))}
      </p>
    )
  }

  const dates = geosphere.dates
  const markerIndex = markerDate ? dates.indexOf(markerDate) : -1
  const active = hover ?? (markerIndex >= 0 ? markerIndex : null)

  return (
    <section
      style={{ display: 'flex', flexDirection: 'column', gap: 10 }}
      onMouseLeave={() => setHover(null)}
    >
      <Panel
        title="Air temperature"
        unit="°C"
        dates={dates}
        active={active}
        onHover={setHover}
        band={{ lower: geosphere.variables.TN ?? [], upper: geosphere.variables.TX ?? [] }}
        line={geosphere.variables.TM ?? []}
        readoutLabel={(i) => {
          const lo = geosphere.variables.TN?.[i]
          const hi = geosphere.variables.TX?.[i]
          return lo != null && hi != null ? `${lo.toFixed(1)} to ${hi.toFixed(1)} °C` : '—'
        }}
      />

      <Panel
        title="Precipitation"
        unit="mm/day"
        dates={dates}
        active={active}
        onHover={setHover}
        bars={geosphere.variables.RR ?? []}
        readoutLabel={(i) => {
          const value = geosphere.variables.RR?.[i]
          return value != null ? `${value.toFixed(1)} mm` : '—'
        }}
      />

      {context.derived.gdd_cumulative && (
        <Panel
          title="Cumulative growing degree days"
          unit="°C·d, base 5"
          dates={dates}
          active={active}
          onHover={setHover}
          line={context.derived.gdd_cumulative}
          zeroBased
          readoutLabel={(i) => {
            const value = context.derived.gdd_cumulative?.[i]
            return value != null ? `${value.toFixed(0)} °C·d` : '—'
          }}
        />
      )}

      {openMeteo?.variables.soil_moisture_0_to_7cm_mean && (
        <Panel
          title="Topsoil moisture, 0–7 cm"
          unit="m³/m³"
          dates={dates}
          active={active}
          onHover={setHover}
          line={openMeteo.variables.soil_moisture_0_to_7cm_mean}
          readoutLabel={(i) => {
            const value = openMeteo.variables.soil_moisture_0_to_7cm_mean?.[i]
            return value != null ? value.toFixed(3) : '—'
          }}
        />
      )}

      <SoilSummary context={context} />
      <CropRotation context={context} />
    </section>
  )
}

interface PanelProps {
  title: string
  unit: string
  dates: string[]
  active: number | null
  onHover: (index: number | null) => void
  line?: (number | null)[]
  bars?: (number | null)[]
  band?: { lower: (number | null)[]; upper: (number | null)[] }
  zeroBased?: boolean
  readoutLabel: (index: number) => string
}

function Panel({
  title,
  unit,
  dates,
  active,
  onHover,
  line,
  bars,
  band,
  zeroBased,
  readoutLabel,
}: PanelProps) {
  const [width, setWidth] = useState(460)

  const model = useMemo(() => {
    const finite: number[] = []
    for (const series of [line, bars, band?.lower, band?.upper]) {
      for (const value of series ?? []) if (value !== null && Number.isFinite(value)) finite.push(value)
    }
    if (finite.length === 0) return null

    const rawMin = zeroBased || bars ? Math.min(0, ...finite) : Math.min(...finite)
    const rawMax = Math.max(...finite)
    const pad = (rawMax - rawMin) * 0.06 || 1
    const min = rawMin - (bars || zeroBased ? 0 : pad)
    const max = rawMax + pad

    const innerW = width - PADDING.left - PADDING.right
    const innerH = PANEL_HEIGHT - PADDING.top - PADDING.bottom
    const x = (i: number) =>
      PADDING.left + (dates.length <= 1 ? 0 : (i / (dates.length - 1)) * innerW)
    const y = (v: number) => PADDING.top + innerH - ((v - min) / (max - min)) * innerH
    return { x, y, min, max, innerW }
  }, [line, bars, band, dates.length, width, zeroBased])

  if (!model) return null
  const { x, y, min, max, innerW } = model

  const path = (series: (number | null)[]) => {
    let d = ''
    let pen = false
    series.forEach((value, i) => {
      if (value === null || !Number.isFinite(value)) {
        pen = false
        return
      }
      d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)},${y(value).toFixed(1)}`
      pen = true
    })
    return d
  }

  const barWidth = Math.max(0.7, innerW / Math.max(1, dates.length) - 0.4)

  return (
    <figure style={{ margin: 0 }} ref={(node) => { if (node) setWidth(node.clientWidth) }}>
      <figcaption
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          fontSize: 11,
          color: 'var(--text-secondary)',
          marginBottom: 2,
        }}
      >
        <span>
          {title} <span style={{ color: 'var(--text-muted)' }}>({unit})</span>
        </span>
        <span style={{ fontVariantNumeric: 'tabular-nums' }}>
          {active !== null ? `${dates[active]} · ${readoutLabel(active)}` : ''}
        </span>
      </figcaption>

      <svg
        width="100%"
        height={PANEL_HEIGHT}
        viewBox={`0 0 ${width} ${PANEL_HEIGHT}`}
        role="img"
        aria-label={`${title} in ${unit} over the season`}
        style={{ display: 'block' }}
        onMouseMove={(event) => {
          const rect = event.currentTarget.getBoundingClientRect()
          const px = ((event.clientX - rect.left) / rect.width) * width
          const index = Math.round(((px - PADDING.left) / innerW) * (dates.length - 1))
          onHover(Math.min(dates.length - 1, Math.max(0, index)))
        }}
      >
        {[min, max].map((tick) => (
          <g key={tick}>
            <line
              x1={PADDING.left}
              x2={width - PADDING.right}
              y1={y(tick)}
              y2={y(tick)}
              stroke="var(--gridline)"
              strokeWidth={1}
            />
            <text
              x={PADDING.left - 6}
              y={y(tick) + 3}
              textAnchor="end"
              fontSize={9}
              fill="var(--text-muted)"
              style={{ fontVariantNumeric: 'tabular-nums' }}
            >
              {Math.abs(tick) >= 100 ? tick.toFixed(0) : tick.toFixed(1)}
            </text>
          </g>
        ))}

        {band && (
          <path
            d={`${path(band.upper)}L${band.lower
              .map((v, i) => (v === null ? '' : `${x(i).toFixed(1)},${y(v).toFixed(1)}`))
              .filter(Boolean)
              .reverse()
              .join('L')}Z`}
            fill="var(--series-1)"
            fillOpacity={0.18}
            stroke="none"
          />
        )}

        {bars?.map((value, i) =>
          value === null || value <= 0 ? null : (
            <rect
              key={i}
              x={x(i) - barWidth / 2}
              y={y(value)}
              width={barWidth}
              height={Math.max(0.5, y(min) - y(value))}
              fill="var(--series-1)"
              fillOpacity={0.85}
            />
          ),
        )}

        {line && <path d={path(line)} fill="none" stroke="var(--series-1)" strokeWidth={1.5} />}

        {active !== null && (
          <line
            x1={x(active)}
            x2={x(active)}
            y1={PADDING.top}
            y2={PANEL_HEIGHT - PADDING.bottom}
            stroke="var(--text-secondary)"
            strokeWidth={1}
            strokeOpacity={0.5}
          />
        )}

        <line
          x1={PADDING.left}
          x2={width - PADDING.right}
          y1={PANEL_HEIGHT - PADDING.bottom}
          y2={PANEL_HEIGHT - PADDING.bottom}
          stroke="var(--axis)"
          strokeWidth={1}
        />
        {[0, Math.floor(dates.length / 2), dates.length - 1].map((i) => (
          <text
            key={i}
            x={x(i)}
            y={PANEL_HEIGHT - 5}
            textAnchor={i === 0 ? 'start' : i === dates.length - 1 ? 'end' : 'middle'}
            fontSize={9}
            fill="var(--text-muted)"
          >
            {dates[i]?.slice(5)}
          </text>
        ))}
      </svg>
    </figure>
  )
}

function SoilSummary({ context }: { context: Context }) {
  const soilgrids = context.soil.find((s) => s.source === 'soilgrids')
  const ebod = context.soil.find((s) => s.source === 'ebod')
  if (!soilgrids && !ebod) return null

  const rows: { label: string; value: string }[] = []
  const site = soilgrids?.site ?? {}
  const number = (key: string) => (typeof site[key] === 'number' ? (site[key] as number) : null)

  const clay = number('clay_0_30cm')
  const sand = number('sand_0_30cm')
  const silt = number('silt_0_30cm')
  if (clay !== null && sand !== null && silt !== null) {
    rows.push({
      label: 'Texture 0–30 cm',
      value: `${clay.toFixed(0)}% clay · ${silt.toFixed(0)}% silt · ${sand.toFixed(0)}% sand`,
    })
  }
  const awc = number('awc_0_30cm_mm')
  if (awc !== null) rows.push({ label: 'Plant-available water', value: `${awc.toFixed(0)} mm` })
  const soc = number('soc_0_30cm')
  if (soc !== null) rows.push({ label: 'Organic carbon', value: `${soc.toFixed(1)} g/kg` })
  const ph = number('phh2o_0_30cm')
  if (ph !== null) rows.push({ label: 'pH', value: ph.toFixed(1) })

  // eBOD attributes are ordinal class codes, not measurements. The backend attaches
  // the published label as `<field>_class`; show that and never the bare number,
  // which reads like a score and is not one.
  const ebodRows: [string, string][] = [
    ['ackerwert_class', 'Arable value (BFW)'],
    ['gruendigkeit_class', 'Rooting depth'],
    ['nutzbare_feldkapazitaet_class', 'Field capacity'],
    ['wasserverhaeltnisse_class', 'Water regime'],
    ['durchlaessigkeit_class', 'Permeability'],
    ['bodenreaktion_class', 'Reaction'],
    ['humuswert_class', 'Humus'],
    ['kalkgehalt_class', 'Carbonate'],
  ]
  for (const [key, label] of ebodRows) {
    const value = ebod?.site[key]
    if (value) rows.push({ label, value: String(value) })
  }
  for (const key of ['bodentyp', 'bodenart'] as const) {
    const value = ebod?.site[key]
    if (value) {
      rows.push({ label: key === 'bodentyp' ? 'Soil type' : 'Texture class', value: String(value) })
    }
  }

  return (
    <div>
      <h3 style={{ fontSize: 12, margin: '4px 0 4px', color: 'var(--text-secondary)' }}>Soil</h3>
      <dl
        style={{
          margin: 0,
          display: 'grid',
          gridTemplateColumns: 'auto 1fr',
          gap: '2px 12px',
          fontSize: 12,
        }}
      >
        {rows.map((row) => (
          <div key={row.label} style={{ display: 'contents' }}>
            <dt style={{ color: 'var(--text-muted)' }}>{row.label}</dt>
            <dd style={{ margin: 0 }}>{row.value}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

function CropRotation({ context }: { context: Context }) {
  if (context.crops.length === 0) return null
  return (
    <div>
      <h3 style={{ fontSize: 12, margin: '4px 0 4px', color: 'var(--text-secondary)' }}>
        Crop rotation
      </h3>
      <ul style={{ margin: 0, padding: 0, listStyle: 'none', fontSize: 12 }}>
        {[...context.crops].reverse().map((crop) => (
          <li
            key={crop.year}
            style={{ display: 'flex', gap: 8, borderBottom: '1px solid var(--gridline)', padding: '2px 0' }}
          >
            <span style={{ fontVariantNumeric: 'tabular-nums', color: 'var(--text-muted)' }}>
              {crop.year}
            </span>
            <span>{crop.crop_name}</span>
            {crop.organic && <span style={{ color: 'var(--text-muted)' }}>bio</span>}
          </li>
        ))}
      </ul>
    </div>
  )
}

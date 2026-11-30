/**
 * Date strip. Every observation is a tick; the gaps between them are the cloudy
 * stretches, which is information the user needs — a sparse period means the grid
 * they are looking at is interpolated context, not dense evidence.
 */

interface Props {
  dates: string[]
  index: number
  coverage: (index: number) => number
  onChange: (index: number) => void
}

export function Timeline({ dates, index, coverage, onChange }: Props) {
  if (dates.length === 0) return null

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 8 }}>
        <strong style={{ fontVariantNumeric: 'tabular-nums' }}>{dates[index]}</strong>
        <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
          observation {index + 1} of {dates.length} · {(coverage(index) * 100).toFixed(0)}% of
          cells observed
        </span>
      </div>

      <input
        type="range"
        min={0}
        max={dates.length - 1}
        value={index}
        onChange={(event) => onChange(Number(event.target.value))}
        aria-label="Observation date"
        style={{ width: '100%' }}
      />

      <div style={{ display: 'flex', gap: 2, height: 14 }}>
        {dates.map((date, i) => (
          <button
            key={date}
            type="button"
            title={`${date} — ${(coverage(i) * 100).toFixed(0)}% observed`}
            onClick={() => onChange(i)}
            aria-label={date}
            aria-current={i === index}
            style={{
              flex: 1,
              minWidth: 0,
              padding: 0,
              border: 'none',
              cursor: 'pointer',
              borderRadius: 2,
              // Height encodes how much of the field that date actually covers, so a
              // barely-observed date is visibly weaker than a clear one.
              background: i === index ? 'var(--series-1)' : 'var(--axis)',
              opacity: i === index ? 1 : 0.35 + 0.65 * coverage(i),
            }}
          />
        ))}
      </div>
    </div>
  )
}

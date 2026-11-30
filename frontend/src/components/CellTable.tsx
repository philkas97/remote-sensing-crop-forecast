/**
 * Table view — the WCAG-clean twin of the grid. A continuous colour encoding must
 * never be the only way to read a value.
 */

import { metricInfo } from '../lib/scales'
import type { Grid } from '../lib/types'

interface Props {
  grid: Grid
  metric: string
  dateIndex: number
}

export function CellTable({ grid, metric, dateIndex }: Props) {
  const info = metricInfo(metric)
  const mean = grid.field_mean[metric]?.[dateIndex] ?? null

  const rows = grid.cells
    .map((cell) => ({
      row: cell.row,
      col: cell.col,
      coverage: cell.coverage,
      value: cell.metrics[metric]?.[dateIndex] ?? null,
    }))
    .sort((a, b) => (a.value === null ? 1 : b.value === null ? -1 : a.value - b.value))

  return (
    <div style={{ maxHeight: 280, overflow: 'auto' }}>
      <table
        style={{
          width: '100%',
          borderCollapse: 'collapse',
          fontSize: 12,
          fontVariantNumeric: 'tabular-nums',
        }}
      >
        <caption
          style={{
            textAlign: 'left',
            paddingBottom: 6,
            color: 'var(--text-secondary)',
            captionSide: 'top',
          }}
        >
          {info.label} per cell on {grid.dates[dateIndex]}, weakest first
          {mean !== null && ` · field mean ${mean.toFixed(2)}`}
        </caption>
        <thead>
          <tr style={{ borderBottom: '1px solid var(--border)' }}>
            <th style={cellStyle('left')}>Cell</th>
            <th style={cellStyle('right')}>{info.label}</th>
            <th style={cellStyle('right')}>vs mean</th>
            <th style={cellStyle('right')}>In field</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={`${row.row}-${row.col}`} style={{ borderBottom: '1px solid var(--gridline)' }}>
              <td style={cellStyle('left')}>
                {row.row}·{row.col}
              </td>
              <td style={cellStyle('right')}>{row.value === null ? '—' : row.value.toFixed(2)}</td>
              <td style={cellStyle('right')}>
                {row.value === null || mean === null
                  ? '—'
                  : `${row.value - mean >= 0 ? '+' : ''}${(row.value - mean).toFixed(2)}`}
              </td>
              <td style={cellStyle('right')}>{(row.coverage * 100).toFixed(0)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length === 0 && (
        <p style={{ color: 'var(--text-secondary)' }}>No cells cover enough of this field.</p>
      )}
    </div>
  )
}

function cellStyle(align: 'left' | 'right'): React.CSSProperties {
  return { textAlign: align, padding: '4px 8px', color: 'var(--text-secondary)' }
}

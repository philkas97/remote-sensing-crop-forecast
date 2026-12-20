import { describe, expect, it } from 'vitest'

import { earlyLine, outlookAsOf } from './outlook'
import type { Forecast } from './types'

describe('outlookAsOf', () => {
  const dates = ['2026-06-08', '2026-06-18', '2026-06-20']

  it('is the last clear scene of the series the outlook was made from', () => {
    expect(outlookAsOf({ hindcast_from: null } as Forecast, dates, [3.4, 2.5, null])).toBe('2026-06-18')
  })

  it('is the hindcast date when the outlook was made as of an earlier day', () => {
    expect(outlookAsOf({ hindcast_from: '2026-05-15' } as Forecast, dates, [3.4, 2.5, 2.7])).toBe(
      '2026-05-15',
    )
  })
})

describe('earlyLine', () => {
  it('says from when forecasts were scored when this one is earlier', () => {
    expect(earlyLine({ scored_from: '2026-06-01' } as Forecast)).toBe(
      'Forecasts of this crop were scored from 1 Jun 2026 on. How well one made this early ' +
        'does is not known, and there is no hint yet whether the field runs below it.',
    )
  })

  it('says nothing from that date on', () => {
    expect(earlyLine({ scored_from: null } as Forecast)).toBeNull()
  })
})

import { describe, expect, it } from 'vitest'

import { outlookAsOf } from './outlook'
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

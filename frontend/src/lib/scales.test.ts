import { describe, expect, it } from 'vitest'

import { deviationColour } from './scales'

describe('deviationColour', () => {
  // The legend and docs/frontend.md: red is below the field mean, blue above.
  it('draws a cell below the field mean in the red arm', () => {
    expect(deviationColour(-1, 1)).toBe('#621b1a')
    expect(deviationColour(-0.5, 1)).toBe('#d75853')
  })

  it('draws a cell above the field mean in the blue arm', () => {
    expect(deviationColour(1, 1)).toBe('#0d366b')
  })

  it('draws the field mean itself in the neutral grey', () => {
    expect(deviationColour(0, 1)).toBe('#f0efec')
  })
})

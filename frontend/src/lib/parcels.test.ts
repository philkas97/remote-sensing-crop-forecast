import { describe, expect, it } from 'vitest'

import { clickedParcel } from './parcels'
import type { Parcel, ParcelCollection } from './types'

const parcel = (id: string | null, lon: number): Parcel =>
  ({
    type: 'Feature',
    geometry: { type: 'Polygon', coordinates: [[[lon, 47.20166127], [lon, 47.2], [14.7, 47.2], [lon, 47.20166127]]] },
    properties: { parcel_id: id, snar_code: '138' },
  }) as unknown as Parcel

describe('clickedParcel', () => {
  const loaded = { type: 'FeatureCollection', features: [parcel('a', 14.1), parcel('b', 14.63108702)] } as unknown as ParcelCollection

  it('is the parcel as the server sent it, not the outline the map drew', () => {
    // MapLibre rounds drawn coordinates to its tile grid, differently at each zoom. The
    // server keys a field's satellite reads and its finished map on the exact outline.
    const drawn = parcel('b', 14.631083965)

    expect(clickedParcel(loaded, drawn)).toBe(loaded.features[1])
  })

  it('falls back to what was drawn when the parcel is not in the loaded set', () => {
    const drawn = parcel(null, 14.5)

    expect(clickedParcel(loaded, drawn)).toBe(drawn)
    expect(clickedParcel(null, drawn)).toBe(drawn)
  })
})

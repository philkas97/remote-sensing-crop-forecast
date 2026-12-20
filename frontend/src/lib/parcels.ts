import type { Parcel, ParcelCollection } from './types'

/**
 * The parcel behind a clicked outline, as the server sent it.
 *
 * MapLibre hands back the geometry it drew, rounded to its tile grid and differently at
 * each zoom. The server keys a field's satellite reads and its finished forecast map on
 * the exact outline, so sending the drawn one reads a known field from scratch.
 */
export function clickedParcel(parcels: ParcelCollection | null, drawn: Parcel): Parcel {
  const id = drawn.properties.parcel_id
  if (id === null || id === undefined) return drawn
  return parcels?.features.find((parcel) => parcel.properties.parcel_id === id) ?? drawn
}

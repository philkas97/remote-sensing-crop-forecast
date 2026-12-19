/**
 * Map view: orthophoto, INVEKOS parcels, and the evaluation grid on top.
 *
 * The basemap is deliberately the 30 cm orthophoto rather than a street map. A grid
 * of coloured squares is only interpretable if you can see what is underneath it —
 * the tramlines, the headland, the wet corner. On a road map the overlay is just
 * abstract colour.
 */

import {
  GeoJSONSource,
  Map as MapLibreMap,
  NavigationControl,
  RasterTileSource,
  ScaleControl,
  type LngLatBoundsLike,
  type MapMouseEvent,
} from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import { useCallback, useEffect, useMemo, useRef } from 'react'

import { pixelDepartures, pixelKind } from '../lib/forecastMap'
import { clickedParcel } from '../lib/parcels'
import {
  EDGE_FILL,
  NO_DATA_FILL,
  absoluteColour,
  deviationColour,
} from '../lib/scales'
import type {
  Cell,
  ColourMode,
  ForecastMap,
  Grid,
  MapPixel,
  Parcel,
  ParcelCollection,
} from '../lib/types'

/** basemap.at — Austrian government, free, no API key, CC BY 4.0. */
const ORTHOPHOTO =
  'https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857/{z}/{y}/{x}.jpeg'
const STREET =
  'https://mapsneu.wien.gv.at/basemap/geolandbasemap/normal/google3857/{z}/{y}/{x}.png'

/** Marchfeld — dense arable land, a sensible place to open. */
const INITIAL_CENTRE: [number, number] = [16.7058, 48.2179]
const INITIAL_ZOOM = 14

/** Below this the parcel query would cover more ground than the API allows. */
export const MIN_PARCEL_ZOOM = 13

/** Past this many cells, per-cell outlines become a dark mesh rather than a separator. */
const MAX_OUTLINED_CELLS = 400

interface Props {
  parcels: ParcelCollection | null
  selectedParcel: Parcel | null
  grid: Grid | null
  dateIndex: number
  metric: string
  colourMode: ColourMode
  absoluteDomain: [number, number]
  deviationExtent: number
  fieldMeanOnDate: number | null
  selectedCell: Cell | null
  basemap: 'ortho' | 'street'
  /** Drawn instead of the observed grid when `showForecastMap` is set. */
  forecastMap: ForecastMap | null
  showForecastMap: boolean
  mapDateIndex: number
  mapExtent: number
  selectedPixel: MapPixel | null
  onSelectParcel: (parcel: Parcel) => void
  onSelectCell: (cell: Cell | null) => void
  onSelectPixel: (pixel: MapPixel | null) => void
  onViewportChange: (bbox: [number, number, number, number], zoom: number) => void
}

export function FieldMap({
  parcels,
  selectedParcel,
  grid,
  dateIndex,
  metric,
  colourMode,
  absoluteDomain,
  deviationExtent,
  fieldMeanOnDate,
  selectedCell,
  basemap,
  forecastMap,
  showForecastMap,
  mapDateIndex,
  mapExtent,
  selectedPixel,
  onSelectParcel,
  onSelectCell,
  onSelectPixel,
  onViewportChange,
}: Props) {
  const container = useRef<HTMLDivElement>(null)
  const map = useRef<MapLibreMap | null>(null)
  const ready = useRef(false)

  // Handlers change on every render; the map listeners are bound once, so they read
  // through a ref rather than being rebound (which would drop the map's own state).
  const handlers = useRef({ onSelectParcel, onSelectCell, onSelectPixel, onViewportChange })
  handlers.current = { onSelectParcel, onSelectCell, onSelectPixel, onViewportChange }
  // The click listener is bound once too; it finds the clicked pixel through this ref.
  const pixels = useRef<MapPixel[]>([])
  useEffect(() => {
    pixels.current = forecastMap?.pixels ?? []
  }, [forecastMap])
  const loadedParcels = useRef<ParcelCollection | null>(null)
  useEffect(() => {
    loadedParcels.current = parcels
  }, [parcels])

  useEffect(() => {
    if (!container.current || map.current) return

    const instance = new MapLibreMap({
      container: container.current,
      style: {
        version: 8,
        sources: {
          basemap: {
            type: 'raster',
            tiles: [ORTHOPHOTO],
            tileSize: 256,
            maxzoom: 19,
            attribution:
              '<a href="https://basemap.at" target="_blank" rel="noreferrer">basemap.at</a>',
          },
        },
        layers: [{ id: 'basemap', type: 'raster', source: 'basemap' }],
      },
      center: INITIAL_CENTRE,
      zoom: INITIAL_ZOOM,
      maxZoom: 19,
    })

    instance.addControl(new NavigationControl({ showCompass: false }), 'top-right')
    instance.addControl(new ScaleControl({ unit: 'metric' }), 'bottom-left')

    instance.on('load', () => {
      instance.addSource('parcels', { type: 'geojson', data: emptyCollection() })
      instance.addSource('grid', { type: 'geojson', data: emptyCollection() })
      instance.addSource('pixels', { type: 'geojson', data: emptyCollection() })

      // Parcel outlines sit under the grid so the grid is never obscured.
      instance.addLayer({
        id: 'parcel-fill',
        type: 'fill',
        source: 'parcels',
        paint: { 'fill-color': '#ffffff', 'fill-opacity': 0.06 },
      })
      instance.addLayer({
        id: 'parcel-line',
        type: 'line',
        source: 'parcels',
        paint: { 'line-color': '#ffffff', 'line-width': 1, 'line-opacity': 0.65 },
      })
      instance.addLayer({
        id: 'parcel-selected',
        type: 'line',
        source: 'parcels',
        filter: ['==', ['get', 'parcel_id'], '__none__'],
        paint: { 'line-color': '#ffffff', 'line-width': 3 },
      })

      instance.addLayer({
        id: 'grid-fill',
        type: 'fill',
        source: 'grid',
        paint: {
        'fill-color': ['get', 'colour'],
        // Cells with no observation on this date are drawn much fainter, so a gap
        // reads as absence rather than as a very low value.
        'fill-opacity': ['case', ['get', 'hasValue'], 0.8, 0.28],
      },
      })
      // A hairline between cells rather than a border around each: the gap is what
      // separates fills, not a stroke. Hidden entirely at fine resolutions, where
      // thousands of outlines stop separating anything and just darken the map.
      instance.addLayer({
        id: 'grid-line',
        type: 'line',
        source: 'grid',
        paint: { 'line-color': '#000000', 'line-width': 0.5, 'line-opacity': 0.25 },
      })
      // Extrapolated rim cells carry a dashed outline. They are drawn because the
      // field should look whole, but their values were carried in from a neighbour
      // and the map must not present that as a measurement.
      instance.addLayer({
        id: 'grid-extrapolated',
        type: 'line',
        source: 'grid',
        filter: ['==', ['get', 'extrapolated'], true],
        paint: {
          'line-color': '#ffffff',
          'line-width': 1,
          'line-opacity': 0.55,
          'line-dasharray': [2, 2],
        },
      })

      instance.addLayer({
        id: 'grid-selected',
        type: 'line',
        source: 'grid',
        filter: ['==', ['get', 'id'], '__none__'],
        paint: { 'line-color': '#ffffff', 'line-width': 2.5 },
      })

      // The forecast map: one 10 m pixel per feature, clipped to the field. Edge
      // pixels are drawn grey and fainter: headland and tracks are not forecast. A
      // pixel with too little history is drawn dark, so it is not taken for either.
      instance.addLayer({
        id: 'pixel-fill',
        type: 'fill',
        source: 'pixels',
        layout: { visibility: 'none' },
        paint: {
          'fill-color': ['get', 'colour'],
          'fill-opacity': ['case', ['get', 'interior'], 0.85, 0.55],
        },
      })
      instance.addLayer({
        id: 'pixel-selected',
        type: 'line',
        source: 'pixels',
        layout: { visibility: 'none' },
        filter: ['==', ['get', 'id'], '__none__'],
        paint: { 'line-color': '#ffffff', 'line-width': 2.5 },
      })

      ready.current = true
      emitViewport(instance)

      if (import.meta.env.DEV) {
        // A handle for poking at layers and sources from the console. Dev only.
        ;(window as unknown as { __map?: MapLibreMap }).__map = instance
      }
    })

    const emitViewport = (m: MapLibreMap) => {
      const b = m.getBounds()
      handlers.current.onViewportChange(
        [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()],
        m.getZoom(),
      )
    }

    instance.on('moveend', () => emitViewport(instance))

    instance.on('click', (event: MapMouseEvent) => {
      if (instance.getLayoutProperty('pixel-fill', 'visibility') === 'visible') {
        const pixelHits = instance.queryRenderedFeatures(event.point, { layers: ['pixel-fill'] })
        if (pixelHits.length > 0) {
          const { index } = pixelHits[0].properties as { index: number }
          const pixel = pixels.current[index] ?? null
          // Clicking an edge pixel clears the selection. An interior pixel without a
          // forecast can be selected: the panel says why it has none.
          handlers.current.onSelectPixel(pixel?.interior ? pixel : null)
          return
        }
      }
      const gridHits = instance.queryRenderedFeatures(event.point, { layers: ['grid-fill'] })
      if (gridHits.length > 0) {
        const { row, col } = gridHits[0].properties as { row: number; col: number }
        handlers.current.onSelectCell({ row, col } as Cell)
        return
      }
      const parcelHits = instance.queryRenderedFeatures(event.point, { layers: ['parcel-fill'] })
      if (parcelHits.length > 0) {
        const hit = parcelHits[0]
        handlers.current.onSelectParcel(
          clickedParcel(loadedParcels.current, {
            type: 'Feature',
            geometry: hit.geometry as GeoJSON.Polygon,
            properties: hit.properties as Parcel['properties'],
          }),
        )
      }
    })

    for (const layer of ['parcel-fill', 'grid-fill', 'pixel-fill']) {
      instance.on('mouseenter', layer, () => {
        instance.getCanvas().style.cursor = 'pointer'
      })
      instance.on('mouseleave', layer, () => {
        instance.getCanvas().style.cursor = ''
      })
    }

    map.current = instance
    return () => {
      instance.remove()
      map.current = null
      ready.current = false
    }
  }, [])

  useEffect(() => {
    const instance = map.current
    if (!instance || !ready.current) return
    const source = instance.getSource('basemap') as RasterTileSource | undefined
    source?.setTiles([basemap === 'ortho' ? ORTHOPHOTO : STREET])
  }, [basemap])

  useEffect(() => {
    const instance = map.current
    if (!instance || !ready.current) return
    const source = instance.getSource('parcels') as GeoJSONSource | undefined
    source?.setData(parcels ?? emptyCollection())
  }, [parcels])

  useEffect(() => {
    const instance = map.current
    if (!instance || !ready.current) return
    instance.setFilter('parcel-selected', [
      '==',
      ['get', 'parcel_id'],
      selectedParcel?.properties.parcel_id ?? '__none__',
    ])
  }, [selectedParcel])

  const gridGeoJson = useMemo(
    () =>
      buildGridGeoJson(
        grid,
        dateIndex,
        metric,
        colourMode,
        absoluteDomain,
        deviationExtent,
        fieldMeanOnDate,
      ),
    [grid, dateIndex, metric, colourMode, absoluteDomain, deviationExtent, fieldMeanOnDate],
  )

  useEffect(() => {
    const instance = map.current
    if (!instance || !ready.current) return
    const source = instance.getSource('grid') as GeoJSONSource | undefined
    source?.setData(gridGeoJson)
  }, [gridGeoJson])

  useEffect(() => {
    const instance = map.current
    if (!instance || !ready.current) return
    instance.setFilter('grid-selected', [
      '==',
      ['get', 'id'],
      selectedCell ? `${selectedCell.row}-${selectedCell.col}` : '__none__',
    ])
  }, [selectedCell])

  const pixelGeoJson = useMemo(
    () => buildPixelGeoJson(forecastMap, mapDateIndex, mapExtent),
    [forecastMap, mapDateIndex, mapExtent],
  )

  useEffect(() => {
    const instance = map.current
    if (!instance || !ready.current) return
    const source = instance.getSource('pixels') as GeoJSONSource | undefined
    source?.setData(pixelGeoJson)
  }, [pixelGeoJson])

  useEffect(() => {
    const instance = map.current
    if (!instance || !ready.current) return
    const forecastShown = showForecastMap && forecastMap !== null
    for (const layer of ['pixel-fill', 'pixel-selected']) {
      instance.setLayoutProperty(layer, 'visibility', forecastShown ? 'visible' : 'none')
    }
    // One map at a time: the observed grid under the forecast would read as part of it.
    // Outlines help at coarse cells and hurt at fine ones: at 10 m a field is
    // thousands of cells, and the strokes merge into a dark mesh over the colours
    // they are meant to separate. The dashed rim outline survives at every
    // resolution: it is the only thing distinguishing an inferred cell from a
    // measured one.
    const outlined = (grid?.cells.length ?? 0) <= MAX_OUTLINED_CELLS
    for (const layer of ['grid-fill', 'grid-line', 'grid-extrapolated', 'grid-selected']) {
      const visible = !forecastShown && (layer !== 'grid-line' || outlined)
      instance.setLayoutProperty(layer, 'visibility', visible ? 'visible' : 'none')
    }
  }, [showForecastMap, forecastMap, grid])

  useEffect(() => {
    const instance = map.current
    if (!instance || !ready.current) return
    instance.setFilter('pixel-selected', [
      '==',
      ['get', 'id'],
      selectedPixel ? `${selectedPixel.row}-${selectedPixel.col}` : '__none__',
    ])
  }, [selectedPixel])

  const fitTo = useCallback((bounds: [number, number, number, number]) => {
    map.current?.fitBounds(bounds as LngLatBoundsLike, { padding: 80, duration: 600 })
  }, [])

  useEffect(() => {
    if (grid) fitTo(grid.bounds)
  }, [grid, fitTo])

  return <div ref={container} style={{ position: 'absolute', inset: 0 }} />
}

function emptyCollection(): GeoJSON.FeatureCollection {
  return { type: 'FeatureCollection', features: [] }
}

function buildGridGeoJson(
  grid: Grid | null,
  dateIndex: number,
  metric: string,
  mode: ColourMode,
  domain: [number, number],
  extent: number,
  fieldMean: number | null,
): GeoJSON.FeatureCollection {
  if (!grid) return emptyCollection()

  const features: GeoJSON.Feature[] = grid.cells.map((cell) => {
    const value = cell.metrics[metric]?.[dateIndex] ?? null
    let colour = NO_DATA_FILL

    if (value !== null && Number.isFinite(value)) {
      if (mode === 'absolute') {
        colour = absoluteColour(value, domain)
      } else if (fieldMean !== null) {
        colour = deviationColour(value - fieldMean, extent)
      }
    }

    const [minLon, minLat, maxLon, maxLat] = cell.bounds
    // Prefer the clipped outline; fall back to the rectangle only if the server
    // could not compute an intersection.
    const coordinates =
      cell.polygon.length > 0
        ? cell.polygon
        : [
            [
              [minLon, minLat],
              [maxLon, minLat],
              [maxLon, maxLat],
              [minLon, maxLat],
              [minLon, minLat],
            ],
          ]

    return {
      type: 'Feature',
      geometry: { type: 'Polygon', coordinates },
      properties: {
        id: `${cell.row}-${cell.col}`,
        row: cell.row,
        col: cell.col,
        colour,
        hasValue: value !== null && Number.isFinite(value),
        extrapolated: cell.extrapolated,
        value,
      },
    }
  })

  return { type: 'FeatureCollection', features }
}

function buildPixelGeoJson(
  forecastMap: ForecastMap | null,
  dateIndex: number,
  extent: number,
): GeoJSON.FeatureCollection {
  if (!forecastMap) return emptyCollection()
  const departures = pixelDepartures(forecastMap, dateIndex)
  return {
    type: 'FeatureCollection',
    features: forecastMap.pixels.map((pixel, index) => {
      const departure = departures[index]
      return {
        type: 'Feature',
        geometry: { type: 'Polygon', coordinates: pixel.polygon },
        properties: {
          id: `${pixel.row}-${pixel.col}`,
          index,
          interior: pixel.interior,
          colour:
            departure !== null
              ? deviationColour(departure, extent)
              : pixelKind(pixel) === 'edge'
                ? EDGE_FILL
                : NO_DATA_FILL,
          departure,
        },
      }
    }),
  }
}

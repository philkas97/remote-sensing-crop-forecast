import { describe, expect, it } from 'vitest'

import {
  beforeMapLine,
  defaultMapDateIndex,
  mapForecastDate,
  pixelDepartures,
  pixelForecast,
  pixelKind,
  progressLine,
  readMapStream,
  shownAttributions,
} from './forecastMap'
import type { Forecast, ForecastMap, MapProgress } from './types'

/** A response body that arrives in the given chunks, as fetch hands it over. */
function body(...chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder()
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk))
      controller.close()
    },
  })
}

const SEARCH = '{"event":"progress","stage":"search","done":3,"total":9,"message":"scene search, by year"}'
const READ = '{"event":"progress","stage":"read","done":40,"total":480,"message":"Sentinel-2 scenes"}'
const RESULT = '{"event":"result","dates":["2025-05-20"],"cached":true}'

describe('readMapStream', () => {
  it('reports each progress line and resolves with the map, lines split across chunks', async () => {
    const seen: MapProgress[] = []
    const map = await readMapStream(
      body(`${SEARCH}\n${READ.slice(0, 20)}`, `${READ.slice(20)}\n${RESULT}`, '\n'),
      (progress) => seen.push(progress),
    )

    expect(seen.map((p) => [p.stage, p.done, p.total])).toEqual([
      ['search', 3, 9],
      ['read', 40, 480],
    ])
    expect(map.cached).toBe(true)
    expect(map.dates).toEqual(['2025-05-20'])
  })

  it('rejects with the server reason when the stream ends in an error line', async () => {
    const failing = readMapStream(
      body(
        `${SEARCH}\n`,
        '{"event":"error","status":422,"detail":"the winter wheat season ends on 31 July 2024; pick a forecast date before it"}\n',
      ),
      () => {},
    )

    await expect(failing).rejects.toMatchObject({
      status: 422,
      message: expect.stringContaining('season ends on 31 July 2024'),
    })
  })

  it('rejects when the stream stops before the map', async () => {
    await expect(readMapStream(body(`${SEARCH}\n`), () => {})).rejects.toThrow(/before the map/)
  })
})

describe('defaultMapDateIndex', () => {
  const dates = ['2025-04-20', '2025-04-25', '2025-04-30', '2025-05-05', '2025-05-10', '2025-05-15']

  it('opens on the forecast date nearest the crop’s usual peak', () => {
    expect(defaultMapDateIndex(dates, '2025-05-06')).toBe(3)
  })

  it('opens on the first forecast date when the peak was before the forecast date', () => {
    expect(defaultMapDateIndex(dates, '2025-04-02')).toBe(0)
  })

  it('opens on the last forecast date when the peak lies past the season end', () => {
    expect(defaultMapDateIndex(dates, '2025-07-01')).toBe(5)
  })
})

/**
 * A field forecast of LAI 2 then 4; one pixel behind, one ahead, one new to the field
 * without a forecast and one at the edge. The pixel forecasts average 1.9 then 3.8, below
 * the field forecast: the map colours against their mean, not against the field.
 */
function smallMap(): ForecastMap {
  const square = [[[16.7, 48.2], [16.7001, 48.2], [16.7001, 48.2001], [16.7, 48.2]]]
  return {
    dates: ['2025-05-20', '2025-05-25'],
    field: { median: [2, 4], lower: [1, 3], upper: [3, 5] },
    pixel_mean: [1.9, 3.8],
    pixels: [
      {
        row: 1,
        col: 1,
        polygon: square,
        interior: true,
        fan: { median: [1.5, 3.6], lower: [1.1, 2.9], upper: [2.2, 4.4] },
      },
      {
        row: 1,
        col: 2,
        polygon: square,
        interior: true,
        fan: { median: [2.3, 4.0], lower: [1.8, 3.1], upper: [2.6, 5.2] },
      },
      { row: 1, col: 3, polygon: square, interior: true, fan: null },
      { row: 0, col: 0, polygon: square, interior: false, fan: null },
    ],
  } as unknown as ForecastMap
}

describe('pixelDepartures', () => {
  it('is each pixel’s forecast minus the mean of the pixel forecasts, in LAI, on the date', () => {
    const departures = pixelDepartures(smallMap(), 1)

    expect(departures[0]).toBeCloseTo(-0.2)
    expect(departures[1]).toBeCloseTo(0.2)
  })

  it('leaves a pixel without a forecast without a value, at the edge or new to the field', () => {
    const departures = pixelDepartures(smallMap(), 0)

    expect(departures[2]).toBeNull()
    expect(departures[3]).toBeNull()
  })
})

describe('pixelKind', () => {
  it('tells a pixel with too little history from the edge strip', () => {
    expect(smallMap().pixels.map(pixelKind)).toEqual([
      'forecast',
      'forecast',
      'too-little-history',
      'edge',
    ])
  })
})

/** Two cuts this season: the last one is the field the forecast starts from. */
const afterACut = {
  hindcast_from: null,
  season_ended: null,
  events: [
    { type: 'cut', occurred: '2025-05-12', detected: '2025-05-17', reaction: 'restart' },
    { type: 'cut', occurred: '2025-06-08', detected: '2025-06-18', reaction: 'restart' },
  ],
} as Forecast

describe('mapForecastDate', () => {
  const observed = ['2025-03-02', '2025-04-11', '2025-06-20', '2025-10-23']

  it('is the hindcast date when the field forecast was one, so map and fan agree', () => {
    expect(mapForecastDate({ hindcast_from: '2025-05-15' } as Forecast, observed)).toBe('2025-05-15')
  })

  it('is the last observation the field forecast saw otherwise', () => {
    expect(mapForecastDate({ hindcast_from: null } as Forecast, observed)).toBe('2025-10-23')
  })

  it('is none once the field was harvested: there is no season left to map', () => {
    const ended = { hindcast_from: null, season_ended: '2025-06-18' } as Forecast

    expect(mapForecastDate(ended, observed)).toBeNull()
  })

  it('is none after a cut: the field forecast restarts from it, the pixels do not', () => {
    expect(mapForecastDate(afterACut, observed)).toBeNull()
  })

  it('stays after a flag the forecast does not act on', () => {
    const flagged = {
      hindcast_from: null,
      events: [{ type: 'unexplained_drop', occurred: '2025-05-20', detected: '2025-05-25', reaction: 'flag' }],
    } as Forecast

    expect(mapForecastDate(flagged, observed)).toBe('2025-10-23')
  })
})

describe('beforeMapLine', () => {
  it('says how to get a map while none was asked for', () => {
    expect(beforeMapLine(null)).toMatch(/^Forecast the field mean of LAI below/)
    expect(beforeMapLine({ season_ended: null } as Forecast)).toMatch(/follows in the background/)
  })

  it('promises none after a harvest, and says why', () => {
    const line = beforeMapLine({ season_ended: '2026-07-13' } as Forecast)

    expect(line).toBe('No forecast map: the harvest on 13 Jul 2026 ended the season.')
  })

  it('promises none after a cut, and says why', () => {
    expect(beforeMapLine(afterACut)).toBe(
      'No forecast map after the cut on 8 Jun 2025: the field forecast starts again from ' +
        'the cut sward, but a forecast of every pixel after a cut has not been tested.',
    )
  })
})

describe('shownAttributions', () => {
  it('adds the sources the map reads to the field’s, each once', () => {
    const map = { attributions: ['Sentinel', 'Weather data: GeoSphere Austria', 'Soil map: BFW'] }

    expect(shownAttributions(['Sentinel', 'AMA'], map as ForecastMap)).toEqual([
      'Sentinel',
      'AMA',
      'Weather data: GeoSphere Austria',
      'Soil map: BFW',
    ])
    expect(shownAttributions(['Sentinel'], null)).toEqual(['Sentinel'])
  })
})

describe('progressLine', () => {
  it('names the step of five and how far it is', () => {
    const line = progressLine({
      event: 'progress',
      stage: 'read',
      done: 40,
      total: 480,
      message: 'Sentinel-2 scenes',
    })

    expect(line).toBe('Step 3 of 5: Sentinel-2 scenes, 40 of 480')
  })

  it('leaves the count out of a single-step stage', () => {
    const line = progressLine({
      event: 'progress',
      stage: 'forecast',
      done: 0,
      total: 1,
      message: 'field forecast',
    })

    expect(line).toBe('Step 5 of 5: field forecast')
  })
})

describe('pixelForecast', () => {
  const map = {
    ...smallMap(),
    forecast_date: '2025-05-15',
    crop_label: 'Winter wheat',
    calendar_median: [3, 3.5],
  }

  it('is the pixel’s own fan on the map dates, for the chart', () => {
    const forecast = pixelForecast(map, map.pixels[1], ['2025-05-10'])!

    expect(forecast.dates).toEqual(['2025-05-20', '2025-05-25'])
    expect(forecast.median).toEqual([2.3, 4.0])
    expect(forecast.lower).toEqual([1.8, 3.1])
    expect(forecast.upper).toEqual([2.6, 5.2])
    expect(forecast.calendar_median).toEqual([3, 3.5])
    expect(forecast.crop_label).toBe('Winter wheat')
    expect(forecast.hindcast_from).toBeNull()
  })

  it('carries no outlook: events, crop dates and the alert are the field’s, not the pixel’s', () => {
    const forecast = pixelForecast(map, map.pixels[1], ['2025-05-10'])!

    expect(forecast.events).toBeNull()
    expect(forecast.crop_dates).toBeNull()
    expect(forecast.alert).toBeNull()
    expect(forecast.season_ended).toBeNull()
    expect(forecast.precomputed_at).toBeNull()
  })

  it('is a hindcast when the field was observed past the map date', () => {
    const forecast = pixelForecast(map, map.pixels[1], ['2025-05-10', '2025-06-30'])!

    expect(forecast.hindcast_from).toBe('2025-05-15')
  })

  it('is absent for a pixel without a forecast: the field’s is not passed off as its own', () => {
    expect(pixelForecast(map, map.pixels[2], ['2025-05-10'])).toBeNull()
    expect(pixelForecast(map, map.pixels[3], ['2025-05-10'])).toBeNull()
  })
})

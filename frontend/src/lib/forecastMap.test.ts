import { describe, expect, it } from 'vitest'

import {
  defaultMapDateIndex,
  mapForecastDate,
  pixelDepartures,
  pixelFan,
  pixelForecast,
  progressLine,
  readMapStream,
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
const RESULT = '{"event":"result","dates":["2025-05-20"],"deviation_model":"zone_map"}'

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
    expect(map.deviation_model).toBe('zone_map')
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

/** A field forecast of LAI 2 then 4, a pixel a tenth behind, one ahead, one at the edge. */
function smallMap(): ForecastMap {
  const square = [[[16.7, 48.2], [16.7001, 48.2], [16.7001, 48.2001], [16.7, 48.2]]]
  return {
    dates: ['2025-05-20', '2025-05-25'],
    field: { median: [2, 4], lower: [1, 3], upper: [3, 5] },
    pixels: [
      { row: 1, col: 1, polygon: square, interior: true, deviation: [-0.1, -0.1], standing: -0.1 },
      { row: 1, col: 2, polygon: square, interior: true, deviation: [0.2, 0.05], standing: 0.1 },
      { row: 0, col: 0, polygon: square, interior: false, deviation: null, standing: null },
    ],
  } as ForecastMap
}

describe('pixelDepartures', () => {
  it('is each pixel’s forecast minus the forecast field mean, in LAI, on the date', () => {
    const departures = pixelDepartures(smallMap(), 1)

    expect(departures[0]).toBeCloseTo(-0.4)
    expect(departures[1]).toBeCloseTo(0.2)
  })

  it('leaves edge pixels without a value: they are not forecast', () => {
    expect(pixelDepartures(smallMap(), 0)[2]).toBeNull()
  })
})

describe('pixelFan', () => {
  it('is the field fan scaled by the pixel’s departure', () => {
    const fan = pixelFan(smallMap(), smallMap().pixels[0])!

    expect(fan.median[0]).toBeCloseTo(1.8)
    expect(fan.median[1]).toBeCloseTo(3.6)
    expect(fan.lower[1]).toBeCloseTo(2.7)
    expect(fan.upper[1]).toBeCloseTo(4.5)
  })

  it('is absent for an edge pixel', () => {
    expect(pixelFan(smallMap(), smallMap().pixels[2])).toBeNull()
  })
})

describe('mapForecastDate', () => {
  const observed = ['2025-03-02', '2025-04-11', '2025-06-20', '2025-10-23']

  it('is the hindcast date when the field forecast was one, so map and fan agree', () => {
    expect(mapForecastDate({ hindcast_from: '2025-05-15' } as Forecast, observed)).toBe('2025-05-15')
  })

  it('is the last observation the field forecast saw otherwise', () => {
    expect(mapForecastDate({ hindcast_from: null } as Forecast, observed)).toBe('2025-10-23')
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
      message: 'field and pixels',
    })

    expect(line).toBe('Step 5 of 5: field and pixels')
  })
})

describe('pixelForecast', () => {
  const map = {
    ...smallMap(),
    forecast_date: '2025-05-15',
    crop_label: 'Winter wheat',
    calendar_median: [3, 3.5],
  }

  it('is the pixel’s fan on the map dates, for the chart', () => {
    const forecast = pixelForecast(map, map.pixels[1], ['2025-05-10'])!

    expect(forecast.dates).toEqual(['2025-05-20', '2025-05-25'])
    expect(forecast.median[0]).toBeCloseTo(2.4)
    expect(forecast.calendar_median).toEqual([3, 3.5])
    expect(forecast.crop_label).toBe('Winter wheat')
    expect(forecast.hindcast_from).toBeNull()
  })

  it('is a hindcast when the field was observed past the map date', () => {
    const forecast = pixelForecast(map, map.pixels[1], ['2025-05-10', '2025-06-30'])!

    expect(forecast.hindcast_from).toBe('2025-05-15')
  })

  it('is absent for an edge pixel', () => {
    expect(pixelForecast(map, map.pixels[2], ['2025-05-10'])).toBeNull()
  })
})

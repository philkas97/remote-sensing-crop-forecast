/**
 * Colour scales for the grid overlay.
 *
 * Two encodings, because they answer different questions and only one of them is
 * usually the interesting one:
 *
 * - **absolute** — a single-hue sequential ramp over the metric's value. Answers
 *   "how much canopy is there". On any one date the whole field is roughly the same
 *   colour, because the seasonal signal dominates everything else.
 * - **deviation** — a diverging ramp over each cell's departure from the field mean
 *   *on that date*. Answers "which parts of this field are underperforming", which
 *   is the question a grid view exists for. The seasonal signal cancels out, so what
 *   remains is soil, drainage and management.
 *
 * The absolute domain is fixed across the whole period, never per date. Rescaling
 * per date would make every date look the same and hide the season entirely — the
 * colours would encode within-date rank instead of magnitude.
 *
 * Sequential is one hue light→dark; diverging is two opposed hues with a neutral
 * grey midpoint. Both palettes are the validated reference steps.
 */

/** Blue sequential ramp, steps 100→700. Light means near-zero. */
const SEQUENTIAL = [
  '#cde2fb',
  '#b7d3f6',
  '#9ec5f4',
  '#86b6ef',
  '#6da7ec',
  '#5598e7',
  '#3987e5',
  '#2a78d6',
  '#256abf',
  '#1c5cab',
  '#184f95',
  '#104281',
  '#0d366b',
] as const

/**
 * Diverging blue↔red with a neutral grey midpoint, six steps per arm.
 *
 * Red is *below* the field mean: on a crop field, underperforming is the finding
 * worth drawing the eye to.
 *
 * The red arm is not eyeballed. It is the blue arm mirrored in OKLCH — each red step
 * carries the lightness and chroma of its blue counterpart at the hue of the palette
 * red, so the two arms are perceptually balanced and neither pole looks louder than
 * the other. Measured lightness runs 0.34 → 0.91 out to the midpoint on both sides,
 * strictly monotone, with the grey midpoint the lightest step of all.
 */
const DIVERGING = [
  '#0d366b',
  '#184f95',
  '#256abf',
  '#3987e5',
  '#86b6ef',
  '#cde2fb',
  '#f0efec',
  '#fad6d2',
  '#ea9a93',
  '#d75853',
  '#b13f3c',
  '#892b2a',
  '#621b1a',
] as const

/** Fill for a cell with no usable observation on the selected date. */
export const NO_DATA_FILL = '#4a4a47'

/**
 * Fill for an edge pixel of the forecast map: the headland strip is not forecast. A
 * mid grey, darker than the diverging midpoint so it never reads as "at the mean".
 */
export const EDGE_FILL = '#8c8b87'

export interface MetricInfo {
  key: string
  label: string
  unit: string
  /** Plausible range, used as a fallback when the data's own range is degenerate. */
  fallbackDomain: [number, number]
  description: string
}

/**
 * The metrics the explorer offers, ordered by how much they are worth forecasting.
 * LAI and CIre lead because they keep responding once the canopy has closed; NDVI is
 * present because every published benchmark uses it, not because it is good.
 */
export const METRICS: MetricInfo[] = [
  {
    key: 'lai',
    label: 'LAI',
    unit: 'm²/m²',
    fallbackDomain: [0, 6],
    description: 'Leaf area index — physical canopy density. Saturates least.',
  },
  {
    key: 'cire',
    label: 'CIre',
    unit: '',
    fallbackDomain: [0, 7],
    description: 'Red-edge chlorophyll index. r² 0.96 against LAI from two bands.',
  },
  {
    key: 'ndvi',
    label: 'NDVI',
    unit: '',
    fallbackDomain: [0, 1],
    description: 'Standard greenness. Saturates above ~LAI 3 — kept for comparability.',
  },
  {
    key: 'ndmi',
    label: 'NDMI',
    unit: '',
    fallbackDomain: [-0.3, 0.6],
    description: 'Canopy water content. Drought stress shows here first.',
  },
  {
    key: 'fapar',
    label: 'FAPAR',
    unit: 'fraction',
    fallbackDomain: [0, 1],
    description: 'Absorbed PAR fraction — the physical route to biomass.',
  },
]

export function metricInfo(key: string): MetricInfo {
  return METRICS.find((m) => m.key === key) ?? METRICS[0]
}

/** Finite min/max over every cell and every date, ignoring gaps. */
export function absoluteDomain(
  values: (number | null)[][],
  fallback: [number, number],
): [number, number] {
  let min = Infinity
  let max = -Infinity
  for (const series of values) {
    for (const value of series) {
      if (value === null || !Number.isFinite(value)) continue
      if (value < min) min = value
      if (value > max) max = value
    }
  }
  // A degenerate range (one observation, or a perfectly flat field) would put every
  // cell at the same ramp position and make the legend meaningless.
  if (!Number.isFinite(min) || !Number.isFinite(max) || max - min < 1e-6) return fallback
  return [min, max]
}

/**
 * Symmetric half-width for the deviation ramp, from the 95th percentile of absolute
 * deviations rather than the maximum: one bad edge cell would otherwise set the scale
 * and flatten every real difference to the midpoint.
 */
export function deviationExtent(deviations: number[]): number {
  const finite = deviations.filter((d) => Number.isFinite(d)).map(Math.abs).sort((a, b) => a - b)
  if (finite.length === 0) return 1
  const extent = finite[Math.floor(0.95 * (finite.length - 1))]
  return extent < 1e-6 ? 1 : extent
}

function rampColour(ramp: readonly string[], t: number): string {
  const clamped = Math.min(1, Math.max(0, t))
  return ramp[Math.min(ramp.length - 1, Math.round(clamped * (ramp.length - 1)))]
}

export function absoluteColour(value: number, [min, max]: [number, number]): string {
  return rampColour(SEQUENTIAL, (value - min) / (max - min))
}

export function deviationColour(deviation: number, extent: number): string {
  // Map [-extent, +extent] onto the full ramp; 0 lands exactly on the grey midpoint.
  // The ramp runs blue to red, so below the mean (negative) takes the red end.
  return rampColour(DIVERGING, 0.5 * (1 - Math.min(1, Math.max(-1, deviation / extent))))
}

/** Legend swatches, coarse enough that adjacent classes stay distinguishable. */
export function legendStops(
  mode: 'absolute' | 'deviation',
  domain: [number, number],
  extent: number,
  steps = 7,
): { colour: string; value: number }[] {
  return Array.from({ length: steps }, (_, i) => {
    const t = i / (steps - 1)
    if (mode === 'absolute') {
      const value = domain[0] + t * (domain[1] - domain[0])
      return { colour: absoluteColour(value, domain), value }
    }
    const value = -extent + t * 2 * extent
    return { colour: deviationColour(value, extent), value }
  })
}

export const SERIES = {
  /** Categorical slot 1 — the field mean. */
  fieldMean: 'var(--series-1)',
  /** Categorical slot 2 — the selected cell. */
  cell: 'var(--series-2)',
} as const


/**
 * The date to open on.
 *
 * Not the last observation: a season ends on bare soil under autumn cloud, which is
 * the least informative frame in the whole series. Not the first either. The peak of
 * the field mean is where the crop is actually doing something and where spatial
 * differences are largest, so that is the default — restricted to dates where enough
 * of the field was actually seen, since a peak read off three cells is noise.
 */
export function defaultDateIndex(
  fieldMean: (number | null)[],
  coverageAt: (index: number) => number,
  minCoverage = 0.6,
): number {
  let best = -1
  let bestValue = -Infinity
  for (let i = 0; i < fieldMean.length; i += 1) {
    const value = fieldMean[i]
    if (value === null || !Number.isFinite(value)) continue
    if (coverageAt(i) < minCoverage) continue
    if (value > bestValue) {
      bestValue = value
      best = i
    }
  }
  if (best >= 0) return best

  // Nothing well observed: fall back to whichever date saw the most of the field.
  let fallback = 0
  let bestCoverage = -1
  for (let i = 0; i < fieldMean.length; i += 1) {
    const coverage = coverageAt(i)
    if (coverage > bestCoverage) {
      bestCoverage = coverage
      fallback = i
    }
  }
  return fallback
}

/** Decimals needed to tell adjacent legend steps apart. */
export function precisionFor(span: number): number {
  if (span >= 20) return 0
  if (span >= 2) return 1
  if (span >= 0.2) return 2
  return 3
}

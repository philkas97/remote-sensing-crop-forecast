/** Wire types. These mirror `remote_sensing_crop_forecast/api/schemas.py` exactly. */

export interface ParcelProperties {
  parcel_id: string | null;
  field_block_id: string | null;
  snar_code: string | null;
  crop_name: string | null;
  crop_group: string | null;
  area_ha: number | null;
  organic: boolean | null;
  /**
   * False for multi-cut grassland, forage and permanent crops. Their traces are
   * saw-teeth rather than one seasonal curve, so a growth-curve forecast is
   * misleading on them — we warn rather than hide.
   */
  single_growth_curve: boolean | null;
}

export interface Parcel {
  type: "Feature";
  geometry: GeoJSON.Polygon | GeoJSON.MultiPolygon;
  properties: ParcelProperties;
}

export interface ParcelCollection {
  type: "FeatureCollection";
  features: Parcel[];
  year: number;
  release: string;
  attributions: string[];
}

export interface Cell {
  row: number;
  col: number;
  /** [minLon, minLat, maxLon, maxLat] */
  bounds: [number, number, number, number];
  /**
   * The cell rectangle clipped to the field boundary. Painting the full rectangle
   * would colour the neighbouring field with this field's values.
   */
  polygon: number[][][];
  coverage: number;
  pixels: number;
  /**
   * True when the values came from the nearest interior cell rather than from this
   * cell's own pixels, because it lies in the discarded boundary strip.
   */
  extrapolated: boolean;
  metrics: Record<string, (number | null)[]>;
}

export interface Grid {
  rows: number;
  cols: number;
  cell_size_m: number;
  bounds: [number, number, number, number];
  dates: string[];
  metrics: string[];
  cells: Cell[];
  field_mean: Record<string, (number | null)[]>;
  scene_count: number;
  usable_scene_count: number;
  edge_buffer_m: number;
  extrapolated_cells: number;
  attributions: string[];
}

export interface Forecast {
  dates: string[];
  context_dates: string[];
  context: (number | null)[];
  median: number[];
  lower: number[];
  upper: number[];
  baseline: number[];
  /**
   * `crop_season` (anchored calendar corrected with TiRex-2), `crop_calendar` (anchored
   * calendar only) or `tirex2` (raw curve, for crops without a calendar).
   */
  model: "tirex2" | "crop_season" | "crop_calendar";
  /** Past covariates the model actually saw. Empty means history only. */
  covariates: string[];
  forecast_covariates: string[];
  crop_calendar: string | null;
  crop_label: string | null;
  /** What this crop usually does on the forecast dates. */
  calendar_median: (number | null)[] | null;
  /** Earlier seasons of this field the correction compared; null without the correction. */
  memory_seasons: number | null;
  /**
   * Set when the crop's season was over by the end of the range: the forecast was
   * made from this date with only the observations up to it.
   */
  hindcast_from: string | null;
  /** Set when the outlook came from the weekly precompute: when it was computed. */
  precomputed_at: string | null;
  /** Management events and unexplained drops of the season; null on the raw path. */
  events: OutlookEvent[] | null;
  /** Peak, maturity, harvest with their 10–90 % range; null on the raw path. */
  crop_dates: CropDate[] | null;
  /** The departure alert, with its precision and recall; null where there is none. */
  alert: DepartureAlert | null;
  /**
   * Set when a harvest was detected: the date the crop came off the field. There is
   * then no forecast (`dates` and the fan are empty).
   */
  season_ended: string | null;
  note: string;
}

export interface OutlookEvent {
  type: "cut" | "harvest" | "resowing" | "unexplained_drop";
  /** The first clear scene that shows it. */
  occurred: string;
  /** The clear scene that confirmed it. */
  detected: string;
  /** Restarted from the new level, ended (harvest), or only flagged. */
  reaction: "restart" | "end" | "flag";
}

export interface CropDate {
  name: "peak" | "maturity" | "harvest";
  expected: string;
  earliest: string;
  latest: string;
}

export interface DepartureAlert {
  active: boolean;
  /** The first clear scene of the run below the band. */
  since: string | null;
  /** How far the last clear scene lies below the band edge. */
  below_edge: number | null;
  /** Test-season precision, recall and lead time of the shipped rule. */
  precision: number;
  recall: number;
  lead_days: number;
  /** Precision against picking fields at random (1 = no better). */
  lift: number;
  /** Plain-language note, saying that the alert is a hint with known precision. */
  note: string;
}

export interface WeatherSeries {
  source: string;
  resource: string;
  dates: string[];
  variables: Record<string, (number | null)[]>;
  units: Record<string, string>;
}

export interface SoilProfile {
  source: string;
  layers: {
    top_cm: number;
    bottom_cm: number;
    properties: Record<string, number>;
  }[];
  site: Record<string, number | string>;
  units: Record<string, string>;
}

export interface CropYear {
  year: number;
  snar_code: string | null;
  crop_name: string | null;
  crop_group: string | null;
  area_ha: number | null;
  organic: boolean | null;
}

export interface Context {
  lat: number;
  lon: number;
  weather: WeatherSeries[];
  soil: SoilProfile[];
  crops: CropYear[];
  derived: Record<string, (number | null)[]>;
  errors: Record<string, string>;
  attributions: string[];
}

export type ColourMode = "absolute" | "deviation";

/** The field centre's earlier seasons, as a season forecast would use them. */
export interface FieldHistory {
  lat: number;
  lon: number;
  metric: string;
  /** Clear Sentinel-2 scenes before the range start. */
  dates: string[];
  values: (number | null)[];
  /** AMA crop code by harvest year. */
  crops: Record<string, string>;
  /** Earlier seasons with a crop calendar and enough clear scenes to compare. */
  seasons: number;
  errors: Record<string, string>;
  attributions: string[];
}

/** Words and dates for the field outlook: events, crop dates, the departure alert. */

import type { CropDate, Forecast, OutlookEvent } from "./types";

export const EVENT_LABELS: Record<OutlookEvent["type"], string> = {
  cut: "Cut",
  harvest: "Harvest",
  resowing: "Re-sowing or bare field",
  unexplained_drop: "Unexplained drop",
};

/** Short marks on the curve, so several events stay legible side by side. */
export const EVENT_MARKS: Record<OutlookEvent["type"], string> = {
  cut: "C",
  harvest: "H",
  resowing: "R",
  unexplained_drop: "!",
};

export const REACTION_LABELS: Record<OutlookEvent["reaction"], string> = {
  restart: "forecast restarted from the new level",
  end: "season over, no forecast",
  flag: "flagged only: check the field",
};

export const CROP_DATE_LABELS: Record<CropDate["name"], string> = {
  peak: "Peak",
  maturity: "Maturity",
  harvest: "Harvest",
};

/** `2024-07-04` as `4 Jul 2024`. */
export function longDate(iso: string): string {
  const [year, month, day] = iso.split("-").map(Number);
  const name = new Date(Date.UTC(year, month - 1, day)).toLocaleString("en-GB", {
    month: "short",
    timeZone: "UTC",
  });
  return `${day} ${name} ${year}`;
}

/** The day the outlook stands on: its hindcast date, else the last clear scene it saw. */
export function outlookAsOf(
  forecast: Forecast,
  dates: string[],
  values: (number | null)[],
): string | null {
  if (forecast.hindcast_from) return forecast.hindcast_from;
  return dates.filter((_, i) => (values[i] ?? null) !== null).at(-1) ?? null;
}

/** What to say of a forecast made before any that was scored; null for the others. */
export function earlyLine(forecast: Forecast): string | null {
  if (!forecast.scored_from) return null;
  return (
    `Forecasts of this crop were scored from ${longDate(forecast.scored_from)} on. How well ` +
    "one made this early does is not known, and there is no hint yet whether the field runs " +
    "below it."
  );
}

/** Days between two ISO dates. */
export function daysBetween(from: string, to: string): number {
  return Math.round((Date.parse(to) - Date.parse(from)) / 86_400_000);
}

/**
 * A date's place on an index axis whose ticks are `dates`: fractional between two
 * neighbours, `null` outside the axis by more than half a step.
 */
export function indexOfDate(dates: string[], iso: string): number | null {
  if (dates.length === 0) return null;
  const time = Date.parse(iso);
  const times = dates.map((d) => Date.parse(d));
  const last = times.length - 1;
  const step = last > 0 ? (times[last] - times[0]) / last : 86_400_000;
  if (time < times[0] - step / 2 || time > times[last] + step / 2) return null;
  if (time <= times[0]) return 0;
  if (time >= times[last]) return last;
  let i = 0;
  while (times[i + 1] < time) i += 1;
  return i + (time - times[i]) / (times[i + 1] - times[i]);
}

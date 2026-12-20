/**
 * The field outlook beside the forecast: whether the season has ended, the departure
 * alert, the crop dates with their range, and the events read in the series.
 *
 * The alert's note, with its precision and recall, comes from the API with every
 * alert, so the numbers live in one place (the server) and cannot drift here.
 */

import type { ReactNode } from "react";

import type { Forecast } from "../lib/types";
import {
  CROP_DATE_LABELS,
  EVENT_LABELS,
  REACTION_LABELS,
  daysBetween,
  earlyLine,
  longDate,
} from "../lib/outlook";

export function OutlookPanel({
  forecast,
  asOf,
}: {
  forecast: Forecast;
  asOf: string | null;
}) {
  const { events, crop_dates: cropDates, alert, season_ended: ended } = forecast;
  const early = earlyLine(forecast);
  if (!events && !cropDates && !alert && !early) return null;

  return (
    <div
      style={{
        display: "flex",
        gap: "8px 24px",
        flexWrap: "wrap",
        alignItems: "flex-start",
        margin: "8px 0 0",
        fontSize: 12,
        color: "var(--text-secondary)",
      }}
    >
      {asOf && (
        <div style={{ width: "100%" }}>
          Field outlook as of{" "}
          <strong style={{ color: "var(--text-primary)" }}>
            {longDate(asOf)}
          </strong>
        </div>
      )}

      {ended && (
        <Block title="Season over">
          Harvest detected on {longDate(ended)}. There is nothing left to
          forecast.
        </Block>
      )}

      {early && (
        <Block title="Earlier than any tested forecast">
          <div style={{ maxWidth: 460 }}>{early}</div>
        </Block>
      )}

      {alert && (
        <Block
          title={
            alert.active
              ? "Hint: running below its forecast"
              : "No sign of running below its forecast"
          }
        >
          {/* The server writes the note, with the rule's precision and recall on
              the test seasons. One alert in five is right, so it is worded and coloured
              as a hint, not as a warning. */}
          <div style={{ maxWidth: 460 }}>{alert.note}</div>
        </Block>
      )}

      {cropDates && cropDates.length > 0 && (
        <Block title="Crop dates (10–90 % range)">
          <table style={{ borderCollapse: "collapse" }}>
            <tbody>
              {cropDates.map((d) => (
                <tr key={d.name}>
                  <td style={{ paddingRight: 10 }}>{CROP_DATE_LABELS[d.name]}</td>
                  <td
                    style={{
                      paddingRight: 10,
                      color: "var(--text-primary)",
                      fontVariantNumeric: "tabular-nums",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {longDate(d.expected)}
                  </td>
                  <td style={{ fontVariantNumeric: "tabular-nums" }}>
                    {d.earliest === d.latest
                      ? "observed"
                      : `${longDate(d.earliest)} – ${longDate(d.latest)} (−${daysBetween(
                          d.earliest,
                          d.expected,
                        )} / +${daysBetween(d.expected, d.latest)} days)`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Block>
      )}

      {events && (
        <Block title="Events this season">
          {events.length === 0 ? (
            "None detected."
          ) : (
            <ul style={{ margin: 0, paddingLeft: 16 }}>
              {events.map((e) => (
                <li key={`${e.type}-${e.occurred}`}>
                  <strong style={{ color: "var(--text-primary)" }}>
                    {EVENT_LABELS[e.type]}
                  </strong>{" "}
                  on {longDate(e.occurred)}, seen {longDate(e.detected)}:{" "}
                  {REACTION_LABELS[e.reaction]}
                </li>
              ))}
            </ul>
          )}
        </Block>
      )}
    </div>
  );
}

function Block({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  return (
    <section
      style={{
        borderLeft: "3px solid var(--border)",
        paddingLeft: 8,
      }}
    >
      <div
        style={{
          fontWeight: 600,
          color: "var(--text-primary)",
          marginBottom: 2,
        }}
      >
        {title}
      </div>
      {children}
    </section>
  );
}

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
  longDate,
} from "../lib/outlook";

export function OutlookPanel({ forecast }: { forecast: Forecast }) {
  const { events, crop_dates: cropDates, alert, season_ended: ended } = forecast;
  if (!events && !cropDates && !alert) return null;

  return (
    <div
      style={{
        display: "flex",
        gap: 24,
        flexWrap: "wrap",
        alignItems: "flex-start",
        margin: "8px 0 0",
        fontSize: 12,
        color: "var(--text-secondary)",
      }}
    >
      {ended && (
        <Block title="Season over">
          Harvest detected on {longDate(ended)}. There is nothing left to
          forecast.
        </Block>
      )}

      {alert && (
        <Block
          title={alert.active ? "Departure alert" : "No departure alert"}
          accent={alert.active ? "var(--status-critical)" : undefined}
        >
          {/* The server writes the note, with the rule's precision and recall on
              the test seasons: the alert is a hint with known precision. */}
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
  accent,
  children,
}: {
  title: string;
  accent?: string;
  children: ReactNode;
}) {
  return (
    <section
      style={{
        borderLeft: `3px solid ${accent ?? "var(--border)"}`,
        paddingLeft: 8,
      }}
    >
      <div
        style={{
          fontWeight: 600,
          color: accent ?? "var(--text-primary)",
          marginBottom: 2,
        }}
      >
        {title}
      </div>
      {children}
    </section>
  );
}

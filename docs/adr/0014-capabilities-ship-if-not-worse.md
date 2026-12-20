# ADR-0014: Capabilities ship if not worse; features and methods still need a gain

Status: accepted — 2026-12-13 (v3 practical package, Q10)

## Context

ADR-0006 and the v2 spec ship a feature or method only with a significant pooled gain
on the test seasons and no crop significantly worse, and data if it is not
significantly worse. v3 brings changes of a third kind. A forecast from any day, and a
forecast that restarts after a management event, do not make the model more accurate
on the old forecast dates. They make it usable on days and fields where it was not
used before. Requiring a gain for them would make a useful capability wait on an
accuracy effect it was never meant to have. Dropping the bar altogether would let
model changes in under the same label.

## Decision

Three kinds of change, three rules, all on the paired bootstrap over field-seasons of
ADR-0006 (fit 2019–2023, test 2024–2026):

- **Capability** (forecast from any day, restart after events): ships if it is not
  significantly worse than the shipped model on all grid origins **and** on the
  shipped model's old forecast dates, and no crop is significantly worse. No gain is
  required.
- **Feature or method** (a correction input, a fine-tune, a learned event detector, a
  new band method): a significant pooled gain and no crop significantly worse, as in
  ADR-0006.
- **Data** (more fields, more seasons): not significantly worse.

A change that is both, such as a capability that needs a new band method, is judged
part by part, each by its own rule.

## Consequences

The old forecast dates stay a guard. The figures published for v1 and v2 cannot
silently get worse behind a new headline figure on all origins. What counts as a
capability has to be named in the spec before the run, not after.

How the rule came out for each change of the v3 practical package is in
[ADR-0016](0016-v3-practical-ships-a-field-outlook-around-v2s-model.md).

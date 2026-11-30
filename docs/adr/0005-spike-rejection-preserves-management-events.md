# ADR-0005: Reject atmospheric spikes, preserve management steps

Status: accepted — 2026-08-22

## Context

SCL catches obvious cloud but lets thin haze through. A real case from the Marchfeld,
2024-04-09: blue reflectance jumped from 0.011 to 0.079 and red from 0.018 to 0.101
while NIR barely moved — an unmistakable aerosol signature that SCL labelled
VEGETATION. The retrieved LAI dropped from 3.5 to 2.0 and recovered to 2.9 three days
later.

The difficulty is that cropland series also contain genuine discontinuities of the
same magnitude. At the Machland point in 2024 a cover crop was ploughed under in late
April (LAI 2.9 → 0.26) and silage maize was harvested in early September (LAI 2.7 →
0.29). Those events are the most informative content in the series. A filter that
removed them would delete precisely what a growth model must learn.

## Decision

Reject a point only when both hold:

1. it departs from the mean of its two nearest *observed* neighbours by more than a
   per-variable absolute threshold, set at that variable's own retrieval noise
   (1.0 for LAI, 0.08 for the normalised indices), and
2. that departure exceeds 1.3 times the gap between those two neighbours.

Condition 2 is the discriminator. A spike has neighbours that agree with each other
and disagree with it; a step has neighbours that disagree with each other. On the
measured Austrian series a haze spike scores about 2.0 on that ratio and a harvest
step about 0.5.

Rejected points become NaN rather than interpolated values.

## Consequences

Both real events above survive the filter and the haze pixel does not. Tests in
`tests/test_quality.py` pin the actual series rather than synthetic ones.

A textbook Hampel filter on raw values was tried first and does not work here, for
two compounding reasons. It masks itself — a single spike contributes three large
residuals, inflating the robust scale meant to detect it — and a steeply growing
canopy has genuine curvature that inflates it further. On the real haze case the
adaptive threshold came out at 2.04 against a deviation of 1.58, so the outlier
survived. Hence the fixed per-variable threshold: since each variable's usable range
is known, naming the number is both simpler and more reliable than estimating it.

The filter runs before binning. At native acquisition spacing a spike sits between
two good observations; after binning it may be alone in its bin with no neighbours to
be judged against.

Endpoints are never flagged, having no neighbour pair. Rare spikes at the very start
or end of a series therefore survive.

Setting the threshold at retrieval noise means small contaminations pass. That is
deliberate: with LAI retrieval RMSE around 1.0, a smaller threshold cannot separate
contamination from ordinary scatter and would start deleting real observations, which
are already scarce.

# ADR-0004: Forecast LAI and CIre, not NDVI alone

Status: accepted — 2026-08-22

## Context

The obvious target for a vegetation growth model is NDVI, and most of the literature
uses it. But NDVI saturates: once a canopy closes, further growth barely moves it.
That saturation sits exactly in the mid-season phase whose dynamics we want to
predict.

Measured on 54 cloud-free observations at two verified Austrian arable points
(`scripts/evaluate_indices.py`), using the share of each variable's 5–95 percentile
spread still used at LAI > 2:

| | r²(LAI) | share of spread retained in dense canopy |
|---|---|---|
| gcvi | 0.932 | 0.732 |
| cire | 0.960 | 0.711 |
| lai | 1.000 | 0.691 |
| ireci | 0.974 | 0.661 |
| ndre | 0.843 | 0.394 |
| evi | 0.838 | 0.349 |
| **ndvi** | 0.777 | **0.234** |

The split is not index-by-index, it is structural: every unbounded ratio scores
0.64–0.73, every normalised difference 0.23–0.39. NDVI is last in the whole field.

Concretely, on a maize stand between 23 June and 23 July 2024, NDVI moved from 0.728
to 0.843 (+16 %) while LAI went 1.577 to 3.166 (+101 %). The canopy doubled; NDVI
registered a sixth.

## Decision

Forecast **LAI**, **CIre** and **NDVI**, in that order of priority.

* **LAI** is a physical quantity with a defined unit, retrieved by inverting PROSAIL
  through ESA's S2ToolBox networks. It saturates least.
* **CIre** is the best cheap proxy: r² = 0.96 against LAI from two bands, no geometry
  and no domain checks. If only one index were allowed, it would be this one.
* **NDVI** is kept despite being the worst performer, because every published
  benchmark uses it. Dropping it would make our results incomparable with the field.

Everything else — NDMI, NDWI, GCVI, IRECI, FAPAR, the raw bands — becomes a
covariate rather than a target.

## Consequences

Retrieving LAI pulls in the biophysical module and its dependency on the 20 m bands
and the STAC viewing geometry. Observations lacking either yield no LAI, so the LAI
series is slightly sparser than the NDVI series.

LAI's absolute accuracy is limited: the networks are trained on generic crop canopies
rather than calibrated per crop, and validation studies report RMSE around 0.5–1.0
over cropland. Dynamics are reliable, absolute values indicative. For time-series
forecasting that is the right trade, but it rules out quoting an absolute yield in
t/ha without local calibration.

Forecasting the eight raw bands directly was considered and rejected as a target,
though they remain available as covariates. Band predictions are uninterpretable,
incomparable with any published work, and would train the model to reproduce
residual atmospheric and BRDF artefacts that cancel in ratios. Because targets are a
`FeatureSpec` field, testing that belief costs one line.

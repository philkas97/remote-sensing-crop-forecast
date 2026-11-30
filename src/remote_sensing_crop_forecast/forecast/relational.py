"""Scoring a forecast on the differences *inside* a field, not on its level.

Every metric in `forecast.metrics` asks the same question: how far is the prediction
from the truth. For a decision taken on one field that is the wrong question. A
forecast that is half a LAI unit too high everywhere, or whose senescence is too
shallow everywhere, still answers "which part of this field goes first, and how much
earlier" — and that is what a variable-rate application or a harvest order is
actually decided on.

So these functions strip the level and score what is left:

* the **anomaly** — each zone minus the field mean at the same step — is the pattern
  the level-based metrics throw away, and `anomaly_mae` scores it directly. Its null
  model is a uniform field, so the skill against that null is the whole question in
  one number: does the forecast know anything about *where* in the field it is?
* the **ordering** — `rank_agreement` and `pair_sign_agreement` ask only whether the
  zones come out in the right order, which survives any monotone distortion of the
  level.
* the **spread** — `spread_ratio` says whether the differences are the right size,
  because an order can be right while the model flattens the field to nothing.
* the **timing** — `senescence_step` dates each zone's decline, so a report can ask
  whether the weak zone was predicted to turn first, which is the agronomic claim.

All of them take `(n_zones, n_steps)` arrays, zones in a fixed order (weakest first),
and treat NaN as "not observed" rather than as a value.
"""

from __future__ import annotations

import numpy as np

#: Fraction of a zone's own peak that counts as the start of senescence.
DEFAULT_SENESCENCE_FRACTION = 0.5


def _finite_columns(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Steps where every zone has both a truth and a prediction.

    Whole columns, not individual cells: an anomaly, a rank and a spread are all
    statements about the zones *at one step* relative to each other, so a step with a
    missing zone would compare a five-zone field against a four-zone one.
    """
    both = np.isfinite(truth) & np.isfinite(prediction)
    return both.all(axis=0)


def anomaly(values: np.ndarray) -> np.ndarray:
    """Each zone minus the mean over zones at the same step."""
    return values - np.nanmean(values, axis=0, keepdims=True)


def anomaly_mae(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Mean absolute error of the within-field pattern, level removed from both.

    This is the metric the whole test exists for: a constant offset between forecast
    and truth cancels, and what is scored is whether the zones are placed correctly
    relative to one another.
    """
    keep = _finite_columns(truth, prediction)
    if not keep.any():
        return float("nan")
    return float(np.mean(np.abs(anomaly(truth[:, keep]) - anomaly(prediction[:, keep]))))


def uniform_anomaly_mae(truth: np.ndarray, prediction: np.ndarray) -> float:
    """The same score for a forecast that says the field is uniform.

    The null model. Anything that cannot beat it has learned nothing about the field's
    interior, however good its level looks.
    """
    keep = _finite_columns(truth, prediction)
    if not keep.any():
        return float("nan")
    return float(np.mean(np.abs(anomaly(truth[:, keep]))))


def anomaly_skill(truth: np.ndarray, prediction: np.ndarray) -> float:
    """Relative improvement of `anomaly_mae` over the uniform-field null, in percent."""
    null = uniform_anomaly_mae(truth, prediction)
    scored = anomaly_mae(truth, prediction)
    if not np.isfinite(null) or null <= 0 or not np.isfinite(scored):
        return float("nan")
    return float(100.0 * (null - scored) / null)


def _rank(values: np.ndarray) -> np.ndarray:
    """Average ranks, so tied zones do not fabricate an ordering."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=float)
    ranks[order] = np.arange(values.size, dtype=float)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    for index in np.flatnonzero(counts > 1):
        tied = inverse == index
        ranks[tied] = ranks[tied].mean()
    return ranks


def rank_agreement(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Spearman correlation between the zone orderings, per step.

    Implemented here rather than pulled from scipy: it is Pearson on ranks over five
    numbers, and the project has no scipy dependency to add for it.
    """
    keep = _finite_columns(truth, prediction)
    out = np.full(truth.shape[1], np.nan)
    for step in np.flatnonzero(keep):
        a, b = _rank(truth[:, step]), _rank(prediction[:, step])
        sa, sb = a.std(), b.std()
        if sa == 0 or sb == 0:
            continue
        out[step] = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
    return out


def pair_sign_agreement(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Share of zone pairs whose ordering is predicted correctly, per step.

    More honest than a correlation on five points, and it is the form the question is
    asked in: is zone 1 below zone 5 here, yes or no. Pairs that are tied in the truth
    are skipped rather than counted as a win.
    """
    keep = _finite_columns(truth, prediction)
    n_zones = truth.shape[0]
    out = np.full(truth.shape[1], np.nan)
    for step in np.flatnonzero(keep):
        hits = 0
        total = 0
        for i in range(n_zones):
            for j in range(i + 1, n_zones):
                difference = truth[i, step] - truth[j, step]
                if difference == 0:
                    continue
                total += 1
                if np.sign(difference) == np.sign(prediction[i, step] - prediction[j, step]):
                    hits += 1
        if total:
            out[step] = hits / total
    return out


def spread_ratio(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Predicted zone spread over observed zone spread, per step.

    1.0 is a forecast that keeps the field as varied as it is; below 1 it flattens the
    field towards its mean, above 1 it exaggerates. The order can be perfect while
    this number is 0.2, which would be a forecast that knows the ranking and denies
    the magnitude.
    """
    keep = _finite_columns(truth, prediction)
    out = np.full(truth.shape[1], np.nan)
    for step in np.flatnonzero(keep):
        observed = truth[:, step].max() - truth[:, step].min()
        if observed <= 0:
            continue
        out[step] = (prediction[:, step].max() - prediction[:, step].min()) / observed
    return out


def senescence_step(
    values: np.ndarray, fraction: float = DEFAULT_SENESCENCE_FRACTION
) -> np.ndarray:
    """First step at which each zone falls below `fraction` of its own peak.

    Its own peak, not the field's: the question is when *this* zone turns, and a weak
    zone that never reaches the field's maximum would otherwise look as if it had
    senesced from the start. Linear interpolation between the bracketing steps, so the
    answer is not quantised to the 5-day grid. NaN when the zone never falls that far
    inside the window, which is a real state — the stand was still standing at the end.
    """
    out = np.full(values.shape[0], np.nan)
    for zone in range(values.shape[0]):
        series = values[zone]
        finite = np.flatnonzero(np.isfinite(series))
        if finite.size < 2:
            continue
        peak_index = finite[np.argmax(series[finite])]
        threshold = series[peak_index] * fraction
        after = finite[finite > peak_index]
        below = after[series[after] < threshold]
        if below.size == 0:
            continue
        first = below[0]
        previous = after[after < first]
        if previous.size == 0:
            out[zone] = float(first)
            continue
        last_above = previous[-1]
        span = series[last_above] - series[first]
        if span <= 0:
            out[zone] = float(first)
            continue
        share = (series[last_above] - threshold) / span
        out[zone] = float(last_above + share * (first - last_above))
    return out


def _turn_agreement(truth_turn: np.ndarray, predicted_turn: np.ndarray, both: np.ndarray) -> float:
    """Spearman between the zones' observed and predicted turning points.

    Fewer than two zones that actually turned inside the window leaves nothing to
    order, which is a normal outcome for an April forecast: most of its horizon is
    the stand still building.
    """
    if both.sum() < 2:
        return float("nan")
    scored = rank_agreement(truth_turn[both][:, None], predicted_turn[both][:, None])
    return float(scored[0])


def summarise(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    """Every relational metric for one window, as one flat record."""
    ranks = rank_agreement(truth, prediction)
    pairs = pair_sign_agreement(truth, prediction)
    spread = spread_ratio(truth, prediction)
    truth_turn = senescence_step(truth)
    predicted_turn = senescence_step(prediction)
    both_turn = np.isfinite(truth_turn) & np.isfinite(predicted_turn)

    return {
        "anomaly_mae": anomaly_mae(truth, prediction),
        "uniform_anomaly_mae": uniform_anomaly_mae(truth, prediction),
        "anomaly_skill_pct": anomaly_skill(truth, prediction),
        "rank_agreement": float(np.nanmean(ranks)) if np.isfinite(ranks).any() else float("nan"),
        "pair_sign_agreement": float(np.nanmean(pairs))
        if np.isfinite(pairs).any()
        else float("nan"),
        "spread_ratio": float(np.nanmean(spread)) if np.isfinite(spread).any() else float("nan"),
        "n_scored_steps": int(_finite_columns(truth, prediction).sum()),
        "senescence_rank_agreement": _turn_agreement(truth_turn, predicted_turn, both_turn),
        "senescence_spread_steps": (
            float(np.nanmax(truth_turn) - np.nanmin(truth_turn))
            if np.isfinite(truth_turn).sum() >= 2
            else float("nan")
        ),
        "senescence_spread_steps_predicted": (
            float(np.nanmax(predicted_turn) - np.nanmin(predicted_turn))
            if np.isfinite(predicted_turn).sum() >= 2
            else float("nan")
        ),
    }


__all__ = [
    "DEFAULT_SENESCENCE_FRACTION",
    "anomaly",
    "anomaly_mae",
    "anomaly_skill",
    "pair_sign_agreement",
    "rank_agreement",
    "senescence_step",
    "spread_ratio",
    "summarise",
    "uniform_anomaly_mae",
]

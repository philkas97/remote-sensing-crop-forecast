"""Per-window normalisation, fitted on the context only.

The rule that matters: statistics come from the context window, never from the
horizon. Fitting a scaler on the full window leaks the answer — the model learns the
horizon's mean and standard deviation before predicting it, and backtest scores come
out flattering and wrong.

Standardisation is followed by an `arcsinh` squash, which behaves like the identity
near zero and like a log in the tails. Vegetation series carry occasional
undetected-cloud spikes, and this keeps one bad pixel from dominating a window
without discarding it.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

#: Guards against dividing by the standard deviation of a constant series, which is
#: common here: a fallow point's NDVI barely moves for weeks.
_MIN_SCALE = 1e-6


@dataclass(frozen=True)
class Scaler:
    """Per-channel centre and scale, plus the squash flag used to fit them."""

    centre: np.ndarray
    scale: np.ndarray
    squash: bool

    @classmethod
    def fit(cls, context: np.ndarray, squash: bool = True) -> Scaler:
        """Fit on a `(channels, context_length)` block, ignoring NaN.

        NaN is expected rather than exceptional: cloud gaps are the normal state of
        an optical vegetation series, so the statistics are taken over whatever is
        actually observed.
        """
        if context.ndim != 2:
            raise ValueError(f"expected (channels, time), got shape {context.shape}")

        with warnings.catch_warnings():
            # An all-NaN channel is expected, not exceptional: a variable can be
            # absent for a whole window. numpy warns and returns NaN; we substitute
            # neutral values just below, so the warning is noise.
            warnings.simplefilter("ignore", RuntimeWarning)
            centre = np.nanmean(context, axis=1, keepdims=True)
            scale = np.nanstd(context, axis=1, keepdims=True)

        # An all-NaN channel yields NaN statistics; neutral values keep it harmless
        # instead of poisoning every other channel through the network.
        centre = np.nan_to_num(centre, nan=0.0)
        scale = np.nan_to_num(scale, nan=1.0)
        scale = np.where(scale < _MIN_SCALE, 1.0, scale)

        return cls(centre=centre, scale=scale, squash=squash)

    def transform(self, values: np.ndarray) -> np.ndarray:
        standardised = (values - self.centre) / self.scale
        result = np.arcsinh(standardised) if self.squash else standardised
        return np.asarray(result, dtype=float)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        """Map model output back to physical units.

        Broadcasts over a leading quantile axis, so `(channels, quantiles, horizon)`
        inverts as readily as `(channels, horizon)`.
        """
        unsquashed = np.sinh(values) if self.squash else values
        centre, scale = self.centre, self.scale
        if unsquashed.ndim == 3:
            centre = centre[:, None, :]
            scale = scale[:, None, :]
        return np.asarray(unsquashed * scale + centre, dtype=float)


__all__ = ["Scaler"]

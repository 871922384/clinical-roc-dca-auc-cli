"""Net reclassification improvement (NRI) and integrated discrimination
improvement (IDI).

The formulas are exactly those of ``Hmisc::improveProb``, which is the
function called by ``PredictABEL::reclassification``:

* continuous NRI compares the direction of change in predicted risk for
  events and non-events, with the asymptotic variance of Pencina et al.;
* categorical NRI applies the same construction to the change in risk
  category (categories are ranked from lowest to highest risk);
* IDI is the difference in mean risk change between events and non-events,
  with a two-sample variance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Hashable, Sequence

import numpy as np

from ._stats import norm_ppf, two_sided_p

__all__ = [
    "NRResult",
    "IDIResult",
    "nri_continuous",
    "nri_categorical",
    "idi",
]


def _binary(y_true: Sequence[float]) -> np.ndarray:
    y = np.asarray(y_true, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y_true must be a non-empty one-dimensional array")
    if not np.all(np.isin(np.unique(y), (0.0, 1.0))):
        raise ValueError("y_true must contain only 0/1 labels")
    return y.astype(int)


def _probabilities(values: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(array < 0.0) or np.any(array > 1.0):
        raise ValueError(f"{name} must lie in [0, 1]")
    return array


def _paired_inputs(
    y_true: Sequence[float], old: Sequence[float], new: Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = _binary(y_true)
    old_array = _probabilities(old, "old")
    new_array = _probabilities(new, "new")
    if y.size != old_array.size or y.size != new_array.size:
        raise ValueError("y_true, old and new must have the same length")
    if int((y == 1).sum()) < 2 or int((y == 0).sum()) < 2:
        raise ValueError("at least two events and two non-events are required")
    return y, old_array, new_array


def _z_and_p(estimate: float, se: float) -> tuple[float, float]:
    if not math.isfinite(se) or se < 0:
        return math.nan, math.nan
    if se == 0.0:
        if estimate == 0.0:
            return 0.0, 1.0
        return math.copysign(math.inf, estimate), 0.0
    z = estimate / se
    return z, two_sided_p(z)


@dataclass(frozen=True)
class NRResult:
    """Net reclassification improvement with asymptotic inference."""

    method: str
    nri: float
    nri_events: float
    nri_non_events: float
    se: float
    z: float
    p_value: float
    ci_lower: float
    ci_upper: float
    alpha: float
    n_events: int
    n_non_events: int
    up_events: int
    down_events: int
    up_non_events: int
    down_non_events: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "nri": self.nri,
            "nri_events": self.nri_events,
            "nri_non_events": self.nri_non_events,
            "se": self.se,
            "z": self.z,
            "p_value": self.p_value,
            "ci_level": 1.0 - self.alpha,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "n_events": self.n_events,
            "n_non_events": self.n_non_events,
            "up_events": self.up_events,
            "down_events": self.down_events,
            "up_non_events": self.up_non_events,
            "down_non_events": self.down_non_events,
        }


@dataclass(frozen=True)
class IDIResult:
    """Integrated discrimination improvement with asymptotic inference."""

    idi: float
    mean_change_events: float
    mean_change_non_events: float
    se: float
    z: float
    p_value: float
    ci_lower: float
    ci_upper: float
    alpha: float
    n_events: int
    n_non_events: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "idi": self.idi,
            "mean_change_events": self.mean_change_events,
            "mean_change_non_events": self.mean_change_non_events,
            "se": self.se,
            "z": self.z,
            "p_value": self.p_value,
            "ci_level": 1.0 - self.alpha,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "n_events": self.n_events,
            "n_non_events": self.n_non_events,
        }


def _nri_from_direction(
    d: np.ndarray,
    y: np.ndarray,
    *,
    method: str,
    alpha: float,
) -> NRResult:
    events = y == 1
    non_events = y == 0
    n_events = int(events.sum())
    n_non_events = int(non_events.sum())

    up_events = int(np.count_nonzero(d[events] > 0))
    down_events = int(np.count_nonzero(d[events] < 0))
    up_non_events = int(np.count_nonzero(d[non_events] > 0))
    down_non_events = int(np.count_nonzero(d[non_events] < 0))

    nri_events = (up_events - down_events) / n_events
    nri_non_events = (down_non_events - up_non_events) / n_non_events
    nri = nri_events + nri_non_events

    variance_events = (
        (up_events + down_events) / n_events**2
        - (up_events - down_events) ** 2 / n_events**3
    )
    variance_non_events = (
        (down_non_events + up_non_events) / n_non_events**2
        - (down_non_events - up_non_events) ** 2 / n_non_events**3
    )
    variance = variance_events + variance_non_events
    se = math.sqrt(variance) if variance >= 0 else math.nan
    z, p_value = _z_and_p(nri, se)
    if math.isfinite(se):
        half = norm_ppf(1.0 - alpha / 2.0) * se
        ci_lower, ci_upper = nri - half, nri + half
    else:
        ci_lower = ci_upper = math.nan

    return NRResult(
        method=method,
        nri=nri,
        nri_events=nri_events,
        nri_non_events=nri_non_events,
        se=se,
        z=z,
        p_value=p_value,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=alpha,
        n_events=n_events,
        n_non_events=n_non_events,
        up_events=up_events,
        down_events=down_events,
        up_non_events=up_non_events,
        down_non_events=down_non_events,
    )


def nri_continuous(
    y_true: Sequence[float],
    old: Sequence[float],
    new: Sequence[float],
    *,
    alpha: float = 0.05,
) -> NRResult:
    """Continuous (category-free) NRI for two predicted-risk vectors."""
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    y, old_array, new_array = _paired_inputs(y_true, old, new)
    return _nri_from_direction(
        new_array - old_array, y, method="continuous", alpha=float(alpha)
    )


def _category_codes(
    old: Sequence[Hashable],
    new: Sequence[Hashable],
    levels: Sequence[Hashable] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[Hashable]]:
    old_values = list(old)
    new_values = list(new)
    if len(old_values) != len(new_values):
        raise ValueError("old and new categories must have the same length")
    if not old_values:
        raise ValueError("category vectors must not be empty")
    if levels is None:
        try:
            ordered = sorted(set(old_values) | set(new_values))
        except TypeError as exc:  # pragma: no cover - defensive
            raise ValueError("categories must be mutually comparable") from exc
    else:
        ordered = list(levels)
        if len(set(ordered)) != len(ordered):
            raise ValueError("levels must be unique")
        observed = set(old_values) | set(new_values)
        missing = observed.difference(ordered)
        if missing:
            raise ValueError(
                f"categories {sorted(map(str, missing))} are not in levels"
            )
    lookup = {level: index for index, level in enumerate(ordered)}
    old_codes = np.array([lookup[value] for value in old_values], dtype=int)
    new_codes = np.array([lookup[value] for value in new_values], dtype=int)
    return old_codes, new_codes, ordered


def nri_categorical(
    y_true: Sequence[float],
    old_categories: Sequence[Hashable],
    new_categories: Sequence[Hashable],
    *,
    levels: Sequence[Hashable] | None = None,
    alpha: float = 0.05,
) -> NRResult:
    """Categorical NRI based on upward/downward movement between risk groups.

    Categories are ranked from lowest to highest risk.  This reproduces the
    ``PredictABEL::reclassification`` construction, which feeds category ranks
    (scaled to ``[0, 1]``) into ``Hmisc::improveProb``.

    When the labels are not naturally ordered (for example ``"low"``,
    ``"medium"``, ``"high"``) pass ``levels`` in increasing risk order;
    otherwise the sorted unique values are used.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    y = _binary(y_true)
    old_codes, new_codes, _ = _category_codes(old_categories, new_categories, levels)
    if y.size != old_codes.size:
        raise ValueError("y_true and categories must have the same length")
    if int((y == 1).sum()) < 2 or int((y == 0).sum()) < 2:
        raise ValueError("at least two events and two non-events are required")
    return _nri_from_direction(
        (new_codes - old_codes).astype(float),
        y,
        method="categorical",
        alpha=float(alpha),
    )


def idi(
    y_true: Sequence[float],
    old: Sequence[float],
    new: Sequence[float],
    *,
    alpha: float = 0.05,
) -> IDIResult:
    """Integrated discrimination improvement for two risk vectors."""
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    y, old_array, new_array = _paired_inputs(y_true, old, new)
    change = new_array - old_array
    events = change[y == 1]
    non_events = change[y == 0]
    mean_events = float(events.mean())
    mean_non_events = float(non_events.mean())
    estimate = mean_events - mean_non_events
    variance = float(np.var(events, ddof=1) / events.size + np.var(non_events, ddof=1) / non_events.size)
    se = math.sqrt(variance) if variance >= 0 else math.nan
    z, p_value = _z_and_p(estimate, se)
    if math.isfinite(se):
        half = norm_ppf(1.0 - alpha / 2.0) * se
        ci_lower, ci_upper = estimate - half, estimate + half
    else:
        ci_lower = ci_upper = math.nan
    return IDIResult(
        idi=estimate,
        mean_change_events=mean_events,
        mean_change_non_events=mean_non_events,
        se=se,
        z=z,
        p_value=p_value,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=float(alpha),
        n_events=int(events.size),
        n_non_events=int(non_events.size),
    )

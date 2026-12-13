"""Empirical ROC curves and the exact DeLong variance.

The implementation follows the conventions of ``pROC`` 1.19.1:

* thresholds are the midpoints between adjacent sorted unique scores, with
  ``-Inf`` and ``+Inf`` at the ends;
* for ``direction="greater"`` a subject is classified positive when
  ``score >= threshold``; for ``direction="less"`` when ``score <= threshold``;
* the area under the curve is the trapezoidal area over the empirical operating
  points, which is identical to the Mann-Whitney statistic with mid-ranks for
  ties;
* the variance is DeLong's placement-value variance with ``n - 1``
  denominators, and the confidence interval is the normal interval clamped to
  ``[0, 1]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ._stats import (
    clamp01,
    norm_cdf,
    norm_ppf,
    norm_sf,
    t_cdf,
    t_ppf,
    t_sf,
    t_two_sided_p,
    two_sided_p,
)

__all__ = [
    "ROCResult",
    "DeLongTestResult",
    "roc_curve",
    "delong_placements",
    "delong_test",
]


def _as_float_array(values: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    return array


def _binary_labels(y_true: Sequence[float]) -> np.ndarray:
    y = np.asarray(y_true, dtype=float)
    if y.ndim != 1:
        raise ValueError("y_true must be one-dimensional")
    if y.size == 0:
        raise ValueError("y_true must not be empty")
    unique = np.unique(y)
    if not np.all(np.isin(unique, (0.0, 1.0))):
        raise ValueError("y_true must contain only 0/1 (or False/True) labels")
    return y.astype(int)


def _thresholds(scores: np.ndarray, direction: str) -> np.ndarray:
    """pROC-style threshold grid (midpoints between sorted unique values).

    The grid is ordered from the most inclusive threshold (where every
    subject is predicted positive) to the strictest, matching ``pROC``.
    """
    unique = np.unique(scores)
    if unique.size == 1:
        mids = np.empty(0, dtype=float)
    else:
        mids = (unique[:-1] + unique[1:]) / 2.0
    grid = np.concatenate(([-math.inf], mids, [math.inf]))
    if direction == "less":
        grid = grid[::-1]
    return grid


def _operating_points(
    y: np.ndarray, scores: np.ndarray, direction: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    thresholds = _thresholds(scores, direction)
    cases = y == 1
    controls = y == 0
    n_cases = int(cases.sum())
    n_controls = int(controls.sum())
    sensitivities = np.empty(thresholds.size, dtype=float)
    specificities = np.empty(thresholds.size, dtype=float)
    if direction == "greater":
        for index, threshold in enumerate(thresholds):
            positive = scores >= threshold
            sensitivities[index] = np.count_nonzero(positive & cases) / n_cases
            specificities[index] = np.count_nonzero(~positive & controls) / n_controls
    else:
        for index, threshold in enumerate(thresholds):
            positive = scores <= threshold
            sensitivities[index] = np.count_nonzero(positive & cases) / n_cases
            specificities[index] = np.count_nonzero(~positive & controls) / n_controls
    return thresholds, sensitivities, specificities


def _trapezoid_auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    # Several thresholds can share the same false-positive rate while the
    # sensitivity still changes.  Sorting by ``(fpr, tpr)`` walks the upper
    # envelope of the empirical ROC, so the zero-width vertical steps never
    # subtract area; the result then equals the Mann-Whitney statistic.
    order = np.lexsort((tpr, fpr))
    x = fpr[order]
    y = tpr[order]
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2.0))


@dataclass(frozen=True)
class ROCResult:
    """An empirical ROC curve together with its DeLong variance.

    Attributes
    ----------
    thresholds:
        Score cut-offs in ``pROC`` order, from the most inclusive threshold
        (every subject predicted positive) to the strictest, always including
        both infinities.  For ``direction="greater"`` this is increasing; for
        ``direction="less"`` it is decreasing.
    sensitivities, specificities:
        Operating characteristics at each threshold.
    auc:
        Trapezoidal area under the empirical ROC curve.
    variance:
        DeLong placement-value variance of ``auc``.
    """

    thresholds: np.ndarray
    sensitivities: np.ndarray
    specificities: np.ndarray
    auc: float
    variance: float
    n_cases: int
    n_controls: int
    direction: str
    alpha: float
    y_true: np.ndarray
    scores: np.ndarray

    @property
    def tpr(self) -> np.ndarray:
        """True-positive rate at each threshold (alias of sensitivity)."""
        return self.sensitivities

    @property
    def fpr(self) -> np.ndarray:
        """False-positive rate at each threshold (``1 - specificity``)."""
        return 1.0 - self.specificities

    @property
    def se(self) -> float:
        """Standard error of the AUC."""
        return math.sqrt(self.variance) if self.variance >= 0 else math.nan

    def ci(self, alpha: float | None = None) -> tuple[float, float]:
        """Normal (DeLong) confidence interval for the AUC."""
        level = self.alpha if alpha is None else float(alpha)
        if not 0.0 < level < 1.0:
            raise ValueError("alpha must lie strictly between 0 and 1")
        if not math.isfinite(self.variance) or self.variance < 0:
            return (math.nan, math.nan)
        half = norm_ppf(1.0 - level / 2.0) * math.sqrt(self.variance)
        return (clamp01(self.auc - half), clamp01(self.auc + half))

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary (operating points are summarised)."""
        lower, upper = self.ci()
        return {
            "direction": self.direction,
            "n_cases": self.n_cases,
            "n_controls": self.n_controls,
            "auc": self.auc,
            "se": self.se,
            "variance": self.variance,
            "ci_level": 1.0 - self.alpha,
            "ci_lower": lower,
            "ci_upper": upper,
            "n_thresholds": int(self.thresholds.size),
        }


def delong_placements(roc: ROCResult) -> tuple[np.ndarray, np.ndarray]:
    """Return DeLong placement values for cases and controls.

    ``v10[i]`` is the proportion of controls that case ``i`` outranks (ties
    count one half); ``v01[j]`` is the proportion of cases that outrank control
    ``j``.  ``mean(v10) == auc`` and ``mean(v01) == 1 - auc``.
    """
    y = roc.y_true
    scores = roc.scores
    cases = scores[y == 1]
    controls = scores[y == 0]
    if cases.size == 0 or controls.size == 0:
        raise ValueError("both cases and controls are required")
    if roc.direction == "greater":
        greater = cases[:, None] > controls[None, :]
    else:
        greater = cases[:, None] < controls[None, :]
    equal = cases[:, None] == controls[None, :]
    psi = greater.astype(float) + 0.5 * equal.astype(float)
    v10 = psi.mean(axis=1)
    v01 = psi.mean(axis=0)
    return v10, v01


@dataclass(frozen=True)
class DeLongTestResult:
    """Paired (or unpaired) DeLong comparison of two ROC curves."""

    auc_old: float
    auc_new: float
    difference: float
    se: float
    z: float
    p_value: float
    ci_lower: float
    ci_upper: float
    alpha: float
    paired: bool
    alternative: str
    correlation: float | None = None
    df: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "DeLong",
            "paired": self.paired,
            "alternative": self.alternative,
            "auc_old": self.auc_old,
            "auc_new": self.auc_new,
            "difference": self.difference,
            "se": self.se,
            "statistic": self.z,
            "df": self.df,
            "z": self.z,
            "p_value": self.p_value,
            "ci_level": 1.0 - self.alpha,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "correlation": self.correlation,
        }


def roc_curve(
    y_true: Sequence[float],
    scores: Sequence[float],
    *,
    direction: str = "greater",
    alpha: float = 0.05,
    dropna: bool = True,
) -> ROCResult:
    """Build an empirical ROC curve and compute the DeLong variance.

    Parameters
    ----------
    y_true:
        Binary outcome coded ``1`` for cases and ``0`` for controls.
    scores:
        Continuous or ordinal score; larger values mean "more likely a case"
        when ``direction="greater"``.
    direction:
        ``"greater"`` (default) or ``"less"``.
    alpha:
        Default significance level for :meth:`ROCResult.ci`.
    dropna:
        Drop pairs where either value is non-finite.
    """
    if direction not in ("greater", "less"):
        raise ValueError("direction must be 'greater' or 'less'")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")

    y = _binary_labels(y_true)
    score_array = _as_float_array(scores, "scores")
    if y.size != score_array.size:
        raise ValueError("y_true and scores must have the same length")

    if dropna:
        keep = np.isfinite(score_array)
        y = y[keep]
        score_array = score_array[keep]
    elif not np.all(np.isfinite(score_array)):
        raise ValueError("scores contain non-finite values")

    if y.size == 0:
        raise ValueError("no complete observations remain")
    n_cases = int((y == 1).sum())
    n_controls = int((y == 0).sum())
    if n_cases == 0 or n_controls == 0:
        raise ValueError("both cases (1) and controls (0) are required")

    thresholds, sensitivities, specificities = _operating_points(
        y, score_array, direction
    )
    fpr = 1.0 - specificities

    ordered = np.argsort(fpr, kind="stable")
    auc = _trapezoid_auc(fpr[ordered], sensitivities[ordered])

    if direction == "greater":
        # Placement values need cases and controls in their original groups.
        cases = score_array[y == 1]
        controls = score_array[y == 0]
        psi = (cases[:, None] > controls[None, :]).astype(float)
        psi += 0.5 * (cases[:, None] == controls[None, :]).astype(float)
    else:
        cases = score_array[y == 1]
        controls = score_array[y == 0]
        psi = (cases[:, None] < controls[None, :]).astype(float)
        psi += 0.5 * (cases[:, None] == controls[None, :]).astype(float)
    v10 = psi.mean(axis=1)
    v01 = psi.mean(axis=0)

    if n_cases > 1 and n_controls > 1:
        variance = float(
            np.var(v10, ddof=1) / n_cases + np.var(v01, ddof=1) / n_controls
        )
    else:
        variance = math.nan

    return ROCResult(
        thresholds=thresholds,
        sensitivities=sensitivities,
        specificities=specificities,
        auc=float(auc),
        variance=variance,
        n_cases=n_cases,
        n_controls=n_controls,
        direction=direction,
        alpha=float(alpha),
        y_true=y,
        scores=score_array,
    )


def _sample_variance(values: np.ndarray) -> float:
    return float(np.var(values, ddof=1)) if values.size > 1 else math.nan


def _sample_covariance(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2 or right.size < 2:
        return math.nan
    return float(np.cov(left, right, ddof=1)[0, 1])


def _placement_covariance(left: ROCResult, right: ROCResult) -> tuple[float, float]:
    v10_left, v01_left = delong_placements(left)
    v10_right, v01_right = delong_placements(right)
    s10_left = _sample_variance(v10_left)
    s10_right = _sample_variance(v10_right)
    s01_left = _sample_variance(v01_left)
    s01_right = _sample_variance(v01_right)
    cov10 = _sample_covariance(v10_left, v10_right)
    cov01 = _sample_covariance(v01_left, v01_right)
    n_cases = left.n_cases
    n_controls = left.n_controls
    var_diff = (
        (s10_left + s10_right - 2.0 * cov10) / n_cases
        + (s01_left + s01_right - 2.0 * cov01) / n_controls
    )
    denominator = left.variance * right.variance
    if math.isfinite(denominator) and denominator > 0:
        corr = (cov10 / n_cases + cov01 / n_controls) / math.sqrt(denominator)
    else:
        corr = math.nan
    return var_diff, corr


def delong_test(
    roc_old: ROCResult,
    roc_new: ROCResult,
    *,
    paired: bool = True,
    alpha: float = 0.05,
    alternative: str = "two.sided",
) -> DeLongTestResult:
    """Compare two AUCs with DeLong's test.

    The default is the paired test, appropriate when both scores come from the
    same subjects.  The unpaired branch uses the same placement variances with
    a normal approximation.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    if alternative not in ("two.sided", "less", "greater"):
        raise ValueError("alternative must be 'two.sided', 'less' or 'greater'")
    if roc_old.direction != roc_new.direction:
        raise ValueError("both ROC curves must use the same direction")

    difference = roc_old.auc - roc_new.auc
    correlation: float | None = None
    df: float | None = None
    if paired:
        if roc_old.y_true.size != roc_new.y_true.size:
            raise ValueError("paired ROC curves must have the same sample size")
        if not np.array_equal(roc_old.y_true, roc_new.y_true):
            raise ValueError("paired ROC curves must share the same outcome vector")
        variance, correlation = _placement_covariance(roc_old, roc_new)
    else:
        # pROC's unpaired DeLong test is a Welch t test on the two placement
        # variances, with Satterthwaite degrees of freedom.
        variance = roc_old.variance + roc_new.variance
        if math.isfinite(variance) and variance > 0:
            n_old = roc_old.y_true.size
            n_new = roc_new.y_true.size
            numerator = variance**2
            denominator = (
                roc_old.variance**2 / (n_old - 1)
                + roc_new.variance**2 / (n_new - 1)
            )
            df = numerator / denominator if denominator > 0 else math.nan
        else:
            df = math.nan

    if math.isfinite(variance) and -1e-12 < variance < 0.0:
        # Round-off can make a genuine zero variance slightly negative, for
        # example when a curve is compared with itself.
        variance = 0.0

    if not math.isfinite(variance) or variance < 0:
        se = math.nan
        z = math.nan
        p_value = math.nan
        ci_lower = math.nan
        ci_upper = math.nan
    else:
        se = math.sqrt(variance)
        if se == 0.0:
            z = 0.0 if difference == 0.0 else math.copysign(math.inf, difference)
        else:
            z = difference / se
        if alternative == "two.sided":
            p_value = two_sided_p(z) if df is None else t_two_sided_p(z, df)
        elif alternative == "greater":
            p_value = norm_sf(z) if df is None else t_sf(z, df)
        else:
            p_value = norm_cdf(z) if df is None else t_cdf(z, df)
        quantile = (
            norm_ppf(1.0 - alpha / 2.0)
            if df is None
            else t_ppf(1.0 - alpha / 2.0, df)
        )
        half = quantile * se
        ci_lower = difference - half
        ci_upper = difference + half

    return DeLongTestResult(
        auc_old=roc_old.auc,
        auc_new=roc_new.auc,
        difference=difference,
        se=se,
        z=z,
        p_value=p_value,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=float(alpha),
        paired=bool(paired),
        alternative=alternative,
        correlation=correlation,
        df=df,
    )

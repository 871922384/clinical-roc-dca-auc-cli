"""Optimal cut-off selection and operating characteristics.

Three criteria are provided:

* **Youden** maximises ``sensitivity + specificity - 1``;
* **closest to top-left** minimises ``sqrt((1 - sensitivity)^2 +
  (1 - specificity)^2)``;
* **cost-weighted** maximises ``sensitivity - w * (1 - specificity)``, where
  ``w = cost_false_positive / cost_false_negative``.

Ties are resolved by taking the first threshold in ROC order, i.e. the most
inclusive threshold (lowest score for ``direction="greater"``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .roc import ROCResult, roc_curve

__all__ = [
    "CutoffResult",
    "best_cutoff",
    "youden_cutoff",
    "closest_topleft_cutoff",
    "cost_weighted_cutoff",
    "cutoff_performance",
]


@dataclass(frozen=True)
class CutoffResult:
    """Operating characteristics at a chosen score threshold."""

    method: str
    threshold: float
    sensitivity: float
    specificity: float
    youden: float
    ppv: float
    npv: float
    prevalence: float
    cost_ratio: float
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.tn + self.fn
        return (self.tp + self.tn) / total if total else math.nan

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "threshold": self.threshold,
            "sensitivity": self.sensitivity,
            "specificity": self.specificity,
            "youden": self.youden,
            "ppv": self.ppv,
            "npv": self.npv,
            "prevalence": self.prevalence,
            "accuracy": self.accuracy,
            "cost_ratio": self.cost_ratio,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
        }


def _confusion(
    y: np.ndarray, scores: np.ndarray, threshold: float, direction: str
) -> tuple[int, int, int, int]:
    if direction == "greater":
        positive = scores >= threshold
    else:
        positive = scores <= threshold
    tp = int(np.count_nonzero(positive & (y == 1)))
    fp = int(np.count_nonzero(positive & (y == 0)))
    fn = int(np.count_nonzero(~positive & (y == 1)))
    tn = int(np.count_nonzero(~positive & (y == 0)))
    return tp, fp, tn, fn


def _result(
    method: str,
    threshold: float,
    sensitivity: float,
    specificity: float,
    tp: int,
    fp: int,
    tn: int,
    fn: int,
    *,
    prevalence: float,
    cost_ratio: float,
) -> CutoffResult:
    if prevalence is None:
        raise ValueError("prevalence must be provided")
    ppv_denominator = tp + fp
    npv_denominator = tn + fn
    ppv = tp / ppv_denominator if ppv_denominator else math.nan
    npv = tn / npv_denominator if npv_denominator else math.nan
    return CutoffResult(
        method=method,
        threshold=float(threshold),
        sensitivity=float(sensitivity),
        specificity=float(specificity),
        youden=float(sensitivity + specificity - 1.0),
        ppv=ppv,
        npv=npv,
        prevalence=float(prevalence),
        cost_ratio=float(cost_ratio),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def _finish(
    roc: ROCResult,
    index: int,
    method: str,
    *,
    prevalence: float | None,
    cost_ratio: float,
) -> CutoffResult:
    threshold = float(roc.thresholds[index])
    sensitivity = float(roc.sensitivities[index])
    specificity = float(roc.specificities[index])
    tp, fp, tn, fn = _confusion(roc.y_true, roc.scores, threshold, roc.direction)
    if prevalence is None:
        prevalence = roc.n_cases / (roc.n_cases + roc.n_controls)
    return _result(
        method,
        threshold,
        sensitivity,
        specificity,
        tp,
        fp,
        tn,
        fn,
        prevalence=prevalence,
        cost_ratio=cost_ratio,
    )


def _candidate_mask(roc: ROCResult) -> np.ndarray:
    return np.isfinite(roc.thresholds)


def _validate(cost_ratio: float, prevalence: float | None) -> None:
    if not math.isfinite(cost_ratio) or cost_ratio <= 0:
        raise ValueError("cost_ratio must be a positive finite number")
    if prevalence is not None and not 0.0 < float(prevalence) < 1.0:
        raise ValueError("prevalence must lie strictly between 0 and 1")


def best_cutoff(
    roc: ROCResult,
    *,
    method: str = "youden",
    cost_ratio: float = 1.0,
    prevalence: float | None = None,
) -> CutoffResult:
    """Select the optimal cut-off from an existing ROC curve."""
    if method not in ("youden", "closest_topleft", "cost"):
        raise ValueError("method must be 'youden', 'closest_topleft' or 'cost'")
    _validate(cost_ratio, prevalence)
    mask = _candidate_mask(roc)
    if not np.any(mask):
        raise ValueError("the ROC curve contains no finite thresholds")
    sens = roc.sensitivities[mask]
    spec = roc.specificities[mask]
    if method == "youden":
        criterion = sens + spec - 1.0
        offset = int(np.argmax(criterion))
    elif method == "closest_topleft":
        criterion = np.sqrt((1.0 - sens) ** 2 + (1.0 - spec) ** 2)
        offset = int(np.argmin(criterion))
    else:
        criterion = sens - cost_ratio * (1.0 - spec)
        offset = int(np.argmax(criterion))
    indices = np.flatnonzero(mask)
    return _finish(
        roc,
        int(indices[offset]),
        method,
        prevalence=prevalence,
        cost_ratio=cost_ratio,
    )


def youden_cutoff(
    y_true: Sequence[float],
    scores: Sequence[float],
    *,
    direction: str = "greater",
    prevalence: float | None = None,
) -> CutoffResult:
    """Youden-index optimal cut-off."""
    roc = roc_curve(y_true, scores, direction=direction)
    return best_cutoff(roc, method="youden", prevalence=prevalence)


def closest_topleft_cutoff(
    y_true: Sequence[float],
    scores: Sequence[float],
    *,
    direction: str = "greater",
    prevalence: float | None = None,
) -> CutoffResult:
    """Cut-off closest to the top-left corner of the ROC plane."""
    roc = roc_curve(y_true, scores, direction=direction)
    return best_cutoff(roc, method="closest_topleft", prevalence=prevalence)


def cost_weighted_cutoff(
    y_true: Sequence[float],
    scores: Sequence[float],
    *,
    cost_ratio: float = 1.0,
    direction: str = "greater",
    prevalence: float | None = None,
) -> CutoffResult:
    """Cost-weighted cut-off maximising ``sens - w * (1 - spec)``."""
    roc = roc_curve(y_true, scores, direction=direction)
    return best_cutoff(
        roc, method="cost", cost_ratio=cost_ratio, prevalence=prevalence
    )


def cutoff_performance(
    y_true: Sequence[float],
    scores: Sequence[float],
    threshold: float,
    *,
    direction: str = "greater",
    prevalence: float | None = None,
    cost_ratio: float = 1.0,
    alpha: float = 0.05,
) -> CutoffResult:
    """Sensitivity, specificity, PPV and NPV at a fixed threshold."""
    if not math.isfinite(float(threshold)):
        raise ValueError("threshold must be finite")
    _validate(cost_ratio, prevalence)
    roc = roc_curve(y_true, scores, direction=direction, alpha=alpha)
    tp, fp, tn, fn = _confusion(roc.y_true, roc.scores, float(threshold), direction)
    sensitivity = tp / (tp + fn) if tp + fn else math.nan
    specificity = tn / (tn + fp) if tn + fp else math.nan
    if prevalence is None:
        prevalence = roc.n_cases / (roc.n_cases + roc.n_controls)
    return _result(
        "fixed",
        float(threshold),
        sensitivity,
        specificity,
        tp,
        fp,
        tn,
        fn,
        prevalence=prevalence,
        cost_ratio=cost_ratio,
    )

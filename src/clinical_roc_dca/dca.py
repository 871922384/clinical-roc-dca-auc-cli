"""Decision curve analysis (DCA).

Net benefit at threshold probability ``p_t`` is

``NB = TP / n - (FP / n) * p_t / (1 - p_t)``,

matching ``dcurves::dca``.  The treat-all strategy uses
``prevalence - (1 - prevalence) * p_t / (1 - p_t)`` and treat-none is zero.
The net reduction in interventions is the number of interventions avoided per
patient relative to treat-all:

``(NB_model - NB_all) / (p_t / (1 - p_t))``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "DCASeries",
    "DCAResult",
    "decision_curve",
    "net_benefit",
    "default_thresholds",
]


def default_thresholds() -> np.ndarray:
    """Threshold grid from 0.01 to 0.99 in steps of 0.01."""
    return np.round(np.arange(1, 100, dtype=float) / 100.0, 2)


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


def _thresholds(values: Sequence[float] | float | None) -> np.ndarray:
    if values is None:
        return default_thresholds()
    array = np.atleast_1d(np.asarray(values, dtype=float))
    if array.ndim != 1 or array.size == 0:
        raise ValueError("thresholds must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError("thresholds contain non-finite values")
    if np.any((array <= 0.0) | (array >= 1.0)):
        raise ValueError("thresholds must lie strictly between 0 and 1")
    return np.unique(array)


def net_benefit(
    y_true: Sequence[float],
    probabilities: Sequence[float],
    thresholds: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(thresholds, net_benefit)`` for one risk vector."""
    y = _binary(y_true)
    risk = _probabilities(probabilities, "probabilities")
    if y.size != risk.size:
        raise ValueError("y_true and probabilities must have the same length")
    grid = _thresholds(thresholds)
    events = y == 1
    n = y.size
    values = np.empty(grid.size, dtype=float)
    for index, threshold in enumerate(grid):
        positive = risk >= threshold
        tp = int(np.count_nonzero(positive & events))
        fp = int(np.count_nonzero(positive & ~events))
        values[index] = tp / n - (fp / n) * threshold / (1.0 - threshold)
    return grid, values


@dataclass(frozen=True)
class DCASeries:
    """A single model's decision-curve values."""

    name: str
    net_benefit: np.ndarray
    net_reduction: np.ndarray
    net_reduction_per_100: np.ndarray
    tp: np.ndarray
    fp: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "net_benefit": [float(value) for value in self.net_benefit],
            "net_reduction": [float(value) for value in self.net_reduction],
            "net_reduction_per_100": [float(value) for value in self.net_reduction_per_100],
            "tp": [int(value) for value in self.tp],
            "fp": [int(value) for value in self.fp],
        }


@dataclass(frozen=True)
class DCAResult:
    """Decision curve analysis for one or more models."""

    thresholds: np.ndarray
    event_rate: float
    n: int
    series: dict[str, DCASeries]
    treat_all: np.ndarray
    treat_none: np.ndarray

    def model(self, name: str) -> DCASeries:
        """Return the series for ``name``."""
        try:
            return self.series[name]
        except KeyError as exc:
            raise KeyError(f"unknown model {name!r}; available: {sorted(self.series)}") from exc

    @property
    def net_benefit(self) -> np.ndarray:
        """Net benefit of the first model (convenience for single-model DCA)."""
        return next(iter(self.series.values())).net_benefit

    def at(self, threshold: float, name: str | None = None) -> dict[str, float]:
        """Values at the threshold closest to ``threshold``."""
        index = int(np.argmin(np.abs(self.thresholds - float(threshold))))
        series = next(iter(self.series.values())) if name is None else self.model(name)
        return {
            "threshold": float(self.thresholds[index]),
            "net_benefit": float(series.net_benefit[index]),
            "net_benefit_all": float(self.treat_all[index]),
            "net_benefit_none": 0.0,
            "net_reduction": float(series.net_reduction[index]),
            "net_reduction_per_100": float(series.net_reduction_per_100[index]),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "event_rate": self.event_rate,
            "thresholds": [float(value) for value in self.thresholds],
            "treat_all": [float(value) for value in self.treat_all],
            "treat_none": [float(value) for value in self.treat_none],
            "series": {name: series.to_dict() for name, series in self.series.items()},
        }


def decision_curve(
    y_true: Sequence[float],
    probabilities: Sequence[float] | Mapping[str, Sequence[float]],
    *,
    thresholds: Sequence[float] | None = None,
) -> DCAResult:
    """Compute net benefit and net reduction across threshold probabilities.

    ``probabilities`` may be a single risk vector or a mapping of model name to
    risk vector.
    """
    y = _binary(y_true)
    if isinstance(probabilities, Mapping):
        if not probabilities:
            raise ValueError("at least one model is required")
        models = {
            str(name): _probabilities(values, f"probabilities[{name!r}]")
            for name, values in probabilities.items()
        }
    else:
        models = {"model": _probabilities(probabilities, "probabilities")}
    for name, values in models.items():
        if values.size != y.size:
            raise ValueError(f"model {name!r} has {values.size} values for {y.size} outcomes")

    grid = _thresholds(thresholds)
    n = int(y.size)
    events = y == 1
    event_rate = float(events.mean())

    treat_all = event_rate - (1.0 - event_rate) * grid / (1.0 - grid)
    treat_none = np.zeros_like(grid)

    series: dict[str, DCASeries] = {}
    for name, risk in models.items():
        nb = np.empty(grid.size, dtype=float)
        tp_values = np.empty(grid.size, dtype=int)
        fp_values = np.empty(grid.size, dtype=int)
        for index, threshold in enumerate(grid):
            positive = risk >= threshold
            tp = int(np.count_nonzero(positive & events))
            fp = int(np.count_nonzero(positive & ~events))
            tp_values[index] = tp
            fp_values[index] = fp
            nb[index] = tp / n - (fp / n) * threshold / (1.0 - threshold)
        odds = grid / (1.0 - grid)
        reduction = (nb - treat_all) / odds
        series[name] = DCASeries(
            name=name,
            net_benefit=nb,
            net_reduction=reduction,
            net_reduction_per_100=reduction * 100.0,
            tp=tp_values,
            fp=fp_values,
        )

    return DCAResult(
        thresholds=grid,
        event_rate=event_rate,
        n=n,
        series=series,
        treat_all=treat_all,
        treat_none=treat_none,
    )

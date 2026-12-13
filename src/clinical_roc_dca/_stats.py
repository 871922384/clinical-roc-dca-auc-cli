"""Normal and Student-t distribution helpers.

DeLong confidence intervals and the paired test use the standard normal
distribution.  The unpaired DeLong test follows ``pROC`` and uses a Welch
t approximation, so a small, dependency-free implementation of the t
distribution (via the regularised incomplete beta function) is included.
"""

from __future__ import annotations

import math
from statistics import NormalDist

__all__ = [
    "norm_cdf",
    "norm_sf",
    "norm_ppf",
    "two_sided_p",
    "clamp01",
    "t_cdf",
    "t_sf",
    "t_two_sided_p",
    "t_ppf",
]

_STANDARD = NormalDist()


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def norm_sf(x: float) -> float:
    """Standard normal survival function, ``1 - norm_cdf(x)``."""
    return 0.5 * math.erfc(float(x) / math.sqrt(2.0))


def norm_ppf(probability: float) -> float:
    """Inverse standard normal CDF (quantile function)."""
    p = float(probability)
    if not 0.0 < p < 1.0:
        raise ValueError("probability must lie strictly between 0 and 1")
    return _STANDARD.inv_cdf(p)


def two_sided_p(z: float) -> float:
    """Two-sided p value for a standard normal statistic."""
    return 2.0 * norm_sf(abs(float(z)))


def clamp01(value: float) -> float:
    """Clamp a number to the closed unit interval."""
    return min(1.0, max(0.0, float(value)))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-16:
            break
    return h


def _reg_incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    """Student-t cumulative distribution function."""
    t = float(t)
    df = float(df)
    if not math.isfinite(df) or df <= 0.0:
        raise ValueError("df must be a positive finite number")
    x = df / (df + t * t)
    tail = 0.5 * _reg_incomplete_beta(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0.0 else tail


def t_sf(t: float, df: float) -> float:
    """Student-t survival function."""
    return 1.0 - t_cdf(t, df)


def t_two_sided_p(t: float, df: float) -> float:
    """Two-sided p value for a Student-t statistic."""
    return 2.0 * t_sf(abs(float(t)), df)


def t_ppf(probability: float, df: float) -> float:
    """Student-t quantile function, by deterministic bisection."""
    p = float(probability)
    if not 0.0 < p < 1.0:
        raise ValueError("probability must lie strictly between 0 and 1")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df)
    low, high = 0.0, 1.0
    while t_cdf(high, df) < p:
        low, high = high, high * 2.0
        if high > 1e12:  # pragma: no cover - defensive
            break
    for _ in range(200):
        middle = 0.5 * (low + high)
        if t_cdf(middle, df) < p:
            low = middle
        else:
            high = middle
        if high - low < 1e-13:
            break
    return 0.5 * (low + high)

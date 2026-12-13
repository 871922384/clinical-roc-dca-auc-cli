"""A reproducible synthetic cohort for demonstrations and tutorials.

The cohort is generated from a small logistic model with fixed coefficients,
so every run returns exactly the same numbers for a given ``n`` and ``seed``.
Two risk models are included:

* ``old_risk`` uses age alone;
* ``new_risk`` adds a standardised biomarker and comorbidity burden, so it has
  the higher AUC and a positive continuous NRI / IDI in the demo report.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["DemoCohort", "demo_cohort", "demo_data"]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


@dataclass(frozen=True)
class DemoCohort:
    """Synthetic subjects with an outcome and two predicted risks."""

    subject_id: np.ndarray
    outcome: np.ndarray
    age: np.ndarray
    biomarker: np.ndarray
    comorbidity: np.ndarray
    old_risk: np.ndarray
    new_risk: np.ndarray

    def __len__(self) -> int:
        return int(self.outcome.size)

    def as_columns(self) -> dict[str, np.ndarray]:
        """Return the cohort as a mapping of column name to values."""
        return {
            "subject_id": self.subject_id,
            "outcome": self.outcome,
            "age": self.age,
            "biomarker": self.biomarker,
            "comorbidity": self.comorbidity,
            "old_risk": self.old_risk,
            "new_risk": self.new_risk,
        }


def demo_cohort(n: int = 400, seed: int = 20240601) -> DemoCohort:
    """Generate a synthetic cohort of ``n`` subjects.

    Parameters
    ----------
    n:
        Number of subjects; must be at least 20 so both outcome classes and
        every analysis have enough data.
    seed:
        Seed for :class:`numpy.random.Generator`.
    """
    n = int(n)
    if n < 20:
        raise ValueError("n must be at least 20")
    rng = np.random.default_rng(int(seed))

    age = np.clip(np.round(rng.normal(62.0, 12.0, n)), 25.0, 90.0)
    raw_biomarker = np.exp(rng.normal(0.0, 0.55, n))
    biomarker = np.round(raw_biomarker, 3)
    z_biomarker = (raw_biomarker - raw_biomarker.mean()) / raw_biomarker.std(ddof=0)
    comorbidity = rng.poisson(0.7, n).astype(int)

    logit = (
        -1.35
        + 0.048 * (age - 60.0)
        + 0.85 * z_biomarker
        + 0.45 * comorbidity
    )
    probability = _sigmoid(logit)
    outcome = (rng.random(n) < probability).astype(int)

    old_logit = -0.85 + 0.050 * (age - 60.0)
    new_logit = old_logit + 0.80 * z_biomarker + 0.40 * comorbidity
    old_risk = np.round(_sigmoid(old_logit), 6)
    new_risk = np.round(_sigmoid(new_logit), 6)

    return DemoCohort(
        subject_id=np.arange(1, n + 1),
        outcome=outcome,
        age=age,
        biomarker=biomarker,
        comorbidity=comorbidity,
        old_risk=old_risk,
        new_risk=new_risk,
    )


def demo_data(n: int = 400, seed: int = 20240601) -> DemoCohort:
    """Alias of :func:`demo_cohort` kept for a convenient demo API."""
    return demo_cohort(n=n, seed=seed)

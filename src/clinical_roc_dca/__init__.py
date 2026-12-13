"""ROC curves, exact DeLong inference, reclassification and decision curves.

The public API is deliberately small::

    from clinical_roc_dca import roc_curve, delong_test, decision_curve

    roc = roc_curve(outcome, risk_score)
    roc.auc, roc.ci()
"""

from __future__ import annotations

from ._version import __version__
from .cutoffs import (
    CutoffResult,
    best_cutoff,
    closest_topleft_cutoff,
    cost_weighted_cutoff,
    cutoff_performance,
    youden_cutoff,
)
from .dca import DCAResult, DCASeries, decision_curve, default_thresholds, net_benefit
from .demo import DemoCohort, demo_cohort, demo_data
from .reclassification import IDIResult, NRResult, idi, nri_categorical, nri_continuous
from .roc import DeLongTestResult, ROCResult, delong_placements, delong_test, roc_curve

__all__ = [
    "__version__",
    "ROCResult",
    "DeLongTestResult",
    "CutoffResult",
    "NRResult",
    "IDIResult",
    "DCAResult",
    "DCASeries",
    "DemoCohort",
    "roc_curve",
    "delong_placements",
    "delong_test",
    "best_cutoff",
    "youden_cutoff",
    "closest_topleft_cutoff",
    "cost_weighted_cutoff",
    "cutoff_performance",
    "nri_continuous",
    "nri_categorical",
    "idi",
    "decision_curve",
    "net_benefit",
    "default_thresholds",
    "demo_data",
    "demo_cohort",
]

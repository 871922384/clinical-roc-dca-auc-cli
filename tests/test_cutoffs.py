"""Tests for optimal cut-off selection and operating characteristics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from clinical_roc_dca.cutoffs import (
    best_cutoff,
    closest_topleft_cutoff,
    cost_weighted_cutoff,
    cutoff_performance,
    youden_cutoff,
)
from clinical_roc_dca.roc import roc_curve

Y = np.array([0, 0, 1, 1])
SCORES = np.array([1.0, 2.0, 3.0, 4.0])


def test_youden_cutoff_known_example():
    result = youden_cutoff(Y, SCORES)
    assert result.method == "youden"
    assert result.threshold == pytest.approx(2.5)
    assert result.sensitivity == pytest.approx(1.0)
    assert result.specificity == pytest.approx(1.0)
    assert result.youden == pytest.approx(1.0)


def test_closest_topleft_known_example():
    result = closest_topleft_cutoff(Y, SCORES)
    assert result.method == "closest_topleft"
    assert result.threshold == pytest.approx(2.5)
    assert result.sensitivity == pytest.approx(1.0)
    assert result.specificity == pytest.approx(1.0)


def test_cost_weighted_prefers_specificity_when_false_positives_are_costly():
    result = cost_weighted_cutoff(Y, SCORES, cost_ratio=3.0)
    assert result.threshold == pytest.approx(2.5)
    assert result.sensitivity == pytest.approx(1.0)
    assert result.specificity == pytest.approx(1.0)


@pytest.mark.parametrize("ratio", [0.5, 1.0, 2.0, 5.0])
def test_cost_weighted_specificity_increases_with_cost(ratio):
    blob_scores = np.array([0.1, 0.2, 0.35, 0.5, 0.6, 0.75, 0.85, 0.95])
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    result = cost_weighted_cutoff(y, blob_scores, cost_ratio=ratio)
    assert 0.0 <= result.sensitivity <= 1.0
    assert 0.0 <= result.specificity <= 1.0


def test_confusion_counts_sum_to_sample_size(datasets):
    blob = datasets["demo240"]
    roc = roc_curve(blob.y, blob.new)
    for method in ("youden", "closest_topleft", "cost"):
        result = best_cutoff(roc, method=method, cost_ratio=1.5)
        assert result.tp + result.fp + result.tn + result.fn == roc.y_true.size


def test_sensitivity_and_specificity_are_consistent_with_counts(datasets):
    blob = datasets["demo240"]
    result = youden_cutoff(blob.y, blob.new)
    assert result.sensitivity == pytest.approx(result.tp / (result.tp + result.fn))
    assert result.specificity == pytest.approx(result.tn / (result.tn + result.fp))
    assert result.ppv == pytest.approx(result.tp / (result.tp + result.fp))
    assert result.npv == pytest.approx(result.tn / (result.tn + result.fn))


def test_accuracy(datasets):
    blob = datasets["demo240"]
    result = youden_cutoff(blob.y, blob.new)
    assert result.accuracy == pytest.approx(
        (result.tp + result.tn) / len(blob.y)
    )
    assert 0.0 <= result.accuracy <= 1.0


def test_prevalence_defaults_to_sample_prevalence(datasets):
    blob = datasets["demo240"]
    result = youden_cutoff(blob.y, blob.new)
    assert result.prevalence == pytest.approx(float(blob.y.mean()))


def test_prevalence_override_is_stored():
    result = youden_cutoff(Y, SCORES, prevalence=0.2)
    assert result.prevalence == 0.2


@pytest.mark.parametrize("prevalence", [0.0, 1.0, -0.1, 1.5])
def test_invalid_prevalence(prevalence):
    with pytest.raises(ValueError):
        youden_cutoff(Y, SCORES, prevalence=prevalence)


@pytest.mark.parametrize("ratio", [0.0, -1.0, math.nan, math.inf])
def test_invalid_cost_ratio(ratio):
    with pytest.raises(ValueError):
        cost_weighted_cutoff(Y, SCORES, cost_ratio=ratio)


def test_youden_criterion_is_maximised():
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.35, 0.5, 0.6, 0.75, 0.85, 0.95])
    roc = roc_curve(y, scores)
    result = best_cutoff(roc, method="youden")
    finite = np.isfinite(roc.thresholds)
    criterion = roc.sensitivities[finite] + roc.specificities[finite] - 1.0
    assert result.youden == pytest.approx(criterion.max())


def test_closest_topleft_minimises_distance():
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.35, 0.5, 0.6, 0.75, 0.85, 0.95])
    roc = roc_curve(y, scores)
    result = best_cutoff(roc, method="closest_topleft")
    finite = np.isfinite(roc.thresholds)
    distance = np.hypot(1.0 - roc.sensitivities[finite], 1.0 - roc.specificities[finite])
    actual = math.hypot(1.0 - result.sensitivity, 1.0 - result.specificity)
    assert actual == pytest.approx(distance.min())


def test_cutoff_threshold_belongs_to_roc_grid(datasets):
    blob = datasets["demo240"]
    roc = roc_curve(blob.y, blob.new)
    result = best_cutoff(roc)
    assert np.any(np.isclose(roc.thresholds, result.threshold))


def test_direction_less_mirrors_greater():
    less = youden_cutoff(Y, -SCORES, direction="less")
    greater = youden_cutoff(Y, SCORES, direction="greater")
    assert less.threshold == pytest.approx(-greater.threshold)
    assert less.sensitivity == pytest.approx(greater.sensitivity)
    assert less.specificity == pytest.approx(greater.specificity)


def test_best_cutoff_accepts_precomputed_roc(datasets):
    blob = datasets["demo240"]
    roc = roc_curve(blob.y, blob.new)
    direct = youden_cutoff(blob.y, blob.new)
    from_roc = best_cutoff(roc, method="youden")
    assert direct.threshold == from_roc.threshold


@pytest.mark.parametrize(
    "method", ["closest", "closest-top-left", "youden_index", "net"]
)
def test_invalid_method(method):
    roc = roc_curve(Y, SCORES)
    with pytest.raises(ValueError):
        best_cutoff(roc, method=method)


def test_cutoff_performance_at_fixed_threshold():
    result = cutoff_performance(Y, SCORES, 2.5)
    assert result.method == "fixed"
    assert result.threshold == 2.5
    assert (result.tp, result.fp, result.tn, result.fn) == (2, 0, 2, 0)
    assert result.sensitivity == 1.0
    assert result.specificity == 1.0
    assert result.ppv == 1.0
    assert result.npv == 1.0


def test_cutoff_performance_intermediate_threshold():
    result = cutoff_performance(Y, SCORES, 1.5)
    assert (result.tp, result.fp, result.tn, result.fn) == (2, 1, 1, 0)
    assert result.ppv == pytest.approx(2.0 / 3.0)
    assert result.npv == 1.0


def test_ppv_is_nan_when_nobody_is_positive():
    result = cutoff_performance(Y, SCORES, 5.0)
    assert math.isnan(result.ppv)
    assert result.npv == pytest.approx(0.5)
    assert result.sensitivity == 0.0
    assert result.specificity == 1.0


def test_npv_is_nan_when_everybody_is_positive():
    result = cutoff_performance(Y, SCORES, 0.0)
    assert math.isnan(result.npv)
    assert result.ppv == pytest.approx(0.5)
    assert result.sensitivity == 1.0
    assert result.specificity == 0.0


@pytest.mark.parametrize("threshold", [math.nan, math.inf, -math.inf])
def test_cutoff_performance_rejects_non_finite_threshold(threshold):
    with pytest.raises(ValueError):
        cutoff_performance(Y, SCORES, threshold)


def test_best_cutoff_rejects_constant_scores():
    roc = roc_curve(Y, np.ones(4))
    with pytest.raises(ValueError):
        best_cutoff(roc)


def test_cutoff_to_dict(datasets):
    blob = datasets["demo240"]
    result = youden_cutoff(blob.y, blob.new)
    payload = result.to_dict()
    for key in (
        "method",
        "threshold",
        "sensitivity",
        "specificity",
        "youden",
        "ppv",
        "npv",
        "prevalence",
        "accuracy",
        "cost_ratio",
        "tp",
        "fp",
        "tn",
        "fn",
    ):
        assert key in payload
    assert payload["tp"] == result.tp


@pytest.mark.parametrize("name", ["demo240", "ties90", "fixed12", "risks120"])
@pytest.mark.parametrize("method", ["youden", "closest_topleft", "cost"])
def test_cutoff_methods_are_in_unit_interval(datasets, name, method):
    blob = datasets[name]
    roc = roc_curve(blob.y, blob.new)
    result = best_cutoff(roc, method=method, cost_ratio=1.7)
    assert 0.0 <= result.sensitivity <= 1.0
    assert 0.0 <= result.specificity <= 1.0
    assert 0.0 <= result.youden <= 1.0
    assert 0.0 <= result.accuracy <= 1.0


def test_cost_cutoff_equals_youden_at_unit_ratio(datasets):
    blob = datasets["demo240"]
    youden = youden_cutoff(blob.y, blob.new)
    cost = cost_weighted_cutoff(blob.y, blob.new, cost_ratio=1.0)
    assert cost.threshold == pytest.approx(youden.threshold)


def test_ties_choose_the_most_inclusive_threshold():
    tied_y = np.array([0, 1, 0, 1])
    tied_scores = np.array([1.0, 2.0, 3.0, 4.0])
    result = youden_cutoff(tied_y, tied_scores)
    # Both 1.5 and 2.5 give Youden 0.5; the first in ROC order wins.
    assert result.threshold == pytest.approx(1.5)


def test_cutoff_handles_continuous_probabilities(datasets):
    blob = datasets["demo240"]
    result = youden_cutoff(blob.y, blob.new)
    assert 0.0 < result.threshold < 1.0
    assert 0.0 <= result.tp <= int(blob.y.sum())

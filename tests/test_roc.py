"""Tests for empirical ROC curves and the exact DeLong inference."""

from __future__ import annotations

import math

import numpy as np
import pytest

from clinical_roc_dca.roc import (
    delong_placements,
    delong_test,
    roc_curve,
)


def _mann_whitney(y: np.ndarray, scores: np.ndarray, direction: str = "greater") -> float:
    cases = scores[y == 1]
    controls = scores[y == 0]
    if direction == "greater":
        greater = cases[:, None] > controls[None, :]
    else:
        greater = cases[:, None] < controls[None, :]
    equal = cases[:, None] == controls[None, :]
    return float((greater + 0.5 * equal).mean())


@pytest.mark.parametrize("name", ["demo240", "ties90", "fixed12", "risks120"])
@pytest.mark.parametrize("direction", ["greater", "less"])
def test_auc_matches_mann_whitney(datasets, name, direction):
    blob = datasets[name]
    roc = roc_curve(blob.y, blob.new, direction=direction)
    assert roc.auc == pytest.approx(_mann_whitney(blob.y, blob.new, direction), abs=1e-12)


@pytest.mark.parametrize("name", ["demo240", "ties90", "fixed12", "risks120"])
def test_direction_less_complements_greater(datasets, name):
    blob = datasets[name]
    greater = roc_curve(blob.y, blob.new, direction="greater")
    less = roc_curve(blob.y, blob.new, direction="less")
    assert greater.auc + less.auc == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("name", ["demo240", "ties90", "fixed12", "risks120"])
def test_variance_is_positive_and_matches_placements(datasets, name):
    blob = datasets[name]
    roc = roc_curve(blob.y, blob.new)
    v10, v01 = delong_placements(roc)
    expected = np.var(v10, ddof=1) / roc.n_cases + np.var(v01, ddof=1) / roc.n_controls
    assert roc.variance == pytest.approx(float(expected), abs=1e-15)
    assert roc.variance > 0.0
    assert roc.se == pytest.approx(math.sqrt(roc.variance), abs=1e-15)


def test_placements_have_expected_means(datasets):
    blob = datasets["demo240"]
    roc = roc_curve(blob.y, blob.new)
    v10, v01 = delong_placements(roc)
    assert float(v10.mean()) == pytest.approx(roc.auc, abs=1e-14)
    assert float(v01.mean()) == pytest.approx(roc.auc, abs=1e-14)
    assert v10.size == roc.n_cases
    assert v01.size == roc.n_controls


def test_threshold_grid_includes_infinities_and_midpoints():
    y = np.array([0, 0, 1, 1])
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    roc = roc_curve(y, scores)
    assert roc.thresholds[0] == -math.inf
    assert roc.thresholds[-1] == math.inf
    assert list(roc.thresholds[1:-1]) == [1.5, 2.5, 3.5]


def test_thresholds_are_ordered_from_most_inclusive():
    y = np.array([0, 0, 1, 1])
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    for direction in ("greater", "less"):
        roc = roc_curve(y, scores, direction=direction)
        assert roc.sensitivities[0] == 1.0
        assert roc.specificities[0] == 0.0
        assert roc.sensitivities[-1] == 0.0
        assert roc.specificities[-1] == 1.0


@pytest.mark.parametrize("name", ["demo240", "ties90", "fixed12"])
def test_curve_is_monotone(datasets, name):
    blob = datasets[name]
    roc = roc_curve(blob.y, blob.new)
    assert np.all(np.diff(roc.sensitivities) <= 0.0)
    assert np.all(np.diff(roc.specificities) >= 0.0)


def test_perfect_discrimination():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    roc = roc_curve(y, scores)
    assert roc.auc == 1.0
    assert roc.variance == pytest.approx(0.0, abs=1e-15)
    assert roc.ci() == (1.0, 1.0)


def test_complete_reversal():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    roc = roc_curve(y, scores)
    assert roc.auc == 0.0
    assert roc.ci() == (0.0, 0.0)


def test_constant_scores_give_chance_auc():
    y = np.array([0, 1, 0, 1, 0, 1])
    scores = np.ones(6)
    roc = roc_curve(y, scores)
    assert roc.auc == pytest.approx(0.5, abs=1e-15)
    assert roc.thresholds.size == 2


def test_ci_contains_auc_and_respects_limits(datasets):
    blob = datasets["demo240"]
    roc = roc_curve(blob.y, blob.new)
    lower, upper = roc.ci()
    assert 0.0 <= lower < roc.auc < upper <= 1.0


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.10, 0.20])
def test_ci_width_increases_as_alpha_shrinks(datasets, alpha):
    blob = datasets["demo240"]
    roc = roc_curve(blob.y, blob.new)
    lower, upper = roc.ci(alpha)
    wider = roc.ci(alpha + 0.01)
    assert wider[1] - wider[0] < upper - lower
    assert roc.to_dict()["ci_level"] == pytest.approx(1.0 - roc.alpha)


def test_ci_alpha_validation():
    roc = roc_curve(np.array([0, 1, 0, 1]), np.array([0.1, 0.4, 0.6, 0.9]))
    with pytest.raises(ValueError):
        roc.ci(0.0)
    with pytest.raises(ValueError):
        roc.ci(1.0)


def test_small_sample_variance_is_nan():
    roc = roc_curve(np.array([0, 1]), np.array([0.2, 0.8]))
    assert math.isnan(roc.variance)
    lower, upper = roc.ci()
    assert math.isnan(lower) and math.isnan(upper)


def test_dropna_removes_non_finite_scores():
    y = np.array([0, 1, 0, 1, 1])
    scores = np.array([0.1, np.nan, 0.4, 0.9, np.inf])
    roc = roc_curve(y, scores)
    assert roc.y_true.size == 3
    assert roc.n_cases == 1 and roc.n_controls == 2
    with pytest.raises(ValueError):
        roc_curve(y, scores, dropna=False)


def test_all_non_finite_scores_are_dropped():
    y = np.array([0, 1, 0, 1])
    scores = np.array([np.nan, np.nan, np.inf, -np.inf])
    with pytest.raises(ValueError):
        roc_curve(y, scores)


@pytest.mark.parametrize(
    "y, scores, kwargs",
    [
        ([0, 1, 2], [0.1, 0.5, 0.9], {}),
        ([0, 1], [0.2], {}),
        ([], [], {}),
        ([0, 1], [0.2, 0.4], {"direction": "auto"}),
        ([0, 1], [0.2, 0.4], {"alpha": 0.0}),
        ([1, 1, 1], [0.2, 0.4, 0.6], {}),
        ([0, 0, 0], [0.2, 0.4, 0.6], {}),
    ],
)
def test_roc_validation_errors(y, scores, kwargs):
    with pytest.raises(ValueError):
        roc_curve(y, scores, **kwargs)


def test_roc_rejects_two_dimensional_input():
    with pytest.raises(ValueError):
        roc_curve(np.array([[0, 1]]), np.array([[0.1, 0.2]]))


def test_roc_result_to_dict(datasets):
    blob = datasets["demo240"]
    roc = roc_curve(blob.y, blob.new)
    payload = roc.to_dict()
    assert payload["n_cases"] == int((blob.y == 1).sum())
    assert payload["n_controls"] == int((blob.y == 0).sum())
    assert payload["auc"] == roc.auc
    assert payload["se"] == roc.se
    assert payload["direction"] == "greater"
    assert payload["n_thresholds"] == roc.thresholds.size
    assert payload["ci_lower"] <= payload["auc"] <= payload["ci_upper"]


def test_tpr_fpr_aliases(datasets):
    roc = roc_curve(datasets["demo240"].y, datasets["demo240"].new)
    assert np.array_equal(roc.tpr, roc.sensitivities)
    assert np.allclose(roc.fpr, 1.0 - roc.specificities)


def test_debug_ties_are_counted_as_half():
    y = np.array([0, 1])
    scores = np.array([1.0, 1.0])
    roc = roc_curve(y, scores)
    assert roc.auc == 0.5


@pytest.mark.parametrize("name", ["demo240", "ties90", "fixed12", "risks120"])
def test_paired_delong_test(datasets, name):
    blob = datasets[name]
    old = roc_curve(blob.y, blob.old)
    new = roc_curve(blob.y, blob.new)
    result = delong_test(old, new, paired=True)
    assert result.difference == pytest.approx(old.auc - new.auc, abs=1e-15)
    assert result.se > 0.0
    assert result.z == pytest.approx(result.difference / result.se, abs=1e-12)
    assert 0.0 <= result.p_value <= 1.0
    assert result.paired is True
    assert result.df is None
    assert result.correlation is None or -1.0 <= result.correlation <= 1.0


@pytest.mark.parametrize("name", ["demo240", "ties90", "fixed12"])
def test_unpaired_delong_uses_welch_df(datasets, name):
    blob = datasets[name]
    old = roc_curve(blob.y, blob.old)
    new = roc_curve(blob.y, blob.new)
    result = delong_test(old, new, paired=False)
    assert result.paired is False
    assert result.df is not None and result.df > 0.0
    assert result.se == pytest.approx(math.sqrt(old.variance + new.variance), abs=1e-15)
    assert result.z == pytest.approx(result.difference / result.se, abs=1e-12)


def test_paired_test_of_identical_scores_is_null(datasets):
    blob = datasets["demo240"]
    roc = roc_curve(blob.y, blob.new)
    result = delong_test(roc, roc, paired=True)
    assert result.difference == 0.0
    assert result.z == 0.0
    assert result.p_value == pytest.approx(1.0, abs=1e-15)


def test_paired_and_unpaired_differ(datasets):
    blob = datasets["demo240"]
    old = roc_curve(blob.y, blob.old)
    new = roc_curve(blob.y, blob.new)
    paired = delong_test(old, new, paired=True)
    unpaired = delong_test(old, new, paired=False)
    assert paired.difference == pytest.approx(unpaired.difference, abs=1e-15)
    assert paired.se != pytest.approx(unpaired.se, abs=1e-12)


@pytest.mark.parametrize("alternative", ["two.sided", "greater", "less"])
def test_delong_alternative_p_values(datasets, alternative):
    blob = datasets["demo240"]
    old = roc_curve(blob.y, blob.old)
    new = roc_curve(blob.y, blob.new)
    result = delong_test(old, new, paired=True, alternative=alternative)
    assert 0.0 <= result.p_value <= 1.0
    two_sided = delong_test(old, new, paired=True, alternative="two.sided")
    if alternative != "two.sided":
        assert result.p_value >= two_sided.p_value / 2.0 - 1e-15


def test_delong_two_sided_p_is_double_smaller_tail(datasets):
    blob = datasets["demo240"]
    old = roc_curve(blob.y, blob.old)
    new = roc_curve(blob.y, blob.new)
    greater = delong_test(old, new, paired=True, alternative="greater")
    less = delong_test(old, new, paired=True, alternative="less")
    two_sided = delong_test(old, new, paired=True)
    assert greater.p_value + less.p_value == pytest.approx(1.0, abs=1e-12)
    assert two_sided.p_value == pytest.approx(2.0 * min(greater.p_value, less.p_value), abs=1e-12)


def test_delong_confidence_interval(datasets):
    blob = datasets["demo240"]
    old = roc_curve(blob.y, blob.old)
    new = roc_curve(blob.y, blob.new)
    result = delong_test(old, new, paired=True, alpha=0.05)
    assert result.ci_lower < result.difference < result.ci_upper
    half = (result.ci_upper - result.ci_lower) / 2.0
    assert half == pytest.approx(1.959963984540054 * result.se, abs=1e-10)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0.0},
        {"alternative": "both"},
    ],
)
def test_delong_validation(datasets, kwargs):
    blob = datasets["demo240"]
    old = roc_curve(blob.y, blob.old)
    new = roc_curve(blob.y, blob.new)
    with pytest.raises(ValueError):
        delong_test(old, new, **kwargs)


def test_delong_rejects_mismatched_outcomes():
    roc_one = roc_curve(np.array([0, 1, 0, 1]), np.array([0.1, 0.4, 0.6, 0.9]))
    roc_two = roc_curve(np.array([0, 0, 1, 1]), np.array([0.2, 0.5, 0.7, 0.8]))
    with pytest.raises(ValueError):
        delong_test(roc_one, roc_two, paired=True)


def test_delong_rejects_paired_size_mismatch():
    roc_one = roc_curve(np.array([0, 1, 0, 1]), np.array([0.1, 0.4, 0.6, 0.9]))
    roc_two = roc_curve(np.array([0, 1, 0, 1, 1, 0]), np.array([0.1, 0.4, 0.6, 0.9, 0.3, 0.2]))
    with pytest.raises(ValueError):
        delong_test(roc_one, roc_two, paired=True)


def test_delong_rejects_mixed_directions():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    roc_one = roc_curve(y, scores, direction="greater")
    roc_two = roc_curve(y, scores, direction="less")
    with pytest.raises(ValueError):
        delong_test(roc_one, roc_two)


def test_delong_result_to_dict(datasets):
    blob = datasets["demo240"]
    old = roc_curve(blob.y, blob.old)
    new = roc_curve(blob.y, blob.new)
    payload = delong_test(old, new, paired=True).to_dict()
    assert payload["method"] == "DeLong"
    assert payload["paired"] is True
    assert payload["statistic"] == payload["z"]
    assert payload["df"] is None
    assert payload["ci_level"] == pytest.approx(0.95)

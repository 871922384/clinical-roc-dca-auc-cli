"""Edge cases and robustness checks across the package."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from clinical_roc_dca import (
    best_cutoff,
    decision_curve,
    delong_test,
    demo_cohort,
    idi,
    nri_categorical,
    nri_continuous,
    roc_curve,
)
from clinical_roc_dca.dca import net_benefit
from clinical_roc_dca.report import build_report, dumps_json, render_markdown


def test_boolean_labels_are_accepted():
    y = np.array([False, False, True, True])
    roc = roc_curve(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert roc.auc == 1.0


def test_integer_labels_are_accepted():
    roc = roc_curve([0, 0, 1, 1], [0.1, 0.3, 0.7, 0.9])
    assert roc.n_cases == 2


def test_single_case_has_undefined_variance():
    roc = roc_curve([0, 0, 0, 1], [0.1, 0.2, 0.3, 0.9])
    assert math.isnan(roc.variance)
    assert math.isnan(roc.se)


def test_two_subjects():
    roc = roc_curve([0, 1], [0.2, 0.8])
    assert roc.auc == 1.0
    assert roc.thresholds.size == 3


def test_all_scores_tied_is_valid_curve():
    roc = roc_curve([0, 1, 0, 1, 1], np.zeros(5))
    assert roc.auc == 0.5
    assert roc.thresholds.size == 2


def test_cutoff_fails_when_no_finite_threshold_exists():
    roc = roc_curve([0, 1, 0, 1], np.zeros(4))
    with pytest.raises(ValueError):
        best_cutoff(roc)


def test_extreme_thresholds_still_produce_confusion_counts():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    roc = roc_curve(y, scores)
    for threshold in roc.thresholds[np.isfinite(roc.thresholds)]:
        tp = int(np.count_nonzero((scores >= threshold) & (y == 1)))
        fp = int(np.count_nonzero((scores >= threshold) & (y == 0)))
        assert tp + fp == int(np.count_nonzero(scores >= threshold))


def test_net_benefit_with_extreme_probabilities():
    y = np.array([0, 1, 0, 1])
    probs = np.array([0.0, 1.0, 0.0, 1.0])
    grid, values = net_benefit(y, probs, [0.1, 0.5, 0.9])
    assert np.all(np.isfinite(values))
    assert values[1] == pytest.approx(0.5)


def test_dca_fine_grid():
    cohort = demo_cohort(n=60, seed=2)
    grid = np.round(np.arange(0.001, 0.999, 0.001), 6)
    result = decision_curve(cohort.outcome, cohort.new_risk, thresholds=grid)
    assert result.thresholds.size == grid.size


def test_nri_with_extreme_probabilities():
    y = np.array([1, 1, 0, 0])
    old = np.array([0.0, 0.0, 1.0, 1.0])
    new = np.array([1.0, 1.0, 0.0, 0.0])
    result = nri_continuous(y, old, new)
    assert result.nri == 2.0


def test_nri_with_all_zero_change():
    y = np.array([1, 1, 0, 0])
    probs = np.array([0.2, 0.4, 0.6, 0.8])
    result = nri_continuous(y, probs, probs)
    assert result.nri == 0.0
    assert result.se == 0.0
    assert result.z == 0.0


def test_categorical_nri_with_three_levels():
    y = np.array([1, 1, 1, 0, 0, 0])
    old = np.array([1, 1, 2, 1, 2, 3])
    new = np.array([2, 2, 3, 1, 1, 2])
    result = nri_categorical(y, old, new)
    assert math.isfinite(result.nri)
    assert result.n_events == 3


def test_json_handles_undefined_variance():
    roc = roc_curve([0, 0, 0, 1], [0.1, 0.2, 0.3, 0.9])
    report = build_report(roc=roc)
    parsed = json.loads(dumps_json(report))
    assert parsed["roc"]["se"] is None
    assert parsed["roc"]["variance"] is None


def test_markdown_handles_nan():
    roc = roc_curve([0, 0, 0, 1], [0.1, 0.2, 0.3, 0.9])
    text = render_markdown(build_report(roc=roc))
    assert "NaN" in text or "n/a" in text


def test_delong_with_undefined_variance():
    roc_one = roc_curve([0, 0, 0, 1], [0.1, 0.2, 0.3, 0.9])
    roc_two = roc_curve([0, 0, 0, 1], [0.2, 0.3, 0.4, 0.8])
    result = delong_test(roc_one, roc_two, paired=True)
    assert math.isnan(result.se)
    assert math.isnan(result.p_value)


def test_idi_with_constant_change():
    y = np.array([1, 1, 0, 0])
    old = np.array([0.2, 0.2, 0.2, 0.2])
    new = np.array([0.4, 0.4, 0.4, 0.4])
    result = idi(y, old, new)
    assert result.idi == pytest.approx(0.0)
    assert result.se == 0.0
    assert result.p_value == 1.0


def test_large_sample_smoke():
    cohort = demo_cohort(n=1500, seed=55)
    roc = roc_curve(cohort.outcome, cohort.new_risk)
    assert 0.65 < roc.auc < 0.95
    assert roc.variance > 0.0


def test_scores_scaled_by_constant_do_not_change_auc():
    y = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.4, 0.8, 0.3, 0.9])
    base = roc_curve(y, scores)
    scaled = roc_curve(y, scores * 1000.0)
    assert base.auc == pytest.approx(scaled.auc, abs=1e-15)
    assert base.variance == pytest.approx(scaled.variance, abs=1e-15)


def test_shifted_scores_do_not_change_auc():
    y = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.4, 0.8, 0.3, 0.9])
    base = roc_curve(y, scores)
    shifted = roc_curve(y, scores + 100.0)
    assert base.auc == pytest.approx(shifted.auc, abs=1e-15)


def test_dca_threshold_count_matches_input():
    y = np.array([0, 1, 0, 1, 1, 0])
    probs = np.array([0.1, 0.8, 0.3, 0.6, 0.9, 0.2])
    thresholds = [0.05, 0.15, 0.25, 0.35]
    result = decision_curve(y, probs, thresholds=thresholds)
    assert result.thresholds.size == 4
    assert all(series.tp.size == 4 for series in result.series.values())


def test_probabilities_of_zero_and_one_are_allowed():
    y = np.array([0, 1])
    result = decision_curve(y, np.array([0.0, 1.0]), thresholds=[0.5])
    assert result.series["model"].tp[0] == 1
    assert result.series["model"].fp[0] == 0

"""Tests for decision curve analysis."""

from __future__ import annotations

import math

import numpy as np
import pytest

from clinical_roc_dca.dca import (
    DCAResult,
    DCASeries,
    decision_curve,
    default_thresholds,
    net_benefit,
)

Y = np.array([0, 0, 1, 1])
PROBS = np.array([0.1, 0.4, 0.6, 0.9])


def test_default_thresholds_cover_the_unit_interval():
    grid = default_thresholds()
    assert grid.size == 99
    assert grid[0] == pytest.approx(0.01)
    assert grid[-1] == pytest.approx(0.99)
    assert np.all(np.diff(grid) > 0.0)
    assert np.all((grid > 0.0) & (grid < 1.0))


def test_net_benefit_known_values():
    grid, values = net_benefit(Y, PROBS, [0.2, 0.5])
    assert list(grid) == [0.2, 0.5]
    assert values[0] == pytest.approx(0.4375)
    assert values[1] == pytest.approx(0.5)


def test_net_benefit_default_grid():
    grid, values = net_benefit(Y, PROBS)
    assert grid.size == 99
    assert values.size == 99


def test_net_benefit_counts():
    result = decision_curve(Y, PROBS, thresholds=[0.2, 0.5])
    series = result.series["model"]
    assert list(series.tp) == [2, 2]
    assert list(series.fp) == [1, 0]


def test_treat_all_baseline():
    result = decision_curve(Y, PROBS, thresholds=[0.2, 0.5])
    assert result.event_rate == pytest.approx(0.5)
    assert result.treat_all[0] == pytest.approx(0.375)
    assert result.treat_all[1] == pytest.approx(0.0)
    assert np.all(result.treat_none == 0.0)


def test_net_reduction_formula():
    result = decision_curve(Y, PROBS, thresholds=[0.2, 0.5])
    series = result.series["model"]
    grid = np.array([0.2, 0.5])
    expected = (series.net_benefit - result.treat_all) / (grid / (1.0 - grid))
    assert np.allclose(series.net_reduction, expected, atol=1e-15)
    assert np.allclose(series.net_reduction_per_100, expected * 100.0, atol=1e-14)


def test_net_reduction_known_value():
    result = decision_curve(Y, PROBS, thresholds=[0.2])
    series = result.series["model"]
    assert series.net_reduction[0] == pytest.approx(0.25)
    assert series.net_reduction_per_100[0] == pytest.approx(25.0)


def test_multiple_models():
    better = np.array([0.05, 0.2, 0.8, 0.95])
    result = decision_curve(Y, {"old": PROBS, "new": better}, thresholds=[0.2, 0.5])
    assert set(result.series) == {"old", "new"}
    assert result.series["new"].net_benefit[0] >= result.series["old"].net_benefit[0]


def test_model_lookup():
    result = decision_curve(Y, {"a": PROBS}, thresholds=0.3)
    assert result.model("a").name == "a"
    with pytest.raises(KeyError):
        result.model("missing")


def test_net_benefit_property_returns_first_model():
    result = decision_curve(Y, {"a": PROBS}, thresholds=0.3)
    assert np.array_equal(result.net_benefit, result.series["a"].net_benefit)


def test_at_helper_picks_nearest_threshold():
    result = decision_curve(Y, PROBS, thresholds=[0.15, 0.25, 0.45])
    values = result.at(0.22)
    assert values["threshold"] == 0.25
    assert values["net_benefit_none"] == 0.0
    assert values["net_benefit"] == pytest.approx(
        result.series["model"].net_benefit[1]
    )
    with pytest.raises(KeyError):
        result.at(0.2, name="missing")


def test_to_dict_round_trip():
    result = decision_curve(Y, {"a": PROBS, "b": PROBS}, thresholds=[0.2, 0.4])
    payload = result.to_dict()
    assert payload["n"] == 4
    assert payload["event_rate"] == pytest.approx(0.5)
    assert payload["thresholds"] == [0.2, 0.4]
    assert set(payload["series"]) == {"a", "b"}
    assert len(payload["series"]["a"]["net_benefit"]) == 2
    assert payload["treat_none"] == [0.0, 0.0]


def test_series_to_dict_has_all_keys():
    series = DCASeries(
        name="x",
        net_benefit=np.array([0.1]),
        net_reduction=np.array([0.2]),
        net_reduction_per_100=np.array([20.0]),
        tp=np.array([1]),
        fp=np.array([2]),
    )
    payload = series.to_dict()
    assert payload["net_benefit"] == [0.1]
    assert payload["tp"] == [1]
    assert payload["fp"] == [2]


def test_thresholds_are_sorted_and_unique():
    result = decision_curve(Y, PROBS, thresholds=[0.5, 0.2, 0.5, 0.3])
    assert list(result.thresholds) == [0.2, 0.3, 0.5]


@pytest.mark.parametrize("thresholds", [[], [0.0], [1.0], [-0.1], [0.5, 1.2]])
def test_invalid_thresholds(thresholds):
    with pytest.raises(ValueError):
        decision_curve(Y, PROBS, thresholds=thresholds)


def test_thresholds_must_be_finite():
    with pytest.raises(ValueError):
        decision_curve(Y, PROBS, thresholds=[0.2, math.nan])


@pytest.mark.parametrize("probs", [[0.1, 0.2], [0.1, 0.2, 0.3, 1.2], [0.1, -0.2, 0.3, 0.4]])
def test_probability_validation(probs):
    with pytest.raises(ValueError):
        decision_curve(Y, probs, thresholds=0.2)


def test_rejects_non_finite_probabilities():
    with pytest.raises(ValueError):
        decision_curve(Y, [0.1, math.nan, 0.6, 0.9], thresholds=0.2)


def test_rejects_bad_outcome():
    with pytest.raises(ValueError):
        decision_curve([0, 1, 2, 1], PROBS, thresholds=0.2)
    with pytest.raises(ValueError):
        decision_curve([], [], thresholds=0.2)


def test_rejects_empty_model_mapping():
    with pytest.raises(ValueError):
        decision_curve(Y, {}, thresholds=0.2)


def test_rejects_model_length_mismatch():
    with pytest.raises(ValueError):
        decision_curve(Y, {"a": PROBS, "b": [0.1, 0.2]}, thresholds=0.2)


def test_single_threshold_scalar_like_input():
    result = decision_curve(Y, PROBS, thresholds=[0.35])
    assert result.thresholds.size == 1
    assert math.isfinite(result.series["model"].net_benefit[0])


def test_all_negative_outcome():
    y = np.zeros(4)
    result = decision_curve(y, PROBS, thresholds=[0.2, 0.5])
    assert result.event_rate == 0.0
    assert result.treat_all[0] == pytest.approx(-0.25)
    assert result.series["model"].tp.sum() == 0


def test_all_positive_outcome():
    y = np.ones(4)
    result = decision_curve(y, PROBS, thresholds=[0.2])
    assert result.event_rate == 1.0
    assert result.treat_all[0] == pytest.approx(1.0)
    assert result.series["model"].tp[0] == 3


def test_net_benefit_is_zero_when_nobody_is_positive():
    grid, values = net_benefit(Y, PROBS, [0.95])
    assert values[0] == pytest.approx(0.0)


def test_perfect_model_never_worse_than_treat_all():
    y = np.array([0, 0, 0, 1, 1, 1])
    perfect = np.array([0.05, 0.1, 0.2, 0.8, 0.9, 0.95])
    result = decision_curve(y, perfect, thresholds=[0.1, 0.3, 0.5])
    assert np.all(
        result.series["model"].net_benefit
        >= result.treat_all - 1e-15
    )


def test_dca_result_type():
    result = decision_curve(Y, PROBS, thresholds=0.2)
    assert isinstance(result, DCAResult)
    assert result.n == 4
    assert isinstance(result.series["model"], DCASeries)


@pytest.mark.parametrize("name", ["demo240", "ties90", "fixed12", "risks120"])
def test_dca_on_all_datasets(datasets, name):
    blob = datasets[name]
    result = decision_curve(blob.y, {"old": blob.old, "new": blob.new})
    assert result.thresholds.size == 99
    for series in result.series.values():
        assert np.all(np.isfinite(series.net_benefit))
        assert np.all(np.isfinite(series.net_reduction))
        assert series.tp.shape == result.thresholds.shape

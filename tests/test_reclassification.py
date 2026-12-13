"""Tests for continuous and categorical NRI and for IDI."""

from __future__ import annotations

import math

import numpy as np
import pytest

from clinical_roc_dca.reclassification import (
    idi,
    nri_categorical,
    nri_continuous,
)

Y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
OLD = np.array([0.20, 0.30, 0.40, 0.50, 0.30, 0.35, 0.40, 0.45])
NEW = np.array([0.30, 0.40, 0.35, 0.70, 0.20, 0.25, 0.45, 0.43])


def test_continuous_nri_known_value():
    result = nri_continuous(Y, OLD, NEW)
    assert result.method == "continuous"
    assert result.nri_events == pytest.approx(0.5)
    assert result.nri_non_events == pytest.approx(0.5)
    assert result.nri == pytest.approx(1.0)


def test_continuous_nri_counts():
    result = nri_continuous(Y, OLD, NEW)
    assert (result.up_events, result.down_events) == (3, 1)
    assert (result.up_non_events, result.down_non_events) == (1, 3)
    assert result.n_events == 4
    assert result.n_non_events == 4


def test_continuous_nri_variance_formula():
    result = nri_continuous(Y, OLD, NEW)
    v_events = (3 + 1) / 4**2 - (3 - 1) ** 2 / 4**3
    v_non = (3 + 1) / 4**2 - (3 - 1) ** 2 / 4**3
    assert result.se == pytest.approx(math.sqrt(v_events + v_non), abs=1e-15)


def test_continuous_nri_z_and_p():
    result = nri_continuous(Y, OLD, NEW)
    assert result.z == pytest.approx(result.nri / result.se)
    expected_p = 2.0 * 0.5 * math.erfc(abs(result.z) / math.sqrt(2.0))
    assert result.p_value == pytest.approx(expected_p, abs=1e-14)


def test_continuous_nri_ci():
    result = nri_continuous(Y, OLD, NEW)
    half = 1.959963984540054 * result.se
    assert result.ci_lower == pytest.approx(result.nri - half, abs=1e-12)
    assert result.ci_upper == pytest.approx(result.nri + half, abs=1e-12)


def test_continuous_nri_is_antisymmetric():
    forward = nri_continuous(Y, OLD, NEW)
    backward = nri_continuous(Y, NEW, OLD)
    assert backward.nri == pytest.approx(-forward.nri, abs=1e-15)
    assert backward.se == pytest.approx(forward.se, abs=1e-15)


def test_continuous_nri_no_change_is_zero():
    result = nri_continuous(Y, OLD, OLD)
    assert result.nri == 0.0
    assert result.se == 0.0
    assert result.p_value == 1.0


def test_continuous_nri_worse_model_is_negative():
    result = nri_continuous(Y, NEW, OLD)
    assert result.nri < 0.0
    assert (result.up_events, result.down_events) == (1, 3)


def test_continuous_nri_ci_narrows_with_larger_sample():
    rng = np.random.default_rng(3)
    n = 400
    y = rng.integers(0, 2, n)
    old = np.clip(0.5 + 0.1 * (y - 0.5) + rng.normal(0, 0.1, n), 0, 1)
    new = np.clip(old + 0.05 * (2 * y - 1), 0, 1)
    result = nri_continuous(y, old, new)
    assert result.ci_upper - result.ci_lower < 1.0


def test_idi_known_value():
    result = idi(Y, OLD, NEW)
    d = NEW - OLD
    expected = float(d[Y == 1].mean() - d[Y == 0].mean())
    assert result.idi == pytest.approx(expected, abs=1e-15)
    assert result.mean_change_events == pytest.approx(float(d[Y == 1].mean()))
    assert result.mean_change_non_events == pytest.approx(float(d[Y == 0].mean()))


def test_idi_variance_formula():
    result = idi(Y, OLD, NEW)
    d = NEW - OLD
    expected = math.sqrt(
        float(np.var(d[Y == 1], ddof=1) / 4 + np.var(d[Y == 0], ddof=1) / 4)
    )
    assert result.se == pytest.approx(expected, abs=1e-15)
    assert result.z == pytest.approx(result.idi / result.se, abs=1e-12)


def test_idi_no_change_is_zero():
    result = idi(Y, OLD, OLD)
    assert result.idi == 0.0
    assert result.se == 0.0
    assert result.p_value == 1.0


def test_idi_is_antisymmetric():
    forward = idi(Y, OLD, NEW)
    backward = idi(Y, NEW, OLD)
    assert backward.idi == pytest.approx(-forward.idi, abs=1e-15)
    assert backward.se == pytest.approx(forward.se, abs=1e-15)


def test_idi_ci():
    result = idi(Y, OLD, NEW, alpha=0.1)
    half = 1.6448536269514722 * result.se
    assert result.ci_lower == pytest.approx(result.idi - half, abs=1e-10)
    assert result.ci_upper == pytest.approx(result.idi + half, abs=1e-10)


def test_categorical_nri_known_value():
    old = np.array([1, 2, 2, 3, 1, 2, 3, 3])
    new = np.array([2, 3, 2, 3, 1, 1, 2, 2])
    result = nri_categorical(Y, old, new)
    assert result.method == "categorical"
    assert result.nri_events == pytest.approx(0.5)
    assert result.nri_non_events == pytest.approx(0.75)
    assert result.nri == pytest.approx(1.25)


def test_categorical_nri_counts():
    old = np.array([1, 2, 2, 3, 1, 2, 3, 3])
    new = np.array([2, 3, 2, 3, 1, 1, 2, 2])
    result = nri_categorical(Y, old, new)
    assert (result.up_events, result.down_events) == (2, 0)
    assert (result.up_non_events, result.down_non_events) == (0, 3)


def test_categorical_nri_no_change():
    old = np.array([1, 2, 2, 3, 1, 2, 3, 3])
    result = nri_categorical(Y, old, old)
    assert result.nri == 0.0
    assert result.se == 0.0


def test_categorical_nri_explicit_levels():
    old = np.array(["low", "medium", "medium", "high", "low", "medium", "high", "high"])
    new = np.array(["medium", "high", "medium", "high", "low", "low", "medium", "medium"])
    levels = ["low", "medium", "high"]
    result = nri_categorical(Y, old, new, levels=levels)
    assert result.nri == pytest.approx(1.25)
    assert result.up_events == 2
    assert result.down_non_events == 3


def test_categorical_nri_rejects_unknown_levels():
    old = np.array([1, 2, 1, 2, 1, 2, 1, 2])
    new = np.array([2, 3, 1, 2, 1, 2, 1, 2])
    with pytest.raises(ValueError):
        nri_categorical(Y, old, new, levels=[1, 2])


def test_categorical_nri_rejects_duplicate_levels():
    old = np.array([1, 2, 1, 2, 1, 2, 1, 2])
    with pytest.raises(ValueError):
        nri_categorical(Y, old, old, levels=[1, 1, 2])


def test_categorical_nri_length_mismatch():
    old = np.array([1, 2, 3])
    new = np.array([1, 2, 3, 1])
    with pytest.raises(ValueError):
        nri_categorical(Y, old, new)


def test_categorical_nri_requires_two_events_each():
    y = np.array([1, 1, 1, 0])
    old = np.array([1, 2, 1, 2])
    new = np.array([2, 1, 2, 1])
    with pytest.raises(ValueError):
        nri_categorical(y, old, new)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1])
def test_alpha_validation(alpha):
    with pytest.raises(ValueError):
        nri_continuous(Y, OLD, NEW, alpha=alpha)
    with pytest.raises(ValueError):
        nri_categorical(Y, [1, 2, 2, 3, 1, 2, 3, 3], [2, 3, 2, 3, 1, 1, 2, 2], alpha=alpha)
    with pytest.raises(ValueError):
        idi(Y, OLD, NEW, alpha=alpha)


@pytest.mark.parametrize(
    "old, new",
    [
        ([0.2, 0.3], [0.1, 0.2, 0.3]),
        ([-0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], OLD),
        ([0.1, 0.2, 0.3, 1.2, 0.5, 0.6, 0.7, 0.8], OLD),
    ],
)
def test_probability_validation(old, new):
    with pytest.raises(ValueError):
        nri_continuous(Y, old, new)


def test_requires_two_of_each_class():
    with pytest.raises(ValueError):
        nri_continuous(np.array([1, 1, 1, 0]), [0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5])


def test_bad_outcome_labels():
    with pytest.raises(ValueError):
        nri_continuous(np.array([0, 1, 2, 0, 1, 0, 1, 0]), OLD, NEW)


def test_nri_to_dict():
    payload = nri_continuous(Y, OLD, NEW).to_dict()
    for key in (
        "method",
        "nri",
        "nri_events",
        "nri_non_events",
        "se",
        "z",
        "p_value",
        "ci_lower",
        "ci_upper",
        "n_events",
        "n_non_events",
        "up_events",
        "down_events",
        "up_non_events",
        "down_non_events",
    ):
        assert key in payload


def test_idi_to_dict():
    payload = idi(Y, OLD, NEW).to_dict()
    for key in (
        "idi",
        "mean_change_events",
        "mean_change_non_events",
        "se",
        "z",
        "p_value",
        "ci_lower",
        "ci_upper",
    ):
        assert key in payload


@pytest.mark.parametrize("name", ["demo240", "ties90", "fixed12", "risks120"])
@pytest.mark.parametrize("function", [nri_continuous, idi])
def test_reclassification_on_all_datasets(datasets, name, function):
    blob = datasets[name]
    result = function(blob.y, blob.old, blob.new)
    assert math.isfinite(result.se)
    assert 0.0 <= result.p_value <= 1.0
    assert result.ci_lower <= result.ci_upper
    if result.se > 0.0:
        assert result.ci_lower < result.ci_upper


def test_categorical_matches_continuous_for_single_step_categories():
    old_codes = np.array([1, 2, 2, 3, 1, 2, 3, 3], dtype=float)
    new_codes = np.array([2, 3, 2, 3, 1, 1, 2, 2], dtype=float)
    categorical = nri_categorical(Y, old_codes.astype(int), new_codes.astype(int))
    continuous = nri_continuous(Y, old_codes / 3.0, new_codes / 3.0)
    assert categorical.nri == pytest.approx(continuous.nri, abs=1e-15)

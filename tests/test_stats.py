"""Tests for the normal and Student-t helpers."""

from __future__ import annotations

import math

import pytest

from clinical_roc_dca._stats import (
    clamp01,
    norm_cdf,
    norm_ppf,
    norm_sf,
    t_cdf,
    t_ppf,
    t_sf,
    t_two_sided_p,
    two_sided_p,
)


def test_norm_cdf_known_values():
    assert norm_cdf(0.0) == pytest.approx(0.5, abs=1e-15)
    assert norm_cdf(1.959963984540054) == pytest.approx(0.975, abs=1e-13)
    assert norm_cdf(-1.959963984540054) == pytest.approx(0.025, abs=1e-13)


def test_norm_cdf_symmetry():
    for value in (0.1, 0.7, 1.3, 2.5, 4.0):
        assert norm_cdf(value) + norm_cdf(-value) == pytest.approx(1.0, abs=1e-15)


def test_norm_sf_is_one_minus_cdf():
    for value in (-3.0, -0.5, 0.0, 0.9, 3.2):
        assert norm_sf(value) == pytest.approx(1.0 - norm_cdf(value), abs=1e-15)


def test_norm_ppf_round_trip():
    for probability in (1e-6, 0.01, 0.2, 0.5, 0.8, 0.975, 0.999999):
        value = norm_ppf(probability)
        assert norm_cdf(value) == pytest.approx(probability, abs=1e-13)


def test_norm_ppf_975():
    assert norm_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-12)


@pytest.mark.parametrize("probability", [0.0, 1.0, -0.1, 1.5])
def test_norm_ppf_rejects_out_of_range(probability):
    with pytest.raises(ValueError):
        norm_ppf(probability)


def test_two_sided_p_at_zero_is_one():
    assert two_sided_p(0.0) == pytest.approx(1.0, abs=1e-15)


def test_two_sided_p_known_value():
    assert two_sided_p(1.959963984540054) == pytest.approx(0.05, abs=1e-13)


@pytest.mark.parametrize("magnitude", [0.5, 1.0, 2.0, 4.0])
def test_two_sided_p_is_symmetric(magnitude):
    assert two_sided_p(magnitude) == pytest.approx(two_sided_p(-magnitude), abs=1e-15)


def test_clamp01():
    assert clamp01(-2.0) == 0.0
    assert clamp01(0.35) == 0.35
    assert clamp01(7.0) == 1.0


def test_t_cdf_cauchy_is_arctan():
    # df = 1 is the standard Cauchy distribution.
    assert t_cdf(1.0, 1) == pytest.approx(0.75, abs=1e-12)
    assert t_cdf(0.0, 1) == pytest.approx(0.5, abs=1e-15)
    assert t_cdf(-1.0, 1) == pytest.approx(0.25, abs=1e-12)


def test_t_cdf_matches_known_quantile():
    # qt(0.975, 10) = 2.228138851986274
    assert t_cdf(2.228138851986274, 10) == pytest.approx(0.975, abs=1e-12)


def test_t_cdf_approaches_normal():
    assert t_cdf(1.959963984540054, 10**8) == pytest.approx(0.975, abs=1e-8)


def test_t_sf_and_two_sided():
    assert t_sf(2.228138851986274, 10) == pytest.approx(0.025, abs=1e-12)
    assert t_two_sided_p(2.228138851986274, 10) == pytest.approx(0.05, abs=1e-12)


@pytest.mark.parametrize(
    "df, expected",
    [
        (1, 12.706204736174698),
        (2, 4.302652729749464),
        (5, 2.570581835636314),
        (10, 2.228138851986274),
        (30, 2.042272456301238),
        (120, 1.979930405184194),
    ],
)
def test_t_ppf_975_matches_r(df, expected):
    assert t_ppf(0.975, df) == pytest.approx(expected, abs=1e-9)


def test_t_ppf_symmetry_and_median():
    assert t_ppf(0.5, 7) == 0.0
    assert t_ppf(0.1, 7) == pytest.approx(-t_ppf(0.9, 7), abs=1e-12)


@pytest.mark.parametrize("probability", [0.0, 1.0, -0.2])
def test_t_ppf_rejects_out_of_range(probability):
    with pytest.raises(ValueError):
        t_ppf(probability, 5)


@pytest.mark.parametrize("df", [0.0, -1.0, math.inf])
def test_t_cdf_rejects_bad_df(df):
    with pytest.raises(ValueError):
        t_cdf(1.0, df)

"""Tests for the synthetic demo cohort."""

from __future__ import annotations

import numpy as np
import pytest

from clinical_roc_dca import demo_cohort, demo_data
from clinical_roc_dca.roc import roc_curve


def test_default_size_and_columns():
    cohort = demo_cohort()
    assert len(cohort) == 400
    assert cohort.outcome.size == 400
    assert cohort.old_risk.size == 400
    assert cohort.new_risk.size == 400


def test_reproducible_for_same_seed():
    first = demo_cohort(n=120, seed=11)
    second = demo_cohort(n=120, seed=11)
    assert np.array_equal(first.outcome, second.outcome)
    assert np.array_equal(first.old_risk, second.old_risk)
    assert np.array_equal(first.new_risk, second.new_risk)


def test_different_seeds_differ():
    first = demo_cohort(n=120, seed=11)
    second = demo_cohort(n=120, seed=12)
    assert not np.array_equal(first.old_risk, second.old_risk)


def test_demo_data_is_an_alias():
    assert np.array_equal(
        demo_cohort(n=60, seed=5).new_risk, demo_data(n=60, seed=5).new_risk
    )


def test_subject_ids_are_sequential():
    cohort = demo_cohort(n=30, seed=1)
    assert list(cohort.subject_id) == list(range(1, 31))


def test_outcome_is_binary():
    cohort = demo_cohort(n=200, seed=3)
    assert set(np.unique(cohort.outcome)).issubset({0, 1})


def test_risks_are_probabilities():
    cohort = demo_cohort(n=200, seed=3)
    assert np.all((cohort.old_risk >= 0.0) & (cohort.old_risk <= 1.0))
    assert np.all((cohort.new_risk >= 0.0) & (cohort.new_risk <= 1.0))


def test_event_rate_is_clinically_plausible():
    cohort = demo_cohort(n=400, seed=9)
    rate = float(cohort.outcome.mean())
    assert 0.15 <= rate <= 0.45


def test_new_model_has_higher_auc():
    cohort = demo_cohort(n=400, seed=9)
    old = roc_curve(cohort.outcome, cohort.old_risk)
    new = roc_curve(cohort.outcome, cohort.new_risk)
    assert new.auc > old.auc
    assert new.auc > 0.7


def test_new_model_improves_reclassification():
    from clinical_roc_dca.reclassification import idi, nri_continuous

    cohort = demo_cohort(n=400, seed=9)
    assert nri_continuous(cohort.outcome, cohort.old_risk, cohort.new_risk).nri > 0.0
    assert idi(cohort.outcome, cohort.old_risk, cohort.new_risk).idi > 0.0


def test_as_columns():
    cohort = demo_cohort(n=25, seed=2)
    columns = cohort.as_columns()
    assert set(columns) == {
        "subject_id",
        "outcome",
        "age",
        "biomarker",
        "comorbidity",
        "old_risk",
        "new_risk",
    }
    assert len(columns["age"]) == 25


def test_covariates_have_expected_ranges():
    cohort = demo_cohort(n=200, seed=13)
    assert np.all((cohort.age >= 25) & (cohort.age <= 90))
    assert np.all(cohort.biomarker > 0)
    assert np.all(cohort.comorbidity >= 0)


@pytest.mark.parametrize("n", [0, 1, 10, 19])
def test_small_n_is_rejected(n):
    with pytest.raises(ValueError):
        demo_cohort(n=n)


def test_n_is_cast_to_int():
    cohort = demo_cohort(n=25.0, seed=1)
    assert len(cohort) == 25

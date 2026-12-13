"""Tests for reading and writing cohorts."""

from __future__ import annotations

import io
import sys

import numpy as np
import pytest

from clinical_roc_dca.io import Cohort, read_cohort, read_table, write_cohort_csv

CSV = """subject,outcome,old_risk,new_risk
1,0,0.10,0.12
2,1,0.40,0.55
3,0,0.20,0.31
4,1,0.80,0.90
"""


def _write(tmp_path, text: str, name: str = "cohort.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_read_cohort_by_name(tmp_path):
    cohort = read_cohort(_write(tmp_path, CSV))
    assert len(cohort) == 4
    assert list(cohort.outcome) == [0.0, 1.0, 0.0, 1.0]
    assert list(cohort["old"]) == [0.10, 0.40, 0.20, 0.80]
    assert list(cohort["new"]) == [0.12, 0.55, 0.31, 0.90]


def test_read_table_returns_header_and_rows(tmp_path):
    header, rows = read_table(_write(tmp_path, CSV))
    assert header == ["subject", "outcome", "old_risk", "new_risk"]
    assert len(rows) == 4
    assert rows[0][0] == "1"


def test_custom_column_names(tmp_path):
    text = """id,event,baseline,updated
a,0,0.2,0.3
b,1,0.6,0.8
"""
    cohort = read_cohort(
        _write(tmp_path, text), outcome="event", old="baseline", new="updated"
    )
    assert len(cohort) == 2
    assert list(cohort["new"]) == [0.3, 0.8]


def test_column_by_index(tmp_path):
    cohort = read_cohort(_write(tmp_path, CSV), outcome=1, old=2, new=3)
    assert len(cohort) == 4


def test_missing_values_are_dropped(tmp_path):
    text = """outcome,old_risk,new_risk
0,0.1,0.2
1,,0.4
0,0.3,NA
1,0.6,0.8
"""
    cohort = read_cohort(_write(tmp_path, text))
    assert len(cohort) == 2
    assert list(cohort.outcome) == [0.0, 1.0]


def test_all_missing_rows_is_an_error(tmp_path):
    text = """outcome,old_risk,new_risk
0,,
1,,
"""
    with pytest.raises(ValueError):
        read_cohort(_write(tmp_path, text))


def test_tab_delimiter_is_inferred(tmp_path):
    text = "outcome\told_risk\tnew_risk\n0\t0.1\t0.2\n1\t0.7\t0.9\n"
    cohort = read_cohort(_write(tmp_path, text, "cohort.tsv"))
    assert len(cohort) == 2


def test_semicolon_delimiter_is_inferred(tmp_path):
    text = "outcome;old_risk;new_risk\n0;0.1;0.2\n1;0.7;0.9\n"
    cohort = read_cohort(_write(tmp_path, text, "cohort.txt"))
    assert len(cohort) == 2


def test_explicit_delimiter(tmp_path):
    text = "outcome|old_risk|new_risk\n0|0.1|0.2\n1|0.7|0.9\n"
    cohort = read_cohort(_write(tmp_path, text), delimiter="|")
    assert len(cohort) == 2


def test_quoted_fields(tmp_path):
    text = 'outcome,old_risk,new_risk\n0,"0.1","0.2"\n1,"0.7","0.9"\n'
    cohort = read_cohort(_write(tmp_path, text))
    assert len(cohort) == 2


def test_blank_lines_are_ignored(tmp_path):
    text = "outcome,old_risk,new_risk\n\n0,0.1,0.2\n\n1,0.7,0.9\n\n"
    cohort = read_cohort(_write(tmp_path, text))
    assert len(cohort) == 2


def test_missing_column_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        read_cohort(_write(tmp_path, CSV), outcome="nope")


def test_out_of_range_index_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        read_cohort(_write(tmp_path, CSV), outcome=99)


def test_ragged_row_is_an_error(tmp_path):
    text = "outcome,old_risk,new_risk\n0,0.1\n1,0.7,0.9\n"
    with pytest.raises(ValueError):
        read_cohort(_write(tmp_path, text))


def test_non_numeric_value_is_an_error(tmp_path):
    text = "outcome,old_risk,new_risk\n0,0.1,abc\n1,0.7,0.9\n"
    with pytest.raises(ValueError):
        read_cohort(_write(tmp_path, text))


def test_empty_file_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        read_table(_write(tmp_path, "   \n"))


def test_header_only_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        read_table(_write(tmp_path, "outcome,old_risk,new_risk\n"))


def test_extra_columns_are_kept(tmp_path):
    text = """outcome,old_risk,new_risk,old_cat,new_cat
0,0.1,0.2,low,low
1,0.7,0.9,low,high
"""
    cohort = read_cohort(
        _write(tmp_path, text),
        extra_columns=[("old_category", "old_cat"), ("new_category", "new_cat")],
    )
    assert cohort.extra["old_category"] == ["low", "low"]
    assert cohort.extra["new_category"] == ["low", "high"]


def test_risk_columns_mapping(tmp_path):
    cohort = read_cohort(
        _write(tmp_path, CSV),
        risk_columns=[("baseline", "old_risk"), ("followup", "new_risk")],
    )
    assert set(cohort.risks) == {"baseline", "followup"}


def test_stdin_reading(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(CSV))
    cohort = read_cohort("-")
    assert len(cohort) == 4


def test_cohort_protocol():
    cohort = Cohort([0, 1], {"a": [0.2, 0.7]})
    assert len(cohort) == 2
    assert cohort.n == 2
    assert np.array_equal(cohort["a"], np.array([0.2, 0.7]))


def test_write_cohort_csv_text():
    cohort = Cohort([0, 1], {"old": [0.2, 0.7], "new": [0.25, 0.8]})
    text = write_cohort_csv(cohort)
    lines = text.strip().splitlines()
    assert lines[0] == "subject_id,outcome,old,new"
    assert lines[1].startswith("1,0,")
    assert len(lines) == 3


def test_write_cohort_csv_file(tmp_path):
    cohort = Cohort([0, 1], {"old": [0.2, 0.7], "new": [0.25, 0.8]})
    path = tmp_path / "out.csv"
    write_cohort_csv(cohort, path)
    assert path.read_text(encoding="utf-8").startswith("subject_id,outcome")


def test_round_trip(tmp_path):
    cohort = Cohort(
        [0, 1, 0, 1],
        {"old": [0.1, 0.4, 0.2, 0.8], "new": [0.12, 0.55, 0.31, 0.9]},
    )
    path = tmp_path / "cohort.csv"
    write_cohort_csv(cohort, path)
    loaded = read_cohort(path, old="old", new="new")
    assert np.allclose(loaded["old"], cohort["old"])
    assert np.allclose(loaded["new"], cohort["new"])

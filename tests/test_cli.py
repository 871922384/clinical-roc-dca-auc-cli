"""End-to-end tests for the command-line interface."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from clinical_roc_dca import __version__, demo_cohort
from clinical_roc_dca.cli import build_parser, main


def _cohort_csv(cohort, *, categories: bool = False) -> str:
    header = ["subject_id", "outcome", "old_risk", "new_risk"]
    if categories:
        header += ["old_cat", "new_cat"]
    lines = [",".join(header)]
    for index in range(len(cohort)):
        row = [
            str(index + 1),
            str(int(cohort.outcome[index])),
            repr(float(cohort.old_risk[index])),
            repr(float(cohort.new_risk[index])),
        ]
        if categories:
            old_cat = 1 + int(cohort.old_risk[index] > 0.3) + int(
                cohort.old_risk[index] > 0.6
            )
            new_cat = 1 + int(cohort.new_risk[index] > 0.3) + int(
                cohort.new_risk[index] > 0.6
            )
            row += [str(old_cat), str(new_cat)]
        lines.append(",".join(row))
    return "\n".join(lines) + "\n"


@pytest.fixture
def cohort_file(tmp_path):
    cohort = demo_cohort(n=120, seed=31)
    path = tmp_path / "cohort.csv"
    path.write_text(_cohort_csv(cohort), encoding="utf-8")
    return path


@pytest.fixture
def categorical_file(tmp_path):
    cohort = demo_cohort(n=120, seed=31)
    path = tmp_path / "categories.csv"
    path.write_text(_cohort_csv(cohort, categories=True), encoding="utf-8")
    return path


def test_parser_program_name():
    assert build_parser().prog == "clinical-roc-dca"


def test_version(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_demo_to_stdout(capsys):
    assert main(["demo", "--n", "25", "--seed", "4"]) == 0
    text = capsys.readouterr().out
    lines = text.strip().splitlines()
    assert lines[0].startswith("subject_id,outcome,age")
    assert len(lines) == 26


def test_demo_to_file(tmp_path, capsys):
    path = tmp_path / "demo.csv"
    assert main(["demo", "--n", "25", "--output", str(path)]) == 0
    assert capsys.readouterr().out == ""
    assert path.read_text(encoding="utf-8").count("\n") == 26


@pytest.mark.parametrize("n", ["0", "10", "19"])
def test_demo_rejects_small_n(n, capsys):
    assert main(["demo", "--n", n]) == 1
    assert "error:" in capsys.readouterr().err


def test_analyse_json(cohort_file, capsys):
    assert main(["analyse", str(cohort_file)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["n"] == 120
    assert 0.0 < report["roc"]["auc"] < 1.0
    assert "comparison" in report
    assert set(report["cutoffs"]) == {"youden", "closest_topleft", "cost"}
    assert "reclassification" in report
    assert len(report["dca"]["thresholds"]) == 99


def test_analyse_accepts_american_spelling(cohort_file, capsys):
    assert main(["analyze", str(cohort_file)]) == 0
    assert json.loads(capsys.readouterr().out)["n"] == 120


def test_analyse_markdown(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--format", "markdown"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("# ROC and decision curve analysis")
    assert "## Decision curve analysis" in text


def test_analyse_csv(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--format", "csv"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("threshold,")
    assert "net_benefit_new" in text


def test_analyse_svg(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--format", "svg"]) == 0
    root = ET.fromstring(capsys.readouterr().out)
    assert root.tag.endswith("svg")


def test_analyse_writes_output_file(cohort_file, tmp_path, capsys):
    path = tmp_path / "out.json"
    assert main(["analyse", str(cohort_file), "--output", str(path)]) == 0
    assert capsys.readouterr().out == ""
    assert json.loads(path.read_text(encoding="utf-8"))["n"] == 120


def test_analyse_skips_dca(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--no-dca"]) == 0
    assert "dca" not in json.loads(capsys.readouterr().out)


def test_analyse_skips_reclassification(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--no-reclassification"]) == 0
    assert "reclassification" not in json.loads(capsys.readouterr().out)


def test_analyse_custom_threshold_grid(cohort_file, capsys):
    argv = [
        "analyse",
        str(cohort_file),
        "--threshold-min",
        "0.1",
        "--threshold-max",
        "0.5",
        "--threshold-step",
        "0.1",
    ]
    assert main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dca"]["thresholds"] == [0.1, 0.2, 0.3, 0.4, 0.5]


def test_analyse_direction_less(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--direction", "less"]) == 0
    less = json.loads(capsys.readouterr().out)["roc"]["auc"]
    assert main(["analyse", str(cohort_file)]) == 0
    greater = json.loads(capsys.readouterr().out)["roc"]["auc"]
    assert less + greater == pytest.approx(1.0, abs=1e-12)


def test_analyse_categorical_nri(categorical_file, capsys):
    argv = [
        "analyse",
        str(categorical_file),
        "--old-category",
        "old_cat",
        "--new-category",
        "new_cat",
    ]
    assert main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert "nri_categorical" in report["reclassification"]
    assert report["reclassification"]["nri_categorical"]["method"] == "categorical"


def test_analyse_requires_both_category_columns(categorical_file, capsys):
    assert main(["analyse", str(categorical_file), "--old-category", "old_cat"]) == 1
    assert "together" in capsys.readouterr().err


def test_analyse_stdin(cohort_file, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(cohort_file.read_text(encoding="utf-8")))
    assert main(["analyse"]) == 0
    assert json.loads(capsys.readouterr().out)["n"] == 120


def test_analyse_missing_file(capsys):
    assert main(["analyse", "/nonexistent/cohort.csv"]) == 1
    assert "error:" in capsys.readouterr().err


def test_analyse_missing_column(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--new", "absent"]) == 1
    assert "not found" in capsys.readouterr().err


def test_analyse_invalid_alpha(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--alpha", "1.5"]) == 1
    assert "alpha" in capsys.readouterr().err


def test_analyse_invalid_cost_ratio(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--cost-ratio", "0"]) == 1
    assert "cost-ratio" in capsys.readouterr().err


def test_analyse_invalid_threshold_range(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--threshold-min", "0.995"]) == 1
    assert "thresholds" in capsys.readouterr().err


def test_csv_requires_dca(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--format", "csv", "--no-dca"]) == 1
    assert "requires" in capsys.readouterr().err


def test_svg_requires_dca(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--format", "svg", "--no-dca"]) == 1


def test_custom_title(cohort_file, capsys):
    assert main(["analyse", str(cohort_file), "--title", "My report"]) == 0
    assert json.loads(capsys.readouterr().out)["title"] == "My report"


def test_module_entry_point():
    proc = subprocess.run(
        [sys.executable, "-m", "clinical_roc_dca", "demo", "--n", "20"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("subject_id,outcome")


def test_column_index_selection(tmp_path, capsys):
    path = tmp_path / "plain.csv"
    path.write_text(
        "a,b,c\n0,0.1,0.2\n1,0.7,0.9\n0,0.2,0.3\n1,0.9,0.95\n",
        encoding="utf-8",
    )
    assert main(["analyse", str(path), "--outcome", "0", "--old", "1", "--new", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["n"] == 4


def test_svg_dimensions(cohort_file, tmp_path, capsys):
    path = tmp_path / "plot.svg"
    argv = [
        "analyse",
        str(cohort_file),
        "--format",
        "svg",
        "--width",
        "1100",
        "--height",
        "520",
        "--output",
        str(path),
    ]
    assert main(argv) == 0
    root = ET.fromstring(path.read_text(encoding="utf-8"))
    assert root.attrib["width"] == "1100"
    assert root.attrib["height"] == "520"

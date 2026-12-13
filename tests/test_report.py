"""Tests for JSON, Markdown and CSV reports."""

from __future__ import annotations

import json

import pytest

from clinical_roc_dca.cutoffs import best_cutoff
from clinical_roc_dca.dca import decision_curve
from clinical_roc_dca.reclassification import idi, nri_continuous
from clinical_roc_dca.report import (
    build_report,
    dumps_json,
    render_csv,
    render_markdown,
    write_report,
)
from clinical_roc_dca.roc import delong_test, roc_curve


@pytest.fixture
def parts(datasets):
    blob = datasets["demo240"]
    roc = roc_curve(blob.y, blob.new)
    old = roc_curve(blob.y, blob.old)
    return {
        "blob": blob,
        "roc": roc,
        "delong": delong_test(old, roc, paired=True),
        "cutoffs": {
            "youden": best_cutoff(roc, method="youden"),
            "closest_topleft": best_cutoff(roc, method="closest_topleft"),
        },
        "nri": nri_continuous(blob.y, blob.old, blob.new),
        "idi": idi(blob.y, blob.old, blob.new),
        "dca": decision_curve(blob.y, {"old": blob.old, "new": blob.new}),
    }


def test_build_report_structure(parts):
    report = build_report(
        roc=parts["roc"],
        delong=parts["delong"],
        cutoffs=parts["cutoffs"],
        nri=parts["nri"],
        idi=parts["idi"],
        dca=parts["dca"],
        title="Example",
        metadata={"source": "demo"},
    )
    assert report["title"] == "Example"
    assert report["generated_by"].startswith("clinical-roc-dca")
    assert report["n"] == 240
    assert set(report) >= {
        "roc",
        "comparison",
        "cutoffs",
        "reclassification",
        "dca",
        "metadata",
    }
    assert set(report["cutoffs"]) == {"youden", "closest_topleft"}
    assert report["reclassification"]["nri"]["method"] == "continuous"


def test_build_report_minimal(parts):
    report = build_report(roc=parts["roc"])
    assert set(report) == {"title", "generated_by", "n", "event_rate", "roc"}
    assert report["roc"]["auc_ci"][0] < report["roc"]["auc_ci"][1]


def test_dumps_json_is_valid(parts):
    report = build_report(roc=parts["roc"], dca=parts["dca"])
    text = dumps_json(report)
    parsed = json.loads(text)
    assert parsed["n"] == 240
    assert len(parsed["dca"]["thresholds"]) == 99


def test_dumps_json_replaces_non_finite(parts):
    report = build_report(roc=parts["roc"])
    report["roc"]["se"] = float("nan")
    text = dumps_json(report)
    parsed = json.loads(text)
    assert parsed["roc"]["se"] is None


def test_markdown_sections(parts):
    report = build_report(
        roc=parts["roc"],
        delong=parts["delong"],
        cutoffs=parts["cutoffs"],
        nri=parts["nri"],
        idi=parts["idi"],
        dca=parts["dca"],
    )
    text = render_markdown(report)
    for heading in (
        "# ROC and decision curve analysis",
        "## Discrimination",
        "## AUC comparison (DeLong)",
        "## Optimal cut-offs",
        "## Reclassification",
        "## Decision curve analysis",
    ):
        assert heading in text
    assert "Research use only" in text
    assert "| AUC (trapezoidal) |" in text


def test_markdown_without_optional_sections(parts):
    text = render_markdown(build_report(roc=parts["roc"]))
    assert "## Discrimination" in text
    assert "## AUC comparison" not in text
    assert "## Decision curve analysis" not in text


def test_csv_table(parts):
    text = render_csv(parts["dca"])
    lines = text.strip().splitlines()
    header = lines[0].split(",")
    assert header[:3] == ["threshold", "net_benefit_all", "net_benefit_none"]
    assert "net_benefit_old" in header
    assert "net_benefit_new" in header
    assert len(lines) == 100


def test_csv_with_cutoff(parts):
    text = render_csv(parts["dca"], parts["cutoffs"]["youden"])
    assert "cutoff_rule,youden" in text
    assert "cutoff_threshold," in text
    assert "cutoff_sensitivity," in text


def test_csv_single_model(datasets):
    blob = datasets["demo240"]
    dca = decision_curve(blob.y, blob.new)
    text = render_csv(dca)
    header = text.splitlines()[0]
    assert "net_benefit_model" in header
    assert "net_benefit_old" not in header


def test_write_json(parts, tmp_path):
    path = tmp_path / "report.json"
    result = write_report(
        path,
        roc=parts["roc"],
        delong=parts["delong"],
        dca=parts["dca"],
    )
    assert result == path
    parsed = json.loads(path.read_text(encoding="utf-8"))
    assert parsed["n"] == 240


def test_write_markdown(parts, tmp_path):
    path = tmp_path / "report.md"
    write_report(path, roc=parts["roc"], dca=parts["dca"])
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# ")


def test_write_csv(parts, tmp_path):
    path = tmp_path / "report.csv"
    write_report(path, roc=parts["roc"], dca=parts["dca"])
    assert path.read_text(encoding="utf-8").startswith("threshold,")


def test_write_csv_requires_dca(parts, tmp_path):
    with pytest.raises(ValueError):
        write_report(tmp_path / "report.csv", roc=parts["roc"])


def test_write_report_rejects_unknown_suffix(parts, tmp_path):
    with pytest.raises(ValueError):
        write_report(tmp_path / "report.xlsx", roc=parts["roc"])


def test_metadata_is_preserved(parts):
    report = build_report(roc=parts["roc"], metadata={"alpha": 0.05})
    assert report["metadata"] == {"alpha": 0.05}
    assert "alpha" in json.loads(dumps_json(report))["metadata"]


def test_markdown_p_value_sentence(parts):
    report = build_report(roc=parts["roc"], delong=parts["delong"])
    text = render_markdown(report)
    assert "differ" in text


def test_json_is_deterministic(parts):
    first = dumps_json(build_report(roc=parts["roc"], dca=parts["dca"]))
    second = dumps_json(build_report(roc=parts["roc"], dca=parts["dca"]))
    assert first == second

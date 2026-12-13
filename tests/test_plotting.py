"""Tests for the two-panel SVG renderer."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from clinical_roc_dca.cutoffs import youden_cutoff
from clinical_roc_dca.dca import decision_curve
from clinical_roc_dca.plotting import render_roc_dca_svg
from clinical_roc_dca.roc import roc_curve


@pytest.fixture
def chart(datasets):
    blob = datasets["demo240"]
    roc = roc_curve(blob.y, blob.new)
    dca = decision_curve(blob.y, {"old": blob.old, "new": blob.new})
    return roc, dca


def test_returns_well_formed_svg(chart):
    roc, dca = chart
    svg = render_roc_dca_svg(roc, dca)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert root.attrib["width"] == "960"
    assert root.attrib["height"] == "470"


def test_svg_contains_roc_and_dca_curves(chart):
    roc, dca = chart
    svg = render_roc_dca_svg(roc, dca)
    assert svg.count("<polyline") >= 4  # ROC, treat all, two models
    assert "1 - specificity" in svg
    assert "Threshold probability" in svg
    assert "Net benefit" in svg


def test_svg_reports_auc_and_ci(chart):
    roc, dca = chart
    svg = render_roc_dca_svg(roc, dca)
    assert f"AUC = {roc.auc:.3f}" in svg
    lower, upper = roc.ci()
    assert f"{lower:.3f}-{upper:.3f}" in svg


def test_title_is_rendered_and_escaped(chart):
    roc, dca = chart
    svg = render_roc_dca_svg(roc, dca, title="A < B & C")
    assert "A &lt; B &amp; C" in svg


def test_cutoff_marker_is_drawn(chart):
    roc, dca = chart
    cutoff = youden_cutoff(roc.y_true, roc.scores)
    svg = render_roc_dca_svg(roc, dca, cutoff=cutoff)
    assert "<circle" in svg
    assert "cut-off" in svg
    assert f"{cutoff.threshold:.3g}" in svg


def test_legend_can_be_disabled(chart):
    roc, dca = chart
    with_legend = render_roc_dca_svg(roc, dca, show_legend=True)
    without = render_roc_dca_svg(roc, dca, show_legend=False)
    assert "Treat all" in with_legend
    assert "Treat all" not in without
    assert len(without) < len(with_legend)


def test_custom_dimensions(chart):
    roc, dca = chart
    svg = render_roc_dca_svg(roc, dca, width=1200, height=600)
    root = ET.fromstring(svg)
    assert root.attrib["width"] == "1200"
    assert root.attrib["height"] == "600"


@pytest.mark.parametrize("width, height", [(200, 400), (800, 200), (0, 0)])
def test_invalid_dimensions(chart, width, height):
    roc, dca = chart
    with pytest.raises(ValueError):
        render_roc_dca_svg(roc, dca, width=width, height=height)


def test_many_models_are_coloured(chart):
    roc, dca = chart
    assert len(dca.series) == 2
    svg = render_roc_dca_svg(roc, dca)
    for name in dca.series:
        assert name in svg


def test_research_disclaimer(chart):
    roc, dca = chart
    svg = render_roc_dca_svg(roc, dca)
    assert "Research use only" in svg


def test_svg_has_no_nan_coordinates(chart):
    roc, dca = chart
    svg = render_roc_dca_svg(roc, dca)
    assert "nan" not in svg.lower()


def test_three_model_legend(datasets):
    blob = datasets["demo240"]
    roc = roc_curve(blob.y, blob.new)
    dca = decision_curve(
        blob.y, {"old": blob.old, "new": blob.new, "copy": blob.new}
    )
    svg = render_roc_dca_svg(roc, dca)
    assert "copy" in svg


def test_roc_with_extreme_auc_renders(datasets):
    blob = datasets["fixed12"]
    roc = roc_curve(blob.y, blob.new)
    dca = decision_curve(blob.y, blob.new)
    svg = render_roc_dca_svg(roc, dca)
    assert svg.startswith("<svg")


def test_dca_with_single_threshold(chart):
    roc, _ = chart
    dca = decision_curve(roc.y_true, roc.scores, thresholds=[0.3])
    svg = render_roc_dca_svg(roc, dca)
    assert "<svg" in svg

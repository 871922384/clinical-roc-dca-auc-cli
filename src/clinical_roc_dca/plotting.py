"""A dependency-free two-panel SVG renderer: ROC curve and decision curve.

The output is a standalone SVG document that can be embedded in HTML, a
notebook or a PDF pipeline without a plotting library.
"""

from __future__ import annotations

import math
from typing import Sequence
from xml.sax.saxutils import escape

import numpy as np

from .cutoffs import CutoffResult
from .dca import DCAResult
from .roc import ROCResult

__all__ = ["render_roc_dca_svg", "SvgPlot"]

_PALETTE = ("#2b6cb0", "#c05621", "#2f855a", "#6b46c1")


class SvgPlot:
    """Minimal SVG document builder."""

    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height
        self._parts: list[str] = []

    def add(self, markup: str) -> None:
        self._parts.append(markup)

    @staticmethod
    def _attrs(attrs: dict[str, object]) -> str:
        return " ".join(
            f'{key.replace("_", "-")}="{escape(str(value), {chr(34): "&quot;"})}"'
            for key, value in attrs.items()
        )

    def line(self, x1: float, y1: float, x2: float, y2: float, **attrs: object) -> None:
        self.add(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f"{self._attrs(attrs)}/>"
        )

    def rect(self, x: float, y: float, w: float, h: float, **attrs: object) -> None:
        self.add(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f"{self._attrs(attrs)}/>"
        )

    def circle(self, cx: float, cy: float, r: float, **attrs: object) -> None:
        self.add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" {self._attrs(attrs)}/>')

    def polyline(self, points: Sequence[tuple[float, float]], **attrs: object) -> None:
        if len(points) < 2:
            return
        coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        self.add(f'<polyline points="{coordinates}" {self._attrs(attrs)}/>')

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        anchor: str = "start",
        size: float = 12,
        fill: str = "#1a202c",
        weight: str = "normal",
        rotate: float | None = None,
    ) -> None:
        transform = f' transform="rotate({rotate:.1f} {x:.1f} {y:.1f})"' if rotate else ""
        self.add(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size:.1f}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}"{transform}>'
            f"{escape(content)}</text>"
        )

    def to_svg(self, title: str = "") -> str:
        header = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width:.0f}" '
            f'height="{self.height:.0f}" viewBox="0 0 {self.width:.0f} {self.height:.0f}" '
            'font-family="Helvetica, Arial, sans-serif">'
        )
        if title:
            header += f"<title>{escape(title)}</title>"
        return header + "".join(self._parts) + "</svg>"


class _Scale:
    """Linear mapping from data coordinates to pixels."""

    def __init__(self, lo: float, hi: float, pixel_lo: float, pixel_hi: float) -> None:
        self.lo = float(lo)
        self.hi = float(hi)
        self.pixel_lo = float(pixel_lo)
        self.pixel_hi = float(pixel_hi)

    def map(self, value: float) -> float:
        if self.hi == self.lo:
            return 0.5 * (self.pixel_lo + self.pixel_hi)
        fraction = (float(value) - self.lo) / (self.hi - self.lo)
        return self.pixel_lo + fraction * (self.pixel_hi - self.pixel_lo)


def _nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return [lo]
    raw = (hi - lo) / max(1, target)
    magnitude = 10.0 ** math.floor(math.log10(raw))
    norm = raw / magnitude
    if norm < 1.5:
        step = magnitude
    elif norm < 3.0:
        step = 2.0 * magnitude
    elif norm < 7.0:
        step = 5.0 * magnitude
    else:
        step = 10.0 * magnitude
    start = math.ceil(lo / step) * step
    ticks: list[float] = []
    value = start
    while value <= hi + step * 1e-9 and len(ticks) < 40:
        ticks.append(round(value, 12))
        value += step
    return ticks


def _fmt(value: float, digits: int = 2) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1e4 or (abs(value) < 1e-3 and value != 0):
        return f"{value:.1e}"
    return f"{value:.{digits}g}"


def _panel(
    plot: SvgPlot,
    left: float,
    top: float,
    right: float,
    bottom: float,
    *,
    x_label: str,
    y_label: str,
    x_ticks: Sequence[float],
    y_ticks: Sequence[float],
    x_scale: _Scale,
    y_scale: _Scale,
) -> None:
    for tick in x_ticks:
        px = x_scale.map(tick)
        plot.line(px, top, px, bottom, stroke="#e2e8f0", stroke_width="1")
        plot.text(px, bottom + 17.0, _fmt(tick), anchor="middle", size=10, fill="#4a5568")
    for tick in y_ticks:
        py = y_scale.map(tick)
        plot.line(left, py, right, py, stroke="#e2e8f0", stroke_width="1")
        plot.text(left - 8.0, py + 3.5, _fmt(tick), anchor="end", size=10, fill="#4a5568")
    plot.rect(
        left,
        top,
        right - left,
        bottom - top,
        fill="none",
        stroke="#4a5568",
        stroke_width="1.2",
    )
    plot.text((left + right) / 2.0, bottom + 40.0, x_label, anchor="middle", size=12)
    plot.text(
        left - 48.0,
        (top + bottom) / 2.0,
        y_label,
        anchor="middle",
        size=12,
        rotate=-90.0,
    )


def _roc_points(roc: ROCResult) -> list[tuple[float, float]]:
    fpr = roc.fpr
    tpr = roc.sensitivities
    order = np.lexsort((tpr, fpr))
    return [(float(fpr[i]), float(tpr[i])) for i in order]


def render_roc_dca_svg(
    roc: ROCResult,
    dca: DCAResult,
    *,
    cutoff: CutoffResult | None = None,
    title: str = "ROC and decision curve analysis",
    width: float = 960.0,
    height: float = 470.0,
    show_legend: bool = True,
) -> str:
    """Render the ROC and decision-curve panels as a single SVG document."""
    if width < 480 or height < 320:
        raise ValueError("width and height must be at least 480x320")

    outer = 18.0
    gap = 44.0
    panel_width = (width - 2.0 * outer - gap) / 2.0
    plot_top = 64.0
    plot_bottom = height - 74.0

    left_one = outer + 70.0
    right_one = outer + panel_width
    left_two = outer + panel_width + gap + 70.0
    right_two = width - outer

    plot = SvgPlot(width, height)
    plot.rect(0, 0, width, height, fill="#ffffff")
    plot.text(width / 2.0, 30.0, title, anchor="middle", size=17, weight="bold")
    plot.text(
        width / 2.0,
        48.0,
        "Empirical ROC and DeLong inference (left)  |  net benefit (right)",
        anchor="middle",
        size=11,
        fill="#4a5568",
    )

    # --- ROC panel -------------------------------------------------------
    roc_scale_x = _Scale(0.0, 1.0, left_one, right_one)
    roc_scale_y = _Scale(0.0, 1.0, plot_bottom, plot_top)
    _panel(
        plot,
        left_one,
        plot_top,
        right_one,
        plot_bottom,
        x_label="1 - specificity",
        y_label="Sensitivity",
        x_ticks=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        y_ticks=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        x_scale=roc_scale_x,
        y_scale=roc_scale_y,
    )
    plot.line(
        roc_scale_x.map(0.0),
        roc_scale_y.map(0.0),
        roc_scale_x.map(1.0),
        roc_scale_y.map(1.0),
        stroke="#a0aec0",
        stroke_width="1.2",
        stroke_dasharray="5 4",
    )
    plot.polyline(
        [(roc_scale_x.map(x), roc_scale_y.map(y)) for x, y in _roc_points(roc)],
        fill="none",
        stroke=_PALETTE[0],
        stroke_width="2.2",
    )

    lower, upper = roc.ci()
    plot.text(
        left_one + 10.0,
        plot_top + 18.0,
        f"AUC = {roc.auc:.3f}",
        size=13,
        weight="bold",
        fill=_PALETTE[0],
    )
    plot.text(
        left_one + 10.0,
        plot_top + 34.0,
        f"{100.0 * (1.0 - roc.alpha):.0f}% CI {lower:.3f}-{upper:.3f}",
        size=10,
        fill="#4a5568",
    )

    if cutoff is not None and math.isfinite(cutoff.threshold):
        cx = roc_scale_x.map(1.0 - cutoff.specificity)
        cy = roc_scale_y.map(cutoff.sensitivity)
        plot.circle(cx, cy, 4.6, fill="#c53030", stroke="#ffffff", stroke_width="1.0")
        label = f"{cutoff.method} cut-off {cutoff.threshold:.3g}"
        if cx > right_one - 130.0:
            plot.text(cx - 8.0, cy - 8.0, label, anchor="end", size=10, fill="#c53030")
        else:
            plot.text(cx + 8.0, cy - 8.0, label, size=10, fill="#c53030")

    # --- DCA panel -------------------------------------------------------
    thresholds = dca.thresholds
    series_values = [
        float(value) for series in dca.series.values() for value in series.net_benefit
    ]
    # Keep the y axis focused on the model curves: the treat-all line plunges
    # steeply at high thresholds and is clipped at the panel edge instead of
    # compressing every model curve into a flat band.
    y_lo = min(-0.02, min(series_values) - 0.02)
    y_hi = max(0.05, max(series_values) + 0.05)
    x_lo = float(thresholds.min())
    x_hi = float(thresholds.max())

    dca_scale_x = _Scale(x_lo, x_hi, left_two, right_two)
    dca_scale_y = _Scale(y_lo, y_hi, plot_bottom, plot_top)
    _panel(
        plot,
        left_two,
        plot_top,
        right_two,
        plot_bottom,
        x_label="Threshold probability",
        y_label="Net benefit",
        x_ticks=_nice_ticks(x_lo, x_hi),
        y_ticks=_nice_ticks(y_lo, y_hi),
        x_scale=dca_scale_x,
        y_scale=dca_scale_y,
    )

    def _mapped(values: Sequence[float]) -> list[tuple[float, float]]:
        return [
            (dca_scale_x.map(t), dca_scale_y.map(v)) for t, v in zip(thresholds, values)
        ]

    clip_id = "dca-clip"
    plot.add(
        f'<clipPath id="{clip_id}"><rect x="{left_two:.2f}" y="{plot_top:.2f}" '
        f'width="{right_two - left_two:.2f}" height="{plot_bottom - plot_top:.2f}"/></clipPath>'
    )
    plot.add(f'<g clip-path="url(#{clip_id})">')
    plot.line(
        left_two,
        dca_scale_y.map(0.0),
        right_two,
        dca_scale_y.map(0.0),
        stroke="#1a202c",
        stroke_width="1.0",
    )
    plot.polyline(
        _mapped(dca.treat_all),
        fill="none",
        stroke="#718096",
        stroke_width="1.4",
        stroke_dasharray="6 4",
    )
    for index, series in enumerate(dca.series.values()):
        colour = _PALETTE[index % len(_PALETTE)]
        plot.polyline(
            _mapped(series.net_benefit),
            fill="none",
            stroke=colour,
            stroke_width="2.1",
        )
    plot.add("</g>")

    if show_legend:
        entries: list[tuple[str, str, str | None]] = [
            (name, _PALETTE[index % len(_PALETTE)], None)
            for index, name in enumerate(dca.series)
        ]
        entries.append(("Treat all", "#718096", "6 4"))
        entries.append(("Treat none", "#1a202c", None))
        legend_x = right_two - 116.0
        legend_y = plot_top + 16.0
        for index, (label, colour, dash) in enumerate(entries):
            offset = legend_y + index * 16.0
            attributes: dict[str, object] = {"stroke": colour, "stroke_width": "1.8"}
            if dash:
                attributes["stroke_dasharray"] = dash
            plot.line(legend_x, offset - 4.0, legend_x + 20.0, offset - 4.0, **attributes)
            plot.text(legend_x + 27.0, offset, label, size=10, fill="#4a5568")

    plot.text(
        width / 2.0,
        height - 12.0,
        "Research use only - not a medical device.",
        anchor="middle",
        size=9,
        fill="#a0aec0",
    )
    return plot.to_svg(title)

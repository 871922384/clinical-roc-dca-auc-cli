"""End-to-end quick start for clinical-roc-dca.

Run this script from a checkout:

    python examples/quickstart.py

It writes a JSON report, a Markdown report, a decision-curve CSV and a
two-panel SVG into ``examples/output/``.
"""

from __future__ import annotations

from pathlib import Path

from clinical_roc_dca import (
    best_cutoff,
    decision_curve,
    delong_test,
    demo_cohort,
    idi,
    nri_continuous,
    roc_curve,
)
from clinical_roc_dca.plotting import render_roc_dca_svg
from clinical_roc_dca.report import build_report, dumps_json, render_csv, render_markdown


def main() -> None:
    cohort = demo_cohort(n=400, seed=20240601)
    y = cohort.outcome
    old_roc = roc_curve(y, cohort.old_risk)
    new_roc = roc_curve(y, cohort.new_risk)

    comparison = delong_test(old_roc, new_roc, paired=True)
    youden = best_cutoff(new_roc, method="youden")
    nri = nri_continuous(y, cohort.old_risk, cohort.new_risk)
    idi_result = idi(y, cohort.old_risk, cohort.new_risk)
    dca = decision_curve(y, {"old": cohort.old_risk, "new": cohort.new_risk})

    lower, upper = new_roc.ci()
    print(f"AUC (new model) = {new_roc.auc:.4f} (95% CI {lower:.4f}-{upper:.4f})")
    print(
        f"DeLong paired difference = {comparison.difference:.4f}, "
        f"Z = {comparison.z:.3f}, p = {comparison.p_value:.3g}"
    )
    print(
        f"Youden cut-off = {youden.threshold:.4f}: sensitivity "
        f"{youden.sensitivity:.3f}, specificity {youden.specificity:.3f}"
    )
    print(f"Continuous NRI = {nri.nri:.4f} (p = {nri.p_value:.3g})")
    print(f"IDI = {idi_result.idi:.4f} (p = {idi_result.p_value:.3g})")
    print(f"Net benefit at 20%: {dca.at(0.20, name='new')['net_benefit']:.4f}")

    output = Path(__file__).resolve().parent / "output"
    output.mkdir(exist_ok=True)
    report = build_report(
        roc=new_roc,
        delong=comparison,
        cutoffs={
            "youden": youden,
            "closest_topleft": best_cutoff(new_roc, method="closest_topleft"),
        },
        nri=nri,
        idi=idi_result,
        dca=dca,
        title="Demo cohort: old versus new risk model",
    )
    (output / "report.json").write_text(dumps_json(report) + "\n", encoding="utf-8")
    (output / "report.md").write_text(render_markdown(report), encoding="utf-8")
    (output / "decision_curve.csv").write_text(render_csv(dca, youden), encoding="utf-8")
    (output / "roc_dca.svg").write_text(
        render_roc_dca_svg(
            new_roc,
            dca,
            cutoff=youden,
            title="Demo cohort: ROC and decision curve",
        ),
        encoding="utf-8",
    )
    print(f"Wrote reports to {output}")


if __name__ == "__main__":
    main()

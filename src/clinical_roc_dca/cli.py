"""Command-line interface for ``clinical-roc-dca``."""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .cutoffs import best_cutoff
from .dca import decision_curve
from .demo import demo_cohort
from .io import read_cohort
from .plotting import render_roc_dca_svg
from .reclassification import idi, nri_categorical, nri_continuous
from .report import build_report, dumps_json, render_csv, render_markdown
from .roc import delong_test, roc_curve

__all__ = ["main", "build_parser"]

_FORMATS = ("json", "markdown", "csv", "svg")
_CUTOFFS = ("youden", "closest_topleft", "cost")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-roc-dca",
        description=(
            "Empirical ROC, exact DeLong inference, reclassification and "
            "decision curve analysis from the command line."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyse = subparsers.add_parser(
        "analyse",
        aliases=["analyze"],
        help="analyse a CSV file of outcomes and predicted risks",
        description=(
            "Read a table with an outcome and two risk columns, then report "
            "discrimination, calibration-free reclassification and net benefit."
        ),
    )
    analyse.add_argument(
        "input", nargs="?", default="-", help="input file ('-' for standard input)"
    )
    analyse.add_argument("--outcome", default="outcome", help="outcome column name or index")
    analyse.add_argument("--old", default="old_risk", help="baseline risk column")
    analyse.add_argument("--new", default="new_risk", help="new model risk column")
    analyse.add_argument(
        "--old-category", help="baseline risk category column for categorical NRI"
    )
    analyse.add_argument(
        "--new-category", help="new risk category column for categorical NRI"
    )
    analyse.add_argument("--delimiter", help="field delimiter (inferred by default)")
    analyse.add_argument(
        "--direction",
        choices=("greater", "less"),
        default="greater",
        help="whether larger scores mean higher risk (default: greater)",
    )
    analyse.add_argument(
        "--alpha", type=float, default=0.05, help="significance level (default: 0.05)"
    )
    analyse.add_argument(
        "--cost-ratio",
        type=float,
        default=1.0,
        help="cost of a false positive relative to a false negative (default: 1)",
    )
    analyse.add_argument(
        "--threshold-min",
        type=float,
        default=0.01,
        help="lowest decision threshold probability (default: 0.01)",
    )
    analyse.add_argument(
        "--threshold-max",
        type=float,
        default=0.99,
        help="highest decision threshold probability (default: 0.99)",
    )
    analyse.add_argument(
        "--threshold-step",
        type=float,
        default=0.01,
        help="step between decision thresholds (default: 0.01)",
    )
    analyse.add_argument(
        "--format", choices=_FORMATS, default="json", help="output format (default: json)"
    )
    analyse.add_argument("--output", help="write the output to this file instead of stdout")
    analyse.add_argument("--title", default="ROC and decision curve analysis")
    analyse.add_argument("--width", type=float, default=960.0, help="SVG width in pixels")
    analyse.add_argument("--height", type=float, default=470.0, help="SVG height in pixels")
    analyse.add_argument(
        "--no-dca", action="store_true", help="skip the decision curve analysis"
    )
    analyse.add_argument(
        "--no-reclassification",
        action="store_true",
        help="skip NRI and IDI (which need the old model)",
    )

    demo = subparsers.add_parser(
        "demo",
        help="write the synthetic demo cohort as CSV",
        description="Print a reproducible synthetic cohort with two risk models.",
    )
    demo.add_argument("--n", type=int, default=400, help="number of subjects (default: 400)")
    demo.add_argument("--seed", type=int, default=20240601, help="random seed")
    demo.add_argument("--output", help="write the CSV to this file instead of stdout")

    return parser


def _demo_csv(n: int, seed: int) -> str:
    cohort = demo_cohort(n=n, seed=seed)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "subject_id",
            "outcome",
            "age",
            "biomarker",
            "comorbidity",
            "old_risk",
            "new_risk",
        ]
    )
    rows = zip(
        cohort.subject_id,
        cohort.outcome,
        cohort.age,
        cohort.biomarker,
        cohort.comorbidity,
        cohort.old_risk,
        cohort.new_risk,
    )
    for subject, outcome, age, biomarker, comorbidity, old_risk, new_risk in rows:
        writer.writerow(
            [
                int(subject),
                int(outcome),
                f"{float(age):.1f}",
                f"{float(biomarker):.3f}",
                int(comorbidity),
                f"{float(old_risk):.6f}",
                f"{float(new_risk):.6f}",
            ]
        )
    return buffer.getvalue()


def _threshold_grid(args: argparse.Namespace) -> np.ndarray:
    low, high, step = args.threshold_min, args.threshold_max, args.threshold_step
    if not (0.0 < low < high < 1.0):
        raise ValueError("thresholds must satisfy 0 < min < max < 1")
    if step <= 0.0:
        raise ValueError("--threshold-step must be positive")
    count = int(round((high - low) / step)) + 1
    grid = np.round(low + step * np.arange(count), 6)
    return grid[(grid > 0.0) & (grid < 1.0)]


def _run_analyse(args: argparse.Namespace) -> str:
    if not 0.0 < args.alpha < 1.0:
        raise ValueError("--alpha must lie strictly between 0 and 1")
    if args.cost_ratio <= 0.0:
        raise ValueError("--cost-ratio must be positive")
    if (args.old_category is None) != (args.new_category is None):
        raise ValueError("--old-category and --new-category must be given together")

    extras = []
    if args.old_category is not None:
        extras = [
            ("old_category", args.old_category),
            ("new_category", args.new_category),
        ]
    cohort = read_cohort(
        args.input,
        outcome=args.outcome,
        old=args.old,
        new=args.new,
        extra_columns=extras,
        delimiter=args.delimiter,
    )
    outcome = cohort.outcome
    old_risk = cohort["old"]
    new_risk = cohort["new"]
    if np.any((old_risk < 0.0) | (old_risk > 1.0)):
        raise ValueError("the old risk column must lie in [0, 1]")
    if np.any((new_risk < 0.0) | (new_risk > 1.0)):
        raise ValueError("the new risk column must lie in [0, 1]")

    roc = roc_curve(
        outcome, new_risk, direction=args.direction, alpha=args.alpha
    )
    old_roc = roc_curve(outcome, old_risk, direction=args.direction, alpha=args.alpha)
    comparison = delong_test(
        old_roc, roc, paired=True, alpha=args.alpha
    )

    cutoffs = {
        name: best_cutoff(
            roc, method=name, cost_ratio=args.cost_ratio, prevalence=None
        )
        for name in _CUTOFFS
    }

    nri = None
    nri_cat = None
    idi_result = None
    if not args.no_reclassification:
        nri = nri_continuous(outcome, old_risk, new_risk, alpha=args.alpha)
        idi_result = idi(outcome, old_risk, new_risk, alpha=args.alpha)
        if extras:
            nri_cat = nri_categorical(
                outcome,
                cohort.extra["old_category"],
                cohort.extra["new_category"],
                alpha=args.alpha,
            )

    dca_result = None
    if not args.no_dca:
        dca_result = decision_curve(
            outcome,
            {"old": old_risk, "new": new_risk},
            thresholds=_threshold_grid(args),
        )

    if args.format == "csv":
        if dca_result is None:
            raise ValueError("a CSV report requires the decision curve analysis")
        return render_csv(dca_result, cutoffs["youden"])

    if args.format == "svg":
        if dca_result is None:
            raise ValueError("an SVG report requires the decision curve analysis")
        return (
            render_roc_dca_svg(
                roc,
                dca_result,
                cutoff=cutoffs["youden"],
                title=args.title,
                width=args.width,
                height=args.height,
            )
            + "\n"
        )

    report = build_report(
        roc=roc,
        delong=comparison,
        cutoffs=cutoffs,
        nri=nri,
        nri_categorical_result=nri_cat,
        idi=idi_result,
        dca=dca_result,
        title=args.title,
        metadata={"direction": args.direction, "alpha": args.alpha},
    )
    if args.format == "markdown":
        return render_markdown(report)
    return dumps_json(report) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            if args.n < 20:
                raise ValueError("--n must be at least 20")
            text = _demo_csv(args.n, args.seed)
        else:
            text = _run_analyse(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if getattr(args, "output", None):
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

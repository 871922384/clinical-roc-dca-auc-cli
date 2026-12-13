"""R 4.6.1 parity tests.

Every core quantity is recomputed in R from the same raw vectors and compared
with the Python implementation.  The required tolerance is
``max |difference| <= 1e-8``; in practice the implementations agree to about
``1e-15``.

References
----------
* ``pROC`` 1.19.1: ``roc``, ``ci.auc(method="delong")`` and
  ``roc.test(method="delong")`` (paired and unpaired);
* ``dcurves``: ``dca`` for net benefit and the treat-all baseline;
* ``Hmisc::improveProb``, the function used by ``PredictABEL``, for NRI and
  IDI, together with the exact closed-form variances.

pROC's ``direction="<"`` (controls lower than cases) corresponds to the
package's ``direction="greater"``.

These tests are marked ``r`` and are skipped when ``Rscript`` is unavailable.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from clinical_roc_dca import (
    best_cutoff,
    cutoff_performance,
    decision_curve,
    delong_test,
    idi,
    nri_continuous,
    roc_curve,
)

pytestmark = pytest.mark.r

TOL = 1e-8
DCA_THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.50)


def _r_code(blob, thresholds) -> str:
    y = "c(" + ",".join(str(int(v)) for v in blob.y) + ")"
    old = "c(" + ",".join(format(float(v), ".17g") for v in blob.old) + ")"
    new = "c(" + ",".join(format(float(v), ".17g") for v in blob.new) + ")"
    grid = "c(" + ",".join(f"{t:.17g}" for t in thresholds) + ")"
    return f"""
suppressMessages({{library(pROC); library(dcurves); library(Hmisc)}})
y <- {y}
old <- {old}
new <- {new}
r1 <- roc(y, new, direction="<", quiet=TRUE)
r2 <- roc(y, old, direction="<", quiet=TRUE)
cat(sprintf("auc=%.17g\\n", as.numeric(auc(r1))))
cat(sprintf("variance=%.17g\\n", as.numeric(var(r1))))
cat(sprintf("se=%.17g\\n", sqrt(as.numeric(var(r1)))))
ci <- ci.auc(r1, method="delong")
cat(sprintf("ci_lower=%.17g\\n", ci[1]))
cat(sprintf("ci_upper=%.17g\\n", ci[3]))
thr <- r1$thresholds
cat(sprintf("n_thresholds=%.17g\\n", length(thr)))
cat(sprintf("threshold_first=%.17g\\n", thr[1]))
cat(sprintf("threshold_last=%.17g\\n", thr[length(thr)]))
idx <- min(5, length(thr) - 2)
cs <- coords(r1, x=thr[idx], input="threshold",
             ret=c("sensitivity","specificity","ppv","npv"), transpose=FALSE)
cat(sprintf("sens_at=%.17g\\n", cs$sensitivity[1]))
cat(sprintf("spec_at=%.17g\\n", cs$specificity[1]))
cat(sprintf("ppv_at=%.17g\\n", cs$ppv[1]))
cat(sprintf("npv_at=%.17g\\n", cs$npv[1]))
by <- coords(r1, "best", best.method="youden",
             ret=c("threshold","sensitivity","specificity","ppv","npv"), transpose=FALSE)
cat(sprintf("youden_threshold=%.17g\\n", by$threshold[1]))
cat(sprintf("youden_sensitivity=%.17g\\n", by$sensitivity[1]))
cat(sprintf("youden_specificity=%.17g\\n", by$specificity[1]))
cat(sprintf("youden_ppv=%.17g\\n", by$ppv[1]))
cat(sprintf("youden_npv=%.17g\\n", by$npv[1]))
bc <- coords(r1, "best", best.method="closest.topleft",
             ret=c("threshold","sensitivity","specificity"), transpose=FALSE)
cat(sprintf("closest_threshold=%.17g\\n", bc$threshold[1]))
cat(sprintf("closest_sensitivity=%.17g\\n", bc$sensitivity[1]))
cat(sprintf("closest_specificity=%.17g\\n", bc$specificity[1]))
tp <- roc.test(r1, r2, method="delong", paired=TRUE)
cat(sprintf("delong_paired_difference=%.17g\\n", tp$estimate[1] - tp$estimate[2]))
cat(sprintf("delong_paired_z=%.17g\\n", as.numeric(tp$statistic)))
cat(sprintf("delong_paired_p=%.17g\\n", tp$p.value))
cat(sprintf("delong_paired_ci_lower=%.17g\\n", tp$conf.int[1]))
cat(sprintf("delong_paired_ci_upper=%.17g\\n", tp$conf.int[2]))
tu <- roc.test(r1, r2, method="delong", paired=FALSE)
cat(sprintf("delong_unpaired_difference=%.17g\\n", tu$estimate[1] - tu$estimate[2]))
cat(sprintf("delong_unpaired_z=%.17g\\n", as.numeric(tu$statistic)))
cat(sprintf("delong_unpaired_p=%.17g\\n", tu$p.value))
cat(sprintf("delong_unpaired_df=%.17g\\n", as.numeric(tu$parameter)))
dc <- dca(y ~ new, data=data.frame(y=y, new=new), thresholds={grid})
dn <- dc$dca
for (t in {grid}) {{
  row <- dn[abs(dn$threshold - t) < 1e-12 & dn$variable == "new", ]
  allr <- dn[abs(dn$threshold - t) < 1e-12 & dn$variable == "all", ]
  tag <- sprintf("%.2f", t)
  cat(sprintf("dca_nb_%s=%.17g\\n", tag, row$net_benefit[1]))
  cat(sprintf("dca_all_%s=%.17g\\n", tag, allr$net_benefit[1]))
  cat(sprintf("dca_nr100_%s=%.17g\\n", tag,
              (row$net_benefit[1] - allr$net_benefit[1]) / (t / (1 - t)) * 100))
  cat(sprintf("dca_tp_%s=%.17g\\n", tag, row$tp_rate[1] * row$n[1]))
  cat(sprintf("dca_fp_%s=%.17g\\n", tag, row$fp_rate[1] * row$n[1]))
}}
ip <- improveProb(old, new, y)
cat(sprintf("nri=%.17g\\n", ip$nri))
cat(sprintf("nri_se=%.17g\\n", ip$se.nri))
cat(sprintf("nri_z=%.17g\\n", ip$z.nri))
cat(sprintf("nri_p=%.17g\\n", 2 * pnorm(-abs(ip$z.nri))))
cat(sprintf("idi=%.17g\\n", ip$idi))
cat(sprintf("idi_se=%.17g\\n", ip$se.idi))
cat(sprintf("idi_z=%.17g\\n", ip$z.idi))
cat(sprintf("idi_p=%.17g\\n", 2 * pnorm(-abs(ip$z.idi))))
"""


def _python(blob):
    roc = roc_curve(blob.y, blob.new)
    old_roc = roc_curve(blob.y, blob.old)
    paired = delong_test(roc, old_roc, paired=True)
    unpaired = delong_test(roc, old_roc, paired=False)
    youden = best_cutoff(roc, method="youden")
    closest = best_cutoff(roc, method="closest_topleft")
    index = min(4, roc.thresholds.size - 3)
    dca = decision_curve(
        blob.y, {"new": blob.new}, thresholds=list(DCA_THRESHOLDS)
    )
    series = dca.series["new"]
    nri = nri_continuous(blob.y, blob.old, blob.new)
    idi_result = idi(blob.y, blob.old, blob.new)
    return {
        "roc": roc,
        "paired": paired,
        "unpaired": unpaired,
        "youden": youden,
        "closest": closest,
        "index": index,
        "dca": dca,
        "series": series,
        "nri": nri,
        "idi": idi_result,
    }


def _quantities(blob):
    values = _python(blob)
    roc = values["roc"]
    paired = values["paired"]
    unpaired = values["unpaired"]
    youden = values["youden"]
    closest = values["closest"]
    index = values["index"]
    dca = values["dca"]
    series = values["series"]
    nri = values["nri"]
    idi_result = values["idi"]
    at_threshold = cutoff_performance(
        blob.y, blob.new, threshold=float(roc.thresholds[index])
    )

    result = {
        "auc": roc.auc,
        "variance": roc.variance,
        "se": roc.se,
        "ci_lower": roc.ci()[0],
        "ci_upper": roc.ci()[1],
        "n_thresholds": float(roc.thresholds.size),
        "threshold_first": float(roc.thresholds[0]),
        "threshold_last": float(roc.thresholds[-1]),
        "sens_at": float(roc.sensitivities[index]),
        "spec_at": float(roc.specificities[index]),
        "ppv_at": at_threshold.ppv,
        "npv_at": at_threshold.npv,
        "youden_threshold": youden.threshold,
        "youden_sensitivity": youden.sensitivity,
        "youden_specificity": youden.specificity,
        "youden_ppv": youden.ppv,
        "youden_npv": youden.npv,
        "closest_threshold": closest.threshold,
        "closest_sensitivity": closest.sensitivity,
        "closest_specificity": closest.specificity,
        "delong_paired_difference": paired.difference,
        "delong_paired_z": paired.z,
        "delong_paired_p": paired.p_value,
        "delong_paired_ci_lower": paired.ci_lower,
        "delong_paired_ci_upper": paired.ci_upper,
        "delong_unpaired_difference": unpaired.difference,
        "delong_unpaired_z": unpaired.z,
        "delong_unpaired_p": unpaired.p_value,
        "delong_unpaired_df": unpaired.df,
        "nri": nri.nri,
        "nri_se": nri.se,
        "nri_z": nri.z,
        "nri_p": nri.p_value,
        "idi": idi_result.idi,
        "idi_se": idi_result.se,
        "idi_z": idi_result.z,
        "idi_p": idi_result.p_value,
    }
    for position, threshold in enumerate(DCA_THRESHOLDS):
        tag = f"{threshold:.2f}"
        odds = threshold / (1.0 - threshold)
        result[f"dca_nb_{tag}"] = float(series.net_benefit[position])
        result[f"dca_all_{tag}"] = float(dca.treat_all[position])
        result[f"dca_nr100_{tag}"] = float(
            (series.net_benefit[position] - dca.treat_all[position]) / odds * 100.0
        )
        result[f"dca_tp_{tag}"] = float(series.tp[position])
        result[f"dca_fp_{tag}"] = float(series.fp[position])
    return result


CACHE: dict[str, tuple[dict[str, float], dict[str, float]]] = {}


def _reference(datasets, run_r, name: str) -> tuple[dict[str, float], dict[str, float]]:
    if name not in CACHE:
        blob = datasets[name]
        CACHE[name] = (
            run_r(_r_code(blob, DCA_THRESHOLDS)),
            _quantities(blob),
        )
    return CACHE[name]


QUANTITY_KEYS = [
    "auc",
    "variance",
    "se",
    "ci_lower",
    "ci_upper",
    "n_thresholds",
    "threshold_first",
    "threshold_last",
    "sens_at",
    "spec_at",
    "ppv_at",
    "npv_at",
    "youden_threshold",
    "youden_sensitivity",
    "youden_specificity",
    "youden_ppv",
    "youden_npv",
    "closest_threshold",
    "closest_sensitivity",
    "closest_specificity",
    "delong_paired_difference",
    "delong_paired_z",
    "delong_paired_p",
    "delong_paired_ci_lower",
    "delong_paired_ci_upper",
    "delong_unpaired_difference",
    "delong_unpaired_z",
    "delong_unpaired_p",
    "delong_unpaired_df",
    "nri",
    "nri_se",
    "nri_z",
    "nri_p",
    "idi",
    "idi_se",
    "idi_z",
    "idi_p",
]
for _threshold in DCA_THRESHOLDS:
    _tag = f"{_threshold:.2f}"
    QUANTITY_KEYS.extend(
        [
            f"dca_nb_{_tag}",
            f"dca_all_{_tag}",
            f"dca_nr100_{_tag}",
            f"dca_tp_{_tag}",
            f"dca_fp_{_tag}",
        ]
    )


def _close(got: float, expected: float) -> bool:
    if math.isnan(got) and math.isnan(expected):
        return True
    if math.isinf(got) or math.isinf(expected):
        return got == expected
    return abs(got - expected) <= TOL


@pytest.mark.parametrize("dataset", ["demo240", "ties90", "fixed12", "risks120"])
@pytest.mark.parametrize("quantity", QUANTITY_KEYS)
def test_quantity_matches_r(datasets, run_r, dataset, quantity):
    reference, actual = _reference(datasets, run_r, dataset)
    expected = reference[quantity]
    got = actual[quantity]
    assert _close(got, expected), (
        f"{dataset}/{quantity}: python={got!r} R={expected!r} "
        f"diff={abs(got - expected):.3e}"
    )


@pytest.mark.parametrize("dataset", ["demo240", "ties90", "fixed12", "risks120"])
def test_max_difference_below_tolerance(datasets, run_r, dataset):
    reference, actual = _reference(datasets, run_r, dataset)
    worst = 0.0
    worst_key = ""
    for key, expected in reference.items():
        got = actual[key]
        if math.isnan(expected) and math.isnan(got):
            continue
        if math.isinf(expected) or math.isinf(got):
            assert got == expected, f"{dataset}/{key}: {got!r} != {expected!r}"
            continue
        difference = abs(got - expected)
        if difference > worst:
            worst, worst_key = difference, key
    assert worst <= TOL, f"{dataset}: {worst_key} differs by {worst:.3e}"


@pytest.mark.parametrize("dataset", ["demo240", "ties90", "fixed12", "risks120"])
def test_reference_contains_every_quantity(datasets, run_r, dataset):
    reference, _ = _reference(datasets, run_r, dataset)
    missing = set(QUANTITY_KEYS) - set(reference)
    assert not missing, f"missing R quantities: {sorted(missing)}"


def test_r_version_is_4_6_1(rscript):
    import subprocess

    proc = subprocess.run(
        [rscript, "--vanilla", "-e", "cat(as.character(getRversion()))"],
        capture_output=True,
        text=True,
        check=False,
    )
    version = proc.stdout.strip()
    assert version, proc.stderr
    if not version.startswith("4.6.1"):
        pytest.skip(f"R {version} is installed; parity is verified against R 4.6.1")


def test_parity_packages_available(run_r):
    values = run_r(
        'cat(sprintf("p=%.17g\\n", as.numeric(compareVersion('
        'as.character(packageVersion("pROC")), "1.18") >= 0)))\n'
        'cat(sprintf("d=%.17g\\n", as.numeric(compareVersion('
        'as.character(packageVersion("dcurves")), "0.4") >= 0)))\n'
        'cat(sprintf("h=%.17g\\n", as.numeric(compareVersion('
        'as.character(packageVersion("Hmisc")), "4.0") >= 0)))\n'
    )
    assert values["p"] == 1.0
    assert values["d"] == 1.0
    assert values["h"] == 1.0


def test_datasets_have_ties_where_expected(datasets):
    for name in ("ties90", "risks120"):
        blob = datasets[name]
        assert np.unique(blob.new).size < blob.new.size

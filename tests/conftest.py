"""Shared fixtures for the clinical-roc-dca test suite."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from clinical_roc_dca import demo_cohort

TOL = 1e-8


@dataclass(frozen=True)
class Blob:
    """A binary outcome with two predicted-risk vectors."""

    y: np.ndarray
    old: np.ndarray
    new: np.ndarray


def _expit(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def parity_datasets() -> dict[str, Blob]:
    """Four deterministic datasets used by unit and R parity tests."""
    demo = demo_cohort(n=240, seed=99)

    rng = np.random.default_rng(2024)
    n = 90
    z = rng.normal(size=n)
    ties_old = np.round(_expit(z), 1)
    ties_new = np.round(_expit(0.8 * z + rng.normal(0.8, 0.6, n)), 1)
    ties_y = (rng.random(n) < _expit(1.1 * z - 0.4)).astype(int)

    fixed_y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=int)
    fixed_old = np.array(
        [0.05, 0.10, 0.18, 0.30, 0.36, 0.44, 0.28, 0.42, 0.55, 0.68, 0.80, 0.92]
    )
    fixed_new = np.array(
        [0.03, 0.06, 0.12, 0.24, 0.33, 0.40, 0.38, 0.52, 0.64, 0.75, 0.86, 0.97]
    )

    rng = np.random.default_rng(777)
    n = 120
    risks_old = np.round(rng.uniform(0.0, 1.0, n), 2)
    risks_new = np.clip(
        np.round(risks_old + rng.normal(0.07, 0.14, n), 2), 0.0, 1.0
    )
    risks_y = (rng.random(n) < 0.12 + 0.55 * risks_new).astype(int)

    return {
        "demo240": Blob(demo.outcome.astype(int), demo.old_risk, demo.new_risk),
        "ties90": Blob(ties_y, ties_old, ties_new),
        "fixed12": Blob(fixed_y, fixed_old, fixed_new),
        "risks120": Blob(risks_y, risks_old, risks_new),
    }


DATASETS = parity_datasets()


@pytest.fixture(scope="session")
def datasets() -> dict[str, Blob]:
    return DATASETS


@pytest.fixture
def demo():
    """A reproducible 240-subject synthetic cohort."""
    return demo_cohort(n=240, seed=99)


@pytest.fixture
def blob(demo) -> Blob:
    return Blob(demo.outcome.astype(int), demo.old_risk, demo.new_risk)


@pytest.fixture
def small() -> Blob:
    """A small hand-checkable dataset with perfect discrimination."""
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    return Blob(y, scores, scores)


@pytest.fixture(scope="session")
def rscript() -> str:
    path = shutil.which("Rscript")
    if path is None:
        pytest.skip("Rscript is not available; install R to run parity tests")
    return path


@pytest.fixture(scope="session")
def run_r(rscript: str) -> Callable[[str], dict[str, float]]:
    """Execute R code once per unique snippet and parse ``key=value`` lines."""
    cache: dict[str, dict[str, float]] = {}

    def _run(code: str) -> dict[str, float]:
        if code in cache:
            return cache[code]
        # Long multi-line programs exceed what `Rscript -e` reliably accepts,
        # so the snippet is written to a temporary script instead.
        with tempfile.NamedTemporaryFile(
            "w", suffix=".R", delete=False, encoding="utf-8"
        ) as handle:
            handle.write(code)
            script = Path(handle.name)
        try:
            proc = subprocess.run(
                [rscript, "--vanilla", str(script)],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        finally:
            script.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Rscript failed:\n{proc.stderr}")
        values: dict[str, float] = {}
        for line in proc.stdout.splitlines():
            if "=" not in line:
                continue
            key, _, raw = line.partition("=")
            key = key.strip()
            raw = raw.strip()
            if not key:
                continue
            try:
                values[key] = float(raw)
            except ValueError:
                continue
        cache[code] = values
        return values

    return _run


def r_vector(values) -> str:
    """Render a sequence as an R ``c(...)`` vector with exact values."""
    return "c(" + ",".join(format(float(v), ".17g") for v in values) + ")"

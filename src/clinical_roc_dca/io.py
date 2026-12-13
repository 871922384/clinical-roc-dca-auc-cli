"""Reading cohorts from delimited text files.

The CLI accepts any CSV/TSV file with a header row.  Columns can be selected
by name or by zero-based index, and ``-`` reads from standard input.
"""

from __future__ import annotations

import csv
import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

__all__ = ["Cohort", "read_table", "read_cohort", "write_cohort_csv"]

_MISSING = {"", "na", "n/a", "nan", "null", "none", "."}


class Cohort:
    """A binary outcome with one or more model predictions."""

    def __init__(
        self,
        outcome: Sequence[float],
        risks: dict[str, Sequence[float]],
        columns: dict[str, list[str]] | None = None,
        extra: dict[str, list[str]] | None = None,
    ) -> None:
        self.outcome = np.asarray(outcome, dtype=float)
        self.risks = {
            name: np.asarray(values, dtype=float) for name, values in risks.items()
        }
        self.columns = columns or {}
        self.extra = extra or {}

    def __len__(self) -> int:
        return int(self.outcome.size)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.risks[name]

    @property
    def n(self) -> int:
        return len(self)


def _open_text(path: str) -> tuple[io.TextIOBase, bool]:
    if path == "-":
        return sys.stdin, False
    return open(path, "r", encoding="utf-8", newline=""), True


def read_table(
    path: str | Path, *, delimiter: str | None = None
) -> tuple[list[str], list[list[str]]]:
    """Read a delimited file and return ``(header, rows)``.

    The delimiter is inferred from the first non-empty line when not given.
    """
    handle, should_close = _open_text(str(path))
    try:
        text = handle.read()
    finally:
        if should_close:
            handle.close()
    if not text.strip():
        raise ValueError("the input is empty")

    if delimiter is None:
        sample = text.splitlines()[0]
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","

    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise ValueError("the input needs a header row and at least one data row")
    header = [cell.strip() for cell in rows[0]]
    data = [[cell.strip() for cell in row] for row in rows[1:]]
    width = len(header)
    for row in data:
        if len(row) != width:
            raise ValueError(
                f"row has {len(row)} fields but the header has {width}"
            )
    return header, data


def _resolve(header: Sequence[str], token: str | int, role: str) -> int:
    if isinstance(token, int):
        index = token
    elif token in header:
        index = header.index(token)
    else:
        try:
            index = int(token)
        except (TypeError, ValueError):
            index = -1
        if index < 0 or index >= len(header):
            raise ValueError(
                f"column {token!r} for {role} was not found in the header "
                f"{list(header)}"
            )
    if index < 0 or index >= len(header):
        raise ValueError(f"column index {index} for {role} is out of range")
    return index


def _float_cell(cell: str) -> float:
    if cell.strip().lower() in _MISSING:
        return float("nan")
    return float(cell)


def read_cohort(
    path: str | Path,
    *,
    outcome: str | int = "outcome",
    risk_columns: Sequence[tuple[str, str | int]] | None = None,
    old: str | int = "old_risk",
    new: str | int = "new_risk",
    extra_columns: Sequence[tuple[str, str | int]] | None = None,
    delimiter: str | None = None,
) -> Cohort:
    """Read an outcome and predicted risks from a delimited file.

    ``risk_columns`` is an optional sequence of ``(name, column)`` pairs; when
    omitted the two conventional columns ``old`` and ``new`` are used.
    ``extra_columns`` reads additional fields verbatim (for example risk
    categories) alongside the numeric data.  Rows with a missing or
    non-numeric outcome or risk are dropped, which mirrors ``na.omit`` in the
    R reference implementations.
    """
    header, rows = read_table(path, delimiter=delimiter)
    outcome_index = _resolve(header, outcome, "outcome")
    requested = list(risk_columns or [("old", old), ("new", new)])
    indices = {
        name: _resolve(header, column, f"risk {name!r}")
        for name, column in requested
    }
    extra_indices = {
        name: _resolve(header, column, f"column {name!r}")
        for name, column in (extra_columns or [])
    }

    kept_outcome: list[float] = []
    kept_risks: dict[str, list[float]] = {name: [] for name in indices}
    kept_extra: dict[str, list[str]] = {name: [] for name in extra_indices}
    for row in rows:
        try:
            y = _float_cell(row[outcome_index])
            values = {name: _float_cell(row[index]) for name, index in indices.items()}
        except ValueError as exc:
            raise ValueError(f"could not parse numeric data: {exc}") from exc
        if not np.isfinite(y) or not all(np.isfinite(v) for v in values.values()):
            continue
        kept_outcome.append(y)
        for name, value in values.items():
            kept_risks[name].append(value)
        for name, index in extra_indices.items():
            kept_extra[name].append(row[index])

    if not kept_outcome:
        raise ValueError("no complete rows remain after dropping missing values")
    return Cohort(
        outcome=kept_outcome,
        risks=kept_risks,
        columns={"outcome": header},
        extra=kept_extra,
    )


def write_cohort_csv(cohort: Cohort, path: str | Path | None = None) -> str:
    """Serialise a cohort as CSV and optionally write it to ``path``."""
    names = list(cohort.risks)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["subject_id", "outcome", *names])
    for index in range(len(cohort)):
        writer.writerow(
            [
                index + 1,
                int(cohort.outcome[index]),
                *[repr(float(cohort.risks[name][index])) for name in names],
            ]
        )
    text = buffer.getvalue()
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text

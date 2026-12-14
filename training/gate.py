"""Quality gate of the monthly training: the candidate against the published models.

Both are scored on the rows of one full month that neither has trained on: target day
*and* issue day in the month (``gate_rows``). The candidate is scored by its walk-forward
predictions (monthly refit), a previous model by predicting the same dataset rows with its
trees. ``training.ci`` picks the previous models to compare with and passes the best of them.

Why the issue day counts: the walk-forward predicts a row with the refit of its issue
month. A row issued at the end of the month before (D+3 for the 2nd) comes from a refit a
month of data short of a previous model trained up to the month start, which made the gate
fail for every zone in December 2026 although the candidate's refit for the month predicted
exactly what the previous model did. On the remaining rows both models have seen the same
data, so the gate catches what changed in the data or the code since the previous model.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math

import numpy as np

from core.features import HORIZONS, decode
from core.model import ModelFile

from .dataset import Dataset
from .report import Predictions, _ct, _num, accuracy, mean_over_horizons

TOLERANCE = 1.0  # EUR/MWh (0.1 ct/kWh) the candidate's MAE may exceed the previous model's


def gate_rows(anchor: np.ndarray, target_date: np.ndarray, month_start: date) -> np.ndarray:
    """Rows with the target day and the issue day (anchor) in the calendar month."""
    end = (month_start + timedelta(days=32)).replace(day=1)
    return np.fromiter(
        (month_start <= a and month_start <= d < end for a, d in zip(anchor, target_date,
                                                                       strict=True)),
        dtype=bool,
        count=len(target_date),
    )  # fmt: skip


def month_metrics(p: Predictions, month_start: date) -> dict:
    """``rows``, ``mae``, ``naive_mae`` and ``skill`` (EUR/MWh) over the ``gate_rows`` of the
    calendar month; as ``report.evaluate``'s "all": per horizon, then the mean over them."""
    in_month = gate_rows(p.anchor, p.target_date, month_start)
    horizons = {str(k): accuracy(p.subset(in_month & (p.h == k))) for k in HORIZONS}
    return mean_over_horizons(horizons)


def previous_model_predictions(model: ModelFile, ds: Dataset, month_start: date) -> Predictions:
    """The dataset's ``gate_rows`` of the month, predicted by ``model``.

    A composite model predicts the parent zone's rows (``Dataset.X_parent``) with its parent
    model and blends, as the integration does (``predict_rows``). Out of sample only if
    ``model.train_cutoff`` <= ``month_start``; the caller checks that.
    """
    return predict_rows(model, ds.subset(gate_rows(ds.anchor, ds.target_date, month_start)))


def predict_rows(model: ModelFile, rows: Dataset) -> Predictions:
    """``rows`` predicted by ``model``, a composite one blended with its parent's as the
    integration does; the caller chooses the rows (and sees to the capacity columns)."""

    def predict(m: ModelFile, r: Dataset) -> list[np.ndarray]:
        # decode reads only scale and mean7, which the Dataset carries per row like FeatureMatrix
        return [decode(t.predict(r.X), r) for t in (m.median, m.p90, m.p10)]

    median, p90, p10 = predict(model, rows)
    if model.parent is not None:
        b = model.blend
        from_parent = predict(model.parent, rows.parent_rows())
        median, p90, p10 = (
            b * o + (1 - b) * p for o, p in zip((median, p90, p10), from_parent, strict=True)
        )
    return Predictions(
        times=rows.times,
        h=rows.h,
        anchor=rows.anchor,
        target_date=rows.target_date,
        train_last_target=np.full(
            len(rows.h), model.train_cutoff - timedelta(days=1), dtype=object
        ),
        actual=rows.y_price,
        p_lastweek=rows.p_lastweek,
        median=median,
        p90_raw=p90,
        p10_raw=p10,
    )


@dataclass(frozen=True)
class GateResult:
    passed: bool
    candidate: dict  # month_metrics of the candidate
    previous: dict | None  # month_metrics of the best previous model; None on the first run
    reason: str


def _finite(x: float | None) -> bool:
    return x is not None and math.isfinite(x)


def evaluate_gate(
    candidate: dict, previous: dict | None, tolerance: float = TOLERANCE
) -> GateResult:
    """Pass if the candidate beats the naive baseline (skill > 0) and its MAE is at most
    the previous model's + ``tolerance``. Without a previous model only skill counts.

    Fails closed: a metric that is NaN or infinite, the candidate's or the previous
    model's, fails the gate (every comparison with NaN is False).
    """

    def result(passed: bool, reason: str) -> GateResult:
        return GateResult(passed, candidate, previous, reason)

    mae, skill = candidate["mae"], candidate["skill"]
    if not candidate["rows"] or mae is None:
        return result(False, "the candidate has no rows in the gate month")
    if not _finite(mae) or (skill is not None and not _finite(skill)):
        return result(False, f"candidate MAE {mae} or skill {skill} is not finite")
    if skill is None or skill <= 0:
        return result(False, f"candidate skill {_num(skill)} against the naive baseline is not > 0")
    if previous is None:
        return result(True, f"candidate skill {skill:.3f} > 0; no previous model to compare")
    if not previous["rows"] or not _finite(previous["mae"]):
        return result(False, f"the previous model's MAE {previous['mae']} is not finite (no rows?)")
    limit = previous["mae"] + tolerance
    if mae > limit:
        return result(
            False,
            f"candidate MAE {mae:.2f} EUR/MWh is worse than the previous model's "
            f"{previous['mae']:.2f} + {tolerance:.2f} tolerance",
        )
    return result(
        True,
        f"candidate MAE {mae:.2f} EUR/MWh <= previous {previous['mae']:.2f} + "
        f"{tolerance:.2f} tolerance; skill {skill:.3f} > 0",
    )


def render_markdown(result: GateResult, month_start: date) -> str:
    """Gate verdict and the two models' month metrics, prices in ct/kWh."""
    lines = [
        f"## Quality gate: {'passed' if result.passed else 'FAILED'}",
        "",
        f"Target and issue days in {month_start:%Y-%m}, out of sample for both models. "
        f"{result.reason}.",
        "",
        "| model | MAE | naive MAE | skill | rows |",
        "|---|---|---|---|---|",
    ]
    for name, m in (("candidate", result.candidate), ("previous", result.previous)):
        if m is None:
            lines.append(f"| {name} | - | - | - | - |")
        else:
            lines.append(
                f"| {name} | {_ct(m['mae'])} | {_ct(m['naive_mae'])} | {_num(m['skill'])} "
                f"| {m['rows']} |"
            )
    return "\n".join(lines) + "\n"

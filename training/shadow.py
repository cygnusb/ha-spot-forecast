"""Weekly shadow check: the published model against its predecessor after its cutoff.

Scoring core: which rows count, the last complete day, the daily MAE differences and the
decision rule. Only the median forecast counts (EUR/MWh). The active model is revoked if
it is clearly worse than its predecessor: at least ``MIN_DAYS`` days, a mean daily
difference above ``gate.TOLERANCE`` and a one-sided 95 % lower bound of that mean above 0
(circular block bootstrap over days, as neighbouring days are not independent).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from core.features import CAPACITY_NAMES
from core.model import ModelFile

from .dataset import Dataset, RawData
from .gate import TOLERANCE
from .report import Predictions
from .train import _last_valid_hour

MIN_DAYS = 14
BLOCK_DAYS = 3
RESAMPLES = 10_000
SEED = 0
CONFIDENCE = 0.95


def _with_capacity(X: np.ndarray, model: ModelFile) -> np.ndarray:
    X = X.copy()
    for name in CAPACITY_NAMES:
        if name in model.features:
            X[:, model.features.index(name)] = model.capacity.get(name, np.nan)
    return X


def with_model_capacity(rows: Dataset, model: ModelFile) -> Dataset:
    """A copy of ``rows`` with the capacity columns set to ``model.capacity`` (those of
    ``X_parent`` to ``model.parent.capacity``).

    That is what the integration feeds (``run_forecast`` uses ``model.capacity``). The raw
    archive has no capacity for the running month (Energy-Charts publishes it with a lag),
    so without this both models would be scored on NaN capacity.
    """
    X_parent = rows.X_parent
    if X_parent is not None and model.parent is not None:
        X_parent = _with_capacity(X_parent, model.parent)
    return replace(rows, X=_with_capacity(rows.X, model), X_parent=X_parent)


def last_complete_day(raw: RawData) -> date | None:
    """The last local day that every series covers to its end; ``None`` if a series has no
    data. The series are those of ``train.check_data_reaches``."""
    series = [raw.prices, *raw.extra_prices.values()]
    series += [s for by_name in raw.weather.values() for s in by_name.values()]
    tz = ZoneInfo(raw.zone.tz)
    days = []
    for s in series:
        last = _last_valid_hour(s)
        if last is None:
            return None
        days.append((last + timedelta(hours=1)).astimezone(tz).date() - timedelta(days=1))
    return min(days)


def window_rows(ds: Dataset, cutoff: date, last_day: date) -> np.ndarray:
    """Rows issued on or after ``cutoff`` for a target day up to ``last_day``."""
    return np.fromiter(
        (a >= cutoff and d <= last_day for a, d in zip(ds.anchor, ds.target_date, strict=True)),
        dtype=bool,
        count=len(ds.target_date),
    )


def daily_differences(
    active: Predictions, predecessor: Predictions
) -> tuple[np.ndarray, np.ndarray]:
    """``(days, d)`` sorted by day: per target day the MAE of the median forecast over all
    that day's rows (every horizon), the active model's minus the predecessor's."""
    if not (
        np.array_equal(active.times, predecessor.times) and np.array_equal(active.h, predecessor.h)
    ):
        raise ValueError("the two models' predictions do not hold the same rows")
    err = np.abs(active.median - active.actual) - np.abs(predecessor.median - predecessor.actual)
    by_day: dict[date, list[float]] = {}
    for day, e in zip(active.target_date, err, strict=True):
        by_day.setdefault(day, []).append(e)
    days = sorted(by_day)
    d = np.array([np.mean(by_day[day]) for day in days], dtype=float)
    return np.array(days, dtype=object), d


def bootstrap_lower_bound(
    d: np.ndarray,
    block: int = BLOCK_DAYS,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    confidence: float = CONFIDENCE,
) -> float:
    """One-sided lower bound of the mean of ``d``: the (1 - confidence) quantile of the
    means of circular block bootstrap resamples."""
    n = len(d)
    starts = np.random.default_rng(seed).integers(0, n, size=(resamples, -(-n // block)))
    idx = (starts[:, :, None] + np.arange(block)).reshape(resamples, -1)[:, :n] % n
    return float(np.quantile(d[idx].mean(axis=1), 1 - confidence))


@dataclass(frozen=True)
class Verdict:
    days: int
    mean: float
    lower: float  # nan if there are too few days to bootstrap
    revoke: bool
    reason: str


def decide(d: np.ndarray) -> Verdict:
    """Revoke iff there are ``MIN_DAYS`` days, the mean daily difference is above
    ``TOLERANCE`` and its one-sided lower bound is above 0."""
    n = len(d)
    mean = float(np.mean(d)) if n else float("nan")
    nan = float("nan")
    if n < MIN_DAYS:
        return Verdict(n, mean, nan, False, f"fewer than {MIN_DAYS} days ({n}) to judge")
    if not mean > TOLERANCE:
        return Verdict(
            n, mean, nan, False,
            f"mean daily difference {mean:.2f} EUR/MWh is not more than {TOLERANCE:.2f}",
        )  # fmt: skip
    lower = bootstrap_lower_bound(d)
    if not lower > 0:
        return Verdict(
            n, mean, lower, False,
            f"lower bound {lower:.2f} of the mean daily difference is not > 0",
        )  # fmt: skip
    return Verdict(
        n, mean, lower, True,
        f"active worse by {mean:.2f} EUR/MWh a day on average over {n} days "
        f"({CONFIDENCE * 100:.0f} % lower bound {lower:.2f})",
    )  # fmt: skip

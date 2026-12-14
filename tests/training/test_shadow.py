"""Shadow check scoring core (synthetic, no research data needed)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("pandas")
from core.features import CAPACITY_NAMES, FEATURE_NAMES, Hourly, feature_names
from core.zones import DE_LU, DK1
from training import gate
from training.dataset import Dataset, RawData
from training.report import Predictions
from training.shadow import (
    bootstrap_lower_bound,
    daily_differences,
    decide,
    last_complete_day,
    window_rows,
    with_model_capacity,
)


def _dataset(rng: np.random.Generator, targets: list[date], h: list[int], ncols: int) -> Dataset:
    n = len(targets)
    return Dataset(
        X=rng.normal(size=(n, ncols)),
        y_price=rng.normal(80, 30, n),
        times=np.empty(n, dtype=object),
        h=np.array(h),
        anchor=np.array([t - timedelta(days=1) for t in targets], dtype=object),
        target_date=np.array(targets, dtype=object),
        mean7=rng.normal(80, 10, n),
        scale=rng.uniform(50, 100, n),
        p_lastweek=rng.normal(80, 30, n),
    )


def test_predict_rows_is_what_the_gate_scores(tiny_model_file):
    rng = np.random.default_rng(2)
    sept = date(2025, 9, 1)
    targets = [date(2025, 8, 31), sept, date(2025, 9, 2), date(2025, 9, 15), date(2025, 10, 1)]
    ds = _dataset(rng, targets, [1, 2, 1, 2, 1], len(FEATURE_NAMES))
    a = gate.previous_model_predictions(tiny_model_file, ds, sept)
    mask = gate.gate_rows(ds.anchor, ds.target_date, sept)
    b = gate.predict_rows(tiny_model_file, ds.subset(mask))
    assert len(a.median) == 2
    np.testing.assert_array_equal(a.median, b.median)
    np.testing.assert_array_equal(a.p90_raw, b.p90_raw)


def test_with_model_capacity_feeds_what_the_integration_feeds(tiny_model_file, tiny_dk1_model_file):
    rng = np.random.default_rng(3)
    targets = [date(2026, 11, 20), date(2026, 11, 21)]
    cap_cols = [FEATURE_NAMES.index(c) for c in CAPACITY_NAMES]

    ds = _dataset(rng, targets, [1, 1], len(FEATURE_NAMES))
    ds.X[:, cap_cols] = np.nan
    before = ds.X.copy()
    out = with_model_capacity(ds, tiny_model_file)
    assert out.X[:, cap_cols].tolist() == [[100.5, 70.0, 9.0]] * 2
    other = [i for i in range(len(FEATURE_NAMES)) if i not in cap_cols]
    np.testing.assert_array_equal(out.X[:, other], ds.X[:, other])
    np.testing.assert_array_equal(ds.X, before)  # the input is not modified
    assert np.isnan(ds.X[:, cap_cols]).all()

    # DK1 has no capacity columns of its own; its X_parent gets the parent's capacity
    n_dk1 = len(feature_names(DK1))
    assert not set(CAPACITY_NAMES) & set(feature_names(DK1))
    dk = _dataset(rng, targets, [1, 1], n_dk1)
    parent_x = rng.normal(size=(2, len(FEATURE_NAMES)))
    parent_x[:, cap_cols] = np.nan
    dk = Dataset(**{**dk.__dict__, "X_parent": parent_x})
    out = with_model_capacity(dk, tiny_dk1_model_file)
    np.testing.assert_array_equal(out.X, dk.X)
    assert out.X_parent[:, cap_cols].tolist() == [[100.5, 70.0, 9.0]] * 2
    assert np.isnan(dk.X_parent[:, cap_cols]).all()


def test_window_rows_from_the_cutoff_to_the_last_complete_day():
    d = date
    ds = Dataset(
        X=np.zeros((4, 1)), y_price=np.zeros(4), times=np.empty(4, dtype=object),
        h=np.ones(4, dtype=int), mean7=np.zeros(4), scale=np.ones(4), p_lastweek=np.zeros(4),
        anchor=np.array([d(2026, 8, 31), d(2026, 9, 1), d(2026, 9, 1), d(2026, 9, 29)],
                        dtype=object),
        target_date=np.array([d(2026, 9, 1), d(2026, 9, 2), d(2026, 9, 30), d(2026, 10, 1)],
                             dtype=object),
    )  # fmt: skip
    assert window_rows(ds, d(2026, 9, 1), d(2026, 9, 30)).tolist() == [False, True, True, False]


def _raw(
    prices_hours: int, weather_hours: int | None = 24 * 40, start=datetime(2026, 9, 1, tzinfo=UTC)
):
    weather = {} if weather_hours is None else {0: {"a__t": Hourly(start, np.ones(weather_hours))}}
    return RawData(Hourly(start, np.ones(prices_hours)), weather, {}, DE_LU)


@pytest.mark.parametrize(
    ("hours", "expected"),
    [
        (24 * 29 + 22, date(2026, 9, 30)),  # last hour 21:00 UTC ends at local midnight
        (24 * 29 + 21, date(2026, 9, 29)),  # one hour short
    ],
)
def test_last_complete_day_is_local(hours, expected):
    assert last_complete_day(_raw(hours)) == expected


@pytest.mark.parametrize(
    ("hours", "expected"),
    [(24 * 54 + 23, date(2026, 10, 25)), (24 * 54 + 22, date(2026, 10, 24))],
)
def test_last_complete_day_on_the_dst_change(hours, expected):
    # Berlin leaves DST on 2026-10-25 (25 local hours). Series from 2026-09-01 00:00 UTC:
    # 24*54 + 23 hours end at 2026-10-25 23:00 UTC = local midnight; one hour less does not
    assert last_complete_day(_raw(hours, weather_hours=24 * 70)) == expected


def test_last_complete_day_takes_the_series_that_lags():
    assert last_complete_day(_raw(24 * 29 + 22, weather_hours=24 * 28 + 22)) == date(2026, 9, 29)
    assert last_complete_day(_raw(24 * 29 + 22, weather_hours=None)) == date(2026, 9, 30)
    nodata = _raw(24 * 29 + 22)
    nodata.weather[0]["b__t"] = Hourly(nodata.prices.start, np.full(10, np.nan))
    assert last_complete_day(nodata) is None
    extra = _raw(24 * 29 + 22)
    extra.extra_prices["DK1"] = Hourly(extra.prices.start, np.ones(24 * 10))
    assert last_complete_day(extra) == date(2026, 9, 10)


def _preds(days: list[date], actual, median) -> Predictions:
    n = len(days)
    obj = np.array([datetime(2026, 9, 1, i, tzinfo=UTC) for i in range(n)], dtype=object)
    z = np.zeros(n)
    return Predictions(
        times=obj, h=np.ones(n, dtype=int), anchor=np.array(days, dtype=object),
        target_date=np.array(days, dtype=object), train_last_target=obj,
        actual=np.array(actual, dtype=float), p_lastweek=z, median=np.array(median, dtype=float),
        p90_raw=z, p10_raw=z,
    )  # fmt: skip


def test_daily_differences_per_target_day():
    d2, d3 = date(2026, 9, 2), date(2026, 9, 3)
    actual = [10, 10, 10, 10]
    active = _preds(
        [d2, d2, d3, d3], actual, [12, 14, 11, 9]
    )  # errors 2, 4, 1, 1 -> day means 3, 1
    pred = _preds([d2, d2, d3, d3], actual, [11, 11, 12, 8])  # errors 1, 1, 2, 2 -> day means 1, 2
    days, d = daily_differences(active, pred)
    assert days.tolist() == [d2, d3] and d.tolist() == [2.0, -1.0]


def test_daily_differences_need_the_same_rows():
    day = date(2026, 9, 2)
    a = _preds([day, day], [1, 1], [2, 2])
    with pytest.raises(ValueError, match="same rows"):
        daily_differences(a, a.subset(np.array([True, False])))


def test_clearly_worse_is_revoked():
    d = 3.0 + np.random.default_rng(0).normal(0, 1.0, 20)
    v = decide(d)
    assert v.revoke and v.days == 20 and v.mean > 1.0 and v.lower > 0
    assert v.reason.startswith("active worse by ") and "over 20 days (95 % lower bound" in v.reason


@pytest.mark.parametrize(
    ("d", "why"),
    [
        (np.array([12.0, -9.0] * 10), "lower bound"),  # mean 1.5, lower bound below 0
        (np.full(20, 0.8), "not more than 1.00"),  # below the tolerance
        (np.full(13, 5.0), "fewer than 14 days"),
    ],
)
def test_keeps_unless_clearly_worse(d, why):
    v = decide(d)
    assert not v.revoke and why in v.reason
    if len(d) < 14:
        assert np.isnan(v.lower)


def test_bootstrap_is_reproducible_and_blocks_widen_it():
    d = np.repeat(np.random.default_rng(2).normal(1, 3, 10), 3)  # runs of 3 equal days
    assert bootstrap_lower_bound(d) == bootstrap_lower_bound(d)
    assert bootstrap_lower_bound(d, block=3) < bootstrap_lower_bound(d, block=1)

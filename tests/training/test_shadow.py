"""Shadow check scoring core (synthetic, no research data needed)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")
from core.features import CAPACITY_NAMES, FEATURE_NAMES, Hourly, feature_names
from core.model import ModelCorrupt, dump_model
from core.zones import DE_LU, DK1
from tests.training.conftest import METRICS, make_backfill
from training import gate, shadow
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
    d = 3.0 + np.random.default_rng(0).normal(0, 1.0, 21)
    v = decide(d)
    assert v.revoke and v.days == 21 and v.mean > 1.0 and v.lower > 1.0
    assert v.reason.startswith("active worse by ") and "over 21 days (99 % lower bound" in v.reason


@pytest.mark.parametrize(
    ("d", "why"),
    [
        (np.array([12.0, -9.0] * 14), "lower bound"),  # mean 1.5, lower bound below 0
        # mean 2.0 and a lower bound between 0 and 1: worse, but not clearly by more than 1
        (2.0 + np.repeat([2.0, -2.0] * 2, 7), "is not > 1.00"),
        (np.full(28, 0.8), "not more than 1.00"),  # below the tolerance
        (np.full(20, 5.0), "fewer than 21 days"),
    ],
)
def test_keeps_unless_clearly_worse(d, why):
    v = decide(d)
    assert not v.revoke and why in v.reason
    if len(d) < 21:
        assert np.isnan(v.lower)


def test_a_lower_bound_between_0_and_the_tolerance_keeps():
    d = 2.0 + np.repeat([2.0, -2.0] * 2, 7)  # weeks 2 better and 2 worse than the mean
    assert 0 < bootstrap_lower_bound(d) < 1.0
    assert not decide(d).revoke


def test_nan_days_keep_and_are_counted():
    d = np.full(28, 5.0)
    d[[3, 9]] = np.nan
    v = decide(d)
    assert not v.revoke and "2 of 28 days have no daily difference (NaN)" in v.reason


def test_bootstrap_is_reproducible_and_blocks_widen_it():
    d = np.repeat(np.random.default_rng(2).normal(1, 3, 4), 7)  # runs of 7 equal days
    assert bootstrap_lower_bound(d) == bootstrap_lower_bound(d)
    assert bootstrap_lower_bound(d, block=shadow.BLOCK_DAYS) < bootstrap_lower_bound(d, block=1)


def _ar1(rng: np.random.Generator, n: int, rho: float, s: float) -> np.ndarray:
    """AR(1) noise with marginal standard deviation ``s``."""
    e = rng.normal(0, s * np.sqrt(1 - rho**2), n)
    x = np.empty(n)
    x[0] = rng.normal(0, s)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


def revoke_share(mean: float, s: float, looks: tuple[int, ...], models: int, seed: int) -> float:
    """The share of ``models`` simulated models (daily differences: ``mean`` plus AR(1)
    noise, rho 0.5) that ``decide`` revokes at one of the weekly ``looks`` (days)."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(models):
        d = mean + _ar1(rng, max(looks), 0.5, s)
        hits += any(decide(d[:n]).revoke for n in looks)
    return hits / models


def test_a_model_that_is_not_worse_is_rarely_revoked():
    # the spec's anti-goal: no false revokes. Weekly looks at 21 and 28 days, correlated days
    assert revoke_share(0.0, 8.0, (21, 28), models=200, seed=1) <= 0.10


def test_a_clearly_worse_model_is_mostly_revoked():
    assert revoke_share(8.0, 4.0, (28,), models=200, seed=2) >= 0.8


PRED_CUTOFF, ACTIVE_CUTOFF = date(2026, 8, 1), date(2026, 9, 1)


def _release(
    tmp_path: Path,
    manifest_zones: dict[str, str],
    files: dict[str, dict[str, object]],
    revoked=(),
    extra_assets=(),
) -> tuple[Path, Path]:
    """previous/ with manifest.json and the given {slug: {version: ModelFile}} (each with a
    backfill), and assets.json listing them (and ``extra_assets``)."""
    prev = tmp_path / "previous"
    names = list(extra_assets)
    for slug, by_version in files.items():
        (prev / slug).mkdir(parents=True, exist_ok=True)
        for version, model in by_version.items():
            (prev / slug / f"{version}.json.gz").write_bytes(dump_model(model))
            (prev / slug / f"{version}.backfill.json.gz").write_bytes(make_backfill(version))
            names += [f"{version}.json.gz", f"{version}.backfill.json.gz"]
    prev.mkdir(exist_ok=True)
    zones = {slug: {"version": v} for slug, v in manifest_zones.items()}
    manifest = {"format": 1, "updated": "2026-10-01T00:00:00+00:00", "zones": zones}
    if revoked:
        manifest["revoked"] = list(revoked)
    (prev / "manifest.json").write_text(json.dumps(manifest))
    assets = tmp_path / "assets.json"
    assets.write_text(json.dumps({"assets": [{"name": n} for n in names]}))
    return prev, assets


def _run(raw: Path, prev: Path, assets: Path, out: Path) -> int:
    return shadow.run(
        ["--raw", str(raw), "--previous", str(prev), "--assets", str(assets), "--out", str(out),
         "--today", "2026-10-05"]
    )  # fmt: skip


@pytest.fixture
def de_lu_models(tiny_model_file):
    """The predecessor and a clearly worse active model of DE-LU."""
    pred = replace(
        tiny_model_file, version="de_lu-2026-08", train_cutoff=PRED_CUTOFF, metrics=METRICS
    )
    worse = replace(
        pred,
        version="de_lu-2026-09",
        train_cutoff=ACTIVE_CUTOFF,
        # decode is y * scale + mean7, scale 0.5 on the synthetic data: 50 EUR/MWh higher
        median=replace(pred.median, baseline=pred.median.baseline + 100.0),
    )
    return pred, worse


@pytest.fixture
def dk1_models(tiny_dk1_model_file):
    """The predecessor and an identical active model of DK1 (composite)."""
    pred = replace(
        tiny_dk1_model_file, version="dk1-2026-08", train_cutoff=PRED_CUTOFF, metrics=METRICS
    )
    return pred, replace(pred, version="dk1-2026-09", train_cutoff=ACTIVE_CUTOFF)


def test_a_clearly_worse_model_is_revoked_and_the_zone_points_back(
    synthetic_raw_dir, tmp_path, de_lu_models, dk1_models
):
    (pred, worse), (dk_pred, dk_same) = de_lu_models, dk1_models
    prev, assets = _release(
        tmp_path,
        {"de_lu": "de_lu-2026-09", "dk1": "dk1-2026-09"},
        {
            "de_lu": {pred.version: pred, worse.version: worse},
            "dk1": {dk_pred.version: dk_pred, dk_same.version: dk_same},
        },
    )
    out = tmp_path / "out"
    assert _run(synthetic_raw_dir, prev, assets, out) == 0
    (rev,) = json.loads((out / "revokes.json").read_text())
    assert (rev["zone"], rev["revoked"], rev["predecessor"]) == (
        "de_lu", "de_lu-2026-09", "de_lu-2026-08",
    )  # fmt: skip
    assert rev["entry"]["version"] == "de_lu-2026-08"
    pred_bytes = (prev / "de_lu" / "de_lu-2026-08.json.gz").read_bytes()
    assert rev["entry"]["model"]["sha256"] == hashlib.sha256(pred_bytes).hexdigest()
    assert rev["entry"]["model"]["url"].endswith("/models/de_lu-2026-08.json.gz")
    assert rev["entry"]["backfill"]["name"] == "de_lu-2026-08.backfill.json.gz"
    issue = (out / "issue-de_lu.md").read_text()
    assert "de_lu-2026-08" in issue and "29 days" in issue  # 2026-09-02 .. 2026-09-30
    assert "the manifest now points at de_lu-2026-08" in issue
    summary = (out / "summary.md").read_text()
    assert "dk1" in summary and "not more than 1.00" in summary  # composite scored, identical
    assert "2026-09-02 \u2013 2026-09-30, 29 days" in summary
    assert not (out / "issue-dk1.md").exists()


def test_a_second_run_after_the_revoke_changes_nothing(
    synthetic_raw_dir, tmp_path, de_lu_models, dk1_models
):
    (pred, worse), (dk_pred, dk_same) = de_lu_models, dk1_models
    prev, assets = _release(
        tmp_path,
        {"de_lu": "de_lu-2026-08", "dk1": "dk1-2026-09"},
        {
            "de_lu": {pred.version: pred, worse.version: worse},
            "dk1": {dk_pred.version: dk_pred, dk_same.version: dk_same},
        },
        revoked=["de_lu-2026-09"],
    )
    out = tmp_path / "out"
    assert _run(synthetic_raw_dir, prev, assets, out) == 0
    assert json.loads((out / "revokes.json").read_text()) == []
    assert "not the newest model of the zone" in (out / "summary.md").read_text()
    assert not list(out.glob("issue-*.md"))


def test_zone_versions_are_the_zones_model_files_in_order():
    names = [
        "de_lu-2026-10.json.gz", "de_lu-2026-09.backfill.json.gz", "dk1-2026-11.json.gz",
        "manifest.json", "de_lu-2026-09.json.gz", "xde_lu-2026-12.json.gz",
    ]  # fmt: skip
    assert shadow.zone_versions(names, "de_lu") == ["de_lu-2026-09", "de_lu-2026-10"]
    assert shadow.zone_versions(names, "nl") == []


@pytest.mark.parametrize(
    ("case", "why"),
    [
        ("revoked", "already revoked"),
        ("newer asset", "not the newest model of the zone"),
        ("newer revoked, not in the release", "not the newest model of the zone"),
        ("no predecessor", "no comparable predecessor"),
        ("predecessor revoked, older one used", None),
        ("predecessor not downloaded, older one used", None),
        ("predecessor other schema", "no comparable predecessor"),
        ("predecessor not older", "no comparable predecessor"),
        ("active other schema", "active model cannot be loaded"),
        ("unknown zone", "unknown zone"),
    ],
)
def test_choose(case, why, tmp_path, de_lu_models):
    pred, active = de_lu_models
    older = replace(pred, version="de_lu-2026-07", train_cutoff=date(2026, 7, 1))
    files = {pred.version: pred, active.version: active}
    revoked, extra, slug = [], [], "de_lu"
    if case == "revoked":
        revoked = [active.version]
    elif case == "newer asset":
        extra = ["de_lu-2026-10.json.gz"]
    elif case == "newer revoked, not in the release":
        revoked = ["de_lu-2026-10"]
    elif case == "no predecessor":
        files = {active.version: active}
    elif case == "predecessor revoked, older one used":
        files[older.version] = older
        revoked = [pred.version]
    elif case == "predecessor not downloaded, older one used":
        files = {older.version: older, active.version: active}
        extra = [f"{pred.version}.json.gz"]
    elif case == "predecessor other schema":
        files[pred.version] = replace(pred, feature_schema=pred.feature_schema + 1)
    elif case == "predecessor not older":
        files[pred.version] = replace(pred, train_cutoff=ACTIVE_CUTOFF)
    elif case == "active other schema":
        files[active.version] = replace(active, feature_schema=active.feature_schema + 1)
    elif case == "unknown zone":
        slug = "xx"
    prev, assets = _release(
        tmp_path, {slug: active.version}, {"de_lu": files}, revoked=revoked, extra_assets=extra
    )
    manifest = json.loads((prev / "manifest.json").read_text())
    names = [a["name"] for a in json.loads(assets.read_text())["assets"]]
    got = shadow.choose(manifest, names, slug, prev)
    if why is None:
        assert isinstance(got, tuple)
        assert (got[0].version, got[1].version) == (active.version, older.version)
    else:
        assert isinstance(got, str) and why in got


def test_choose_ignores_other_zones_revoked_versions(tmp_path, de_lu_models):
    pred, active = de_lu_models
    files = {"de_lu": {pred.version: pred, active.version: active}}
    revoked = ["dk1-2027-01", "xde_lu-2027-01", "de_lu-2027-01-x"]  # none of them de_lu's
    prev, assets = _release(tmp_path, {"de_lu": active.version}, files, revoked=revoked)
    manifest = json.loads((prev / "manifest.json").read_text())
    names = [a["name"] for a in json.loads(assets.read_text())["assets"]]
    got = shadow.choose(manifest, names, "de_lu", prev)
    assert isinstance(got, tuple) and (got[0].version, got[1].version) == (
        active.version, pred.version,
    )  # fmt: skip


def test_choose_the_release_must_list_the_active_model(tmp_path, de_lu_models):
    pred, active = de_lu_models
    prev, assets = _release(
        tmp_path, {"de_lu": active.version}, {"de_lu": {pred.version: pred, active.version: active}}
    )
    manifest = json.loads((prev / "manifest.json").read_text())
    names = [a["name"] for a in json.loads(assets.read_text())["assets"]]
    names.remove(f"{active.version}.json.gz")
    with pytest.raises(ValueError, match="the release has no model file of de_lu-2026-09"):
        shadow.choose(manifest, names, "de_lu", prev)


def test_choose_the_active_file_must_hold_the_active_version(tmp_path, de_lu_models):
    pred, active = de_lu_models
    prev, assets = _release(
        tmp_path, {"de_lu": active.version}, {"de_lu": {pred.version: pred, active.version: active}}
    )
    (prev / "de_lu" / f"{active.version}.json.gz").write_bytes(dump_model(pred))
    manifest = json.loads((prev / "manifest.json").read_text())
    names = [a["name"] for a in json.loads(assets.read_text())["assets"]]
    with pytest.raises(ValueError, match="the file of de_lu-2026-09 holds de_lu de_lu-2026-08"):
        shadow.choose(manifest, names, "de_lu", prev)


def test_choose_needs_the_active_file(tmp_path, de_lu_models):
    pred, active = de_lu_models
    prev, assets = _release(
        tmp_path, {"de_lu": active.version}, {"de_lu": {pred.version: pred}},
        extra_assets=[f"{active.version}.json.gz"],
    )  # fmt: skip
    manifest = json.loads((prev / "manifest.json").read_text())
    names = [a["name"] for a in json.loads(assets.read_text())["assets"]]
    with pytest.raises(FileNotFoundError):
        shadow.choose(manifest, names, "de_lu", prev)


def test_too_few_days_are_skipped(synthetic_raw_dir, tmp_path, de_lu_models, monkeypatch):
    pred, worse = de_lu_models
    worse = replace(worse, train_cutoff=date(2026, 9, 12))  # 18 target days to 2026-09-30
    prev, assets = _release(
        tmp_path, {"de_lu": worse.version}, {"de_lu": {pred.version: pred, worse.version: worse}}
    )
    out = tmp_path / "out"

    def no_scoring(*args):
        raise AssertionError("a window that is too short is not scored")

    monkeypatch.setattr(shadow, "_score", no_scoring)
    assert _run(synthetic_raw_dir, prev, assets, out) == 0
    assert (
        "- de_lu: skipped: fewer than 21 days (de_lu-2026-09 vs de_lu-2026-08, "
        "2026-09-13 \u2013 2026-09-30, 18 days) (last complete day 2026-09-30)\n"
    ) in (out / "summary.md").read_text()
    assert json.loads((out / "revokes.json").read_text()) == []


def test_a_missing_file_is_an_error_and_writes_nothing(synthetic_raw_dir, tmp_path, de_lu_models):
    pred, worse = de_lu_models
    prev, assets = _release(
        tmp_path, {"de_lu": worse.version}, {"de_lu": {pred.version: pred, worse.version: worse}}
    )
    (prev / "de_lu" / f"{pred.version}.backfill.json.gz").unlink()  # needed for the revoke
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        _run(synthetic_raw_dir, prev, assets, out)
    assert not (out / "revokes.json").exists()
    assert not (out / "summary.md").exists()


def _flipped(data: bytes) -> bytes:
    """``data`` with one byte of the deflate stream changed (a damaged download)."""
    i = len(data) // 2
    return data[:i] + bytes([data[i] ^ 0xFF]) + data[i + 1 :]


@pytest.mark.parametrize("which", ["active", "predecessor"])
def test_choose_a_corrupt_file_is_an_error(which, tmp_path, de_lu_models):
    pred, active = de_lu_models
    older = replace(pred, version="de_lu-2026-07", train_cutoff=date(2026, 7, 1))
    files = {older.version: older, pred.version: pred, active.version: active}
    prev, assets = _release(tmp_path, {"de_lu": active.version}, {"de_lu": files})
    path = prev / "de_lu" / f"{(active if which == 'active' else pred).version}.json.gz"
    path.write_bytes(_flipped(path.read_bytes()))  # never skipped for the older one
    manifest = json.loads((prev / "manifest.json").read_text())
    names = [a["name"] for a in json.loads(assets.read_text())["assets"]]
    with pytest.raises(ModelCorrupt):
        shadow.choose(manifest, names, "de_lu", prev)


def test_a_corrupt_predecessor_is_an_error_and_writes_nothing(
    synthetic_raw_dir, tmp_path, de_lu_models
):
    pred, worse = de_lu_models
    prev, assets = _release(
        tmp_path, {"de_lu": worse.version}, {"de_lu": {pred.version: pred, worse.version: worse}}
    )
    path = prev / "de_lu" / f"{pred.version}.json.gz"
    path.write_bytes(_flipped(path.read_bytes()))
    out = tmp_path / "out"
    with pytest.raises(ModelCorrupt):
        _run(synthetic_raw_dir, prev, assets, out)
    assert not out.exists()


def test_a_skipped_zone_needs_no_raw_data(synthetic_raw_dir, tmp_path, tiny_nl_model_file):
    nl = replace(tiny_nl_model_file, version="nl-2026-09")  # the raw dir has no NL data
    prev, assets = _release(
        tmp_path, {"nl": nl.version}, {"nl": {nl.version: nl}}, revoked=[nl.version]
    )
    out = tmp_path / "out"
    assert _run(synthetic_raw_dir, prev, assets, out) == 0
    assert "nl-2026-09 is already revoked" in (out / "summary.md").read_text()
    assert json.loads((out / "revokes.json").read_text()) == []

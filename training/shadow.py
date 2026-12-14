"""Weekly shadow check: the published model against its predecessor after its cutoff.

python -m training.shadow --raw DIR --previous DIR --assets FILE --out DIR [--today YYYY-MM-DD]

``--previous`` holds the ``models`` release's ``manifest.json`` and, per zone,
``<slug>/<version>.json.gz`` and ``<slug>/<version>.backfill.json.gz`` of the manifest's
model and of the older ones downloaded; ``--assets`` is the release JSON of the GitHub API
(``{"assets": [{"name": ...}, ...]}``), which says which versions exist.

Per zone in the manifest, the active model (the manifest's) is compared with its
predecessor: the newest older model of the zone in the release that is not revoked, loads
with this code and has an earlier cutoff (``choose``). A zone is skipped if its model is
revoked already or is not the newest of the zone in the release (revoked ones count), or a
version in the manifest's ``revoked`` list sorts after it (also once that file is gone from
the release), so a predecessor reinstated by a revoke is never judged in turn and revokes
cannot cascade back. A model that does not fit this code (feature schema or list,
``ModelMismatch``) is skipped too, and so is a window of fewer than ``MIN_DAYS`` days since
the cutoff (without scoring). An inconsistent release is an error, not a skip: the
release's assets do not list the manifest's model, its file is missing or holds another
zone or version, or a model file is corrupt (``ModelCorrupt``), so a truncated download
never lets an older model back in silently. The raw data of a zone is loaded only once it
has a model and a predecessor to compare.

Both models are scored on the same rows of the raw archive: issued on or after the active
model's cutoff, for a target day up to the last complete day of the data, each with the
installed capacity it carries. Only the median forecast counts (EUR/MWh). The active model
is revoked if it is clearly worse than its predecessor: at least ``MIN_DAYS`` (21) days, a
mean daily difference above ``gate.TOLERANCE`` and a one-sided 99 % lower bound of that mean
above ``gate.TOLERANCE`` too (circular block bootstrap over days in 7-day blocks, as
neighbouring days are not independent). The weekly looks at the same model would revoke one
that is not worse far too often with a laxer rule. A day with a NaN difference keeps the
model and is counted in the summary.

It writes to ``--out``:

- ``revokes.json``: a list of ``{"zone", "revoked", "predecessor", "entry"}``, ``entry``
  being the predecessor's ``manifest_entry`` (built from its files, which pass
  ``ci.check_outputs``); always written, ``[]`` if nothing is revoked. The workflow applies
  it to the current manifest.
- ``summary.md``: per zone the days compared and the verdict, or why it was skipped, with
  the last complete day of the raw data for every zone that was compared (or skipped for
  too few days, with the window), so a raw archive that stopped growing shows.
- ``issue-<slug>.md``: the info issue body, one per revoke.

They are written only after every zone has run: an error (bad manifest, inconsistent
release, missing or corrupt file) raises, exits non-zero and writes nothing. Exit 0 whether
or not anything was revoked.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
import json
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

import numpy as np

from core.features import CAPACITY_NAMES
from core.model import ModelCorrupt, ModelFile, ModelMismatch, load_model
from core.zones import zone_by_slug

from .ci import MODELS_BASE_URL, check_outputs
from .dataset import Dataset, RawData, build_dataset, load_raw
from .gate import TOLERANCE, predict_rows
from .manifest import FORMAT, manifest_entry, revoked_versions
from .report import Predictions, _ct
from .train import _last_valid_hour

MIN_DAYS = 21
BLOCK_DAYS = 7
RESAMPLES = 10_000
SEED = 0
CONFIDENCE = 0.99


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
    lower: float  # nan unless bootstrapped: too few days, or mean not above TOLERANCE
    revoke: bool
    reason: str


def decide(d: np.ndarray) -> Verdict:
    """Revoke iff there are ``MIN_DAYS`` days, none of them NaN, the mean daily difference
    is above ``TOLERANCE`` and so is its one-sided lower bound."""
    n = len(d)
    mean = float(np.mean(d)) if n else float("nan")
    nan = float("nan")
    if n < MIN_DAYS:
        return Verdict(n, mean, nan, False, f"fewer than {MIN_DAYS} days ({n}) to judge")
    missing = int(np.isnan(d).sum())
    if missing:
        return Verdict(
            n, mean, nan, False, f"{missing} of {n} days have no daily difference (NaN)"
        )  # fmt: skip
    if not mean > TOLERANCE:
        return Verdict(
            n, mean, nan, False,
            f"mean daily difference {mean:.2f} EUR/MWh is not more than {TOLERANCE:.2f}",
        )  # fmt: skip
    lower = bootstrap_lower_bound(d)
    if not lower > TOLERANCE:
        return Verdict(
            n, mean, lower, False,
            f"lower bound {lower:.2f} of the mean daily difference is not > {TOLERANCE:.2f}",
        )  # fmt: skip
    return Verdict(
        n, mean, lower, True,
        f"active worse by {mean:.2f} EUR/MWh a day on average over {n} days "
        f"({CONFIDENCE * 100:.0f} % lower bound {lower:.2f})",
    )  # fmt: skip


def _version_pattern(slug: str) -> str:
    return rf"{re.escape(slug)}-\d{{4}}-\d{{2}}"


def zone_versions(asset_names: list[str], slug: str) -> list[str]:
    """The zone's model versions among the release's assets, oldest first."""
    pattern = re.compile(rf"{_version_pattern(slug)}\.json\.gz")
    return sorted(n.removesuffix(".json.gz") for n in asset_names if pattern.fullmatch(n))


def _model_path(previous: Path, slug: str, version: str) -> Path:
    return previous / slug / f"{version}.json.gz"


def choose(
    manifest: dict, asset_names: list[str], slug: str, previous: Path
) -> tuple[ModelFile, ModelFile] | str:
    """``(active, predecessor)`` of zone ``slug``, or why the zone is skipped.

    Errors: a missing active model file raises ``FileNotFoundError``; an active version the
    release's assets do not list, or an active file of another zone or version,
    ``ValueError``; a corrupt model file (active or predecessor candidate) ``ModelCorrupt``.
    Only a genuine mismatch with this code (``ModelMismatch`` but not ``ModelCorrupt``) skips.
    """
    try:
        zone_by_slug(slug)
    except KeyError:
        return f"unknown zone {slug!r}"
    active_version = manifest["zones"][slug]["version"]
    revoked = set(revoked_versions(manifest))
    if active_version in revoked:
        return f"{active_version} is already revoked"
    versions = zone_versions(asset_names, slug)
    if active_version not in versions:
        raise ValueError(f"the release has no model file of {active_version}")
    if versions[-1] != active_version:
        return f"{active_version} is not the newest model of the zone: {versions[-1]} is newer"
    pattern = re.compile(_version_pattern(slug))
    newer_revoked = sorted(v for v in revoked if pattern.fullmatch(v) and v > active_version)
    if newer_revoked:
        # a revoke reinstated it: also when the revoked model's file is gone from the release
        return (
            f"{active_version} is not the newest model of the zone: "
            f"{newer_revoked[-1]} (revoked) is newer"
        )
    data = _model_path(previous, slug, active_version).read_bytes()
    try:
        active = load_model(data)
    except ModelCorrupt:
        raise
    except ModelMismatch as e:
        return f"active model cannot be loaded: {active_version}: {e}"
    if (active.zone, active.version) != (slug, active_version):
        raise ValueError(f"the file of {active_version} holds {active.zone} {active.version}")
    skipped = []
    for version in reversed(versions[:-1]):
        path = _model_path(previous, slug, version)
        if version in revoked:
            skipped.append(f"{version} is revoked")
            continue
        if not path.exists():
            skipped.append(f"{version} not downloaded")
            continue
        try:
            model = load_model(path.read_bytes())
        except ModelCorrupt:
            raise  # a truncated download must not let an older model back in
        except ModelMismatch as e:
            skipped.append(f"{version} cannot be loaded: {e}")
            continue
        if model.zone != slug:
            skipped.append(f"{version} is for zone {model.zone}")
        elif model.train_cutoff >= active.train_cutoff:
            skipped.append(f"{version} is trained up to {model.train_cutoff}, not earlier")
        else:
            return active, model
    why = "; ".join(skipped) or "no older model in the release"
    return f"no comparable predecessor of {active_version} ({why})"


def _window(days: np.ndarray) -> str:
    if not len(days):
        return "no days"
    return f"{days[0]} \u2013 {days[-1]}, {len(days)} days"


def _eur_ct(v: float) -> str:
    return f"{v:.2f} EUR/MWh ({_ct(v)} ct/kWh)"


def _issue(slug: str, active: ModelFile, pred: ModelFile, days: np.ndarray, v: Verdict) -> str:
    return (
        f"The weekly shadow check revoked model {active.version} of zone {slug}: on the days "
        f"after its training cutoff it did clearly worse than its predecessor {pred.version}.\n"
        "\n"
        f"- Zone: {slug}\n"
        f"- Active (revoked): {active.version}, trained up to {active.train_cutoff}\n"
        f"- Predecessor: {pred.version}, trained up to {pred.train_cutoff}\n"
        f"- Days compared (target days, every horizon): {_window(days)}\n"
        f"- Mean daily difference of the median forecast's MAE (active minus predecessor): "
        f"{_eur_ct(v.mean)}\n"
        f"- Its one-sided {CONFIDENCE * 100:.0f} % lower bound: {_eur_ct(v.lower)}\n"
        "\n"
        f"The rule: at least {MIN_DAYS} days, a mean daily difference above {TOLERANCE:.2f} "
        f"EUR/MWh and a lower bound above that too. {active.version} is revoked and "
        f"the manifest now points at {pred.version}.\n"
    )


def _score(raw: RawData, last: date, active: ModelFile, pred: ModelFile) -> tuple:
    """``(days, verdict)`` of ``active`` against ``pred`` on the rows from the active
    model's cutoff to ``last``."""
    cutoff = active.train_cutoff
    ds = build_dataset(raw, cutoff, last - timedelta(days=1))
    mask = window_rows(ds, cutoff, last)
    if not mask.any():
        return np.array([], dtype=object), decide(np.array([]))
    rows = ds.subset(mask)
    days, d = daily_differences(
        predict_rows(active, with_model_capacity(rows, active)),
        predict_rows(pred, with_model_capacity(rows, pred)),
    )
    return days, decide(d)


def _parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m training.shadow", description=__doc__)
    ap.add_argument("--raw", type=Path, required=True, help="raw-data directory (fetch output)")
    ap.add_argument(
        "--previous", type=Path, required=True, help="manifest.json and the downloaded models"
    )
    ap.add_argument("--assets", type=Path, required=True, help="the models release JSON")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--today", type=date.fromisoformat, default=None, help="for tests (default: UTC today)"
    )
    return ap.parse_args(argv)


def run(argv: list[str]) -> int:
    """Exit code 0 whether or not anything was revoked; an error raises."""
    args = _parse(argv)
    today = args.today or datetime.now(UTC).date()
    manifest = json.loads((args.previous / "manifest.json").read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"unsupported manifest format {manifest.get('format')!r}")
    asset_names = [a["name"] for a in json.loads(args.assets.read_text())["assets"]]
    revokes: list[dict] = []
    lines: list[str] = []
    issues: dict[str, str] = {}
    for slug in manifest["zones"]:
        chosen = choose(manifest, asset_names, slug, args.previous)
        if isinstance(chosen, str):
            lines.append(f"- {slug}: skipped: {chosen}")
            continue
        active, pred = chosen
        raw = load_raw(args.raw, zone_by_slug(slug))  # only a zone to compare needs raw data
        last = last_complete_day(raw)
        known = f" (last complete day {last or 'none: a series has no data'})"
        cutoff = active.train_cutoff
        if last is None or last < cutoff + timedelta(days=1):
            why = f"fewer than {MIN_DAYS} days: no complete target day after {cutoff}"
            lines.append(f"- {slug}: skipped: {why}{known}")
            continue
        pair = f"{active.version} vs {pred.version}"
        if (last - cutoff).days < MIN_DAYS:  # not worth scoring
            window = f"{cutoff + timedelta(days=1)} \u2013 {last}, {(last - cutoff).days} days"
            lines.append(f"- {slug}: skipped: fewer than {MIN_DAYS} days ({pair}, {window}){known}")
            continue
        days, verdict = _score(raw, last, active, pred)
        if len(days) < MIN_DAYS:  # days without rows (gaps in the data)
            why = f"fewer than {MIN_DAYS} days ({pair}, {_window(days)})"
            lines.append(f"- {slug}: skipped: {why}{known}")
            continue
        head = f"- {slug}: {pair}, {_window(days)}{known}"
        lines.append(f"{head}: {'REVOKE' if verdict.revoke else 'keep'}: {verdict.reason}")
        if not verdict.revoke:
            continue
        model_bytes = _model_path(args.previous, slug, pred.version).read_bytes()
        backfill = args.previous / slug / f"{pred.version}.backfill.json.gz"
        backfill_bytes = backfill.read_bytes()
        checked = check_outputs(model_bytes, backfill_bytes, slug, pred.version, today)
        entry = manifest_entry(model_bytes, backfill_bytes, checked, MODELS_BASE_URL)
        revokes.append(
            {"zone": slug, "revoked": active.version, "predecessor": pred.version, "entry": entry}
        )
        issues[slug] = _issue(slug, active, pred, days, verdict)

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("issue-*.md"):
        stale.unlink()
    (out / "revokes.json").write_text(json.dumps(revokes, indent=2) + "\n")
    summary = "# Shadow check\n\n" + "\n".join(lines) + "\n"
    (out / "summary.md").write_text(summary)
    for slug, body in issues.items():
        (out / f"issue-{slug}.md").write_text(body)
    print(summary, end="")
    return 0


def main() -> None:
    sys.exit(run(sys.argv[1:]))


if __name__ == "__main__":
    main()

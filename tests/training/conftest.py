"""Fixtures and helpers shared across tests/training.

Import the helpers with ``from tests.training.conftest import ...``. Heavy imports stay inside
the functions, so the directory still collects without the training extras.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
import gzip
import json
from pathlib import Path

import pytest

SYNTHETIC_FIRST, SYNTHETIC_LAST = date(2026, 6, 1), date(2026, 9, 30)

# the walk-forward metrics ``manifest_entry`` reads (the tiny models carry other keys)
METRICS = {
    "horizons": {str(h): {"mae": 17.0 + h, "skill": 0.5} for h in range(1, 7)},
    "all": {"mae": 19.21, "skill": 0.45, "p90_exceedance": 0.12, "rows": 25920},
}


def make_backfill(version: str = "de_lu-2026-11", rows: list | None = None) -> bytes:
    """A backfill file of ``version`` (one row unless ``rows`` is given)."""
    rows = [["2026-10-31T23:00:00+00:00", 1, 80.0, 90.0, 70.0]] if rows is None else rows
    doc = {"format": 1, "model_version": version, "rows": rows}
    return gzip.compress(json.dumps(doc).encode(), mtime=0)


def _hours(a: date, b: date) -> list[datetime]:
    t = datetime(a.year, a.month, a.day, tzinfo=UTC)
    return [t + timedelta(hours=i) for i in range(((b - a).days + 1) * 24)]


def _raw_dir(root: Path) -> Path:
    """DE-LU and DK1 prices, the weather of every DK1 point (the DE-LU ones included) and
    the installed capacity, June to September 2026, in the layout of ``training.fetch``."""
    import numpy as np

    from core.zones import DK1
    from training.fetch import month_chunks

    first, last = SYNTHETIC_FIRST, SYNTHETIC_LAST
    rng = np.random.default_rng(0)
    hours = _hours(first - timedelta(days=1), last + timedelta(days=1))
    daily = 60 + 25 * np.sin(np.arange(len(hours)) / 24 * 2 * np.pi)
    for code, shift in (("DE-LU", 0.0), ("DK1", 8.0)):
        noisy = daily + shift + rng.normal(0, 5, len(hours))
        price = {"unix_seconds": [int(t.timestamp()) for t in hours],
                 "price": [round(float(v), 2) for v in noisy]}  # fmt: skip
        (root / "prices" / code).mkdir(parents=True)
        (root / "prices" / code / "2026-06_6m.json").write_text(json.dumps(price))
    (root / "weather").mkdir()
    for points, variables in DK1.point_sets():
        for name in points:
            for a, b in month_chunks(first, last):
                times = _hours(a, b)
                hourly = {"time": [f"{t:%Y-%m-%dT%H:%M}" for t in times]}
                for v in variables:
                    for offset in range(2, 8):
                        hourly[f"{v}_previous_day{offset}"] = list(
                            np.round(rng.uniform(0, 30, len(times)), 1)
                        )
                doc = {"utc_offset_seconds": 0, "hourly": hourly}
                (root / "weather" / f"{name}_{a:%Y-%m}.json").write_text(json.dumps(doc))
    months = [f"{m:02d}.2026" for m in range(1, 11)]
    installed = {
        "time": months,
        "production_types": [
            {"name": "Solar AC", "data": [100.0 + i for i in range(len(months))]},
            {"name": "Wind onshore", "data": [70.0] * len(months)},
            {"name": "Wind offshore", "data": [9.0] * len(months)},
        ],
    }
    (root / "installed_power.json").write_text(json.dumps(installed))
    return root


@pytest.fixture(scope="session")
def synthetic_raw_dir(tmp_path_factory) -> Path:
    """A raw dir (see ``_raw_dir``) from 2026-06-01 to 2026-09-30, its last complete day."""
    return _raw_dir(tmp_path_factory.mktemp("raw"))

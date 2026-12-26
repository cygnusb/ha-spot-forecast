"""Day-ahead prices straight from SMARD (Bundesnetzagentur, CC BY 4.0).

The fallback for Energy-Charts, which publishes the same data for these zones. SMARD
serves static files: an index of week starts per series, and one file per week.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from itertools import pairwise
from typing import Any
from zoneinfo import ZoneInfo

import aiohttp

from ..const import MAX_PRICES_BYTES
from ..core.ingest import MarketSlot, parse_energy_charts
from ..core.zones import ZONES
from .http import RunBlocking, SourceError, decode_json, get_body

BASE_URL = "https://www.smard.de/app/chart_data"
SMARD_IDS = {"DE-LU": 4169, "NL": 256, "DK1": 252, "DK2": 253, "NO2": 4997, "BE": 4996, "CH": 259}
"""SMARD's series ("filter") of the day-ahead price, by zone code."""


async def fetch_prices(
    session: aiohttp.ClientSession,
    zone: str,
    start: date,
    end: date,
    *,
    run_blocking: RunBlocking,
) -> list[MarketSlot]:
    """As ``energy_charts.fetch_prices``: the market slots (EUR/MWh) of the market days
    ``start`` through ``end``, both inclusive, without those that have no price yet.

    One request for the index and one per week, one after the other.
    """
    series = SMARD_IDS[zone]
    base = f"{BASE_URL}/{series}/DE"
    index = await get_body(session, f"{base}/index_quarterhour.json", {}, MAX_PRICES_BYTES)
    weeks = await run_blocking(_weeks, index, zone, start, end)
    bodies = [
        await get_body(session, f"{base}/{series}_DE_quarterhour_{week}.json", {}, MAX_PRICES_BYTES)
        for week in weeks
    ]
    return await run_blocking(_parse, bodies, zone, start, end)


def _bounds(zone: str, start: date, end: date) -> tuple[datetime, datetime]:
    """Local midnight of ``start`` and of the day after ``end``."""
    tz = ZoneInfo(ZONES[zone].tz)
    return (
        datetime.combine(start, time(), tz),
        datetime.combine(end + timedelta(days=1), time(), tz),
    )


def _weeks(body: bytes, zone: str, start: date, end: date) -> list[int]:
    """The week starts (ms) of the files that overlap the market days (blocking)."""
    doc = decode_json(body, BASE_URL)
    lo, hi = (t.timestamp() * 1000 for t in _bounds(zone, start, end))
    try:
        stamps = sorted(int(t) for t in doc["timestamps"])
    except (KeyError, TypeError, ValueError) as e:
        raise SourceError(f"unexpected SMARD index: {type(e).__name__}: {e}") from e
    weeks = [a for a, b in pairwise([*stamps, float("inf")]) if a < hi and b > lo]
    if not weeks:
        raise SourceError(f"SMARD has no {zone} prices for {start} to {end}")
    return weeks


def _parse(bodies: list[bytes], zone: str, start: date, end: date) -> list[MarketSlot]:
    """Slots of the weekly files, cut to the market days (blocking)."""
    lo, hi = _bounds(zone, start, end)
    try:
        rows: list[Any] = [row for b in bodies for row in decode_json(b, BASE_URL)["series"]]
        slots = parse_energy_charts(
            {"unix_seconds": [ms / 1000 for ms, _ in rows], "price": [p for _, p in rows]}
        )
    except (KeyError, TypeError, ValueError) as e:
        raise SourceError(f"unexpected SMARD payload: {type(e).__name__}: {e}") from e
    return [s for s in slots if lo <= s.start < hi]

"""Day-ahead prices: from Energy-Charts, from SMARD what Energy-Charts lacks."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
import logging
from zoneinfo import ZoneInfo

import aiohttp
from homeassistant.util import dt as dt_util

from ..core.features import Hourly
from ..core.ingest import MarketSlot, fill_gaps, hourly_prices, missing_spans
from ..core.zones import ZONES, Zone
from . import energy_charts, smard
from .http import RunBlocking, SourceError

_LOGGER = logging.getLogger(__name__)

# local; tomorrow's prices appear around 13:00, from now on their absence is a gap
TOMORROW_DUE = time(14, 0)


async def fetch_prices(
    session: aiohttp.ClientSession,
    zone: str,
    start: date,
    end: date,
    *,
    run_blocking: RunBlocking,
) -> list[MarketSlot]:
    """Market slots (EUR/MWh) of the market days ``start`` through ``end``, both inclusive.

    SMARD is asked when Energy-Charts could not deliver, or for the days on which it lacks
    prices that are due (see ``_days_to_fill``). ``SourceError`` with both reasons when
    neither delivers; a gap that SMARD cannot fill either stays.
    """
    try:
        slots = await energy_charts.fetch_prices(
            session, zone, start, end, run_blocking=run_blocking
        )
    except SourceError as err:
        first = err
    else:
        days = await run_blocking(_days_to_fill, slots, zone, start, end, dt_util.utcnow())
        if days is None:
            return slots
        return await _filled(session, zone, slots, days, run_blocking)
    try:
        slots = await smard.fetch_prices(session, zone, start, end, run_blocking=run_blocking)
    except SourceError as err:
        raise SourceError(f"{first}; fallback: {err}") from err
    _LOGGER.info("Using %s prices from SMARD, Energy-Charts failed: %s", zone, first)
    return slots


async def _filled(
    session: aiohttp.ClientSession,
    zone: str,
    slots: list[MarketSlot],
    days: tuple[date, date],
    run_blocking: RunBlocking,
) -> list[MarketSlot]:
    """``slots`` with SMARD's prices of ``days`` in their gaps; unchanged if SMARD fails."""
    try:
        extra = await smard.fetch_prices(session, zone, *days, run_blocking=run_blocking)
    except SourceError as err:
        _LOGGER.debug("Energy-Charts lacks %s prices, and SMARD failed: %s", zone, err)
        return slots
    filled = await run_blocking(fill_gaps, slots, extra)
    if len(filled) > len(slots):
        _LOGGER.info(
            "Energy-Charts lacks %s prices, %d taken from SMARD", zone, len(filled) - len(slots)
        )
    return filled


def _days_to_fill(
    slots: list[MarketSlot], zone: str, start: date, end: date, now: datetime
) -> tuple[date, date] | None:
    """First and last market day of ``start`` … ``end`` with a gap; None without one (blocking)."""
    gaps = due_gaps(slots, zone, start, end, now)
    if not gaps:
        return None
    tz = ZoneInfo(ZONES[zone].tz)
    last = gaps[-1][1] - timedelta(microseconds=1)
    return gaps[0][0].astimezone(tz).date(), last.astimezone(tz).date()


def due_gaps(
    slots: list[MarketSlot], zone: str, start: date, end: date, now: datetime
) -> list[tuple[datetime, datetime]]:
    """The spans of the market days ``start`` … ``end`` whose prices are due and missing (blocking).

    Every price through today is due. Tomorrow's are once some of them are there, or from
    ``TOMORROW_DUE`` on: before that, a day without any is not published yet.
    """
    tz = ZoneInfo(ZONES[zone].tz)
    local = now.astimezone(tz)
    today = local.date()
    tomorrow = datetime.combine(today + timedelta(days=1), time(), tz)
    published = local.time() >= TOMORROW_DUE or any(s.start >= tomorrow for s in slots)
    end = min(end, today + timedelta(days=1) if published else today)
    if end < start:
        return []
    return missing_spans(
        slots,
        datetime.combine(start, time(), tz),
        datetime.combine(end + timedelta(days=1), time(), tz),
    )


async def fetch_price_inputs(
    session: aiohttp.ClientSession,
    zone: Zone,
    start: date,
    end: date,
    *,
    run_blocking: RunBlocking,
) -> dict[str, Hourly]:
    """The hourly prices (EUR/MWh) of the zones in ``zone.price_inputs``, by zone code, for
    the market days ``start`` through ``end``; one request each, one after the other."""
    out: dict[str, Hourly] = {}
    for code in zone.price_inputs:
        market = await fetch_prices(session, code, start, end, run_blocking=run_blocking)
        out[code] = await run_blocking(hourly_prices, market)
    return out

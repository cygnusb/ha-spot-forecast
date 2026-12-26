"""Day-ahead prices: from Energy-Charts, from SMARD while Energy-Charts fails."""

from __future__ import annotations

from datetime import date
import logging

import aiohttp

from ..core.features import Hourly
from ..core.ingest import MarketSlot, hourly_prices
from ..core.zones import Zone
from . import energy_charts, smard
from .http import RunBlocking, SourceError

_LOGGER = logging.getLogger(__name__)


async def fetch_prices(
    session: aiohttp.ClientSession,
    zone: str,
    start: date,
    end: date,
    *,
    run_blocking: RunBlocking,
) -> list[MarketSlot]:
    """Market slots (EUR/MWh) of the market days ``start`` through ``end``, both inclusive.

    SMARD is asked only when Energy-Charts could not deliver; ``SourceError`` with both
    reasons when neither can.
    """
    try:
        return await energy_charts.fetch_prices(
            session, zone, start, end, run_blocking=run_blocking
        )
    except SourceError as err:
        first = err
    try:
        slots = await smard.fetch_prices(session, zone, start, end, run_blocking=run_blocking)
    except SourceError as err:
        raise SourceError(f"{first}; fallback: {err}") from err
    _LOGGER.info("Using %s prices from SMARD, Energy-Charts failed: %s", zone, first)
    return slots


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

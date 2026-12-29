"""Day-ahead prices of another integration's sensor, found by comparing with the known prices.

Integrations name their lists and values differently, so no format is fixed: a sensor can have
its prices in any attribute that is a list of items with a time and numbers. The one that shows
the known prices is taken, in EUR/kWh. Other units, and prices with VAT or fees, do not match.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import pairwise, product
import math

from .ingest import MarketSlot, utc_hour

MIN_COMPARED_HOURS = 12
MAX_DIFFERENCE = 1.0  # EUR/MWh; a sensor rounded to 0.001 EUR/kWh is up to 0.5 off
_HOUR = timedelta(hours=1)


@dataclass(frozen=True)
class Reading:
    """Where a sensor has its prices: the attribute, and the keys of its items."""

    attribute: str  # with "today" in its name, the one with "tomorrow" instead belongs to it
    time: str  # when an item starts
    value: str


def has_timed_list(attributes: Mapping) -> bool:
    """Whether an attribute is a list of items with a time, going by its first item only."""
    return any(
        isinstance(items, list)
        and len(items) > 0
        and isinstance(items[0], Mapping)
        and any(_instant(content) is not None for content in items[0].values())
        for items in attributes.values()
    )


def readings(attributes: Mapping) -> list[Reading]:
    """Every combination of a list, a time and a number the attributes have."""
    out: dict[Reading, None] = {}
    for name, items in attributes.items():
        if not isinstance(items, list):
            continue
        times: dict[str, None] = {}
        values: dict[str, None] = {}
        for item in items:
            for key, content in item.items() if isinstance(item, Mapping) else ():
                if key in times or key in values:
                    continue
                if _is_number(content):
                    values[key] = None
                elif _instant(content) is not None:
                    times[key] = None
        for time, value in product(times, values):
            out[Reading(name.replace("tomorrow", "today"), time, value)] = None
    return list(out)


def read_slots(attributes: Mapping, reading: Reading) -> list[MarketSlot]:
    """The slots of ``reading`` (EUR/MWh), by start.

    An item lasts as long as the shorter of the steps before and after it, so that one before
    a gap does not fill it. Skipped are items without a price or longer than their hour.
    """
    found: dict[datetime, object] = {}
    for name in (reading.attribute, reading.attribute.replace("today", "tomorrow")):
        items = attributes.get(name)
        for item in items if isinstance(items, list) else ():
            if isinstance(item, Mapping):
                start = _instant(item.get(reading.time))
                if start is not None:
                    found.setdefault(start, item.get(reading.value))
    starts = sorted(found)
    steps = [b - a for a, b in pairwise(starts)]
    if not steps:
        return []
    out: list[MarketSlot] = []
    for i, start in enumerate(starts):
        end, value = start + min(steps[max(i - 1, 0) : i + 1]), found[start]
        if end <= utc_hour(start) + _HOUR and _is_number(value):
            out.append(MarketSlot(start, end, value * 1000))
    return out


def find_reading(
    attributes: Mapping, official: Sequence[MarketSlot], last: Reading | None = None
) -> Reading | None:
    """The reading that shows the ``official`` prices; ``last`` is the one found before.

    It matches when at least ``MIN_COMPARED_HOURS`` hours are in both and their hourly means
    all agree within ``MAX_DIFFERENCE``. With too few to tell it is ``last``. ``ValueError``
    with the largest difference of the closest one when none matches.
    """
    candidates = readings(attributes)
    if not candidates:
        return last
    known = _full_hours(official)
    if last is not None:
        compared = _compare(attributes, last, known)
        if compared is None or compared[0] <= MAX_DIFFERENCE:
            return last
    results = [(_compare(attributes, r, known), r) for r in candidates]
    best = min(((c, r) for c, r in results if c is not None), key=lambda x: x[0][0], default=None)
    if best is None:
        return None
    (difference, hour, shown), reading = best
    if difference > MAX_DIFFERENCE:
        raise ValueError(
            f"{reading.value} in {reading.attribute} is {shown / 1000:.4f} instead of "
            f"{known[hour] / 1000:.4f} EUR/kWh at {hour:%Y-%m-%d %H:%M} UTC; "
            "it must show the bare exchange price in EUR/kWh"
        )
    return reading


def _compare(
    attributes: Mapping, reading: Reading, known: Mapping[datetime, float]
) -> tuple[float, datetime, float] | None:
    """The largest difference from the ``known`` hours, when, and the price shown then; None
    with too few hours in both."""
    shown = _full_hours(read_slots(attributes, reading))
    both = shown.keys() & known.keys()
    if len(both) < MIN_COMPARED_HOURS:
        return None
    worst = max(both, key=lambda t: abs(shown[t] - known[t]))
    return abs(shown[worst] - known[worst]), worst, shown[worst]


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _instant(value: object) -> datetime | None:
    """A datetime or ISO string as UTC; None if it is neither or has no UTC offset."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime) or value.tzinfo is None:
        return None
    return value.astimezone(UTC)


def _full_hours(slots: Sequence[MarketSlot]) -> dict[datetime, float]:
    """Mean price of every UTC hour the slots cover completely."""
    by_hour: dict[datetime, list[MarketSlot]] = {}
    for s in slots:
        by_hour.setdefault(utc_hour(s.start), []).append(s)
    return {
        hour: sum(s.price * ((s.end - s.start) / _HOUR) for s in part)
        for hour, part in by_hour.items()
        if sum((s.end - s.start for s in part), timedelta()) == _HOUR
    }

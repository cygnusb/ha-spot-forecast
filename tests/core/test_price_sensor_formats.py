"""The price lists of real integrations, built as their source code does (December 2026)."""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from core.ingest import MarketSlot
from core.price_sensor import Reading, find_reading, read_slots, readings

TZ = ZoneInfo("Europe/Berlin")
UTC = ZoneInfo("UTC")
QUARTER = timedelta(minutes=15)
DAY = timedelta(days=1)


def _market(day, days=2):
    """Quarter-hours of ``days`` local days from ``day`` on, EUR/MWh, as the known prices."""
    start, end = (datetime.combine(d, time(), TZ).astimezone(UTC) for d in (day, day + days * DAY))
    count = (end - start) // QUARTER
    return [
        MarketSlot(start + i * QUARTER, start + (i + 1) * QUARTER, round(80 + 40 * (i % 7 - 3), 2))
        for i in range(count)
    ]


def _local(at):
    return at.astimezone(TZ)


def _split(slots):
    """Today's and tomorrow's slots."""
    first = _local(slots[0].start).date()
    today = [s for s in slots if _local(s.start).date() == first]
    return today, slots[len(today) :]


def nordpool(slots, factor=1.0):
    """custom-components/nordpool"""

    def raw(part):
        return [
            {"start": _local(s.start), "end": _local(s.end), "value": s.price / 1000 * factor}
            for s in part
        ]

    today, tomorrow = _split(slots)
    return {
        "today": [s.price / 1000 * factor for s in today],
        "tomorrow": [s.price / 1000 * factor for s in tomorrow],
        "tomorrow_valid": True,
        "raw_today": raw(today),
        "raw_tomorrow": raw(tomorrow),
    }


def entsoe(slots):
    """JaccoR/hass-entso-e: times as ``str(datetime)``, with a space"""

    def stamped(part):
        return [{"time": str(_local(s.start)), "price": s.price / 1000} for s in part]

    today, tomorrow = _split(slots)
    return {
        "prices_today": stamped(today),
        "prices_tomorrow": stamped(tomorrow),
        "prices": stamped(slots),
    }


def epex_spot(slots, key="price_per_kwh", factor=0.001):
    """mampfes/ha_epex_spot"""
    return {
        "data": [
            {
                "start_time": _local(s.start).isoformat(),
                "end_time": _local(s.end).isoformat(),
                key: s.price * factor,
            }
            for s in slots
        ],
        key: slots[0].price * factor,
    }


def energidataservice(slots):
    """MTrab/energidataservice: with a forecast for the days after, in a list of its own"""

    def raw(part):
        return [{"hour": _local(s.start), "price": round(s.price / 1000, 3)} for s in part]

    today, tomorrow = _split(slots)
    later = [MarketSlot(s.start + 2 * DAY, s.end + 2 * DAY, 1.0) for s in today]
    return {
        "today": [s.price / 1000 for s in today],
        "raw_today": raw(today),
        "raw_tomorrow": raw(tomorrow),
        "forecast": raw(later),
    }


def zonneplan(slots):
    """fsaris/home-assistant-zonneplan-one, the quarter-hourly tariff: one of many numbers"""
    return {
        "forecast": [
            {
                "start_date": _local(s.start),
                "end_date": _local(s.end),
                "price_tax_included": {"amount": 2536619},
                "price_tax_excluded": {"amount": 1428138},
                "sustainability_score": {"permille": 383},
                "epex_price": s.price / 1000,
                "return_price": s.price / 1000 + 0.0165,
                "return_price_base": s.price / 1000 + 0.0165,
                "bonus_active": False,
            }
            for s in slots
        ]
    }


def frank_energie(slots):
    """bajansen and HiDiHo01/home-assistant-frank_energie, the market price: times in UTC"""
    return {
        "prices": [{"from": s.start, "till": s.end, "price": s.price / 1000} for s in slots],
    }


def ge_spot(slots):
    """enoch85/ge-spot: ``value`` as set up, here with VAT, and ``raw_value`` without"""

    def listed(part):
        return [
            {
                "time": _local(s.start),
                "value": round(s.price / 1000 * 1.19, 4),
                "raw_value": round(s.price / 1000, 4),
            }
            for s in part
        ]

    today, tomorrow = _split(slots)
    return {
        "today_interval_prices": listed(today),
        "tomorrow_interval_prices": listed(tomorrow),
    }


def awattar(slots):
    """The aWATTar API's own fields: EUR/MWh"""
    return {
        "prices": [
            {
                "start_time": _local(s.start).isoformat(),
                "end_time": _local(s.end).isoformat(),
                "marketprice": s.price,
            }
            for s in slots
        ]
    }


@pytest.mark.parametrize("day", [date(2026, 12, 26), date(2026, 10, 24), date(2026, 3, 28)])
@pytest.mark.parametrize(
    ("integration", "expected"),
    [
        (nordpool, Reading("raw_today", "start", "value")),
        (entsoe, Reading("prices_today", "time", "price")),
        (epex_spot, Reading("data", "start_time", "price_per_kwh")),
        (energidataservice, Reading("raw_today", "hour", "price")),
        (zonneplan, Reading("forecast", "start_date", "epex_price")),
        (frank_energie, Reading("prices", "from", "price")),
        (ge_spot, Reading("today_interval_prices", "time", "raw_value")),
    ],
)
def test_the_prices_are_found_and_read(integration, expected, day):
    """Found with today's known prices, tomorrow's then come from the sensor; the clock changes
    on 25 October and 29 March."""
    slots = _market(day)
    today, _ = _split(slots)
    attributes = integration(slots)
    assert find_reading(attributes, today) == expected
    got = read_slots(attributes, expected)
    assert [(s.start, s.end) for s in got] == [(s.start, s.end) for s in slots]
    assert [s.price for s in got] == pytest.approx([s.price for s in slots], abs=0.5)
    # the next day, with nothing known of it any more
    moved = integration(_market(day + 2 * DAY))
    assert find_reading(moved, slots, expected) == expected
    assert len(read_slots(moved, expected)) == len(_market(day + 2 * DAY))


@pytest.mark.parametrize("integration", [nordpool, entsoe, energidataservice, ge_spot])
def test_tomorrows_list_can_still_be_empty(integration):
    today, _ = _split(_market(date(2026, 12, 26)))
    attributes = integration(today)
    assert len(read_slots(attributes, find_reading(attributes, today))) == len(today)


@pytest.mark.parametrize(
    "attributes",
    [
        lambda slots: nordpool(slots, factor=1.21),
        lambda slots: nordpool(slots, factor=100),
        lambda slots: epex_spot(slots, "price_ct_per_kwh", 0.1),
        awattar,
    ],
    ids=["Nordpool with VAT", "Nordpool in cents", "EPEX Spot in cents", "aWATTar in EUR/MWh"],
)
def test_other_units_and_vat_are_refused(attributes):
    slots = _market(date(2026, 12, 26))
    with pytest.raises(ValueError, match="bare exchange price in EUR/kWh"):
        find_reading(attributes(slots), slots)


def test_lists_of_bare_numbers_are_not_read():
    """As ``today`` and ``tomorrow`` of Tibber-style sensors: they have no times."""
    slots = _market(date(2026, 12, 26))
    numbers = [s.price / 1000 for s in slots]
    assert readings({"today": numbers[:96], "tomorrow": numbers[96:]}) == []

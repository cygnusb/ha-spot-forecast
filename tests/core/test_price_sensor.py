from datetime import UTC, datetime, timedelta, timezone

import pytest

from core.ingest import MarketSlot
from core.price_sensor import (
    MIN_COMPARED_HOURS,
    Reading,
    find_reading,
    read_slots,
    readings,
)

T0 = datetime(2026, 10, 22, tzinfo=UTC)
CET = timezone(timedelta(hours=1))
QUARTER = timedelta(minutes=15)
HOUR = timedelta(hours=1)
NORDPOOL = Reading("raw_today", "start", "value")


def _slots(n, step=QUARTER, price=lambda i: 50.0 + i, start=T0):
    return [MarketSlot(start + i * step, start + (i + 1) * step, price(i)) for i in range(n)]


def _raw(slots, scale=0.001, text=False):
    out = []
    for s in slots:
        start, end = s.start.astimezone(CET), s.end.astimezone(CET)
        if text:
            start, end = start.isoformat(), end.isoformat()
        out.append({"start": start, "end": end, "value": s.price * scale})
    return out


def _same(got, slots):
    assert [(s.start, s.end) for s in got] == [(s.start, s.end) for s in slots]
    assert [s.price for s in got] == pytest.approx([s.price for s in slots])


@pytest.mark.parametrize("text", [False, True])
def test_todays_and_tomorrows_lists_belong_together(text):
    slots = _slots(192)
    attributes = {
        "today": [s.price / 1000 for s in slots[:96]],  # bare numbers have no times
        "raw_today": _raw(slots[:96], text=text),
        "raw_tomorrow": _raw(slots[96:], text=text),
    }
    assert find_reading(attributes, slots[:96]) == NORDPOOL
    _same(read_slots(attributes, NORDPOOL), slots)
    assert find_reading({**attributes, "raw_today": []}, slots[96:]) == NORDPOOL


def test_the_price_is_found_among_other_numbers_and_lists():
    """As Zonneplan has it: several prices per item, in one list that starts yesterday."""
    slots = _slots(192)
    items = [
        {
            "start_date": s.start.astimezone(CET),
            "end_date": s.end.astimezone(CET),
            "price_tax_included": {"amount": 2536619},
            "score": 383,
            "return_price": s.price / 1000 + 0.0165,
            "epex_price": s.price / 1000,
            "bonus_active": False,
        }
        for s in slots
    ]
    solar = [{"start": s.start, "power": 0.0} for s in slots]
    attributes = {"solar": solar, "forecast": items, "unit": "EUR/kWh"}
    found = find_reading(attributes, slots[20:116])
    assert found == Reading("forecast", "start_date", "epex_price")
    _same(read_slots(attributes, found), slots)


def test_the_closest_of_two_that_match_is_taken():
    slots = _slots(96)
    items = [{"t": s.start, "a": s.price / 1000 + 0.0005, "b": s.price / 1000} for s in slots]
    assert find_reading({"prices": items}, slots) == Reading("prices", "t", "b")


def test_an_hourly_sensor_is_compared_with_the_hourly_means():
    hourly = _slots(48, HOUR, lambda i: 51.5 + 4 * i)
    assert find_reading({"raw_today": _raw(hourly)}, _slots(96)) == NORDPOOL


def test_with_too_few_whole_hours_the_last_result_stays():
    slots = _slots(192)
    attributes = {"raw_today": _raw(slots)}
    enough = MIN_COMPARED_HOURS * 4
    assert find_reading(attributes, slots[:enough]) == NORDPOOL
    for few in (slots[: enough - 1], []):  # the last hour lacks a quarter
        assert find_reading(attributes, few) is None
        assert find_reading(attributes, few, NORDPOOL) == NORDPOOL
    assert find_reading({}, slots, NORDPOOL) == NORDPOOL


def test_another_list_does_not_void_the_last_result():
    """The prices have moved past the known ones, a list of something else has not."""
    slots = _slots(192)
    other = [{"start": s.start, "power": 1.0} for s in slots[:96]]
    attributes = {"raw_today": _raw(slots[96:]), "other": other}
    assert find_reading(attributes, slots[:96], NORDPOOL) == NORDPOOL
    with pytest.raises(ValueError, match="power in other"):
        find_reading(attributes, slots[:96])


def test_prices_that_moved_to_another_key_are_found_again():
    slots = _slots(96)
    items = [{**item, "bare": item["value"], "value": 0.3} for item in _raw(slots)]
    found = find_reading({"raw_today": items}, slots, NORDPOOL)
    assert found == Reading("raw_today", "start", "bare")


@pytest.mark.parametrize(
    "scale",
    [0.001 * 1.06, 0.1, 1.0],
    ids=["VAT of 6 %", "ct/kWh", "EUR/MWh"],
)
@pytest.mark.parametrize("last", [None, NORDPOOL])
def test_other_prices_are_refused(scale, last):
    slots = _slots(96)
    with pytest.raises(ValueError, match="bare exchange price in EUR/kWh"):
        find_reading({"raw_today": _raw(slots, scale)}, slots, last)


def test_one_wrong_hour_is_enough_to_refuse():
    slots = _slots(96)
    wrong = [MarketSlot(s.start, s.end, s.price + 5 * (i // 4 == 7)) for i, s in enumerate(slots)]
    expected = r"value in raw_today is 0\.0845 instead of 0\.0795 .* 2026-10-22 07:00 UTC"
    with pytest.raises(ValueError, match=expected):
        find_reading({"raw_today": [{**i, "end": None} for i in _raw(wrong)]}, slots)


def test_prices_rounded_to_a_tenth_of_a_cent_match():
    slots = _slots(96, price=lambda i: 50.49 + i)
    raw = [{**item, "value": round(item["value"], 3)} for item in _raw(slots)]
    assert find_reading({"raw_today": raw}, slots) == NORDPOOL


def test_an_item_before_a_gap_does_not_fill_it():
    slots = _slots(96)
    raw = _raw(slots)
    raw[10]["value"] = None  # not known, or not there at all
    del raw[20:22]
    expected = [s for i, s in enumerate(slots) if i not in (10, 20, 21)]
    _same(read_slots({"raw_today": raw}, NORDPOOL), expected)


def test_unreadable_items_are_skipped():
    slots = _slots(96)
    good = _raw(slots)
    late = T0 + 30 * HOUR
    bad = [
        None,
        *({"start": late + i * QUARTER, "value": v} for i, v in enumerate([None, True, "0.1"])),
        {"start": late + 3 * QUARTER, "value": float("nan")},
        {"start": "2026-10-23T06:00:00", "value": 0.1},  # no offset
        {"start": "soon", "value": 0.1},
        {"value": 0.1},
        good[0],  # twice
    ]
    _same(read_slots({"raw_today": good, "raw_tomorrow": bad}, NORDPOOL), slots)


def test_periods_longer_than_an_hour_or_across_hours_are_not_read():
    for step in (2 * HOUR, timedelta(minutes=40)):
        got = read_slots({"raw_today": _raw(_slots(12, step))}, NORDPOOL)
        assert all(s.end - s.start < HOUR for s in got)
        assert find_reading({"raw_today": _raw(_slots(48, step))}, _slots(384)) is None


@pytest.mark.parametrize(
    "attributes",
    [
        {},
        {"raw_today": None},
        {"raw_today": "x"},
        {"today": [0.1, 0.2]},
        {"names": [{"start": T0, "name": "x"}]},
        {"numbers": [{"id": 1, "value": 0.1}]},
    ],
)
def test_a_sensor_without_prices_gives_none(attributes):
    assert readings(attributes) == []
    assert find_reading(attributes, _slots(96)) is None


def test_a_single_item_has_no_length():
    assert read_slots({"raw_today": _raw(_slots(1))}, NORDPOOL) == []

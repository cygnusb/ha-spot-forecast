"""The fallback price sensor: for prices that neither Energy-Charts nor SMARD has."""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
import logging
from typing import Any
from unittest.mock import patch

from conftest import BERLIN, T10, SetUp, Sources, advance, stat_rows
from freezegun.api import FrozenDateTimeFactory
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
from homeassistant.core import CoreState, HomeAssistant
import pytest

from custom_components.spot_forecast.const import CONF_FALLBACK_PRICE_SENSOR
from custom_components.spot_forecast.coordinator import SpotForecastCoordinator
from custom_components.spot_forecast.core.ingest import parse_energy_charts

SENSOR = "sensor.nordpool"
PRICE = "sensor.spot_forecast_de_lu_price"
TODAY = "energy_charts_price.json"  # up to the end of 2026-10-22
TOMORROW = "energy_charts_price_tomorrow.json"  # up to the end of 2026-10-23
OPTIONS = {CONF_FALLBACK_PRICE_SENSOR: SENSOR}
DAY = timedelta(days=1)
QUARTER = timedelta(minutes=15)
AFTERNOON = T10 + timedelta(hours=6, minutes=1)  # 16:01 local; tomorrow's prices are due


def _set_sensor(
    hass: HomeAssistant, recorded, factor: float = 1.0, shift: int = 0, supplier: bool = False
) -> None:
    """A sensor with the prices of T10's day and the next, times ``factor``, as recorded;
    with ``shift`` that many days later, all hours of the clock change included. A
    ``supplier`` has them in one list, under other names and behind one with VAT and fees."""
    prices = {s.start: s.price for s in parse_energy_charts(recorded(TOMORROW))}
    raw: dict[str, list[dict[str, Any]]] = {"raw_today": [], "raw_tomorrow": []}
    for i, items in enumerate(raw.values()):
        day = T10.date() + (shift + i) * DAY
        at, end = (datetime.combine(d, time(), BERLIN).astimezone(UTC) for d in (day, day + DAY))
        while at < end:
            price = prices.get(at - shift * DAY) or prices[at - (shift + 1) * DAY]
            items.append({"start": at, "end": at + QUARTER, "value": price / 1000 * factor})
            at += QUARTER
    if supplier:
        items = [
            {"from": i["start"], "total": i["value"] * 1.21 + 2, "epex": i["value"]}
            for i in (*raw["raw_today"], *raw["raw_tomorrow"])
        ]
        raw = {"forecast": items}
    hass.states.async_set(SENSOR, "0.1", raw)


async def _started(hass: HomeAssistant) -> None:
    hass.set_state(CoreState.running)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    await hass.async_block_till_done(wait_background_tasks=True)


def _warnings(caplog: pytest.LogCaptureFixture, text: str) -> int:
    return sum(
        text in r.getMessage() and r.levelno == logging.WARNING and "spot_forecast" in r.name
        for r in caplog.records
    )


async def test_outage_of_both_sources_does_not_stop_the_forecast(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The forecast from the sensor equals the one from the sources once they are back."""
    hass = hass_with_recorder
    entry = await set_up(OPTIONS)
    coordinator = entry.runtime_data.coordinator
    _set_sensor(hass, recorded)
    sources.serve(prices_status=503)
    await advance(hass, freezer, T10 + timedelta(minutes=15) + timedelta(hours=3))
    fallback = hass.states.get(PRICE).attributes
    assert fallback["stale"] is False
    assert fallback["anchor_day"] == "2026-10-23"
    assert len(coordinator.ledger.from_sensor) == 24
    await advance(hass, freezer, AFTERNOON + timedelta(hours=1))  # the next weather run
    assert hass.states.get(PRICE).attributes["issued_at"] != fallback["issued_at"]
    assert _warnings(caplog, f"Using the prices of {SENSOR}") == 1
    assert _warnings(caplog, "Forecast run failed") == 0

    sources.serve(TOMORROW)
    await advance(hass, freezer, T10 + timedelta(hours=12, minutes=30))
    served = hass.states.get(PRICE).attributes
    assert coordinator.ledger.from_sensor == set()
    assert len(served["prices"]) == len(fallback["prices"])
    for a, b in zip(served["prices"], fallback["prices"], strict=True):
        assert (a["time"], a["source"]) == (b["time"], b["source"])
        assert a["price"] == pytest.approx(b["price"], abs=1e-5)


async def test_tomorrows_prices_are_not_used_before_they_are_published(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
) -> None:
    """In an outage, a sensor that already has some for tomorrow: those are predictions."""
    hass = hass_with_recorder
    _set_sensor(hass, recorded)
    entry = await set_up(OPTIONS)
    coordinator = entry.runtime_data.coordinator
    sources.serve(prices_status=503)
    for hour, minute, anchor, sensor_hours in ((12, 59, 22, 0), (13, 0, 23, 24)):
        freezer.move_to(T10.replace(hour=hour, minute=minute))
        await coordinator.async_refresh()
        attributes = hass.states.get(PRICE).attributes
        assert attributes["stale"] is False
        assert attributes["anchor_day"] == f"2026-10-{anchor}"
        assert len(coordinator.ledger.from_sensor) == sensor_hours


async def test_a_sensor_with_only_old_prices_is_named_as_the_reason(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """In an outage, a sensor that matched but was not updated since."""
    hass = hass_with_recorder
    _set_sensor(hass, recorded)
    entry = await set_up(OPTIONS)
    sources.serve(prices_status=503)
    await advance(hass, freezer, T10 + 2 * DAY)
    assert hass.states.get(PRICE).attributes["stale"] is True
    assert f"{SENSOR}: it has no prices for today" in entry.runtime_data.coordinator.last_error
    assert _warnings(caplog, "it has no prices for today") == 1
    assert _warnings(caplog, f"Using the prices of {SENSOR}") == 0


async def test_sensor_is_not_asked_while_the_prices_are_complete(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Also not for tomorrow's before they are due, nor while SMARD has the prices."""
    hass = hass_with_recorder
    entry = await set_up(OPTIONS)
    _set_sensor(hass, recorded)
    await advance(hass, freezer, T10 + timedelta(hours=3, minutes=16))
    assert hass.states.get(PRICE).attributes["anchor_day"] == "2026-10-22"
    sources.serve(TOMORROW, prices_status=503, smard=True)
    await advance(hass, freezer, AFTERNOON)
    assert hass.states.get(PRICE).attributes["anchor_day"] == "2026-10-23"
    assert entry.runtime_data.coordinator.ledger.from_sensor == set()
    assert _warnings(caplog, SENSOR) == 0


async def test_sensor_fills_only_what_the_sources_lack(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Within the tolerance the sensor's prices differ: the official ones stay, also those
    that the sources had in an earlier run and lack now."""
    hass = hass_with_recorder
    _set_sensor(hass, recorded, factor=1.0001)
    never = (T10 + timedelta(hours=4), T10 + timedelta(hours=6))
    sources.serve(prices_without=never)
    entry = await set_up(OPTIONS)
    coordinator = entry.runtime_data.coordinator
    assert len(coordinator.ledger.from_sensor) == 2
    sources.serve(prices_without=(never[0], never[1] + timedelta(hours=3)))
    await advance(hass, freezer, AFTERNOON)

    market = {m.start: m.price for m in coordinator.data.market}
    assert hass.states.get(PRICE).attributes["anchor_day"] == "2026-10-23"
    for slot in parse_energy_charts(recorded(TODAY)):
        factor = 1.0001 if never[0] <= slot.start < never[1] else 1
        assert market[slot.start] == pytest.approx(slot.price * factor, abs=1e-9)
    assert len(coordinator.ledger.from_sensor) == 26
    assert _warnings(caplog, f"Prices are missing, using those of {SENSOR}") == 1


async def test_official_prices_replace_the_sensors_in_the_statistics(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
) -> None:
    hass = hass_with_recorder
    await set_up(OPTIONS)
    _set_sensor(hass, recorded, factor=1.002)
    sources.serve(prices_status=503)
    await advance(hass, freezer, AFTERNOON)
    from_sensor = (await stat_rows(hass, "spot_forecast:de_lu_price"))[-24:]
    sources.serve(TOMORROW)
    await advance(hass, freezer, T10 + timedelta(hours=12, minutes=30))
    official = (await stat_rows(hass, "spot_forecast:de_lu_price"))[-24:]
    assert [r["start"] for r in official] == [r["start"] for r in from_sensor]
    assert [r["mean"] * 1.002 for r in official] == pytest.approx(
        [r["mean"] for r in from_sensor], abs=2e-5
    )
    assert official != from_sensor


@pytest.mark.parametrize("supplier", [False, True])
async def test_a_checked_sensor_bridges_an_outage_of_days(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    supplier: bool,
) -> None:
    """After the last day the sources had, nothing official is left to compare with: the
    check from before counts, also after a restart, and also for which of a supplier's prices
    is the right one."""
    hass = hass_with_recorder
    _set_sensor(hass, recorded, supplier=supplier)
    entry = await set_up(OPTIONS)
    sources.serve(prices_status=503)
    for days, sensor_hours in enumerate((24, 48, 73, 97)):  # 25 October has 25 hours
        _set_sensor(hass, recorded, shift=days, supplier=supplier)
        await advance(hass, freezer, AFTERNOON + days * DAY)
        if days == 2:
            assert await hass.config_entries.async_reload(entry.entry_id)
            await hass.async_block_till_done(wait_background_tasks=True)
        state = hass.states.get(PRICE)
        assert state.attributes["stale"] is False, entry.runtime_data.coordinator.last_error
        assert state.attributes["anchor_day"] == f"2026-10-{23 + days}"
        assert float(state.state)
        coordinator = entry.runtime_data.coordinator
        assert len(coordinator.ledger.from_sensor) == sensor_hours
        assert max(coordinator.ledger.actual.values()) < 1000  # not those with VAT


@pytest.mark.parametrize(("factor", "stale"), [(1.0, False), (1.19, True)])
async def test_an_unavailable_sensor_keeps_its_last_result(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    factor: float,
    stale: bool,
) -> None:
    """Neither a pass nor a fail, on a normal run and in an outage: once it is back, on a day
    without official prices, a sensor that matched is used and one that did not is not."""
    hass = hass_with_recorder
    _set_sensor(hass, recorded, factor=factor)
    entry = await set_up(OPTIONS)
    hass.states.async_set(SENSOR, "unavailable")
    await advance(hass, freezer, T10 + timedelta(hours=5))
    assert hass.states.get(PRICE).attributes["stale"] is False
    sources.serve(prices_status=503)
    await advance(hass, freezer, T10 + timedelta(hours=11))
    assert hass.states.get(PRICE).attributes["stale"] is True
    assert "no readable prices" in entry.runtime_data.coordinator.last_error

    _set_sensor(hass, recorded, shift=1)
    await advance(hass, freezer, T10 + DAY)
    assert hass.states.get(PRICE).attributes["stale"] is stale


@pytest.mark.parametrize("before", [None, "unavailable"])
async def test_a_sensor_that_loads_later_is_used_once_home_assistant_has_started(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    before: str | None,
) -> None:
    """The first online run can use a sensor that loads later during startup."""
    hass = hass_with_recorder
    _set_sensor(hass, recorded)
    entry = await set_up(OPTIONS)
    sources.serve(prices_status=503)
    at = AFTERNOON + timedelta(minutes=20)  # just after a weather run
    freezer.move_to(at)
    if before is None:
        hass.states.async_remove(SENSOR)
    else:
        hass.states.async_set(SENSOR, before)
    hass.set_state(CoreState.not_running)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    _set_sensor(hass, recorded)
    await _started(hass)
    attributes = hass.states.get(PRICE).attributes
    assert attributes["stale"] is False
    assert attributes["anchor_day"] == "2026-10-23"
    issued = attributes["issued_at"]
    await advance(hass, freezer, at + timedelta(minutes=25))  # the retry is cancelled
    assert hass.states.get(PRICE).attributes["issued_at"] == issued


@pytest.mark.parametrize(("status", "factor"), [(200, 1.0), (503, 1.0), (503, 1.19)])
async def test_restart_restores_prices_then_runs_once_after_start(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    status: int,
    factor: float,
) -> None:
    """The official prices are there, the sensor is, or it does not match."""
    hass = hass_with_recorder
    _set_sensor(hass, recorded)
    entry = await set_up(OPTIONS)
    sources.serve(prices_status=status)
    freezer.move_to(T10 + timedelta(minutes=5))
    if status == 200:
        hass.states.async_remove(SENSOR)
    else:
        _set_sensor(hass, recorded, factor=factor)
    prices = hass.states.get(PRICE).attributes["prices"]
    hass.set_state(CoreState.not_running)
    with patch.object(
        SpotForecastCoordinator,
        "_async_run",
        autospec=True,
        side_effect=SpotForecastCoordinator._async_run,
    ) as run:
        assert await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done(wait_background_tasks=True)
        run.assert_not_called()
        assert hass.states.get(PRICE).attributes["prices"] == prices
        await _started(hass)
        run.assert_awaited_once()


async def test_no_second_run_when_the_entry_is_reloaded_while_the_sensor_is_missing(
    hass_with_recorder: HomeAssistant, set_up: SetUp, sources: Sources
) -> None:
    """Home Assistant is running: there is no start to wait for, the usual retry follows."""
    hass = hass_with_recorder
    entry = await set_up(OPTIONS)
    sources.serve(prices_status=503)
    with patch.object(SpotForecastCoordinator, "async_refresh") as refresh:
        assert await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done(wait_background_tasks=True)
    refresh.assert_not_called()
    assert hass.states.get(PRICE).attributes["stale"] is True


async def test_a_sensor_never_compared_with_official_prices_is_not_used(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
) -> None:
    hass = hass_with_recorder
    entry = await set_up(OPTIONS)  # without the sensor: nothing to compare
    coordinator = entry.runtime_data.coordinator
    sources.serve(prices_status=503)
    _set_sensor(hass, recorded, shift=1)
    await advance(hass, freezer, T10 + DAY)
    assert hass.states.get(PRICE).attributes["stale"] is True
    assert "has not passed" in coordinator.last_error
    assert coordinator.ledger.from_sensor == set()


async def test_the_sensors_own_earlier_prices_do_not_vouch_for_another(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
) -> None:
    """Another sensor chosen in an outage, when all that is known of its days came from the
    first one."""
    hass = hass_with_recorder
    entry = await set_up(OPTIONS)
    sources.serve(prices_status=503)
    _set_sensor(hass, recorded)
    await advance(hass, freezer, AFTERNOON)
    assert hass.states.get(PRICE).attributes["stale"] is False

    freezer.move_to(T10 + DAY)
    _set_sensor(hass, recorded, shift=1)
    hass.states.async_set("sensor.other", "1", hass.states.get(SENSOR).attributes)
    hass.config_entries.async_update_entry(
        entry, options={CONF_FALLBACK_PRICE_SENSOR: "sensor.other"}
    )
    await hass.async_block_till_done(wait_background_tasks=True)
    assert "sensor.other: it has not passed" in entry.runtime_data.coordinator.last_error


async def test_a_sensor_that_changes_is_noticed_before_an_outage(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """VAT turned on later: one warning on a normal run, and the earlier check is void."""
    hass = hass_with_recorder
    _set_sensor(hass, recorded)
    entry = await set_up(OPTIONS)
    assert _warnings(caplog, SENSOR) == 0
    _set_sensor(hass, recorded, factor=1.19)
    for hours in (5, 11):
        await advance(hass, freezer, T10 + timedelta(hours=hours))
    assert hass.states.get(PRICE).attributes["stale"] is False
    assert _warnings(caplog, f"Cannot use the fallback price sensor {SENSOR}: ") == 1

    sources.serve(prices_status=503)
    _set_sensor(hass, recorded, factor=1.19, shift=1)
    await advance(hass, freezer, T10 + DAY)
    assert "has not passed" in entry.runtime_data.coordinator.last_error


async def test_prices_taken_before_stay_when_only_the_sources_lack_them(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
) -> None:
    """The sources answer again, still without the day that came from the sensor."""
    hass = hass_with_recorder
    entry = await set_up(OPTIONS)
    _set_sensor(hass, recorded)
    sources.serve(prices_status=503)
    await advance(hass, freezer, AFTERNOON)
    hass.states.async_remove(SENSOR)
    sources.serve(TODAY)
    await advance(hass, freezer, T10 + DAY)
    attributes = hass.states.get(PRICE).attributes
    assert attributes["stale"] is False
    assert attributes["anchor_day"] == "2026-10-23"
    assert float(hass.states.get(PRICE).state)
    assert len(entry.runtime_data.coordinator.ledger.from_sensor) == 24


@pytest.mark.parametrize(
    ("factor", "reason"), [(None, "not found"), (1.19, "bare exchange price"), (1000, "EUR/kWh")]
)
async def test_a_sensor_that_does_not_fit_is_not_used(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    caplog: pytest.LogCaptureFixture,
    factor: float | None,
    reason: str,
) -> None:
    """Missing, with VAT, in EUR/MWh: during an outage and for a gap; one warning each."""
    hass = hass_with_recorder
    entry = await set_up(OPTIONS)
    coordinator = entry.runtime_data.coordinator
    if factor is not None:
        _set_sensor(hass, recorded, factor=factor)
    sources.serve(prices_status=503)
    await advance(hass, freezer, T10 + timedelta(hours=3, minutes=16))
    await advance(hass, freezer, T10 + timedelta(hours=3, minutes=40))
    assert hass.states.get(PRICE).attributes["stale"] is True
    assert f"{SENSOR}: " in coordinator.last_error and reason in coordinator.last_error
    assert _warnings(caplog, "Forecast run failed") == 1

    sources.serve(TODAY)  # tomorrow's are due and missing
    for hours in (6, 12):
        await advance(hass, freezer, T10 + timedelta(hours=hours, minutes=30))
    assert hass.states.get(PRICE).attributes["stale"] is False
    assert hass.states.get(PRICE).attributes["anchor_day"] == "2026-10-22"
    assert coordinator.ledger.from_sensor == set()
    assert _warnings(caplog, f"Cannot use the fallback price sensor {SENSOR}: ") == 1


async def test_a_zone_with_price_inputs_does_not_use_it(
    hass_with_recorder: HomeAssistant, set_up: SetUp
) -> None:
    entry = await set_up(OPTIONS, zone="DK1")
    assert entry.runtime_data.coordinator.fallback_price_sensor is None

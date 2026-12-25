"""The fallback price sensor: known prices while Energy-Charts has none."""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from typing import Any
from zoneinfo import ZoneInfo

from conftest import T10, SetUp, Sources, advance
from freezegun.api import FrozenDateTimeFactory
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED, STATE_UNKNOWN
from homeassistant.core import CoreState, HomeAssistant
import pytest

from custom_components.spot_forecast.const import CONF_FALLBACK_PRICE_SENSOR
from custom_components.spot_forecast.core.ingest import parse_energy_charts

BERLIN = ZoneInfo("Europe/Berlin")
SENSOR = "sensor.nordpool"
PRICE = "sensor.spot_forecast_de_lu_price"
LAST_RUN = "sensor.spot_forecast_de_lu_last_run"
TOMORROW = "energy_charts_price_tomorrow.json"
OPTIONS = {CONF_FALLBACK_PRICE_SENSOR: SENSOR}
DAY = timedelta(days=1)


def _set_sensor(hass: HomeAssistant, recorded, today: datetime, shift: int = 0, **attrs) -> None:
    """A Nordpool sensor on the day of ``today``: the recorded prices of ``shift`` days before."""
    raw: dict[str, list[dict[str, Any]]] = {"raw_today": [], "raw_tomorrow": []}
    for slot in parse_energy_charts(recorded(TOMORROW)):
        start, end = ((t + shift * DAY).astimezone(BERLIN) for t in (slot.start, slot.end))
        for key, day in (("raw_today", today), ("raw_tomorrow", today + DAY)):
            if start.date() == day.date():
                raw[key].append({"start": start, "end": end, "value": slot.price / 1000})
    assert raw["raw_today"] and raw["raw_tomorrow"]
    hass.states.async_set(SENSOR, "0.1", {"unit": "kWh", "currency": "EUR", **raw, **attrs})


def _logged(caplog: pytest.LogCaptureFixture, text: str, level: int) -> int:
    return sum(text in r.getMessage() and r.levelno == level for r in caplog.records)


async def test_forecast_from_the_sensor_equals_the_one_from_energy_charts(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    caplog: pytest.LogCaptureFixture,
) -> None:
    hass = hass_with_recorder
    caplog.set_level(logging.INFO, logger="custom_components.spot_forecast")
    await set_up(OPTIONS)
    assert _logged(caplog, "Cannot use the fallback", logging.WARNING) == 0  # not needed yet
    _set_sensor(hass, recorded, T10)
    sources.serve(prices_status=503)
    await advance(hass, freezer, T10 + timedelta(minutes=15))
    fallback = hass.states.get(PRICE).attributes
    assert fallback["stale"] is False
    assert fallback["anchor_day"] == "2026-10-23"
    assert _logged(caplog, "Forecast run failed", logging.WARNING) == 0

    await advance(hass, freezer, T10 + timedelta(hours=6, minutes=15))  # used again
    assert _logged(caplog, f"using the prices of {SENSOR}", logging.WARNING) == 1

    sources.serve(TOMORROW)
    await advance(hass, freezer, T10 + timedelta(hours=12, minutes=15))
    served = hass.states.get(PRICE).attributes
    assert served["issued_at"] != fallback["issued_at"]
    assert _logged(caplog, "Energy-Charts has prices again", logging.INFO) == 1
    assert len(served["prices"]) == len(fallback["prices"])
    for a, b in zip(served["prices"], fallback["prices"], strict=True):
        assert (a["time"], a["source"]) == (b["time"], b["source"])
        assert a["price"] == pytest.approx(b["price"], abs=1e-5)


async def test_outage_past_the_known_prices(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
) -> None:
    """The day after the last good run: the sensor has the days, the ledger the history."""
    hass = hass_with_recorder
    await set_up(OPTIONS)
    sources.serve(prices_status=503)
    await advance(hass, freezer, T10 + DAY)
    assert hass.states.get(PRICE).state == STATE_UNKNOWN
    assert hass.states.get(PRICE).attributes["stale"] is True

    _set_sensor(hass, recorded, T10 + DAY, shift=1)
    await advance(hass, freezer, T10 + DAY + timedelta(hours=4))
    state = hass.states.get(PRICE)
    assert float(state.state) > 0
    assert state.attributes["stale"] is False
    assert state.attributes["anchor_day"] == "2026-10-24"


async def test_sensor_fills_only_the_day_energy_charts_lacks(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    freezer: FrozenDateTimeFactory,
    recorded,
) -> None:
    hass = hass_with_recorder
    await set_up(OPTIONS)
    before = hass.states.get(PRICE).attributes["prices"]
    known = [e for e in before if e["source"] == "market"]
    _set_sensor(hass, recorded, T10)
    raw = hass.states.get(SENSOR).attributes
    wrong_today = [{**item, "value": 9.0} for item in raw["raw_today"]]
    hass.states.async_set(SENSOR, "9", {**raw, "raw_today": wrong_today})

    await advance(hass, freezer, T10 + timedelta(minutes=15))
    attrs = hass.states.get(PRICE).attributes
    assert attrs["anchor_day"] == "2026-10-23"
    assert attrs["prices"][: len(known)] == known  # Energy-Charts' own are never replaced
    assert max(e["price"] for e in attrs["prices"]) < 9


@pytest.mark.parametrize(
    ("attributes", "reason"),
    [
        (None, "not found"),
        ({"raw_today": [], "raw_tomorrow": []}, "it has no prices"),
        ({"currency": "SEK"}, "'SEK', not in EUR"),
        ({"unit": "MJ"}, "unknown price unit 'MJ'"),
    ],
)
async def test_unusable_sensor_leaves_the_run_failed(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
    caplog: pytest.LogCaptureFixture,
    attributes: dict[str, Any] | None,
    reason: str,
) -> None:
    hass = hass_with_recorder
    await set_up(OPTIONS)
    if attributes is not None:
        _set_sensor(hass, recorded, T10, **attributes)
    sources.serve(prices_status=503)
    await advance(hass, freezer, T10 + timedelta(minutes=15))
    await advance(hass, freezer, T10 + timedelta(minutes=35))
    assert hass.states.get(PRICE).attributes["stale"] is True
    assert _logged(caplog, reason, logging.WARNING) == 1
    assert _logged(caplog, "Forecast run failed", logging.WARNING) == 1


async def test_a_zone_with_price_inputs_does_not_use_it(
    hass_with_recorder: HomeAssistant, set_up: SetUp
) -> None:
    entry = await set_up(OPTIONS, zone="DK1")
    assert entry.runtime_data.coordinator.fallback_price_sensor is None


async def test_restart_in_an_outage_tries_again_once_started(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    recorded,
) -> None:
    """At startup the sensor may come after this integration's first run."""
    hass = hass_with_recorder
    entry = await set_up(OPTIONS)
    assert await hass.config_entries.async_unload(entry.entry_id)
    sources.serve(prices_status=503)
    hass.set_state(CoreState.not_running)
    freezer.move_to(T10 + timedelta(minutes=1))
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hass.states.get(PRICE).attributes["stale"] is True

    _set_sensor(hass, recorded, T10)
    hass.set_state(CoreState.running)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    await hass.async_block_till_done(wait_background_tasks=True)
    assert hass.states.get(PRICE).attributes["stale"] is False
    assert datetime.fromisoformat(hass.states.get(LAST_RUN).state) == T10 + timedelta(minutes=1)

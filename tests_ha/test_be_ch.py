"""BE, a composite model like DK1's and DK2's, and CH, which reads DE-LU's prices and points but
has no parent model.

Both are served from their own recordings (``conftest.BE_CH_PRICES``, ``conftest.dk_weather``)
and load their bundled models from ``fixtures/model/be.*`` and ``ch.*``.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from conftest import (
    EC_URL,
    FORECAST_URL,
    PREVIOUS_RUNS_URL,
    T10,
    SetUp,
    Sources,
    advance,
    stat_rows,
)
from freezegun.api import FrozenDateTimeFactory
from homeassistant.const import STATE_UNAVAILABLE
from homeassistant.core import HomeAssistant
import pytest

from custom_components.spot_forecast.const import CONF_BACKFILL_DAYS, CONF_SURCHARGE
from custom_components.spot_forecast.core.features import feature_names
from custom_components.spot_forecast.core.zones import BE, CH

ZONES = pytest.mark.parametrize("zone", [BE, CH], ids=lambda z: z.code)
TOMORROW = {
    "BE": "energy_charts_price_be_tomorrow.json",
    "CH": "energy_charts_price_ch_tomorrow.json",
}


def _requests(sources: Sources, url: str) -> list:
    return [u for _, u, _, _ in sources._mock.mock_calls if str(u).startswith(url)]


def _latitudes(zone) -> set[str]:
    return {",".join(str(lat) for lat, _ in points.values()) for points, _ in zone.point_sets()}


def _market_price(recorded, zone, at: datetime) -> float:
    doc = recorded(f"energy_charts_price_{zone.slug}.json")
    return round(doc["price"][doc["unix_seconds"].index(int(at.timestamp()))] / 1000, 5)


@ZONES
async def test_entry_sets_up_and_forecasts(
    hass_with_recorder: HomeAssistant, set_up: SetUp, sources: Sources, recorded, zone
) -> None:
    hass = hass_with_recorder
    entry = await set_up({CONF_SURCHARGE: 0.15}, zone=zone.code)
    model = entry.runtime_data.model
    assert (model.zone, model.features, model.capacity) == (zone.slug, feature_names(zone), {})
    assert model.version == f"{zone.slug}-2026-10"
    if zone is BE:
        assert (model.parent.zone, model.blend) == ("de_lu", 0.5)
    else:
        assert model.parent is None

    state = hass.states.get(f"sensor.spot_forecast_{zone.slug}_price")
    assert state.state != STATE_UNAVAILABLE
    price = _market_price(recorded, zone, T10)
    assert float(state.state) == price
    forecast = [e for e in state.attributes["prices"] if e["source"] == "forecast"]
    assert {e["h"] for e in forecast} == set(range(1, 7))
    assert forecast[0]["time"] == "2026-10-23T00:00:00+02:00"
    assert all(e["p10"] <= e["price"] <= e["p90"] for e in forecast)
    assert all(-0.5 < e["price"] < 1.0 for e in forecast)  # plausible EUR/kWh

    vat = {"BE": 6.0, "CH": 8.1}[zone.code]
    total = hass.states.get(f"sensor.spot_forecast_{zone.slug}_total_price")
    assert total.attributes["vat"] == vat
    assert float(total.state) == round(price * (1 + vat / 100) + 0.15, 5)

    assert {u.query["latitude"] for u in _requests(sources, FORECAST_URL)} == _latitudes(zone)
    assert [u.query["bzn"] for u in _requests(sources, EC_URL)] == [zone.code, "DE-LU"]


@ZONES
async def test_without_de_lu_prices_the_last_forecast_stays(
    hass_with_recorder: HomeAssistant,
    set_up: SetUp,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    zone,
) -> None:
    """CH too: it has no parent model, but its own model reads DE-LU's prices."""
    hass = hass_with_recorder
    await set_up(zone=zone.code)
    sensor = f"sensor.spot_forecast_{zone.slug}_price"
    issued = hass.states.get(sensor).attributes["issued_at"]

    sources.serve("energy_charts_price_tomorrow.json", be_ch_prices=TOMORROW,
                  zone_prices_status={"DE-LU": 500})  # fmt: skip
    await advance(hass, freezer, T10 + timedelta(hours=4))
    attrs = hass.states.get(sensor).attributes
    assert attrs["stale"] is True and attrs["issued_at"] == issued

    sources.serve("energy_charts_price_tomorrow.json", be_ch_prices=TOMORROW)
    await advance(hass, freezer, T10 + timedelta(hours=4, minutes=20))  # the retry
    attrs = hass.states.get(sensor).attributes
    assert attrs["stale"] is False and attrs["anchor_day"] == "2026-10-23"


@ZONES
async def test_backfill_recomputes_from_all_point_sets(
    hass_with_recorder: HomeAssistant, set_up: SetUp, sources: Sources, zone
) -> None:
    hass = hass_with_recorder
    entry = await set_up({CONF_BACKFILL_DAYS: 30}, zone=zone.code)
    result = entry.runtime_data.coordinator.backfill_result
    assert result is not None and result.error is None
    assert result.imported > 0 and result.recomputed > 0
    calls = _requests(sources, PREVIOUS_RUNS_URL)
    assert {u.query["latitude"] for u in calls} == _latitudes(zone)
    assert [u.query["bzn"] for u in _requests(sources, EC_URL)].count("DE-LU") == 2
    assert await stat_rows(hass, f"spot_forecast:{zone.slug}_forecast_h1")

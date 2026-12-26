"""Prices from SMARD while Energy-Charts fails (issue #26)."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from conftest import BERLIN, EC_URL, SMARD_URL, T10, advance
from homeassistant.helpers.aiohttp_client import async_get_clientsession
import pytest

from custom_components.spot_forecast.core.zones import ZONES
from custom_components.spot_forecast.sources import energy_charts, prices, smard
from custom_components.spot_forecast.sources.http import SourceError

START, END = date(2026, 9, 12), date(2026, 10, 22)


async def _fetch(hass, fetch, zone="DE-LU", start=START, end=END):
    return await fetch(
        async_get_clientsession(hass),
        zone,
        start,
        end,
        run_blocking=hass.async_add_executor_job,
    )


def test_every_zone_and_price_input_has_a_smard_series() -> None:
    assert set(smard.SMARD_IDS) >= set(ZONES) | {c for z in ZONES.values() for c in z.price_inputs}


@pytest.mark.parametrize("zone", list(ZONES))
async def test_smard_slots_equal_those_of_energy_charts(hass, sources, zone) -> None:
    sources.serve(smard=True)
    expected = await _fetch(hass, energy_charts.fetch_prices, zone)
    assert len(expected) == 41 * 96
    assert await _fetch(hass, smard.fetch_prices, zone) == expected


async def test_smard_fetches_only_the_weeks_asked_for(hass, sources) -> None:
    sources.serve(smard=True)
    # Sunday and Monday: the last day of one weekly file and the first of the next
    slots = await _fetch(hass, smard.fetch_prices, start=date(2026, 10, 18), end=date(2026, 10, 19))
    assert slots[0].start == datetime(2026, 10, 18, tzinfo=BERLIN)
    assert slots[-1].end == datetime(2026, 10, 20, tzinfo=BERLIN)
    assert sources.release_calls(SMARD_URL) == 3  # the index and two weeks


async def test_smard_is_not_asked_while_energy_charts_answers(hass, sources) -> None:
    sources.serve(smard=True)
    assert await _fetch(hass, prices.fetch_prices)
    assert sources.release_calls(SMARD_URL) == 0


async def test_both_sources_failing_names_both(hass, sources) -> None:
    sources.serve(prices_status=503)
    with pytest.raises(SourceError, match=r"energy-charts.*503.*smard.*500"):
        await _fetch(hass, prices.fetch_prices)


@pytest.mark.parametrize("body", [{}, {"timestamps": None}, {"timestamps": []}, []])
async def test_unusable_smard_index_is_a_source_error(hass, sources, aioclient_mock, body) -> None:
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{SMARD_URL}4169/DE/index_quarterhour.json", json=body)
    with pytest.raises(SourceError):
        await _fetch(hass, smard.fetch_prices)


async def test_energy_charts_outage_does_not_stop_the_forecast(
    hass_with_recorder, sources, set_up, freezer
) -> None:
    """Issue #26: down at publication time, the anchor still moves to the next day."""
    hass = hass_with_recorder
    entry = await set_up()
    assert entry.runtime_data.coordinator.data.anchor == T10.date()

    sources.serve("energy_charts_price_tomorrow.json", prices_status=503, smard=True)
    await advance(hass, freezer, T10 + timedelta(hours=3, minutes=1))

    data = entry.runtime_data.coordinator.data
    assert not data.stale
    assert data.anchor == date(2026, 10, 23)
    assert data.market[-1].end == datetime(2026, 10, 24, tzinfo=BERLIN)
    assert sources.release_calls(EC_URL) > 0


@pytest.mark.parametrize("zone", ["NL", "DK1", "DK2", "NO2"])
async def test_setup_and_backfill_during_an_outage(sources, set_up, zone) -> None:
    sources.serve(prices_status=503, smard=True)
    entry = await set_up({"backfill_days": 10}, zone=zone)
    coordinator = entry.runtime_data.coordinator
    assert coordinator.data.forecast and not coordinator.data.stale
    assert coordinator.backfill_state == "done"

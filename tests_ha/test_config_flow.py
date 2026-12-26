"""Config flow, options flow and entry setup against a real Home Assistant."""

from __future__ import annotations

import ast
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from homeassistant import config_entries
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import entity_registry as er
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.spot_forecast.const import (
    CONF_AUTO_UPDATE,
    CONF_BACKFILL_DAYS,
    CONF_FALLBACK_PRICE_SENSOR,
    CONF_PEAK_THRESHOLD,
    CONF_SURCHARGE,
    CONF_VAT,
    CONF_ZONE,
    DOMAIN,
)
from custom_components.spot_forecast.core.zones import ZONES

PRICE = "sensor.spot_forecast_de_lu_price"
TOTAL = "sensor.spot_forecast_de_lu_total_price"
CONFIG_FLOW = Path(__file__).parent.parent / "custom_components" / DOMAIN / "config_flow.py"


@pytest.fixture
def recorded_sources(sources, freezer) -> None:
    """Setting an entry up runs the forecast: serve the recorded payloads at their date."""
    freezer.move_to(datetime(2026, 10, 22, 10, tzinfo=ZoneInfo("Europe/Berlin")))


def _entry() -> MockConfigEntry:
    return MockConfigEntry(
        domain=DOMAIN, title="Spot Forecast DE-LU", unique_id="DE-LU", data={CONF_ZONE: "DE-LU"}
    )


def _default(schema, key: str):
    for marker in schema.schema:
        if marker == key:
            return marker.default()
    raise AssertionError(f"{key} not in schema")


def _selector(schema, key: str) -> dict:
    for marker, selector in schema.schema.items():
        if marker == key:
            return selector.config
    raise AssertionError(f"{key} not in schema")


async def test_user_flow_creates_entry(
    hass_with_recorder: HomeAssistant, recorded_sources: None
) -> None:
    hass = hass_with_recorder
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"

    result = await hass.config_entries.flow.async_configure(result["flow_id"], {CONF_ZONE: "DE-LU"})
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Spot Forecast DE-LU"
    assert result["data"] == {CONF_ZONE: "DE-LU"}
    entry = result["result"]
    assert entry.unique_id == "DE-LU"
    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.model.zone == "de_lu"


async def test_second_entry_aborts(hass_with_recorder: HomeAssistant) -> None:
    hass = hass_with_recorder
    _entry().add_to_hass(hass)

    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(result["flow_id"], {CONF_ZONE: "DE-LU"})

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"


async def test_options_flow_saves_threshold_and_backfill(
    hass_with_recorder: HomeAssistant, recorded_sources: None
) -> None:
    hass = hass_with_recorder
    entry = _entry()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    model = entry.runtime_data.model

    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"
    # default comes from the loaded model, EUR/MWh -> ct/kWh
    assert _default(result["data_schema"], CONF_PEAK_THRESHOLD) == round(
        model.peak_threshold / 10, 1
    )
    assert _default(result["data_schema"], CONF_BACKFILL_DAYS) == 60
    assert _default(result["data_schema"], CONF_AUTO_UPDATE) is True
    assert _default(result["data_schema"], CONF_SURCHARGE) == 0.0
    assert _default(result["data_schema"], CONF_VAT) == 19.0
    assert _selector(result["data_schema"], CONF_SURCHARGE)["step"] == "any"  # 4 decimals kept
    vat = _selector(result["data_schema"], CONF_VAT)
    assert (vat["min"], vat["max"], vat["step"], vat["unit_of_measurement"]) == (0, 30, 0.1, "%")

    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {
            CONF_SURCHARGE: 0,
            CONF_VAT: 8.04,
            CONF_PEAK_THRESHOLD: 22.5,
            CONF_BACKFILL_DAYS: 90.0,
            CONF_AUTO_UPDATE: False,
        },
    )
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options == {
        CONF_VAT: 8.0,
        CONF_PEAK_THRESHOLD: 22.5,
        CONF_BACKFILL_DAYS: 90,
        CONF_AUTO_UPDATE: False,
    }
    assert isinstance(entry.options[CONF_BACKFILL_DAYS], int)
    # the update listener reloaded the entry
    assert entry.state is ConfigEntryState.LOADED


async def test_options_flow_saves_the_surcharge(
    hass_with_recorder: HomeAssistant, recorded_sources: None
) -> None:
    hass = hass_with_recorder
    entry = _entry()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {CONF_SURCHARGE: 0.18723, CONF_BACKFILL_DAYS: 60, CONF_AUTO_UPDATE: True},
    )
    await hass.async_block_till_done()

    assert entry.options[CONF_SURCHARGE] == 0.1872  # 0.01 ct
    assert entry.options[CONF_VAT] == 19.0  # not entered: the default
    assert entry.runtime_data.coordinator.surcharge == 0.1872
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _default(result["data_schema"], CONF_SURCHARGE) == 0.1872
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_surcharge_without_a_vat_option_gets_german_vat(
    hass_with_recorder: HomeAssistant, recorded_sources: None
) -> None:
    """An entry from before the VAT option: same surcharge, total now with 19 % on the spot."""
    hass = hass_with_recorder
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Spot Forecast DE-LU",
        unique_id="DE-LU",
        data={CONF_ZONE: "DE-LU"},
        options={CONF_SURCHARGE: 0.187, CONF_BACKFILL_DAYS: 60, CONF_AUTO_UPDATE: True},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    spot = float(hass.states.get(PRICE).state)
    total = hass.states.get(TOTAL)
    assert float(total.state) == round(spot * 1.19 + 0.187, 5)
    assert total.attributes["vat"] == 19.0
    assert hass.states.get(PRICE).attributes["vat"] == 19.0  # the cards read it here
    # EUR/kWh to 0.01 ct, so a 4-decimal surcharge shows in the total
    registry = er.async_get(hass)
    for entity_id in (PRICE, TOTAL, "sensor.spot_forecast_de_lu_forecast_error"):
        options = registry.async_get(entity_id).options["sensor"]
        assert options["suggested_display_precision"] == 4, entity_id

    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _default(result["data_schema"], CONF_SURCHARGE) == 0.187
    assert _default(result["data_schema"], CONF_VAT) == 19.0
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {CONF_SURCHARGE: 0.187, CONF_VAT: 8, CONF_BACKFILL_DAYS: 60, CONF_AUTO_UPDATE: True},
    )
    await hass.async_block_till_done()
    assert float(hass.states.get(TOTAL).state) == round(spot * 1.08 + 0.187, 5)
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_options_flow_threshold_at_the_model_default_follows_the_model(
    hass_with_recorder: HomeAssistant, recorded_sources: None
) -> None:
    """Saving the model's own threshold removes the option, so a newer model's applies."""
    hass = hass_with_recorder
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Spot Forecast DE-LU",
        unique_id="DE-LU",
        data={CONF_ZONE: "DE-LU"},
        options={CONF_PEAK_THRESHOLD: 22.5, CONF_BACKFILL_DAYS: 60, CONF_AUTO_UPDATE: True},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    default = round(entry.runtime_data.model.peak_threshold / 10, 1)
    assert default != 22.5

    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _default(result["data_schema"], CONF_PEAK_THRESHOLD) == 22.5
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {CONF_PEAK_THRESHOLD: default, CONF_BACKFILL_DAYS: 60, CONF_AUTO_UPDATE: True},
    )
    await hass.async_block_till_done()

    assert entry.options == {CONF_BACKFILL_DAYS: 60, CONF_AUTO_UPDATE: True, CONF_VAT: 19.0}
    assert entry.runtime_data.coordinator.peak_threshold == default
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_options_flow_checks_sets_and_clears_the_fallback_sensor(
    hass_with_recorder: HomeAssistant, recorded_sources: None
) -> None:
    hass = hass_with_recorder
    entry = _entry()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    market = entry.runtime_data.coordinator.data.market

    def show(name: str, factor: float) -> None:
        prices = [{"from": m.start, "price": m.price * factor} for m in market]
        hass.states.async_set(f"sensor.{name}", "0.1", {"prices": prices})

    show("with_vat", 0.00119)
    hass.states.async_set("sensor.gone", "0.1")
    base = {CONF_BACKFILL_DAYS: 30, CONF_AUTO_UPDATE: True}

    result = await hass.config_entries.options.async_init(entry.entry_id)
    for sensor, error in (
        ("sensor.gone", "sensor_no_prices"),
        ("sensor.with_vat", "sensor_mismatch"),
    ):
        result = await hass.config_entries.options.async_configure(
            result["flow_id"], {**base, CONF_FALLBACK_PRICE_SENSOR: sensor}
        )
        assert result["type"] is FlowResultType.FORM
        assert result["errors"] == {CONF_FALLBACK_PRICE_SENSOR: error}
        fields = {str(k): k for k in result["data_schema"].schema}  # what was entered stays
        assert fields[CONF_BACKFILL_DAYS].default() == 30
        assert fields[CONF_FALLBACK_PRICE_SENSOR].description == {"suggested_value": sensor}
    assert CONF_FALLBACK_PRICE_SENSOR not in entry.options
    show("bare", 0.001)
    await hass.config_entries.options.async_configure(
        result["flow_id"], {**base, CONF_FALLBACK_PRICE_SENSOR: "sensor.bare"}
    )
    await hass.async_block_till_done()
    assert entry.runtime_data.coordinator.fallback_price_sensor == "sensor.bare"

    # kept as it is while it has no prices: other options can still be saved
    hass.states.async_remove("sensor.bare")
    for sensor in ("sensor.bare", None):
        result = await hass.config_entries.options.async_init(entry.entry_id)
        fields = base if sensor is None else {**base, CONF_FALLBACK_PRICE_SENSOR: sensor}
        result = await hass.config_entries.options.async_configure(result["flow_id"], fields)
        assert result["type"] is FlowResultType.CREATE_ENTRY
        await hass.async_block_till_done()
        assert entry.options.get(CONF_FALLBACK_PRICE_SENSOR) == sensor
    assert await hass.config_entries.async_unload(entry.entry_id)


async def test_options_flow_lists_fallback_sensors_with_a_price_per_kwh_and_a_timed_list(
    hass_with_recorder: HomeAssistant, recorded_sources: None
) -> None:
    hass = hass_with_recorder
    entry = _entry()
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    async def listed() -> list[str] | None:
        result = await hass.config_entries.options.async_init(entry.entry_id)
        hass.config_entries.options.async_abort(result["flow_id"])
        config = result["data_schema"].schema[CONF_FALLBACK_PRICE_SENSOR].config
        assert PRICE in config["exclude_entities"]  # it ends in forecasts
        return config.get("include_entities")

    prices = {"prices": [{"from": "2026-10-22T00:00:00+02:00", "price": 0.1}]}
    euro = {"unit_of_measurement": "EUR/kWh"}
    hass.states.async_set("sensor.now_only", "0.1", euro)
    hass.states.async_set("sensor.numbers", "0.1", {**euro, "today": [0.1, 0.2]})
    hass.states.async_set("sensor.empty", "0.1", {**euro, "prices": []})
    hass.states.async_set("sensor.solar", "5", {"unit_of_measurement": "kWh", **prices})
    assert await listed() is None  # none fits: all sensors
    hass.states.async_set("sensor.supplier", "0.1", {**euro, **prices})
    hass.states.async_set("sensor.dollar", "0.1", {"unit_of_measurement": "$/kWh", **prices})
    assert await listed() == ["sensor.supplier", "sensor.dollar"]
    hass.config_entries.async_update_entry(
        entry, options={CONF_FALLBACK_PRICE_SENSOR: "sensor.unavailable"}
    )
    await hass.async_block_till_done()
    assert await listed() == ["sensor.supplier", "sensor.dollar", "sensor.unavailable"]
    assert await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize("zone", list(ZONES))
async def test_options_flow_offers_the_fallback_sensor_only_without_price_inputs(
    hass_with_recorder: HomeAssistant, zone: str
) -> None:
    hass = hass_with_recorder
    entry = MockConfigEntry(domain=DOMAIN, unique_id=zone, data={CONF_ZONE: zone})
    entry.add_to_hass(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    offered = CONF_FALLBACK_PRICE_SENSOR in result["data_schema"].schema
    assert offered is (zone in ("DE-LU", "NL", "NO2"))


async def test_options_flow_falls_back_without_runtime_data(
    hass_with_recorder: HomeAssistant,
) -> None:
    hass = hass_with_recorder
    entry = _entry()
    entry.add_to_hass(hass)  # not set up: no runtime_data

    result = await hass.config_entries.options.async_init(entry.entry_id)

    assert _default(result["data_schema"], CONF_PEAK_THRESHOLD) == 15.0


async def test_setup_and_unload_entry(
    hass_with_recorder: HomeAssistant, recorded_sources: None
) -> None:
    hass = hass_with_recorder
    entry = _entry()
    entry.add_to_hass(hass)

    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.backfill[:2] == b"\x1f\x8b"  # raw gzip

    assert await hass.config_entries.async_unload(entry.entry_id)
    assert entry.state is ConfigEntryState.NOT_LOADED


def test_options_flow_does_not_set_config_entry_attribute() -> None:
    """OptionsFlow.config_entry is read-only from HA 2024.12 on; keep our own reference."""
    tree = ast.parse(CONFIG_FLOW.read_text())
    options_flows = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(
            (isinstance(b, ast.Attribute) and b.attr == "OptionsFlow")
            or (isinstance(b, ast.Name) and b.id == "OptionsFlow")
            for b in node.bases
        )
    ]
    assert options_flows, "no OptionsFlow subclass in config_flow.py"

    assigned = {
        target.attr
        for cls in options_flows
        for node in ast.walk(cls)
        if isinstance(node, ast.Assign | ast.AnnAssign)
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
    }
    assert "_entry" in assigned
    assert "config_entry" not in assigned

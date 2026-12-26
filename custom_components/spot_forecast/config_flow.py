"""Config flow (choose the zone) and options flow (total price, threshold, backfill, updates,
fallback price sensor)."""

from __future__ import annotations

from typing import Any

from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlow,
)
from homeassistant.const import ATTR_UNIT_OF_MEASUREMENT
from homeassistant.core import callback
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.selector import (
    BooleanSelector,
    EntitySelector,
    EntitySelectorConfig,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
)
import voluptuous as vol

from .const import (
    CONF_AUTO_UPDATE,
    CONF_BACKFILL_DAYS,
    CONF_FALLBACK_PRICE_SENSOR,
    CONF_PEAK_THRESHOLD,
    CONF_SURCHARGE,
    CONF_VAT,
    CONF_ZONE,
    DEFAULT_AUTO_UPDATE,
    DEFAULT_BACKFILL_DAYS,
    DEFAULT_PEAK_THRESHOLD,
    DEFAULT_SURCHARGE,
    DOMAIN,
    MAX_BACKFILL_DAYS,
    MAX_SURCHARGE,
    MAX_VAT,
)
from .core.price_sensor import has_timed_list
from .core.zones import ZONES

_CURRENCIES = "EUR € CHF CZK DKK GBP £ HUF NOK PLN RON SEK kr USD $"
PRICE_UNITS = frozenset(f"{currency}/kWh" for currency in _CURRENCIES.split())


def _zone_options() -> list[SelectOptionDict]:
    """The zones as "DE-LU – Germany and Luxembourg"; the value stays the zone code.

    Not translated: translation keys of selector options must be lower case, the stored
    zone is its code.
    """
    return [
        SelectOptionDict(value=code, label=f"{code} \u2013 {zone.name}")
        for code, zone in ZONES.items()
    ]


class SpotForecastConfigFlow(ConfigFlow, domain=DOMAIN):
    """One entry per bidding zone."""

    VERSION = 1

    async def async_step_user(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Pick the zone."""
        if user_input is not None:
            zone = user_input[CONF_ZONE]
            await self.async_set_unique_id(zone)
            self._abort_if_unique_id_configured()
            return self.async_create_entry(title=f"Spot Forecast {zone}", data={CONF_ZONE: zone})

        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_ZONE, default=next(iter(ZONES))): SelectSelector(
                        SelectSelectorConfig(
                            options=_zone_options(), mode=SelectSelectorMode.DROPDOWN
                        )
                    ),
                }
            ),
        )

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> SpotForecastOptionsFlow:
        """Options flow for an existing entry."""
        return SpotForecastOptionsFlow(config_entry)


class SpotForecastOptionsFlow(OptionsFlow):
    """Surcharge and VAT, peak threshold, backfill window, automatic model updates and the
    fallback price sensor."""

    def __init__(self, entry: ConfigEntry) -> None:
        # Own reference: OptionsFlow.config_entry is read-only from HA 2024.12 on.
        self._entry = entry

    async def async_step_init(self, user_input: dict[str, Any] | None = None) -> ConfigFlowResult:
        """Show and save the options; a new fallback sensor must match the known prices."""
        errors = await self._sensor_errors(user_input or {})
        if user_input is not None and not errors:
            options: dict[str, Any] = {
                CONF_BACKFILL_DAYS: int(user_input[CONF_BACKFILL_DAYS]),
                CONF_AUTO_UPDATE: bool(user_input[CONF_AUTO_UPDATE]),
                CONF_VAT: round(float(user_input[CONF_VAT]), 1),
            }
            surcharge = round(float(user_input[CONF_SURCHARGE]), 4)
            if surcharge:  # 0: no total-price sensor
                options[CONF_SURCHARGE] = surcharge
            threshold = round(float(user_input[CONF_PEAK_THRESHOLD]), 1)
            # the model's own value is not stored: it then follows a newer (downloaded) model
            if threshold != self._model_peak_threshold():
                options[CONF_PEAK_THRESHOLD] = threshold
            if sensor := user_input.get(CONF_FALLBACK_PRICE_SENSOR):
                options[CONF_FALLBACK_PRICE_SENSOR] = sensor
            return self.async_create_entry(data=options)

        options = self._entry.options if user_input is None else user_input
        zone = ZONES.get(self._entry.data.get(CONF_ZONE, ""))
        fallback: dict[vol.Marker, Any] = {}
        if zone is None or not zone.price_inputs:  # those zones also need DE-LU's prices
            # suggested, not a default: a default would come back when the field is cleared
            suggested = {"suggested_value": options.get(CONF_FALLBACK_PRICE_SENSOR)}
            fallback[vol.Optional(CONF_FALLBACK_PRICE_SENSOR, description=suggested)] = (
                self._sensor_selector(options.get(CONF_FALLBACK_PRICE_SENSOR))
            )
        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        CONF_SURCHARGE,
                        default=options.get(CONF_SURCHARGE, DEFAULT_SURCHARGE),
                    ): NumberSelector(
                        NumberSelectorConfig(
                            min=0,
                            max=MAX_SURCHARGE,
                            step="any",  # HA allows 0.001 at the finest; saved to 0.0001
                            unit_of_measurement="EUR/kWh",
                            mode=NumberSelectorMode.BOX,
                        )
                    ),
                    vol.Required(
                        CONF_VAT,
                        default=options.get(CONF_VAT, self._zone_vat()),
                    ): NumberSelector(
                        NumberSelectorConfig(
                            min=0,
                            max=MAX_VAT,
                            step=0.1,
                            unit_of_measurement="%",
                            mode=NumberSelectorMode.BOX,
                        )
                    ),
                    vol.Required(
                        CONF_PEAK_THRESHOLD,
                        default=options.get(CONF_PEAK_THRESHOLD, self._model_peak_threshold()),
                    ): NumberSelector(
                        NumberSelectorConfig(
                            min=0,
                            max=100,
                            step=0.1,
                            unit_of_measurement="ct/kWh",
                            mode=NumberSelectorMode.BOX,
                        )
                    ),
                    vol.Required(
                        CONF_BACKFILL_DAYS,
                        default=options.get(CONF_BACKFILL_DAYS, DEFAULT_BACKFILL_DAYS),
                    ): NumberSelector(
                        NumberSelectorConfig(
                            min=0, max=MAX_BACKFILL_DAYS, step=1, mode=NumberSelectorMode.BOX
                        )
                    ),
                    vol.Required(
                        CONF_AUTO_UPDATE,
                        default=options.get(CONF_AUTO_UPDATE, DEFAULT_AUTO_UPDATE),
                    ): BooleanSelector(),
                    **fallback,
                }
            ),
            errors=errors,
        )

    def _sensor_selector(self, selected: str | None) -> EntitySelector:
        """Offers the sensors with a price per kWh and a list with times, and the ``selected``
        one, which may be unavailable; all sensors when there are none, as the error then says
        what is needed. Never this entry's own, whose prices end in forecasts."""
        own = er.async_entries_for_config_entry(er.async_get(self.hass), self._entry.entry_id)
        exclude = [entity.entity_id for entity in own]
        config = EntitySelectorConfig(domain="sensor", exclude_entities=exclude)
        listed = [
            state.entity_id
            for state in self.hass.states.async_all("sensor")
            if state.attributes.get(ATTR_UNIT_OF_MEASUREMENT) in PRICE_UNITS
            and state.entity_id not in exclude
            and has_timed_list(state.attributes)
        ]
        if listed:
            if selected is not None and selected not in listed:
                listed.append(selected)
            config["include_entities"] = listed
        return EntitySelector(config)

    async def _sensor_errors(self, user_input: dict[str, Any]) -> dict[str, str]:
        """The form error for a newly chosen fallback sensor; none while the entry is not
        loaded, the first run then checks the sensor."""
        sensor = user_input.get(CONF_FALLBACK_PRICE_SENSOR)
        runtime_data = getattr(self._entry, "runtime_data", None)
        if (
            not sensor
            or sensor == self._entry.options.get(CONF_FALLBACK_PRICE_SENSOR)
            or runtime_data is None
        ):
            return {}
        error = await runtime_data.coordinator.async_sensor_error(sensor)
        return {} if error is None else {CONF_FALLBACK_PRICE_SENSOR: error}

    def _zone_vat(self) -> float:
        """The VAT default of the entry's zone (19 % for DE-LU, 21 % for NL)."""
        zone = ZONES.get(self._entry.data.get(CONF_ZONE, ""))
        return zone.default_vat if zone is not None else 0.0

    def _model_peak_threshold(self) -> float:
        """The active model's threshold in ct/kWh; never reads the model file itself."""
        runtime_data = getattr(self._entry, "runtime_data", None)
        if runtime_data is None:
            return DEFAULT_PEAK_THRESHOLD
        return round(runtime_data.model.peak_threshold / 10, 1)  # EUR/MWh -> ct/kWh

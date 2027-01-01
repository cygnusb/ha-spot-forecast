"""Scheduled forecast runs, the quarter-hour clock tick and the data the entities show."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, tzinfo
import logging
import math
from typing import Any

from aiohttp import ClientSession
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_HOMEASSISTANT_STOP
from homeassistant.core import CALLBACK_TYPE, CoreState, Event, HassJob, HomeAssistant, callback
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.event import async_track_point_in_utc_time, async_track_time_change
from homeassistant.helpers.start import async_at_started
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed
from homeassistant.util import dt as dt_util

from . import long_term_statistics
from .backfill import BackfillResult, run_backfill
from .const import (
    CONF_BACKFILL_DAYS,
    CONF_FALLBACK_PRICE_SENSOR,
    CONF_PEAK_THRESHOLD,
    CONF_SURCHARGE,
    CONF_VAT,
    CONF_ZONE,
    DEFAULT_BACKFILL_DAYS,
    DEFAULT_SURCHARGE,
    DOMAIN,
    PRICE_HISTORY_DAYS,
)
from .core.features import HORIZONS, Hourly, InsufficientHistory
from .core.forecast import Slot, run_forecast
from .core.ingest import MarketSlot, fill_gaps, hourly_prices, utc_hour
from .core.ledger import CALIBRATION_DAYS, PRICE, Ledger, Run, statistic_id
from .core.model import ModelFile
from .core.output import prices_attribute
from .core.price_sensor import Reading, find_reading, read_slots, readings
from .core.schedule import (
    POLL_START,
    STALE_AFTER,
    choose_anchor,
    is_expired,
    is_stale,
    next_run,
)
from .core.zones import ZONES, Zone
from .issues import (
    async_check_model_age,
    async_create_stale_issue,
    async_delete_model_issue,
    async_delete_stale_issue,
)
from .sources.http import SourceError
from .sources.open_meteo import check_hydro_history, fetch_forecast, fetch_hydro_history
from .sources.prices import due_gaps, fetch_price_inputs, fetch_prices
from .store import ForecastStore, StoredState

# Seconds a run in flight may take to finish during unload. Below the 10 s Home Assistant
# waits for the unload, so the flush is written before a removed entry's file is deleted.
UNLOAD_WAIT = 8
_LOGGER = logging.getLogger(__name__)

MARKET_KEEP_DAYS = 3  # market slots kept for display and in the Store, before today
# ledger days kept: the calibration window, its anchors' horizons, and a margin. Older days
# keep their written statistics; the backfill reruns only for a wider window than it did.
LEDGER_KEEP_DAYS = CALIBRATION_DAYS + max(HORIZONS) + 8
BACKFILL_RETRY = timedelta(hours=24)  # a failed backfill is tried again at most this often

BACKFILL_OFF = "off"
BACKFILL_PENDING = "pending"
BACKFILL_RUNNING = "running"
BACKFILL_DONE = "done"
BACKFILL_FAILED = "failed"
BACKFILL_STATES = (
    BACKFILL_OFF,
    BACKFILL_PENDING,
    BACKFILL_RUNNING,
    BACKFILL_DONE,
    BACKFILL_FAILED,
)


@dataclass(frozen=True)
class SpotData:
    """What the entities show; prices inside are EUR/MWh except ``entries`` (EUR/kWh)."""

    market: list[MarketSlot]
    forecast: list[Slot]  # the latest run's slots; empty once 36 h old
    p90_off: dict[int, float]
    p10_off: dict[int, float]
    anchor: date
    issued_at: datetime | None
    last_success: datetime | None
    stale: bool  # the last run attempt failed, or the last success is over 7 h old
    model: ModelFile
    model_source: str  # "bundled" or "downloaded"
    entries: list[dict]  # the ``prices`` attribute, from today 00:00 (market local time)
    accuracy: dict


@dataclass(frozen=True)
class _Settled:
    """A ledger after finalize (and retention), with what it yields; built in the executor."""

    ledger: Ledger
    statistics: list[long_term_statistics.Batch]
    p90_off: dict[int, float]
    p10_off: dict[int, float]
    accuracy: dict


@dataclass(frozen=True)
class _Market:
    """The market slots of a run, with what the fallback sensor did; built in the executor."""

    slots: list[MarketSlot]
    sensor_hours: set[datetime]  # UTC hours whose price is the sensor's, now or from before
    added: bool  # the sensor filled a gap now
    reading: Reading | None  # where the sensor has its prices, if its last comparison was good
    problem: str  # why it cannot be used, if it was needed or does not match


class SpotForecastCoordinator(DataUpdateCoordinator[SpotData]):
    """Runs the forecast at the times ``core.schedule.next_run`` names, not on an interval.

    The ledger is never changed in place once published: every change works on a copy in
    the executor, under the run lock, and the copy is swapped in. The Store serialises the
    published ledger in a worker thread, and the loop never walks the whole ledger.
    """

    config_entry: ConfigEntry

    def __init__(
        self,
        hass: HomeAssistant,
        entry: ConfigEntry,
        model: ModelFile,
        backfill: bytes,
        model_source: str,
        tz: tzinfo,
    ) -> None:
        self.zone: Zone = ZONES[entry.data[CONF_ZONE]]
        # the zone's time zone, loaded at setup: a first ZoneInfo(key) reads the tz database
        # from disk, which must not happen on the event loop
        self.tz = tz
        super().__init__(
            hass,
            _LOGGER,
            config_entry=entry,
            name=f"{DOMAIN} {self.zone.code}",
            update_interval=None,
        )
        self.model = model
        self.model_source = model_source  # "bundled" or "downloaded"
        self.backfill = backfill  # raw gzip bytes of the backfill file that fits ``model``
        self.options: dict[str, Any] = dict(entry.options)  # the options this setup applies
        self._store = ForecastStore(hass, entry.entry_id)
        self._ledger = Ledger()
        self._market: list[MarketSlot] = []
        self._last_success: datetime | None = None
        self._last_attempt_failed = False  # the most recent run attempt failed
        self._failures = 0  # failed run attempts in a row: retry backoff
        self._failing_since: datetime | None = None  # this setup's first failure in a row
        self.last_error: str | None = None  # why the last run attempt failed
        self._failure_logged = False  # this setup logged the outage: its retries log at debug
        # the fallback sensor that last matched the official prices, and where it has them
        self._checked_sensor: tuple[str, Reading] | None = None
        self._sensor_logged = ""  # the last message about the fallback sensor, logged once
        self._defer_refresh = hass.state is not CoreState.running
        self._p90_off = dict(model.p90_offsets)
        self._p10_off = dict(model.p10_offsets)
        self._accuracy: dict = {}
        self._unsub_run: CALLBACK_TYPE | None = None
        self._unsub_tick: CALLBACK_TYPE | None = None
        self._unsub_stop: CALLBACK_TYPE | None = None
        self._run_lock = asyncio.Lock()  # runs, refreshes and backfill never interleave
        self._started = False  # between async_start and unload / HA stop
        self._closed = False  # unloaded: nothing is published or saved any more
        self._ran = False  # a run succeeded since this setup
        self._backfill_done_days = 0  # the widest backfill window completed so far
        self._backfill_attempted: datetime | None = None  # start of this setup's last attempt
        self._backfill_running = False
        self.backfill_result: BackfillResult | None = None  # of this setup's last backfill
        self.backfill_error: str | None = None  # why this setup's last backfill failed

    @property
    def peak_threshold(self) -> float:
        """Peak threshold in ct/kWh: the option, else the model's (EUR/MWh) rounded to 0.1."""
        option = self.config_entry.options.get(CONF_PEAK_THRESHOLD)
        return float(option) if option is not None else round(self.model.peak_threshold / 10, 1)

    @property
    def surcharge(self) -> float:
        """Grid fees and taxes in EUR/kWh added for the total price; 0 means none."""
        return float(self.config_entry.options.get(CONF_SURCHARGE, DEFAULT_SURCHARGE))

    @property
    def vat(self) -> float:
        """VAT in percent, charged on the exchange part of the total price; without the
        option the zone's default."""
        return float(self.config_entry.options.get(CONF_VAT, self.zone.default_vat))

    @property
    def fallback_price_sensor(self) -> str | None:
        """The sensor asked for what Energy-Charts and SMARD lack; None without one, and for
        a zone that also needs another zone's prices, which one sensor does not have."""
        if self.zone.price_inputs:
            return None
        return self.config_entry.options.get(CONF_FALLBACK_PRICE_SENSOR) or None

    async def async_apply_options(self, options: Mapping[str, Any]) -> None:
        """Take over options that only change what is shown, without a reload.

        Surcharge, VAT and peak threshold are read from the entry where they are used; the
        30-day accuracy (its peak error) follows the new threshold, and the entities update
        at once. Under the run lock, like every change of the shown data.
        """
        async with self._run_lock:
            self.options = dict(options)
            now = dt_util.utcnow()
            self._p90_off, self._p10_off, self._accuracy = await self.hass.async_add_executor_job(
                self._calibration, self._ledger, now, self.peak_threshold
            )
            self._rebuild(now)

    async def set_model(self, model: ModelFile, source: str, backfill: bytes) -> None:
        """Use ``model`` (with its backfill file) from the next run on.

        Under the run lock, so a run uses one model throughout. The ledger and the written
        statistics stay: forecasts already shown keep the model that made them. The shown
        data, the device's model and the ``model_outdated`` issue follow the new model at once.
        """
        async with self._run_lock:
            self.model, self.model_source, self.backfill = model, source, backfill
            now = dt_util.utcnow()
            entry_id = self.config_entry.entry_id
            async_check_model_age(self.hass, entry_id, model, self._today(now))
            registry = dr.async_get(self.hass)
            # Not async_get_device: deprecated in recent cores, where identifiers are no
            # longer unique across config entries. This entry's own devices are what we mean.
            for device in dr.async_entries_for_config_entry(registry, entry_id):
                if (DOMAIN, entry_id) in device.identifiers:
                    registry.async_update_device(device.id, model=model.version)
            self._rebuild(now)

    @property
    def ledger(self) -> Ledger:
        """The forecast ledger, to read; it is replaced, never changed, by the coordinator."""
        return self._ledger

    @property
    def backfill_done_days(self) -> int:
        """The widest backfill window (days) completed, 0 if none."""
        return self._backfill_done_days

    @property
    def _backfill_days(self) -> int:
        """The backfill window the options ask for; 0 turns the backfill off."""
        return int(self.config_entry.options.get(CONF_BACKFILL_DAYS, DEFAULT_BACKFILL_DAYS))

    @property
    def backfill_state(self) -> str:
        """One of ``BACKFILL_STATES``."""
        days = self._backfill_days
        if days <= 0:
            return BACKFILL_OFF
        if self._backfill_running:
            return BACKFILL_RUNNING
        if self._backfill_done_days >= days:
            return BACKFILL_DONE
        if self.backfill_error is not None:
            return BACKFILL_FAILED
        return BACKFILL_PENDING

    async def _async_setup(self) -> None:
        """Rebuild the last state from the Store before the first run."""
        entry_id = self.config_entry.entry_id
        self.config_entry.async_on_unload(lambda: async_delete_model_issue(self.hass, entry_id))
        self.config_entry.async_on_unload(lambda: async_delete_stale_issue(self.hass, entry_id))
        stored = await self._store.async_load()
        self._ledger = await self._async_reconciled(stored.ledger)
        self._market = list(stored.market)
        self._last_success = stored.last_success
        self._backfill_done_days = stored.backfill_done_days
        self._last_attempt_failed = stored.last_attempt_failed
        self._failures = int(stored.last_attempt_failed)
        self._checked_sensor = stored.checked_sensor
        self._p90_off, self._p10_off, self._accuracy = await self.hass.async_add_executor_job(
            self._calibration, self._ledger, dt_util.utcnow(), self.peak_threshold
        )

    async def _async_reconciled(self, ledger: Ledger) -> Ledger:
        """``ledger`` with the days after the recorder's last price row marked unwritten.

        A day counts as written once its statistics are queued with the recorder; a crash
        before the recorder commits them, or a restored database, loses them while the
        Store keeps the marks. The next ``finalize`` then writes those days again (the
        import replaces rows of the same hour). One read of the recorder, at setup.
        """
        written = [day for day, series in ledger.finalized if series == PRICE]
        if not written:
            return ledger
        try:
            last = await long_term_statistics.async_last_start(
                self.hass, statistic_id(DOMAIN, self.zone.slug, PRICE)
            )
        except Exception as err:  # noqa: BLE001 - the statistics stay as they are
            _LOGGER.warning("Cannot read the last price statistic: %s: %s", type(err).__name__, err)
            return ledger
        last_day = None if last is None else last.astimezone(self.tz).date()
        if last_day is not None and last_day >= max(written):
            return ledger
        _LOGGER.info(
            "The recorder holds price statistics up to %s, the forecast data up to %s: "
            "writing the missing days again",
            last_day,
            max(written),
        )
        ledger = ledger.copy()
        ledger.finalized = {
            f for f in ledger.finalized if last_day is not None and f[0] <= last_day
        }
        return ledger

    async def _async_update_data(self) -> SpotData:
        async with self._run_lock:
            return await self._async_update_locked()

    async def _async_update_locked(self) -> SpotData:
        now = dt_util.utcnow()
        if self._defer_refresh:
            # Publish the Store snapshot without waiting for any external source.
            return self._build(now)
        async_check_model_age(self.hass, self.config_entry.entry_id, self.model, self._today(now))
        ledger = self._ledger.copy()
        try:
            ran = await self._async_run(now, ledger)
        except Exception as err:
            if not self._market and _latest_live_run(ledger) is None:
                if self._started:
                    self.last_error = _reason(err)
                    self._record_attempt(ok=False, now=now)
                raise UpdateFailed(f"no forecast yet and nothing stored: {err}") from err
            # only the first failure in a row is a warning; the retries log at debug level. A
            # restart clears Home Assistant's log, so an outage it interrupts is logged again.
            first = not self._failure_logged
            self._failure_logged = True
            self.last_error = _reason(err)
            if isinstance(err, (SourceError, InsufficientHistory)):
                log = _LOGGER.warning if first else _LOGGER.debug
                log("Forecast run failed, keeping the last forecast: %s", err)
            else:  # a bug: keep the last forecast all the same, the entities stay
                log = _LOGGER.error if first else _LOGGER.debug
                log("Forecast run failed, keeping the last forecast", exc_info=True)
            ran = False
        try:
            # a backfill between its steps needs the old days it recorded: it prunes at its end
            settled = await self.hass.async_add_executor_job(
                self._settle, ledger, now, self.peak_threshold, not self._backfill_running
            )
        except Exception as err:  # a bug: keep the published ledger and what is shown
            _LOGGER.exception("Updating the forecast ledger failed, keeping the last data")
            self.last_error = _reason(err)
            self._record_attempt(ok=False, now=now)
            return self._build(now)
        if ran:
            self._last_success = now
            self._ran = True
        self._record_attempt(ok=ran, now=now)
        self._adopt(settled)
        return self._build(now)

    @callback
    def _record_attempt(self, ok: bool, now: datetime) -> None:
        """Note how a run attempt ended: failures in a row back off the retry, and raise a
        repairs issue once no run has succeeded for longer than ``STALE_AFTER``."""
        if ok and self._failures:
            _LOGGER.info("Forecast run succeeded after %d failed attempts", self._failures)
        self._failures = 0 if ok else self._failures + 1
        self._last_attempt_failed = not ok
        entry_id = self.config_entry.entry_id
        if ok:
            self._failure_logged = False
            self._failing_since = self.last_error = None
            async_delete_stale_issue(self.hass, entry_id)
            return
        self._failing_since = self._failing_since or now
        since = self._last_success or self._failing_since
        if now - since > STALE_AFTER and not self._closed:
            async_create_stale_issue(
                self.hass, entry_id, self.zone.code, since, self.last_error or "unknown"
            )

    def _settle(
        self, ledger: Ledger, now: datetime, peak_threshold: float, prune: bool
    ) -> _Settled:
        """Finalize ``ledger``, prune it if asked, and calibrate (blocking; changes ``ledger``)."""
        rows = ledger.finalize(
            self.zone.tz,
            today=self._today(now),
            domain=DOMAIN,
            zone_id=self.zone.slug,
            default_p90=self.model.p90_offsets,
            default_p10=self.model.p10_offsets,
        )
        if prune:
            ledger.prune(LEDGER_KEEP_DAYS, tz=self.zone.tz)
        p90, p10, accuracy = self._calibration(ledger, now, peak_threshold)
        return _Settled(ledger, long_term_statistics.batches(rows), p90, p10, accuracy)

    def _calibration(
        self, ledger: Ledger, now: datetime, peak_threshold: float
    ) -> tuple[dict[int, float], dict[int, float], dict]:
        """Offsets for the latest live run's anchor and the 30-day accuracy (blocking)."""
        run = _latest_live_run(ledger)
        anchor = run.anchor if run is not None else self._today(now)
        p90, p10 = ledger.offsets(anchor, self.model.p90_offsets, self.model.p10_offsets)
        return p90, p10, ledger.accuracy(now, peak_threshold * 10, tz=self.zone.tz)

    @callback
    def _adopt(self, settled: _Settled) -> None:
        """Publish a settled ledger: queue its statistics and save it.

        Called right after the executor job, with no ``await`` in between: a task cancelled
        while the job ran drops the copy, so no day counts as written that was not. After
        unload it drops it too: the unload's flush stays the last write, so a removed entry's
        file is not recreated by a refresh that outlived it.
        """
        if self._closed:
            return
        self._ledger = settled.ledger
        self._p90_off, self._p10_off = settled.p90_off, settled.p10_off
        self._accuracy = settled.accuracy
        long_term_statistics.async_write(self.hass, settled.statistics)
        self._store.async_save(
            StoredState(
                self._ledger,
                tuple(self._market),
                self._last_success,
                self._backfill_done_days,
                self._last_attempt_failed,
                self._checked_sensor,
            )
        )

    async def async_add_history(
        self, runs: Sequence[Run], actual: Hourly | None = None
    ) -> tuple[int, set[date]]:
        """Add backfilled runs and past prices (EUR/MWh) and write the statistics they complete.

        Holds the run lock, so it never interleaves with a run; the work happens in the
        executor on a copy of the ledger (see ``_adopt``). Nothing is pruned: the backfill
        does that once at its end (``async_finish_backfill``). Returns how many of ``runs``
        were stored new or in place of a different run (a re-import of the same run does
        not count), and the target days that got forecast statistics.
        """
        async with self._run_lock:
            now = dt_util.utcnow()
            ledger = self._ledger.copy()
            threshold = self.peak_threshold

            def add() -> tuple[int, set[date], _Settled]:
                before = set(ledger.finalized)
                if actual is not None:
                    ledger.record_actual(actual)
                stored = 0
                for run in runs:
                    old = ledger.runs.get(run.anchor)
                    ledger.add_run(run)
                    stored += ledger.runs.get(run.anchor) is run and (
                        old is None or _comparable(old) != _comparable(run)
                    )
                settled = self._settle(ledger, now, threshold, prune=False)
                written = {day for day, series in ledger.finalized - before if series != PRICE}
                return stored, written, settled

            stored, written, settled = await self.hass.async_add_executor_job(add)
            self._adopt(settled)
            self._rebuild(now)
            return stored, written

    async def async_finish_backfill(self, days: int) -> None:
        """Record that the backfill of a ``days`` window completed and prune the ledger.

        It reruns only for a wider window, whatever runs the pruning dropped.
        """
        async with self._run_lock:
            now = dt_util.utcnow()
            settled = await self.hass.async_add_executor_job(
                self._settle, self._ledger.copy(), now, self.peak_threshold, True
            )
            self._backfill_done_days = max(self._backfill_done_days, days)
            self._adopt(settled)
            self._rebuild(now)

    @callback
    def _rebuild(self, now: datetime) -> None:
        """Show the current ledger outside a refresh (after the backfill changed it)."""
        if self.data is not None:
            self.data = self._build(now)
            self.async_update_listeners()

    async def _async_run(self, now: datetime, ledger: Ledger) -> bool:
        """Fetch prices and weather, forecast and record the run in ``ledger``.

        Raises on missing data; fresh prices are kept in ``ledger`` even when the prices of
        a price input (DE-LU for DK1 and DK2), the weather or the forecast fail afterwards.
        A zone with ``hydro_extra`` (NO2) also fetches the hydro history, and a hole in it
        is a ``SourceError``, never a forecast from lowered sums.
        An unexpected error in the forecast itself is logged and returns False. True when a
        run was recorded.
        """
        today = self._today(now)
        session = async_get_clientsession(self.hass)
        run_blocking = self.hass.async_add_executor_job
        market, sensor_hours = await self._async_market(session, now, ledger)
        prices, self._market, anchor = await run_blocking(
            self._take_prices, ledger, market, now, sensor_hours
        )
        extra_prices = await fetch_price_inputs(
            session,
            self.zone,
            today - timedelta(days=PRICE_HISTORY_DAYS),
            today + timedelta(days=1),
            run_blocking=run_blocking,
        )
        weather = await fetch_forecast(session, self.zone, run_blocking=run_blocking)
        hydro = None
        if self.zone.hydro_extra:
            hydro = await fetch_hydro_history(session, self.zone, run_blocking=run_blocking)
            await run_blocking(check_hydro_history, hydro, anchor, self.zone)
        try:
            slots = await run_blocking(
                run_forecast,
                self.model,
                anchor,
                prices,
                dict.fromkeys(HORIZONS, weather),
                self.zone,
                None,
                extra_prices,
                hydro,
            )
        except InsufficientHistory:
            raise
        except Exception as err:  # noqa: BLE001 - a bug in core: keep the last forecast, show the prices
            self.last_error = _reason(err)
            log = _LOGGER.error if not self._failure_logged else _LOGGER.debug
            self._failure_logged = True
            log("Forecast for %s failed, keeping the last forecast", anchor, exc_info=True)
            return False
        ledger.add_run(Run(anchor, now, self.model.version, tuple(slots), False))
        return True

    async def _async_market(
        self, session: ClientSession, now: datetime, ledger: Ledger
    ) -> tuple[list[MarketSlot], set[datetime]]:
        """The market slots, and the UTC hours whose prices are the fallback sensor's.

        Every run compares the sensor with the official prices, as long as there are any for
        its days; the sensor steps in when neither source answers, or for prices of today and
        tomorrow that are due and missing, if its last comparison was good. ``SourceError``
        when neither source answers and the sensor cannot be used either.
        """
        today = self._today(now)
        sensor = self.fallback_price_sensor
        official: list[MarketSlot] | None = None
        error: SourceError | None = None
        try:
            official = await fetch_prices(
                session,
                self.zone.code,
                today - timedelta(days=PRICE_HISTORY_DAYS),
                today + timedelta(days=1),
                run_blocking=self.hass.async_add_executor_job,
            )
        except SourceError as err:
            if sensor is None:
                raise
            error = err
        if sensor is None and official is not None and not ledger.from_sensor:
            return official, set()
        state = None if sensor is None else self.hass.states.get(sensor)
        market = await self.hass.async_add_executor_job(
            self._with_sensor, ledger, official, None if state is None else state.attributes, now
        )
        reading = market.reading
        self._checked_sensor = None if sensor is None or reading is None else (sensor, reading)
        if error is not None and market.problem:
            raise SourceError(f"{error}; {sensor}: {market.problem}") from error
        if market.problem:
            self._log_sensor("Cannot use the fallback price sensor %s: %s", sensor, market.problem)
        elif error:
            self._log_sensor("Using the prices of %s: %s", sensor, error)
        elif market.added:
            self._log_sensor("Prices are missing, using those of %s", sensor)
        else:
            self._sensor_logged = ""
        return market.slots, market.sensor_hours

    def _with_sensor(
        self,
        ledger: Ledger,
        official: list[MarketSlot] | None,
        attributes: Mapping[str, Any] | None,
        now: datetime,
    ) -> _Market:
        """``official`` (None: no answer) with its gaps filled (blocking).

        First by the official prices held from before, then by those taken from the sensor in
        earlier runs, last by the sensor's now, which are compared with official ones only. A
        sensor without prices, or with too few to compare, keeps the result it had.
        """
        sensor = self.fallback_price_sensor
        today = self._today(now)
        tomorrow = today + timedelta(days=1)
        held = self._held(ledger, now)
        known = fill_gaps(official or [], _official(held, ledger))
        market = fill_gaps(known, held)
        if official is None:  # whatever the sensor has of today and, once published, tomorrow
            published = now.astimezone(self.tz).time() >= POLL_START
            end = tomorrow + timedelta(days=1) if published else tomorrow
            missing = [(self._midnight(today), self._midnight(end))]
        else:
            missing = due_gaps(market, self.zone.code, today, tomorrow, now)
        reading: Reading | None = None
        if self._checked_sensor is not None and self._checked_sensor[0] == sensor:
            reading = self._checked_sensor[1]
        extra: list[MarketSlot] = []
        problem = ""
        if sensor is not None:
            try:
                reading = find_reading(attributes or {}, known, reading)
            except ValueError as err:
                reading, problem = None, str(err)
            if missing and not problem:
                slots = [] if reading is None else read_slots(attributes or {}, reading)
                if attributes is None:
                    problem = "not found"
                elif not slots and (reading is not None or not readings(attributes)):
                    problem = "it has no readable prices"
                elif reading is None:
                    problem = "it has not passed a comparison with known prices"
                else:
                    extra = [s for s in slots if missing[0][0] <= s.start < missing[-1][1]]
        filled = fill_gaps(market, extra)
        if sensor is not None and not problem:
            start, end = self._midnight(today), self._midnight(tomorrow)
            if not any(start <= s.start < end for s in filled):
                problem = "it has no prices for today"
        hours = {utc_hour(s.start) for s in set(filled).difference(known)}
        return _Market(filled, hours, len(filled) > len(market), reading, problem)

    def _held(self, ledger: Ledger, now: datetime) -> list[MarketSlot]:
        """The prices known from earlier runs (blocking): the slots kept, before them hours."""
        first = self._midnight(self._today(now) - timedelta(days=PRICE_HISTORY_DAYS))
        hour = timedelta(hours=1)
        hours = [MarketSlot(t, t + hour, p) for t, p in ledger.actual.items() if t >= first]
        return fill_gaps(self._market, hours)

    async def async_sensor_error(self, entity_id: str) -> str | None:
        """Why ``entity_id`` cannot be the fallback price sensor, as an error key of the options
        form; None if it matches the known prices, or too few are known for its days."""
        state = self.hass.states.get(entity_id)
        attributes = {} if state is None else state.attributes
        ledger = self._ledger

        def check() -> str | None:
            if not readings(attributes):
                return "sensor_no_prices"
            try:
                find_reading(attributes, _official(self._held(ledger, dt_util.utcnow()), ledger))
            except ValueError:
                return "sensor_mismatch"
            return None

        return await self.hass.async_add_executor_job(check)

    def _log_sensor(self, message: str, *args: object) -> None:
        """Log what the fallback sensor did as a warning, at debug level while it repeats."""
        level = logging.DEBUG if message == self._sensor_logged else logging.WARNING
        self._sensor_logged = message
        _LOGGER.log(level, message, *args)

    def _take_prices(
        self,
        ledger: Ledger,
        market: list[MarketSlot],
        now: datetime,
        sensor_hours: set[datetime],
    ) -> tuple[Hourly, list[MarketSlot], date]:
        """Record the hourly prices in ``ledger`` (blocking); ``sensor_hours`` are not official.

        Returns them, the market slots kept for display and the anchor they allow.
        """
        prices = hourly_prices(market)
        ledger.record_actual(prices, sensor_hours)
        keep_from = self._midnight(self._today(now) - timedelta(days=MARKET_KEEP_DAYS))
        kept = [m for m in market if m.start >= keep_from]
        return prices, kept, choose_anchor(now, market, self.tz)

    def _build(self, now: datetime) -> SpotData:
        """``SpotData`` for ``now`` from what is held in memory; no network."""
        run = self._latest_run()
        expired = is_expired(self._last_success, now)
        forecast = [] if expired or run is None else list(run.slots)
        if run is None:
            anchor, issued_at = choose_anchor(now, self._market, self.tz), None
        else:
            anchor, issued_at = run.anchor, run.issued_at
        return SpotData(
            market=self._market,
            forecast=forecast,
            p90_off=self._p90_off,
            p10_off=self._p10_off,
            anchor=anchor,
            issued_at=issued_at,
            last_success=self._last_success,
            stale=is_stale(self._last_success, now, self._last_attempt_failed),
            model=self.model,
            model_source=self.model_source,
            entries=prices_attribute(
                self._market,
                forecast,
                self._p90_off,
                self._p10_off,
                self.tz,
                self._midnight(self._today(now)),
            ),
            accuracy=self._accuracy,
        )

    def _latest_run(self) -> Run | None:
        return _latest_live_run(self._ledger)

    def _today(self, now: datetime) -> date:
        return now.astimezone(self.tz).date()

    def _midnight(self, day: date) -> datetime:
        return datetime.combine(day, time(), self.tz).astimezone(dt_util.UTC)

    # --- scheduling ---------------------------------------------------------

    @callback
    def async_start(self) -> None:
        """Start the run schedule and the quarter-hour tick; both stop on unload and HA stop."""
        self._started = True
        self._unsub_tick = async_track_time_change(
            self.hass, self._async_tick, minute=(0, 15, 30, 45), second=0
        )
        self._unsub_stop = self.hass.bus.async_listen_once(
            EVENT_HOMEASSISTANT_STOP, self._async_on_hass_stop
        )
        self.config_entry.async_on_unload(self._async_on_unload)
        if self._defer_refresh:
            self.config_entry.async_on_unload(async_at_started(self.hass, self._async_on_started))
            return
        self._schedule_next_run(dt_util.utcnow())
        self._maybe_start_backfill()

    @callback
    def _maybe_start_backfill(self) -> None:
        """Start the backfill in the background right after a successful run.

        Only while the option's window is wider than the one done; a failed attempt is
        tried again after a later successful run, at most once per ``BACKFILL_RETRY``.
        """
        days = self._backfill_days
        now = dt_util.utcnow()
        if (
            self._backfill_running
            or not self._started
            or not self._ran
            or self._last_attempt_failed
            or days <= self._backfill_done_days
            or (
                self._backfill_attempted is not None
                and now - self._backfill_attempted < BACKFILL_RETRY
            )
        ):
            return
        self._backfill_attempted = now
        self._backfill_running = True  # at once: a second call must not start another
        self.config_entry.async_create_background_task(
            self.hass, self._async_backfill(days), f"{self.name} backfill"
        )

    async def _async_backfill(self, days: int) -> None:
        self.async_update_listeners()
        try:
            self.backfill_result = await run_backfill(self.hass, self, days)
            self.backfill_error = self.backfill_result.error
        except Exception as err:  # a bug: report it on the sensor, retry like a source error
            _LOGGER.exception("Backfill failed")
            self.backfill_result = None
            self.backfill_error = f"{type(err).__name__}: {err}"
        finally:
            self._backfill_running = False
        self.async_update_listeners()

    def _schedule_next_run(self, now: datetime) -> None:
        if not self._started:  # a run that was still going during unload
            return
        if self._unsub_run is not None:
            self._unsub_run()
        run = self._latest_run()
        anchor_is_tomorrow = run is not None and run.anchor > self._today(now)
        when = next_run(now, anchor_is_tomorrow, self.tz, failures=self._failures)
        self._unsub_run = async_track_point_in_utc_time(
            self.hass,
            HassJob(self._on_run_due, f"{self.name} run", cancel_on_shutdown=True),
            when,
        )

    @callback
    def _async_on_started(self, _hass: HomeAssistant) -> None:
        """Fetch fresh data once other integrations have loaded their sensors."""
        self._defer_refresh = False
        self._on_run_due(dt_util.utcnow())

    @callback
    def _on_run_due(self, _now: datetime) -> None:
        self._unsub_run = None
        # a background task: unload cancels it rather than waiting for a slow API
        self.config_entry.async_create_background_task(
            self.hass, self._async_scheduled_run(), f"{self.name} scheduled run"
        )

    async def _async_scheduled_run(self) -> None:
        await self.async_refresh()
        self._schedule_next_run(dt_util.utcnow())
        self._maybe_start_backfill()

    @callback
    def _async_tick(self, _now: datetime) -> None:
        """Re-derive the shown data for the new quarter hour from what is held; no fetch."""
        if self.data is None:
            return
        self.data = self._build(dt_util.utcnow())
        self.async_update_listeners()

    @callback
    def _cancel_timers(self) -> None:
        self._started = False
        for unsub in (self._unsub_run, self._unsub_tick):
            if unsub is not None:
                unsub()
        self._unsub_run = self._unsub_tick = None

    @callback
    def _async_on_hass_stop(self, _event: Event) -> None:
        self._unsub_stop = None
        self._cancel_timers()

    async def _async_on_unload(self) -> None:
        self._cancel_timers()
        if self._unsub_stop is not None:
            self._unsub_stop()
            self._unsub_stop = None
        # Let a run still in flight finish its save first, so the flush is the last write
        # (and a removed entry's file is not recreated). Bounded: unload must not hang on
        # a slow API; the scheduled run is cancelled meanwhile, and whatever ends later
        # saves nothing (see ``_adopt``).
        try:
            async with asyncio.timeout(UNLOAD_WAIT), self._run_lock:
                pass
        except TimeoutError:
            pass
        self._closed = True
        async_delete_stale_issue(self.hass, self.config_entry.entry_id)
        await self._store.async_flush()


def _official(slots: list[MarketSlot], ledger: Ledger) -> list[MarketSlot]:
    """``slots`` without the hours that came from the fallback sensor."""
    return [s for s in slots if utc_hour(s.start) not in ledger.from_sensor]


def _reason(err: Exception) -> str:
    """``err`` for the user: the message of an expected error, else with its type."""
    if isinstance(err, (SourceError, InsufficientHistory)):
        return str(err)
    return f"{type(err).__name__}: {err}"


def _comparable(run: Run) -> tuple:
    """``run`` as a value ``==`` can compare: invalid slots hold NaN, which equals nothing."""

    def value(x: float) -> float | None:
        return None if math.isnan(x) else x

    slots = sorted(
        (s.time, s.h, s.valid, value(s.median), value(s.p90_raw), value(s.p10_raw))
        for s in run.slots
    )
    return run.issued_at, run.model_version, run.backfill, slots


def _latest_live_run(ledger: Ledger) -> Run | None:
    """The live run with the latest anchor (backfilled runs are history, not shown)."""
    live = [r for r in ledger.runs.values() if not r.backfill]
    return max(live, key=lambda r: r.anchor, default=None)

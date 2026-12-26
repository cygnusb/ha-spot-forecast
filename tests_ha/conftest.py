"""Fixtures for the tests that run against a real Home Assistant.

Separate from `tests/`, which is pure Python and runs without Home Assistant. Never
collect both suites in one pytest run.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, date, datetime, time, timedelta
import json
import logging
from pathlib import Path
import re
import sys
from typing import Any
from zoneinfo import ZoneInfo

from freezegun.api import FrozenDateTimeFactory
from homeassistant.components.recorder import get_instance
from homeassistant.components.recorder.statistics import statistics_during_period
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
import pytest
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
)
from pytest_homeassistant_custom_component.components.recorder.common import (
    async_wait_recording_done,
)
from pytest_homeassistant_custom_component.test_util.aiohttp import (
    AiohttpClientMocker,
    AiohttpClientMockResponse,
)

# The tests import `custom_components.spot_forecast` the way Home Assistant loads it,
# so the repo root has to be on sys.path; pytest only adds the test directory.
sys.path.insert(0, str(Path(__file__).parent.parent))

from custom_components.spot_forecast.const import (
    CONF_AUTO_UPDATE,
    CONF_BACKFILL_DAYS,
    CONF_ZONE,
    DOMAIN,
    MANIFEST_URL,
)
from custom_components.spot_forecast.core.zones import (
    BE,
    CH,
    DE_LU,
    DK1,
    DK2,
    N_VARS,
    NL,
    NO2,
    POINTS,
    S_VARS,
    SMARD_IDS,
)
from custom_components.spot_forecast.sources import http

pytest_plugins = "pytest_homeassistant_custom_component"

FIXTURES = Path(__file__).parent / "fixtures"
# A copy of the model and backfill file the tests were written against. The integration's
# own `models/` is replaced by every model refresh and by the release workflow; the dates
# the tests freeze to and the backfill days they expect belong to this pair.
MODEL_FIXTURES = FIXTURES / "model"


def pytest_configure(config: pytest.Config) -> None:
    """Silence the SQL echo the plugin turns on.

    It sets `sqlalchemy.engine` to INFO at import; the recorder thread then logs its
    last statements after pytest's capture of a test has ended, straight onto the
    terminal between the progress dots.
    """
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


@pytest.fixture(autouse=True)
def _bundled_model_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load the "bundled" model from `fixtures/model`, not from the integration's `models/`."""
    from custom_components.spot_forecast import model_loader

    monkeypatch.setattr(model_loader, "MODELS_DIR", MODEL_FIXTURES)


@pytest.fixture
def recorded() -> Callable[[str], Any]:
    """Loader of a recorded API payload from `tests_ha/fixtures` (see its README)."""
    return lambda name: json.loads((FIXTURES / name).read_text())


@pytest.fixture
def hass_with_recorder(recorder_mock, enable_custom_integrations, hass) -> HomeAssistant:
    """A Home Assistant with the recorder that can load this custom integration.

    The parameter order is load-bearing: `recorder_mock` refuses to run once `hass`
    exists, so it must be requested before anything that pulls `hass` in.
    """
    return hass


EC_URL = "https://api.energy-charts.info/price"
SMARD_URL = "https://www.smard.de/app/chart_data/"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
MODELS_BASE = MANIFEST_URL.rsplit("/", 1)[0] + "/"  # the ``models`` release's download URL
BERLIN = ZoneInfo("Europe/Berlin")
RECORDED_DAYS = 4  # 2026-10-19 … 2026-10-22, the part both price fixtures share
# 80 days of tiled history before 2026-10-19 (from 2026-07-31, all CEST): the 40 days a
# run fetches, and the 30 days of history the backfill's first recomputed anchors need
HISTORY_BLOCKS = 20


def _with_history(doc: dict) -> dict:
    """The recorded document with ``HISTORY_BLOCKS`` copies of its first four days before it.

    The integration fetches 40 days of prices (``run_forecast`` needs 30), the backfill
    more; the recording holds four. The copies are shifted back in whole 4-day blocks, all
    within CEST, so the quarter-hour grid stays intact. The fixture files themselves stay unchanged.
    """
    n = RECORDED_DAYS * 96
    stamps, prices = [], []
    for block in range(HISTORY_BLOCKS, 0, -1):
        stamps += [u - block * RECORDED_DAYS * 86400 for u in doc["unix_seconds"][:n]]
        prices += doc["price"][:n]
    return {"unix_seconds": stamps + doc["unix_seconds"], "price": prices + doc["price"]}


def _extended(doc: dict, through: date) -> dict:
    """The document with quarter hours appended up to the end of local day ``through``.

    Each appended price repeats the one two days (UTC) before it, so the days after the
    recording, a fall-back day with its 100 quarter hours included, look like recorded ones.
    """
    stamps, prices = list(doc["unix_seconds"]), list(doc["price"])
    end = datetime.combine(through + timedelta(days=1), time(), BERLIN).timestamp()
    by_stamp = dict(zip(stamps, prices, strict=True))
    while stamps[-1] + 900 < end:
        stamps.append(stamps[-1] + 900)
        prices.append(by_stamp[stamps[-1] - 2 * 86400])
        by_stamp[stamps[-1]] = prices[-1]
    return {"unix_seconds": stamps, "price": prices}


# NL's recordings (see fixtures/README.md), per point set in the order of ``NL.point_sets()``
NL_PRICES = "energy_charts_price_nl.json"
NL_WEATHER = (
    ("open_meteo_nl_nb.json", "open_meteo_prev_nl_nb.json"),
    ("open_meteo_nl_nl.json", "open_meteo_prev_nl_nl.json"),
    ("open_meteo_nl_de.json", "open_meteo_prev_nl_de.json"),
)


# DK1's and DK2's recordings (see fixtures/README.md): prices, and the point sets that are not
# DE-LU's (by variable set); their point sets of DE-LU points come from the DE-LU recordings
DK_PRICES = {"DK1": "energy_charts_price_dk1.json", "DK2": "energy_charts_price_dk2.json"}
_DK_TAGS = {S_VARS: "s", N_VARS: "n"}
_DE_LU_RECORDINGS = (
    (DE_LU.own, "open_meteo_de.json", "open_meteo_prev_de.json"),
    (DE_LU.nb, "open_meteo_nb.json", "open_meteo_prev_nb.json"),
)


# NO2's recordings (see fixtures/README.md): prices, its point set of N_VARS points (its other
# two hold DE-LU points only) and the hydro history, live (``past_days``) and as a date range
NO2_PRICES = "energy_charts_price_no2.json"
BE_CH_PRICES = {"BE": "energy_charts_price_be.json", "CH": "energy_charts_price_ch.json"}
NO2_HYDRO = "open_meteo_hydro_no2.json"
NO2_HYDRO_RANGE = "open_meteo_prev_hydro_no2.json"
NO2_HYDRO_LATITUDES = ",".join(str(POINTS[p][0][0]) for p in NO2.hydro_points)


def dk_weather(recorded: Callable[[str], Any], zone, previous: bool) -> list[tuple[str, Any]]:
    """Per point set of ``zone`` (all but DE-LU and NL): its latitudes and the recorded response.

    A point set of DE-LU points is DE-LU's recording, its location documents reordered to
    the set's point order (Open-Meteo answers in request order); the others are the zone's
    own.
    """
    by_point: dict[str, Any] = {}
    for points, forecast, prev in _DE_LU_RECORDINGS:
        docs = recorded(prev if previous else forecast)
        by_point |= dict(zip(points, docs, strict=True))
    out = []
    for points, variables in zone.point_sets():
        latitudes = ",".join(str(lat) for lat, _ in points.values())
        if variables in _DK_TAGS:
            kind = "open_meteo_prev" if previous else "open_meteo"
            body = recorded(f"{kind}_{zone.slug}_{_DK_TAGS[variables]}.json")
        else:
            body = [by_point[p] for p in points]
        out.append((latitudes, body))
    return out


class Sources:
    """Serves the recorded payloads, or errors, for Energy-Charts and Open-Meteo.

    Open-Meteo previous runs answer every request with the whole recording (target hours
    2026-10-01 … 2026-10-22 GMT; NO2's hydro history: its own spans, see ``serve``), whatever
    ``start_date``/``end_date`` asks for.

    The ``models`` release serves ``release`` (URL -> body), read at request time; every
    other file of it, the manifest included while ``release`` is empty, is HTTP 404.
    """

    def __init__(self, mock: AiohttpClientMocker, recorded: Callable[[str], Any]) -> None:
        self._mock = mock
        self._recorded = recorded
        self.release: dict[str, bytes] = {}

    def release_calls(self, url: str = MODELS_BASE) -> int:
        """How many requests went to ``url`` (by default: anywhere in the release)."""
        return sum(str(u).startswith(url) for _, u, _, _ in self._mock.mock_calls)

    def serve(
        self,
        prices: str = "energy_charts_price.json",
        *,
        nl_prices: str = NL_PRICES,
        dk_prices: dict[str, str] | None = None,
        no2_prices: str = NO2_PRICES,
        be_ch_prices: dict[str, str] | None = None,
        hydro: Any = None,
        hydro_range: Any = None,
        zone_prices_status: dict[str, int] | None = None,
        prices_until: dict[str, datetime] | None = None,
        prices_without: tuple[datetime, datetime] | None = None,
        prices_status: int = 200,
        weather_status: int = 200,
        previous_runs_status: int = 200,
        price_overrides: dict[datetime, float] | None = None,
        through: date | None = None,
        smard: bool = False,
    ) -> None:
        """Replace all registered responses (and the call log).

        ``prices`` are DE-LU's, ``nl_prices`` NL's, ``dk_prices`` DK1's and DK2's,
        ``no2_prices`` NO2's, ``be_ch_prices`` BE's and CH's (by the request's ``bzn``); the
        weather of every zone but DE-LU is served for its own point sets. NO2's live hydro
        history request (``past_days``) gets ``hydro`` if given, else its recording; its
        backfill requests (date ranges) get ``hydro_range`` if given, else the range
        recording, whole.
        ``zone_prices_status`` answers a zone's price requests with that HTTP status, and
        ``prices_until`` serves a zone's prices only before that instant, and
        ``prices_without`` leaves that span out for every zone (Energy-Charts only, both).
        ``price_overrides`` sets the price (EUR/MWh) of the quarter hours starting at the
        given instants. ``through`` extends the prices past the recording to the end of that
        local day (see ``_extended``). Prices are cut to the requested ``start``/``end``
        market days. With ``smard`` the fallback source serves the same prices as weekly
        files, whatever Energy-Charts answers; without it SMARD answers HTTP 500.
        """
        self._mock.clear_requests()
        docs = {}
        if prices_status == 200 or smard:
            served = (
                ("DE-LU", prices),
                ("NL", nl_prices),
                *(dk_prices or DK_PRICES).items(),
                ("NO2", no2_prices),
                *(be_ch_prices or BE_CH_PRICES).items(),
            )
            for zone, name in served:
                doc = docs[zone] = _with_history(self._recorded(name))
                if through is not None:
                    docs[zone] = doc = _extended(doc, through)
                for at, price in (price_overrides or {}).items():
                    doc["price"][doc["unix_seconds"].index(int(at.timestamp()))] = price
        if smard:
            self._serve_smard(docs)
        else:
            self._mock.get(re.compile("^" + re.escape(SMARD_URL)), status=500)
        if prices_status != 200:
            self._mock.get(EC_URL, status=prices_status)
        else:
            gap = [t.timestamp() for t in prices_without or (T10, T10)]

            async def respond(method, url, data):
                zone = url.query["bzn"]
                status = (zone_prices_status or {}).get(zone, 200)
                if status != 200:
                    return AiohttpClientMockResponse(method, url, status=status)
                doc = docs[zone]
                first, last = (date.fromisoformat(url.query[k]) for k in ("start", "end"))
                lo = datetime.combine(first, time(), BERLIN).timestamp()
                hi = datetime.combine(last + timedelta(days=1), time(), BERLIN).timestamp()
                if zone in (prices_until or {}):
                    hi = min(hi, prices_until[zone].timestamp())
                pairs = [
                    (u, p)
                    for u, p in zip(doc["unix_seconds"], doc["price"], strict=True)
                    if lo <= u < hi and not gap[0] <= u < gap[1]
                ]
                body = {"unix_seconds": [u for u, _ in pairs], "price": [p for _, p in pairs]}
                return AiohttpClientMockResponse(method, url, json=body)

            self._mock.get(EC_URL, side_effect=respond)
        if weather_status != 200:
            self._mock.get(FORECAST_URL, status=weather_status)
        else:
            for points, name in (
                (DE_LU.points, "open_meteo_de.json"),
                (DE_LU.neighbor_points, "open_meteo_nb.json"),
            ):
                latitudes = ",".join(str(lat) for lat, _ in points.values())
                self._mock.get(
                    FORECAST_URL, params={"latitude": latitudes}, json=self._recorded(name)
                )
            for (points, _), (name, _) in zip(NL.point_sets(), NL_WEATHER, strict=True):
                latitudes = ",".join(str(lat) for lat, _ in points.values())
                self._mock.get(
                    FORECAST_URL, params={"latitude": latitudes}, json=self._recorded(name)
                )
            for zone in (DK1, DK2, NO2, BE, CH):
                for latitudes, body in dk_weather(self._recorded, zone, previous=False):
                    self._mock.get(FORECAST_URL, params={"latitude": latitudes}, json=body)
        if previous_runs_status != 200:
            self._mock.get(PREVIOUS_RUNS_URL, status=previous_runs_status)
        else:
            for points, name in (
                (DE_LU.points, "open_meteo_prev_de.json"),
                (DE_LU.neighbor_points, "open_meteo_prev_nb.json"),
            ):
                latitudes = ",".join(str(lat) for lat, _ in points.values())
                self._mock.get(
                    PREVIOUS_RUNS_URL, params={"latitude": latitudes}, json=self._recorded(name)
                )
            for (points, _), (_, name) in zip(NL.point_sets(), NL_WEATHER, strict=True):
                latitudes = ",".join(str(lat) for lat, _ in points.values())
                self._mock.get(
                    PREVIOUS_RUNS_URL, params={"latitude": latitudes}, json=self._recorded(name)
                )
            for zone in (DK1, DK2, NO2, BE, CH):
                for latitudes, body in dk_weather(self._recorded, zone, previous=True):
                    self._mock.get(PREVIOUS_RUNS_URL, params={"latitude": latitudes}, json=body)
            self._mock.get(
                PREVIOUS_RUNS_URL,
                params={"latitude": NO2_HYDRO_LATITUDES, "past_days": "92"},
                json=self._recorded(NO2_HYDRO) if hydro is None else hydro,
            )
            self._mock.get(
                PREVIOUS_RUNS_URL,
                params={"latitude": NO2_HYDRO_LATITUDES},
                json=self._recorded(NO2_HYDRO_RANGE) if hydro_range is None else hydro_range,
            )

        async def release(method, url, data):
            body = self.release.get(str(url))
            if body is None:
                return AiohttpClientMockResponse(method, url, status=404)
            return AiohttpClientMockResponse(method, url, response=body)

        self._mock.get(re.compile("^" + re.escape(MODELS_BASE)), side_effect=release)

    def _serve_smard(self, docs: dict[str, dict]) -> None:
        """SMARD's index and weekly files (Monday 00:00 local) with the prices of ``docs``."""
        for zone, doc in docs.items():
            weeks: dict[int, list] = {}
            for stamp, price in zip(doc["unix_seconds"], doc["price"], strict=True):
                day = datetime.fromtimestamp(stamp, BERLIN).date()
                monday = datetime.combine(day - timedelta(days=day.weekday()), time(), BERLIN)
                weeks.setdefault(int(monday.timestamp()) * 1000, []).append([stamp * 1000, price])
            base = f"{SMARD_URL}{SMARD_IDS[zone]}/DE/"
            self._mock.get(f"{base}index_quarterhour.json", json={"timestamps": list(weeks)})
            for week, series in weeks.items():
                self._mock.get(
                    f"{base}{SMARD_IDS[zone]}_DE_quarterhour_{week}.json",
                    json={"meta_data": {"version": 1}, "series": series},
                )

    def fail_all(self) -> None:
        """Every source answers HTTP 500."""
        self.serve(prices_status=500, weather_status=500, previous_runs_status=500)


@pytest.fixture
def sources(aioclient_mock: AiohttpClientMocker, recorded, monkeypatch) -> Sources:
    """Recorded sources as of 2026-10-22, before the day-ahead auction; no back-off sleeps."""

    async def no_pause(seconds: float) -> None:
        return None

    monkeypatch.setattr(http, "pause", no_pause)
    served = Sources(aioclient_mock, recorded)
    served.serve()
    return served


T10 = datetime(2026, 10, 22, 10, tzinfo=BERLIN)

SetUp = Callable[..., Awaitable[MockConfigEntry]]


@pytest.fixture
async def set_up(
    hass_with_recorder: HomeAssistant,
    sources: Sources,
    freezer: FrozenDateTimeFactory,
    tmp_path: Path,
) -> AsyncIterator[SetUp]:
    """Set up a DE-LU entry (or one of ``zone``) at 2026-10-22 10:00; unloaded again after
    the test.

    Backfill and model updates are off unless ``options`` set ``CONF_BACKFILL_DAYS`` or
    ``CONF_AUTO_UPDATE``. With ``wait=False`` a started backfill is not waited for. The
    config directory is ``tmp_path``: downloaded models land in its ``.storage``.
    """
    hass = hass_with_recorder
    hass.config.config_dir = str(tmp_path)
    freezer.move_to(T10)
    entries: list[MockConfigEntry] = []

    async def _set_up(
        options: dict[str, Any] | None = None,
        entry_id: str | None = None,
        wait: bool = True,
        zone: str = "DE-LU",
    ) -> MockConfigEntry:
        entry = MockConfigEntry(
            domain=DOMAIN,
            entry_id=entry_id,
            title=f"Spot Forecast {zone}",
            unique_id=zone,
            data={CONF_ZONE: zone},
            options={CONF_BACKFILL_DAYS: 0, CONF_AUTO_UPDATE: False, **(options or {})},
        )
        entry.add_to_hass(hass)
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done(wait_background_tasks=wait)
        entries.append(entry)
        return entry

    yield _set_up
    for entry in entries:
        if entry.state is ConfigEntryState.LOADED:
            assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()


async def advance(hass: HomeAssistant, freezer: FrozenDateTimeFactory, to: datetime) -> None:
    """Move the clock and fire the timers that are due."""
    freezer.move_to(to)
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done(wait_background_tasks=True)


async def stat_rows(hass: HomeAssistant, statistic_id: str) -> list[dict]:
    """Hourly long-term statistic rows of ``statistic_id`` since 2026-01-01."""
    await async_wait_recording_done(hass)
    stats = await get_instance(hass).async_add_executor_job(
        statistics_during_period,
        hass,
        datetime(2026, 1, 1, tzinfo=UTC),
        None,
        {statistic_id},
        "hour",
        None,
        {"mean"},
    )
    return stats.get(statistic_id, [])

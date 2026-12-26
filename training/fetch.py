"""Download the raw training inputs of the zones into a cache directory (no API key needed).

Sources: Energy-Charts day-ahead prices per zone (data from SMARD, CC BY 4.0), Energy-Charts
installed capacity (Germany, for DE-LU), Open-Meteo Previous Runs API (archived ECMWF IFS
0.25 forecasts). While Energy-Charts fails, the prices come straight from SMARD, and the
installed capacity stays as it was fetched last. Same layout as research/data/raw, shared by
the zones: prices/<zone code>/*.json, weather/<point>_<YYYY-MM>.json (one file set per
point, whatever zones use it), installed_power.json. Chunks whose cached data reaches the
chunk end are reused; chunks near the end are refetched.

Usage: python -m training.fetch --raw training/data/raw [--end YYYY-MM-DD] [--zones DE-LU,NL]
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import datetime as dt
import json
from pathlib import Path
import sys
import time

import requests

from core.features import needs_capacity
from core.zones import SMARD_IDS, ZONES, Point, Zone

from .constants import OFFSETS, WEATHER_MODEL

START = dt.date(2024, 3, 1)
SMARD_URL = "https://www.smard.de/app/chart_data"


def _get(url: str, params: dict, retries: int = 8) -> dict:
    """GET JSON, with retries. A server error waits as long as a timeout: an overloaded
    server answers both (Open-Meteo on 2026-11-03), 30 s growing to 3.5 min, 14 min in all."""
    for attempt in range(retries):
        last = attempt == retries - 1
        try:
            r = requests.get(url, params=params, timeout=120)
        except (requests.Timeout, requests.ConnectionError) as err:
            if last:
                raise
            wait = 30 * (attempt + 1)
            print(f"  {type(err).__name__} - retry in {wait}s", file=sys.stderr)
            time.sleep(wait)
            continue
        if r.status_code == 200:
            return r.json()
        if last:
            break
        if r.status_code == 429:
            wait = 60
        elif r.status_code >= 500:
            wait = 30 * (attempt + 1)
        else:
            wait = 5 * (attempt + 1)
        print(f"  HTTP {r.status_code} {r.text[:200]} - retry in {wait}s", file=sys.stderr)
        time.sleep(wait)
    r.raise_for_status()
    raise RuntimeError("unreachable")


def month_chunks(
    start: dt.date, end: dt.date, months: int = 1
) -> Iterator[tuple[dt.date, dt.date]]:
    cur = start.replace(day=1)
    while cur <= end:
        nxt = cur
        for _ in range(months):
            nxt = (nxt.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        yield max(cur, start), min(nxt - dt.timedelta(days=1), end)
        cur = nxt


# Weather hours are labelled at their start, so a full chunk ends at 23:00 UTC of its last day.
_END_TOLERANCE = dt.timedelta(hours=1)


def _last_timestamp(path: Path) -> dt.datetime | None:
    """Last UTC time with data in a cached Energy-Charts or Open-Meteo file, else None."""
    try:
        doc = json.loads(path.read_text())
        if "unix_seconds" in doc:
            times = [
                t for t, v in zip(doc["unix_seconds"], doc["price"], strict=True) if v is not None
            ]
            return dt.datetime.fromtimestamp(max(times), dt.UTC) if times else None
        hourly = doc["hourly"]
        columns = [v for k, v in hourly.items() if k != "time"]
        times = [
            t
            for t, *row in zip(hourly["time"], *columns, strict=True)
            if any(x is not None for x in row)
        ]
        return dt.datetime.fromisoformat(max(times)).replace(tzinfo=dt.UTC) if times else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _is_complete(path: Path, chunk_end: dt.date, end: dt.date) -> bool:
    """A cached chunk is reused only if its data reaches the chunk end.

    A chunk fetched while still open stops early and must be fetched again once it has
    closed. Chunks touching the last few days are refetched so late data gets filled in.
    """
    if chunk_end >= end - dt.timedelta(days=3):
        return False
    last = _last_timestamp(path)
    chunk_stop = dt.datetime.combine(chunk_end + dt.timedelta(days=1), dt.time(), dt.UTC)
    return last is not None and last >= chunk_stop - _END_TOLERANCE


def _smard_prices(zone: Zone, first: dt.date, last: dt.date) -> dict:
    """The prices of the UTC days ``first`` to ``last`` from SMARD's weekly files, in
    Energy-Charts' layout; slots without a price are left out."""
    series = SMARD_IDS[zone.code]
    base = f"{SMARD_URL}/{series}/DE"
    lo = dt.datetime.combine(first, dt.time(), dt.UTC).timestamp() * 1000
    hi = dt.datetime.combine(last + dt.timedelta(days=1), dt.time(), dt.UTC).timestamp() * 1000
    weeks = sorted(_get(f"{base}/index_quarterhour.json", {})["timestamps"])
    slots: dict[int, float] = {}
    for week, following in zip(weeks, [*weeks[1:], float("inf")], strict=True):
        if week >= hi or following <= lo:
            continue
        doc = _get(f"{base}/{series}_DE_quarterhour_{week}.json", {})
        slots |= {ms // 1000: p for ms, p in doc["series"] if p is not None and lo <= ms < hi}
        time.sleep(0.2)
    if not slots:
        raise RuntimeError(f"SMARD has no {zone.code} prices for {first} to {last}")
    return {
        "license_info": "CC BY 4.0 (creativecommons.org/licenses/by/4.0) "
        "from Bundesnetzagentur | SMARD.de",
        "unix_seconds": sorted(slots),
        "price": [slots[t] for t in sorted(slots)],
        "unit": "EUR / MWh",
    }


def fetch_prices(
    raw: Path, end: dt.date, zone: Zone, start: dt.date = START, energy_charts: bool = True
) -> bool:
    """Fetch the zone's missing price chunks. Returns whether Energy-Charts still answers:
    after its first failed request (and with ``energy_charts=False`` from the start) SMARD
    serves the rest, so an outage costs the retries of ``_get`` only once."""
    out = raw / "prices" / zone.code
    out.mkdir(parents=True, exist_ok=True)
    # Energy-Charts rate-limits aggressively: few large requests with pauses.
    for a, b in month_chunks(start - dt.timedelta(days=40), end, months=6):
        path = out / f"{a:%Y-%m}_6m.json"
        if _is_complete(path, b, end):
            continue
        print(f"prices {zone.code} {a}..{b}")
        if energy_charts:
            try:
                data = _get(
                    "https://api.energy-charts.info/price",
                    {
                        "bzn": zone.code,
                        "start": f"{a}T00:00Z",
                        "end": f"{b + dt.timedelta(days=1)}T00:00Z",
                    },
                )
            except requests.RequestException as err:
                print(f"  Energy-Charts failed ({err}): prices from SMARD from here on")
                energy_charts = False
            else:
                path.write_text(json.dumps(data))
                time.sleep(15)
                continue
        path.write_text(json.dumps(_smard_prices(zone, a, b)))
    return energy_charts


def fetch_installed(raw: Path) -> bool:
    """Fetch the installed capacity. If Energy-Charts fails, a file fetched before stays (the
    capacity changes slowly) and the result is ``False``; without one the error is raised."""
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / "installed_power.json"
    try:
        data = _get(
            "https://api.energy-charts.info/installed_power",
            {"country": "de", "time_step": "monthly", "installation_decommission": "false"},
        )
    except requests.RequestException as err:
        if not path.exists():
            raise
        print(f"  Energy-Charts failed ({err}): keeping the installed capacity fetched before")
        return False
    path.write_text(json.dumps(data))
    return True


def fetch_weather(
    raw: Path,
    end: dt.date,
    points: dict[str, tuple[float, float]],
    variables: tuple[str, ...],
    start: dt.date = START,
) -> None:
    out = raw / "weather"
    out.mkdir(parents=True, exist_ok=True)
    hourly = [f"{v}_previous_day{o}" for v in variables for o in OFFSETS]
    for name, (lat, lon) in points.items():
        for a, b in month_chunks(start, end):
            path = out / f"{name}_{a:%Y-%m}.json"
            if _is_complete(path, b, end):
                continue
            print(f"weather {name} {a}..{b}")
            data = _get(
                "https://previous-runs-api.open-meteo.com/v1/forecast",
                {
                    "latitude": lat,
                    "longitude": lon,
                    "hourly": ",".join(hourly),
                    "models": WEATHER_MODEL,
                    "start_date": str(a),
                    "end_date": str(b),
                    "timezone": "GMT",
                },
            )
            path.write_text(json.dumps(data))
            time.sleep(3)


def weather_sets(zones: list[Zone]) -> list[tuple[dict[str, Point], tuple[str, ...]]]:
    """The zones' point sets with every point once (a point has one variable set)."""
    seen: set[str] = set()
    out = []
    for zone in zones:
        for points, variables in zone.point_sets():
            new = {name: coords for name, coords in points.items() if name not in seen}
            seen |= set(new)
            if new:
                out.append((new, variables))
    return out


def price_zones(zones: list[Zone]) -> list[Zone]:
    """The zones whose prices the zones need: each zone and its price inputs, once each."""
    codes = dict.fromkeys(c for z in zones for c in (z.code, *z.price_inputs))
    return [ZONES[c] for c in codes]


def fetch_all(raw: Path, end: dt.date, zones: list[Zone]) -> None:
    energy_charts = fetch_installed(raw) if any(needs_capacity(z) for z in zones) else True
    # serial, with the pauses in fetch_prices: Energy-Charts rate limits
    for zone in price_zones(zones):
        energy_charts = fetch_prices(raw, end, zone, energy_charts=energy_charts)
    for points, variables in weather_sets(zones):
        fetch_weather(raw, end, points, variables)


def _zones(value: str) -> list[Zone]:
    """argparse type for a comma-separated list of zone codes."""
    codes = [c.strip() for c in value.split(",") if c.strip()]
    unknown = [c for c in codes if c not in ZONES]
    if unknown or not codes:
        raise argparse.ArgumentTypeError(f"unknown zones {unknown}; known: {', '.join(ZONES)}")
    return [ZONES[c] for c in dict.fromkeys(codes)]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", type=Path, required=True, help="cache directory")
    p.add_argument(
        "--end",
        type=dt.date.fromisoformat,
        default=dt.date.today() - dt.timedelta(days=1),
        help="last day to fetch (default: yesterday)",
    )
    p.add_argument(
        "--zones",
        type=_zones,
        default=list(ZONES.values()),
        help=f"comma-separated zone codes (default: all, {','.join(ZONES)})",
    )
    args = p.parse_args(argv)
    fetch_all(args.raw, args.end, args.zones)


if __name__ == "__main__":
    main()

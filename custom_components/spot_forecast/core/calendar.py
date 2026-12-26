"""Nationwide public holidays of the zones' countries (no regional ones)."""

from __future__ import annotations

from datetime import date, timedelta


def _easter(year: int) -> date:
    """Easter Sunday, anonymous Gregorian algorithm."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day + 1)


def de_holidays(year: int) -> frozenset[date]:
    """Nationwide German holidays of ``year``."""
    easter = _easter(year)
    return frozenset(
        {
            date(year, 1, 1),
            easter - timedelta(days=2),  # Karfreitag
            easter + timedelta(days=1),  # Ostermontag
            date(year, 5, 1),
            easter + timedelta(days=39),  # Christi Himmelfahrt
            easter + timedelta(days=50),  # Pfingstmontag
            date(year, 10, 3),
            date(year, 12, 25),
            date(year, 12, 26),
        }
    )


def nl_holidays(year: int) -> frozenset[date]:
    """Dutch national holidays of ``year`` (as the ``holidays`` package lists them)."""
    easter = _easter(year)
    kings_day = date(year, 4, 27)
    if kings_day.weekday() == 6:  # moved to Saturday when the 27th is a Sunday
        kings_day = date(year, 4, 26)
    days = {
        date(year, 1, 1),  # Nieuwjaarsdag
        easter - timedelta(days=2),  # Goede vrijdag
        easter,  # Eerste paasdag
        easter + timedelta(days=1),  # Tweede paasdag
        kings_day,  # Koningsdag
        easter + timedelta(days=39),  # Hemelvaartsdag
        easter + timedelta(days=49),  # Eerste pinksterdag
        easter + timedelta(days=50),  # Tweede pinksterdag
        date(year, 12, 25),
        date(year, 12, 26),
    }
    if year % 5 == 0:
        days.add(date(year, 5, 5))  # Bevrijdingsdag, a day off in lustrum years only
    return frozenset(days)


def dk_holidays(year: int) -> frozenset[date]:
    """Danish national holidays of ``year`` (as the ``holidays`` package lists them), plus
    Christmas Eve and New Year's Eve, de-facto days off (research/zones/genfeat.py ``offdays``)."""
    easter = _easter(year)
    days = {
        date(year, 1, 1),  # Nytårsdag
        easter - timedelta(days=3),  # Skærtorsdag
        easter - timedelta(days=2),  # Langfredag
        easter,  # Påskedag
        easter + timedelta(days=1),  # Anden påskedag
        easter + timedelta(days=39),  # Kristi himmelfartsdag
        easter + timedelta(days=49),  # Pinsedag
        easter + timedelta(days=50),  # Anden pinsedag
        date(year, 12, 24),  # Juleaften
        date(year, 12, 25),
        date(year, 12, 26),
        date(year, 12, 31),  # Nytårsaften
    }
    if year <= 2023:
        days.add(easter + timedelta(days=26))  # Store bededag, abolished from 2024
    return frozenset(days)


def no_holidays(year: int) -> frozenset[date]:
    """Norwegian national holidays of ``year`` (as the ``holidays`` package lists them), plus
    Christmas Eve and New Year's Eve, de-facto days off (research/zones/genfeat.py ``offdays``)."""
    easter = _easter(year)
    return frozenset(
        {
            date(year, 1, 1),  # Første nyttårsdag
            easter - timedelta(days=3),  # Skjærtorsdag
            easter - timedelta(days=2),  # Langfredag
            easter,  # Første påskedag
            easter + timedelta(days=1),  # Andre påskedag
            date(year, 5, 1),  # Arbeidernes dag
            date(year, 5, 17),  # Grunnlovsdag
            easter + timedelta(days=39),  # Kristi himmelfartsdag
            easter + timedelta(days=49),  # Første pinsedag
            easter + timedelta(days=50),  # Andre pinsedag
            date(year, 12, 24),  # Julaften
            date(year, 12, 25),
            date(year, 12, 26),
            date(year, 12, 31),  # Nyttårsaften
        }
    )


def be_holidays(year: int) -> frozenset[date]:
    """Belgian national holidays of ``year`` (as the ``holidays`` package lists them)."""
    easter = _easter(year)
    return frozenset(
        {
            date(year, 1, 1),
            easter,
            easter + timedelta(days=1),  # Paasmaandag
            date(year, 5, 1),
            easter + timedelta(days=39),  # O.L.H. Hemelvaart
            easter + timedelta(days=49),  # Pinksteren
            easter + timedelta(days=50),  # Pinkstermaandag
            date(year, 7, 21),  # Nationale feestdag
            date(year, 8, 15),  # O.L.V. Hemelvaart
            date(year, 11, 1),  # Allerheiligen
            date(year, 11, 11),  # Wapenstilstand
            date(year, 12, 25),
        }
    )


def ch_holidays(year: int) -> frozenset[date]:
    """Swiss holidays of ``year`` that every canton has (as the ``holidays`` package lists them)."""
    return frozenset(
        {
            date(year, 1, 1),
            _easter(year) + timedelta(days=39),  # Auffahrt
            date(year, 8, 1),  # Bundesfeier
            date(year, 12, 25),
        }
    )


_CALENDARS = {
    "DE": de_holidays,
    "NL": nl_holidays,
    "DK": dk_holidays,
    "NO": no_holidays,
    "BE": be_holidays,
    "CH": ch_holidays,
}


def holidays(country: str, year: int) -> frozenset[date]:
    """National holidays of ``country`` (a ``Zone.country``) in ``year``."""
    return _CALENDARS[country](year)

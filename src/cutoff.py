"""The one cutoff rule used everywhere, plus the time-zone conversions it needs.

Sources and their clocks (see results/timezones.md):
  * BTS CRSDepTime / CRSArrTime / DepTime / ArrTime are hhmm in the *local clock time* of the
    departure / arrival airport (daylight saving applies). 2400 means midnight at the end of the day.
  * NOAA LCDv2 DATE is *local standard time* (LST): the station's standard offset all year, no
    DST, as documented. Verified in src/check_lcd.py / results/timezones.md: the 3-hourly synoptic
    (FM-12) rows sit at the same local hours in January and July, and the 2025 feed outage ends at
    the same UTC instant at every station. (The files also skip one hourly row on the spring-forward
    day and repeat one on the fall-back day at EVERY station, Phoenix and Honolulu included, which
    is a pipeline artifact, not evidence of clock time.)
Everything is converted to timezone-aware UTC before any comparison. An ambiguous BTS clock time in
the fall-back hour takes the earlier (daylight) reading, so a cutoff can only move earlier.

Prediction points:
  week_out      no time-varying information (cutoff = None)
  two_hours_out T - 2h, T = scheduled departure in UTC
  morning_of    the earlier of 06:00 local (origin clock time) on the flight date and T - 2h
"""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import airportsdata
import numpy as np
import pandas as pd

_AIRPORTS = airportsdata.load("IATA")  # MIT licence (data from mwgg/Airports, MIT)
TWO_HOURS = pd.Timedelta(hours=2)
MORNING_LOCAL_HOUR = 6


# BTS airports missing from airportsdata (checked against the full 2024 file: only PBI).
_TZ_OVERRIDES = {"PBI": "America/New_York"}  # Palm Beach International, Florida


def airport_tz(iata: str) -> str:
    """IANA time-zone name for an airport, e.g. 'America/Chicago' for ORD."""
    if iata in _TZ_OVERRIDES:
        return _TZ_OVERRIDES[iata]
    return _AIRPORTS[iata]["tz"]


def standard_offset(iata: str, year: int) -> dt.timedelta:
    """The station's standard (non-DST) UTC offset, taken in mid-January of that year."""
    return dt.datetime(year, 1, 15, 12, tzinfo=ZoneInfo(airport_tz(iata))).utcoffset()


def local_to_utc(date: dt.date | pd.Timestamp, hhmm: int, iata: str) -> pd.Timestamp:
    """BTS local clock time hhmm on `date` at airport `iata` -> UTC. 2400 -> 00:00 next day.

    Daylight-saving edge cases follow Python's zoneinfo with fold=0: an ambiguous time on the
    fall-back night is read as the first (daylight) occurrence, and a non-existent time on the
    spring-forward night is read with the pre-transition offset (02:30 EST == 03:30 EDT).
    """
    hhmm = int(hhmm)
    if not (0 <= hhmm <= 2400):
        raise ValueError(f"bad hhmm {hhmm}")
    day = pd.Timestamp(date).to_pydatetime().date()
    hh, mm = divmod(hhmm, 100)
    if mm >= 60:
        raise ValueError(f"bad hhmm {hhmm}")
    if hh == 24:
        day = day + dt.timedelta(days=1)
        hh = 0
    local = dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=ZoneInfo(airport_tz(iata)))
    return pd.Timestamp(local.astimezone(dt.timezone.utc))


def local_to_utc_series(dates: pd.Series, hhmm: pd.Series, iata: pd.Series,
                        ambiguous: str = "earlier") -> pd.Series:
    """Vectorised local_to_utc: one tz_localize per airport group. Same DST rules as above when
    ambiguous="earlier" (daylight-time reading, like fold=0; shift_forward matches the
    pre-transition-offset reading of a non-existent time). ambiguous="later" takes the
    standard-time reading of a fall-back-hour time (used for time-stamped events)."""
    hhmm = hhmm.astype("int64")
    hh, mm = hhmm // 100, hhmm % 100
    naive = (pd.to_datetime(dates).values.astype("datetime64[ns]")
             + (hh.values * 60 + mm.values).astype("timedelta64[m]"))  # 2400 rolls to next day
    return naive_local_to_utc_series(pd.Series(naive, index=dates.index), iata, ambiguous)


def naive_local_to_utc_series(naive: pd.Series, iata: pd.Series | str, ambiguous: str = "earlier") -> pd.Series:
    """Naive local-clock timestamps (DST applies) -> UTC, per airport. See local_to_utc_series."""
    if ambiguous not in ("earlier", "later"):
        raise ValueError(ambiguous)
    naive = pd.to_datetime(naive)
    if isinstance(iata, str):
        iata = pd.Series(iata, index=naive.index)
    out = pd.Series(pd.NaT, index=naive.index, dtype="datetime64[ns, UTC]")
    for code, idx in iata.groupby(iata).groups.items():
        flag = np.full(len(idx), ambiguous == "earlier")  # True = DST (earlier UTC), False = standard
        loc = naive.loc[idx].dt.tz_localize(airport_tz(code), ambiguous=flag, nonexistent="shift_forward")
        out.loc[idx] = loc.dt.tz_convert("UTC")
    return out


def lcd_to_utc_series(lcd_date: pd.Series, iata: str) -> pd.Series:
    """NOAA LCDv2 DATE (local standard time, no DST) -> UTC. Alias of lst_to_utc_series."""
    return lst_to_utc_series(lcd_date, iata)


def lst_to_utc_series(naive_lst: pd.Series, iata: str) -> pd.Series:
    """NOAA LCDv2 DATE (local standard time, no DST) -> UTC, using the station's standard offset."""
    ts = pd.to_datetime(naive_lst)
    years = ts.dt.year.unique()
    out = pd.Series(pd.NaT, index=ts.index, dtype="datetime64[ns, UTC]")
    for y in years:
        m = ts.dt.year == y
        off = standard_offset(iata, int(y))
        out.loc[m] = (ts[m] - off).dt.tz_localize("UTC")
    return out


def scheduled_times_utc(flight_date, crs_dep: int, origin: str, crs_arr: int, dest: str
                        ) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Scheduled departure and arrival in UTC. FlightDate is the departure date; if the arrival
    clock time falls before the departure in UTC, the flight crosses midnight: add one day."""
    dep = local_to_utc(flight_date, crs_dep, origin)
    arr = local_to_utc(flight_date, crs_arr, dest)
    if arr < dep:
        arr = arr + pd.Timedelta(days=1)
    return dep, arr


def cutoff_two_hours_out(dep_utc: pd.Timestamp) -> pd.Timestamp:
    return dep_utc - TWO_HOURS


def cutoff_morning_of(flight_date, origin: str, dep_utc: pd.Timestamp) -> pd.Timestamp:
    six_local = local_to_utc(flight_date, MORNING_LOCAL_HOUR * 100, origin)
    return min(six_local, dep_utc - TWO_HOURS)


def cutoffs(flight_date, crs_dep: int, origin: str) -> dict[str, pd.Timestamp | None]:
    dep = local_to_utc(flight_date, crs_dep, origin)
    return {"week_out": None,
            "morning_of": cutoff_morning_of(flight_date, origin, dep),
            "two_hours_out": cutoff_two_hours_out(dep)}


def is_before_cutoff(event_time, cutoff) -> np.ndarray | bool:
    """Vectorised core of the rule: event strictly before cutoff. Both must be timezone-aware."""
    for x, name in ((event_time, "event_time"), (cutoff, "cutoff")):
        tz = getattr(x, "tz", None) or getattr(getattr(x, "dt", None), "tz", None) or getattr(x, "tzinfo", None)
        if tz is None:
            raise ValueError(f"{name} must be timezone-aware (UTC)")
    if isinstance(event_time, (pd.Timestamp, dt.datetime)):
        return bool(event_time < cutoff)
    return np.asarray(event_time < cutoff)


def before_cutoff(cutoff: pd.Timestamp | None, events: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """THE cutoff rule: keep only events whose timestamp is strictly before the cutoff.

    `cutoff` must be timezone-aware (UTC); events[time_col] must be timezone-aware too.
    An event stamped exactly at the cutoff is NOT known yet and is dropped.
    cutoff=None (week out) means no time-stamped information is allowed at all: returns no rows.
    """
    if cutoff is None:
        return events.iloc[0:0]
    return events[is_before_cutoff(events[time_col], cutoff)]


def latest_before_cutoff(flights: pd.DataFrame, cutoff_col: str, events: pd.DataFrame, time_col: str,
                         by: str | list[str] | None = None) -> pd.DataFrame:
    """Vectorised form of before_cutoff for joins: for every flight, the single latest event
    strictly before its cutoff (same rule: allow_exact_matches=False), optionally matched on `by`
    (e.g. airport). Returns flights with the event columns attached (NaN if none qualifies)."""
    for df, c in ((flights, cutoff_col), (events, time_col)):
        if df[c].dt.tz is None:
            raise ValueError(f"{c} must be timezone-aware")
    left = flights.sort_values(cutoff_col)
    right = events.sort_values(time_col)
    merged = pd.merge_asof(left, right, left_on=cutoff_col, right_on=time_col, by=by,
                           direction="backward", allow_exact_matches=False)
    merged.index = left.index
    return merged.loc[flights.index]

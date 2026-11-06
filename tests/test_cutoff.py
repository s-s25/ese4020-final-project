"""Hand-checked flights for the cutoff rule and the time-zone conversions."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.cutoff import (airport_tz, before_cutoff, cutoff_morning_of, cutoff_two_hours_out, cutoffs,
                        latest_before_cutoff, lcd_to_utc_series, local_to_utc, local_to_utc_series, lst_to_utc_series,
                        scheduled_times_utc, standard_offset)

UTC = dt.timezone.utc


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_airport_timezones():
    assert airport_tz("ORD") == "America/Chicago"
    assert airport_tz("HNL") == "Pacific/Honolulu"
    assert airport_tz("PHX") == "America/Phoenix"   # no daylight saving
    assert airport_tz("DEN") == "America/Denver"


def test_local_to_utc_basic_and_2400():
    # ORD on 2024-03-15 is CDT (UTC-5): 15:00 local = 20:00Z
    assert local_to_utc("2024-03-15", 1500, "ORD") == ts("2024-03-15 20:00")
    # 2400 = midnight at the end of the day: 2400 on Nov 3 at ATL (EST after fall-back) = Nov 4 05:00Z
    assert local_to_utc("2024-11-03", 2400, "ATL") == ts("2024-11-04 05:00")
    assert local_to_utc("2024-07-01", 0, "ATL") == ts("2024-07-01 04:00")
    with pytest.raises(ValueError):
        local_to_utc("2024-07-01", 2460, "ATL")


# Flight 1: inbound plane still in the air at the cutoff.
# Outbound ORD 2024-03-15 15:00 CDT -> T = 20:00Z, two-hours-out cutoff = 18:00Z.
# Inbound leg lands at 18:30Z: the landing is not known at the cutoff, so it must be filtered out.
def test_flight1_inbound_airborne_at_cutoff():
    T = local_to_utc("2024-03-15", 1500, "ORD")
    cut = cutoff_two_hours_out(T)
    assert cut == ts("2024-03-15 18:00")
    events = pd.DataFrame({"event": ["inbound_departed", "inbound_landed"],
                           "t": [ts("2024-03-15 16:10"), ts("2024-03-15 18:30")]})
    known = before_cutoff(cut, events, "t")
    assert list(known["event"]) == ["inbound_departed"]   # airborne: departure known, landing not


# Flight 2: inbound plane landed one minute before the cutoff -> landing IS known.
def test_flight2_inbound_landed_one_minute_before():
    cut = cutoff_two_hours_out(local_to_utc("2024-03-15", 1500, "ORD"))
    events = pd.DataFrame({"event": ["inbound_departed", "inbound_landed"],
                           "t": [ts("2024-03-15 16:10"), ts("2024-03-15 17:59")]})
    assert list(before_cutoff(cut, events, "t")["event"]) == ["inbound_departed", "inbound_landed"]


# Flight 3: red-eye crossing midnight. LAX 2024-06-10 23:30 PDT (UTC-7) -> JFK 07:45 EDT (UTC-4).
# Departure = 2024-06-11 06:30Z. Arrival clock 07:45 EDT on the *flight date* would be
# 2024-06-10 11:45Z, before departure, so it rolls to 2024-06-11 11:45Z (block time 5h15).
def test_flight3_redeye_crosses_midnight():
    dep, arr = scheduled_times_utc("2024-06-10", 2330, "LAX", 745, "JFK")
    assert dep == ts("2024-06-11 06:30")
    assert arr == ts("2024-06-11 11:45")
    assert arr - dep == pd.Timedelta(hours=5, minutes=15)
    c = cutoffs("2024-06-10", 2330, "LAX")
    assert c["week_out"] is None
    assert c["two_hours_out"] == ts("2024-06-11 04:30")
    # morning of = min(06:00 PDT on June 10 = 13:00Z June 10, T-2h) = 13:00Z June 10
    assert c["morning_of"] == ts("2024-06-10 13:00")
    # a 05:00 local departure: morning-of cutoff is T-2h = 03:00 local, earlier than 06:00
    c2 = cutoffs("2024-06-10", 500, "LAX")
    assert c2["morning_of"] == ts("2024-06-10 10:00") == c2["two_hours_out"]


# Flight 4: daylight-saving changeover days.
def test_flight4_dst_changeover():
    # Spring forward 2024-03-10: 01:30 EST = 06:30Z; 03:30 EDT = 07:30Z (one clock hour apart).
    assert local_to_utc("2024-03-10", 130, "ATL") == ts("2024-03-10 06:30")
    assert local_to_utc("2024-03-10", 330, "ATL") == ts("2024-03-10 07:30")
    # Fall back 2024-11-03: 00:30 EDT = 04:30Z; 03:00 EST = 08:00Z. 01:30 is ambiguous; the rule
    # takes the first occurrence (EDT) = 05:30Z.
    assert local_to_utc("2024-11-03", 30, "ATL") == ts("2024-11-03 04:30")
    assert local_to_utc("2024-11-03", 130, "ATL") == ts("2024-11-03 05:30")
    assert local_to_utc("2024-11-03", 300, "ATL") == ts("2024-11-03 08:00")
    # Morning-of cutoff on the fall-back day: 06:00 EST = 11:00Z (the day before it was 10:00Z).
    T = local_to_utc("2024-11-03", 1000, "ATL")
    assert cutoff_morning_of("2024-11-03", "ATL", T) == ts("2024-11-03 11:00")
    assert cutoff_morning_of("2024-11-02", "ATL", local_to_utc("2024-11-02", 1000, "ATL")) == ts("2024-11-02 10:00")
    # Phoenix and Honolulu never change: 10:00 local is 17:00Z / 20:00Z in both March and July.
    for d in ("2024-03-01", "2024-07-01"):
        assert local_to_utc(d, 1000, "PHX") == ts(f"{d} 17:00")
        assert local_to_utc(d, 1000, "HNL") == ts(f"{d} 20:00")
    # The vectorised version agrees on all of the above, including the changeover days.
    df = pd.DataFrame({"d": ["2024-03-10", "2024-03-10", "2024-11-03", "2024-11-03", "2024-11-03",
                             "2024-07-01", "2024-11-03", "2024-06-10"],
                       "h": [130, 330, 30, 130, 300, 1000, 2400, 2330],
                       "a": ["ATL", "ATL", "ATL", "ATL", "ATL", "PHX", "ATL", "LAX"]})
    got = local_to_utc_series(df["d"], df["h"], df["a"])
    want = [local_to_utc(d, h, a) for d, h, a in zip(df["d"], df["h"], df["a"])]
    assert list(got) == want


# Flight 5: a weather report time-stamped exactly at the cutoff is excluded; one minute earlier is in.
def test_flight5_weather_report_exactly_at_cutoff_excluded():
    cut = cutoff_morning_of("2024-01-20", "DEN", local_to_utc("2024-01-20", 1400, "DEN"))
    assert cut == ts("2024-01-20 13:00")  # 06:00 MST
    wx = pd.DataFrame({"obs": ["a", "b", "c"],
                       "t": [ts("2024-01-20 12:53"), ts("2024-01-20 13:00"), ts("2024-01-20 13:53")]})
    assert list(before_cutoff(cut, wx, "t")["obs"]) == ["a"]
    # The join form picks the same report: the latest strictly before the cutoff, never the exact match.
    flights = pd.DataFrame({"fid": [1, 2], "ap": ["DEN", "DEN"], "cut": [cut, ts("2024-01-20 13:53")]})
    wx2 = wx.assign(ap="DEN")
    got = latest_before_cutoff(flights, "cut", wx2, "t", by="ap")
    assert list(got["obs"]) == ["a", "b"]
    # week out: no time-stamped information at all
    assert len(before_cutoff(None, wx, "t")) == 0
    # naive timestamps are refused
    with pytest.raises(ValueError):
        before_cutoff(pd.Timestamp("2024-01-20 13:00"), wx, "t")


def test_lcd_times_are_local_standard_time():
    # LCDv2 DATE is local standard time all year (verified in results/timezones.md): 10:53 at ATL
    # is 15:53Z in January AND in July (in July the local clock would read 11:53 EDT).
    s = pd.Series(["2024-01-15T10:53:00", "2024-07-15T10:53:00"])
    assert list(lcd_to_utc_series(s, "ATL")) == [ts("2024-01-15 15:53"), ts("2024-07-15 15:53")]
    assert list(lst_to_utc_series(s, "ATL")) == list(lcd_to_utc_series(s, "ATL"))
    assert list(lcd_to_utc_series(pd.Series(["2024-07-15T10:53:00"]), "HNL")) == [ts("2024-07-15 20:53")]
    assert standard_offset("ATL", 2024) == dt.timedelta(hours=-5)
    assert standard_offset("DEN", 2025) == dt.timedelta(hours=-7)
    assert standard_offset("HNL", 2024) == dt.timedelta(hours=-10)
    # A BTS clock time in the repeated fall-back hour takes the earlier (EDT) reading for cutoffs:
    # 01:52 on 2024-11-03 at ATL -> 05:52Z, while 01:52 LST in the weather file is 06:52Z, so a
    # report stamped 01:52 LST is never counted as known by a cutoff stamped 01:59 clock time.
    assert list(local_to_utc_series(pd.Series(["2024-11-03"]), pd.Series([152]), pd.Series(["ATL"]))) == [ts("2024-11-03 05:52")]
    cut = local_to_utc("2024-11-03", 159, "ATL")
    events = pd.DataFrame({"t": lcd_to_utc_series(pd.Series(["2024-11-03T01:52:00"]), "ATL")})
    assert list(events["t"]) == [ts("2024-11-03 06:52")]
    assert len(before_cutoff(cut, events, "t")) == 0

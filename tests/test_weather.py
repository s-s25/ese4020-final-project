import numpy as np
import pandas as pd

from src.weather import WX_VARS, add_weather, adverse, ceiling_km, to_num


def test_to_num_trace_and_flags():
    s = pd.Series(["0.0", "T", "1.5s", "16.093", "", None, "0.25V"])
    out = to_num(s)
    assert out.iloc[0] == 0 and out.iloc[1] == 0 and out.iloc[2] == 1.5 and out.iloc[3] == 16.093
    assert np.isnan(out.iloc[4]) and np.isnan(out.iloc[5]) and out.iloc[6] == 0.25


def test_ceiling_lowest_broken_or_overcast():
    s = pd.Series(["SCT:04 5.49 OVC:08 21.34", "BKN:07 5.79 OVC:08 13.41", "FEW:02 5.79", "CLR:00", None, "VV:09 0.6"])
    out = ceiling_km(s)
    assert np.isclose(out.iloc[0], 2.134) and np.isclose(out.iloc[1], 0.579)
    assert out.iloc[2] == 3.7 and out.iloc[3] == 3.7 and np.isnan(out.iloc[4]) and np.isclose(out.iloc[5], 0.06)


def test_adverse_codes():
    s = pd.Series(["-SN:03 |SN |SN", "-RA:02 |RA |RA", "TSRA:05", None, "FZFG:2", "BR:1"])
    assert adverse(s).tolist() == [1, 0, 1, 0, 1, 0]


def _wx(times, airport="ORD"):
    t = pd.to_datetime(times).tz_localize("UTC")
    df = pd.DataFrame({"airport": airport, "obs_utc": t})
    for i, v in enumerate(WX_VARS):
        df[v] = np.arange(len(t), dtype=float) + 10 * i
    return df


def test_join_uses_only_reports_strictly_before_cutoff():
    wx = pd.concat([_wx(["2024-01-01 10:00", "2024-01-01 11:00", "2024-01-01 12:00"]),
                    _wx(["2024-01-01 11:30"], airport="ATL")], ignore_index=True)
    flights = pd.DataFrame({"Origin": ["ORD", "ORD", "ORD"], "Dest": ["ATL", "ATL", "ATL"],
                            "cut": pd.to_datetime(["2024-01-01 12:00", "2024-01-01 12:01", "2024-01-01 16:00"]).tz_localize("UTC")})
    out, info = add_weather(flights, "cut", wx)
    # report exactly at 12:00 is not known at a 12:00 cutoff -> the 11:00 report (value 1)
    assert out["wx_o_temp"].tolist()[:2] == [1.0, 2.0]
    # 16:00 cutoff: latest ORD report is 4 h old -> stale -> missing
    assert np.isnan(out["wx_o_temp"].iloc[2])
    assert out["wx_d_temp"].iloc[0] == 0.0 and np.isnan(out["wx_d_temp"].iloc[2])
    assert info["min_report_age_min"] > 0


def test_blank_precip_and_sky_mean_none():
    """Rule fixed before the 2025 pass (src/weather.py "Blank fields"): blank precipitation -> 0 mm,
    blank sky condition -> no ceiling; a measured value or 'T' is kept as before."""
    from src.weather import CEIL_CAP_KM, parse_station_year
    raw = pd.DataFrame({"DATE": ["2025-10-01T00:51:00", "2025-10-01T01:51:00", "2025-10-01T02:51:00"],
                        "REPORT_TYPE": ["FM-15", "FM-15", "FM-15"],
                        "HourlyDryBulbTemperature": ["10.0", "11.0", "12.0"], "HourlyVisibility": ["16.093"] * 3,
                        "HourlyWindSpeed": ["3.1"] * 3, "HourlyPrecipitation": [None, "T", "2.5"],
                        "HourlySkyConditions": [None, "OVC:08 6.1", "FEW:02 30.48"],
                        "HourlyPresentWeatherType": [None, "-RA:02 |RA |RA", None]})
    out = parse_station_year(raw, "ORD")
    assert out["wx_precip"].tolist()[:2] == [0.0, 0.0] and np.isclose(out["wx_precip"].iloc[2], np.log1p(2.5))
    assert out["wx_ceil"].iloc[0] == CEIL_CAP_KM and np.isclose(out["wx_ceil"].iloc[1], 0.61)
    assert out["wx_ceil"].iloc[2] == CEIL_CAP_KM

"""Hand-built tail sequence: the inbound-status logic must follow the cutoff rule exactly."""
import numpy as np
import pandas as pd

from src.cutoff import TWO_HOURS, is_before_cutoff, local_to_utc
from src.features_two_hours_out import add_utc_times


def _flight(date, tail, origin, dest, crs_dep, crs_arr, dep_delay, arr_delay):
    return dict(FlightDate=pd.Timestamp(date), Tail_Number=tail, Origin=origin, Dest=dest, CRSDepTime=crs_dep,
                CRSArrTime=crs_arr, DepDelay=dep_delay, ArrDelay=arr_delay)


def test_inbound_status_at_cutoff():
    # Outbound ORD 15:00 CDT on 2024-03-15 (T = 20:00Z, cutoff 18:00Z). Inbound DEN->ORD scheduled
    # 10:00 MDT -> 13:40 CDT (16:00Z -> 18:40Z), i.e. scheduled to land AFTER the cutoff.
    rows = [_flight("2024-03-15", "N1", "DEN", "ORD", 1000, 1340, 5.0, -10.0),    # lands 18:30Z: airborne at cutoff
            _flight("2024-03-15", "N1", "ORD", "LGA", 1500, 1810, 0.0, 0.0)]
    df = add_utc_times(pd.DataFrame(rows))
    out_cut = df.loc[1, "sched_dep_utc"] - TWO_HOURS
    assert out_cut == pd.Timestamp("2024-03-15 18:00", tz="UTC")
    assert df.loc[0, "act_dep_utc"] == pd.Timestamp("2024-03-15 16:05", tz="UTC")
    assert df.loc[0, "act_arr_utc"] == pd.Timestamp("2024-03-15 18:30", tz="UTC")
    assert is_before_cutoff(df.loc[0, "act_dep_utc"], out_cut) is True
    assert is_before_cutoff(df.loc[0, "act_arr_utc"], out_cut) is False      # still in the air
    # landed one minute before the cutoff -> known
    rows[0] = _flight("2024-03-15", "N1", "DEN", "ORD", 1000, 1340, 5.0, -41.0)  # 18:40Z - 41 min = 17:59Z
    df = add_utc_times(pd.DataFrame(rows))
    assert is_before_cutoff(df.loc[0, "act_arr_utc"], out_cut) is True
    # exactly at the cutoff -> not known
    rows[0] = _flight("2024-03-15", "N1", "DEN", "ORD", 1000, 1340, 5.0, -40.0)
    df = add_utc_times(pd.DataFrame(rows))
    assert df.loc[0, "act_arr_utc"] == out_cut
    assert is_before_cutoff(df.loc[0, "act_arr_utc"], out_cut) is False


def test_end_to_end_status_labels(tmp_path, monkeypatch):
    import src.features_two_hours_out as f2
    rows = [
        _flight("2024-03-15", "N1", "DEN", "ORD", 1000, 1340, 5.0, -10.0),   # airborne at ORD 15:00 cutoff
        _flight("2024-03-15", "N1", "ORD", "LGA", 1500, 1810, 0.0, 0.0),
        _flight("2024-03-15", "N2", "ATL", "ORD", 600, 710, 0.0, 0.0),       # landed well before
        _flight("2024-03-15", "N2", "ORD", "LGA", 1500, 1810, 0.0, 0.0),
        _flight("2024-03-15", "N3", "ATL", "ORD", 1230, 1340, 90.0, 80.0),   # sched 16:30Z, left exactly 18:00Z = cutoff: not known
        _flight("2024-03-15", "N3", "ORD", "LGA", 1500, 1810, 0.0, 0.0),
        _flight("2024-03-15", "N4", "ATL", "LGA", 600, 830, 0.0, 0.0),       # previous leg ends elsewhere -> unknown
        _flight("2024-03-15", "N4", "ORD", "LGA", 1500, 1810, 0.0, 0.0),
    ]
    full = pd.DataFrame(rows)
    for c in ["Year", "Month", "DayofMonth", "DayOfWeek", "DepTime", "ArrTime", "ArrDel15", "Cancelled", "Diverted", "Distance"]:
        full[c] = 0
    full["Reporting_Airline"] = "XX"
    core = full[full.Origin == "ORD"].copy()
    core["dep_hour"] = 15; core["week"] = "2024-W11"; core["y"] = 0
    (tmp_path).mkdir(exist_ok=True)
    full.to_parquet(tmp_path / "bts_full_2024.parquet"); core.to_parquet(tmp_path / "bts_core30_2024.parquet")
    monkeypatch.setattr(f2, "PROCESSED", tmp_path); monkeypatch.setattr(f2, "RESULTS", tmp_path)
    f2.build(2024)
    out = pd.read_parquet(tmp_path / "feat_two_hours_out_2024.parquet").set_index("Tail_Number")
    assert out.loc["N1", "inbound_status"] == "airborne" and out.loc["N1", "inbound_delay_so_far_min"] == 5.0
    assert out.loc["N2", "inbound_status"] == "landed" and out.loc["N2", "inbound_delay_so_far_min"] == 0.0
    assert out.loc["N3", "inbound_status"] == "not_departed" and out.loc["N3", "inbound_delay_so_far_min"] == 90.0  # already 90 min past its scheduled departure
    assert out.loc["N4", "inbound_status"] == "unknown" and out.loc["N4", "inbound_known"] == 0
    assert out.loc["N2", "turn_sched_min"] == (15 * 60) - (7 * 60 + 10)
    assert pd.isna(out.loc["N4", "turn_sched_min"])

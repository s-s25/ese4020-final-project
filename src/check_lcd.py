"""Inspect every LCDv2 station-year file: report types, row counts, the daylight-saving signature
(routine FM-15 reports per hour on the changeover days), gaps, and units. Writes
results/lcd_check.json. Download only: no weather is joined at this checkpoint."""
import json

import pandas as pd

from src.config import CORE30, RAW_LCD, RESULTS, YEARS

DST_DAYS = {2024: ("2024-03-10", "2024-11-03"), 2025: ("2025-03-09", "2025-11-02")}
NO_DST = {"PHX", "HNL"}


def main() -> None:
    out = {"files": {}, "summary": {}}
    for year in YEARS:
        spring, fall = DST_DAYS[year]
        for ap in CORE30:
            f = RAW_LCD / f"lcd_{ap}_{year}.csv"
            df = pd.read_csv(f, low_memory=False, usecols=["DATE", "REPORT_TYPE", "HourlyDryBulbTemperature",
                                                           "HourlyVisibility", "HourlyWindSpeed", "HourlyPrecipitation"])
            df["REPORT_TYPE"] = df["REPORT_TYPE"].str.strip()
            df["t"] = pd.to_datetime(df["DATE"])
            h = df[df.REPORT_TYPE == "FM-15"].sort_values("t")
            day = h["t"].dt.strftime("%Y-%m-%d")
            n_spring = int((day == spring).sum())
            n_fall = int((day == fall).sum())
            n_dup_fall = int(h[day == fall]["t"].duplicated().sum())
            gaps = h["t"].diff()
            big = gaps[gaps > pd.Timedelta(hours=6)]
            rec = {
                "rows": int(len(df)), "report_types": df["REPORT_TYPE"].value_counts().to_dict(),
                "fm15_rows": int(len(h)), "fm15_on_spring_forward_day": n_spring,
                "fm15_on_fall_back_day": n_fall, "duplicated_fm15_timestamps_on_fall_back_day": n_dup_fall,
                "max_fm15_gap_hours": float(gaps.max().total_seconds() / 3600),
                "n_fm15_gaps_over_6h": int(len(big)),
                "gaps_over_6h": [{"end": str(h["t"].loc[i]), "hours": float(g.total_seconds() / 3600)}
                                  for i, g in big.items()],
                "first": str(h["t"].min()), "last": str(h["t"].max()),
                "sorted_by_date": bool(df["t"].is_monotonic_increasing),
                "max_dry_bulb": float(pd.to_numeric(h["HourlyDryBulbTemperature"], errors="coerce").max()),
                "max_visibility": float(pd.to_numeric(h["HourlyVisibility"], errors="coerce").max()),
            }
            rec["clock_time_signature"] = ((n_spring == 23 and n_dup_fall >= 1) if ap not in NO_DST
                                           else (n_spring == 24 and n_dup_fall == 0))
            out["files"][f"{ap}_{year}"] = rec
            print(f"{ap} {year}: rows {rec['rows']:6d} FM-15 {rec['fm15_rows']:5d} spring {n_spring} fall {n_fall} "
                  f"dup {n_dup_fall} maxgap {rec['max_fm15_gap_hours']:.0f}h clock_sig {rec['clock_time_signature']}", flush=True)
    files = out["files"]
    out["summary"] = {
        "n_files": len(files),
        "n_files_with_clock_time_signature": sum(r["clock_time_signature"] for r in files.values()),
        "files_without_signature": [k for k, r in files.items() if not r["clock_time_signature"]],
        "files_with_gap_over_6h": {k: r["gaps_over_6h"] for k, r in files.items() if r["n_fm15_gaps_over_6h"]},
        "max_dry_bulb_over_all_files": max(r["max_dry_bulb"] for r in files.values()),
        "max_visibility_over_all_files": max(r["max_visibility"] for r in files.values()),
        "units_note": "max dry-bulb < 60 and max visibility ~16.09 => metric units (degC, km, m/s, mm)",
    }
    json.dump(out, open(RESULTS / "lcd_check.json", "w"), indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()

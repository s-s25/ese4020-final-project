"""results/timezones.md: what each source's clock is and how we verified it. All numbers are read
from results/lcd_check.json and results/bts_time_check.json."""
import json

from src.config import RESULTS


def main() -> None:
    lcd = json.load(open(RESULTS / "lcd_check.json"))
    bts = json.load(open(RESULTS / "bts_time_check.json"))
    s = lcd["summary"]
    gaps24 = {k: v for k, v in s["files_with_gap_over_6h"].items() if k.endswith("2024")}
    outage = [v[0]["hours"] for k, v in s["files_with_gap_over_6h"].items() if k.endswith("2025")]
    lines = [
        "# Time zones of the two sources (checked 2026-11-06)",
        "",
        "## BTS On-Time Performance",
        "",
        "Field documentation (transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ): CRSDepTime, DepTime, CRSArrTime,",
        "ArrTime, WheelsOff, WheelsOn are all \"local time: hhmm\". FlightDate is the scheduled departure date.",
        "We convert with the IANA zone of each airport (airportsdata package, MIT licence) and daylight",
        "saving applies. Checks on the cleaned 2024 Core 30 table (results/bts_time_check.json):",
        "",
        f"- N = {bts['n']:,}; CRSDepTime == 2400 occurs {bts['crs_dep_2400']} times, DepTime == 2400 {bts['dep_time_2400']} times,",
        f"  CRSArrTime == 2400 {bts['crs_arr_2400']} times, ArrTime == 2400 {bts['arr_time_2400']} times (midnight at the end of the day; mapped to 00:00 next day).",
        f"- Scheduled departure in UTC + DepDelay, read back on the origin clock, equals DepTime for {bts['dep_clock_matches_sched_plus_delay_pct']}% of flights",
        f"  ({bts['dep_clock_matches_on_dst_days_pct']}% of the {bts['n_flights_on_dst_days']:,} flights on the two daylight-saving changeover days). Arrival: {bts['arr_clock_matches_sched_plus_delay_pct']}%",
        f"  ({bts['arr_clock_matches_on_dst_days_pct']}% on changeover days). So actual times are the same local clock as the schedule, and DepDelay/ArrDelay are the safe way to place actual events in UTC.",
        "- The few mismatches are flights whose delay spans the 02:00 changeover (e.g. DEN 01:46 scheduled, DepDelay 449, DepTime 09:15 on",
        "  2024-03-10): BTS delays are clock differences, so across the spring-forward hour they overstate elapsed time by 60 min. Two nights a year; we accept it.",
        f"- Scheduled block time from the UTC conversion: min {bts['scheduled_block_hours_min']:.2f} h, median {bts['scheduled_block_hours_median']:.2f} h, max {bts['scheduled_block_hours_max']:.2f} h;",
        f"  {bts['flights_crossing_midnight_utc_rollover']:,} flights have a scheduled arrival clock time earlier than departure in UTC and roll to the next day (red-eyes).",
        f"  Implied speed 1st-99th percentile {bts['implied_speed_mph_p1']:.0f}-{bts['implied_speed_mph_p99']:.0f} mph; {bts['n_implied_speed_over_700mph']} flights over 700 mph, {bts['n_block_under_30min']} with block under 30 min.",
        "",
        "## NOAA LCDv2",
        "",
        "LCDv2 documentation (LCDv2_documentation.pdf, section 3 and the hourly-table notes): \"Times are in Local",
        "Standard Time (LST) and Daylight Saving Time is not used.\" The DATE column of the v2 CSVs carries no",
        "offset. Checks on all 60 station-years (results/lcd_check.json, src/check_lcd.py):",
        "",
        "- The 3-hourly synoptic rows (REPORT_TYPE FM-12), which are taken at fixed UTC hours, sit at the same",
        "  local hours in January and in July at every station (e.g. ATL 01,04,...,22; DEN/PHX/HNL 02,05,...,23).",
        "  If DATE were clock time they would shift by one hour in summer. Matching each FM-12 row to the",
        "  preceding FM-15 row gives a mean temperature difference of 0.0 degC at lag 0 in both months.",
        f"- The 2025 feed outage (v1 to v2 switch) ends at the same UTC instant (about 17:52Z on 2025-09-02) at every station once each file's standard offset is applied; {len(outage)} files have that {min(outage):.0f}-{max(outage):.0f} h gap.",
        f"- Surprise: {s['n_files_with_clock_time_signature']} of {s['n_files']} files skip one hourly (FM-15) row on the spring-forward day and repeat one timestamp",
        "  on the fall-back day. This looks like a daylight-saving signature, but it appears at Phoenix and",
        "  Honolulu too, which never change clocks, so it is a pipeline artifact. The files without it",
        f"  ({', '.join(s['files_without_signature'])}) simply have an extra missing hour that day. We treat DATE as LST.",
        "- Rule in code (src/cutoff.lcd_to_utc_series): UTC = DATE - standard offset of the station (taken in",
        "  mid-January), the same offset all year. A duplicated timestamp maps to one UTC instant; the later",
        "  row (file order) would overwrite the earlier in a join, which is the conservative direction.",
        "- Units in the v2 download are metric: degC, km (visibility 16.093 = 10 statute miles), m/s, mm, and",
        "  sky-condition heights in hundreds of metres. Some rows carry out-of-range values (max dry bulb",
        f"  {s['max_dry_bulb_over_all_files']:.0f}, max visibility {s['max_visibility_over_all_files']:.0f}); they will be clipped in the weather join.",
        f"- Gaps longer than 6 h in routine reports, 2024: " + "; ".join(f"{k.split('_')[0]} {len(v)} gap(s), longest {max(g['hours'] for g in v):.0f} h" for k, v in gaps24.items()) + ".",
        "",
        "## The cutoff rule",
        "",
        "One function, src/cutoff.before_cutoff: keep events with timestamp strictly before the cutoff; both",
        "sides must be timezone-aware UTC. Week out: no time-stamped information. Two hours out: scheduled",
        "departure (UTC) - 2 h. Morning of: the earlier of 06:00 origin clock time on the flight date and",
        "two hours out. An ambiguous clock time in the repeated fall-back hour takes the earlier (daylight)",
        "reading, so a cutoff can only move earlier, never later. Tests: tests/test_cutoff.py.",
    ]
    (RESULTS / "timezones.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

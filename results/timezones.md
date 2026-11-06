# Time zones of the two sources (checked 2026-11-06)

## BTS On-Time Performance

Field documentation (transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ): CRSDepTime, DepTime, CRSArrTime,
ArrTime, WheelsOff, WheelsOn are all "local time: hhmm". FlightDate is the scheduled departure date.
We convert with the IANA zone of each airport (airportsdata package, MIT licence) and daylight
saving applies. Checks on the cleaned 2024 Core 30 table (results/bts_time_check.json):

- N = 2,349,446; CRSDepTime == 2400 occurs 1 times, DepTime == 2400 409 times,
  CRSArrTime == 2400 0 times, ArrTime == 2400 1379 times (midnight at the end of the day; mapped to 00:00 next day).
- Scheduled departure in UTC + DepDelay, read back on the origin clock, equals DepTime for 99.9991% of flights
  (99.9772% of the 13,141 flights on the two daylight-saving changeover days). Arrival: 99.9651%
  (97.2224% on changeover days). So actual times are the same local clock as the schedule, and DepDelay/ArrDelay are the safe way to place actual events in UTC.
- The few mismatches are flights whose delay spans the 02:00 changeover (e.g. DEN 01:46 scheduled, DepDelay 449, DepTime 09:15 on
  2024-03-10): BTS delays are clock differences, so across the spring-forward hour they overstate elapsed time by 60 min. Two nights a year; we accept it.
- Scheduled block time from the UTC conversion: min 0.30 h, median 2.73 h, max 11.83 h;
  132,800 flights have a scheduled arrival clock time earlier than departure in UTC and roll to the next day (red-eyes).
  Implied speed 1st-99th percentile 132-478 mph; 16 flights over 700 mph, 7 with block under 30 min.

## NOAA LCDv2

LCDv2 documentation (LCDv2_documentation.pdf, section 3 and the hourly-table notes): "Times are in Local
Standard Time (LST) and Daylight Saving Time is not used." The DATE column of the v2 CSVs carries no
offset. Checks on all 60 station-years (results/lcd_check.json, src/check_lcd.py):

- The 3-hourly synoptic rows (REPORT_TYPE FM-12), which are taken at fixed UTC hours, sit at the same
  local hours in January and in July at every station (e.g. ATL 01,04,...,22; DEN/PHX/HNL 02,05,...,23).
  If DATE were clock time they would shift by one hour in summer. Matching each FM-12 row to the
  preceding FM-15 row gives a mean temperature difference of 0.0 degC at lag 0 in both months.
- The 2025 feed outage (v1 to v2 switch) ends at the same UTC instant (about 17:52Z on 2025-09-02) at every station once each file's standard offset is applied; 30 files have that 91-92 h gap.
- Surprise: 52 of 60 files skip one hourly (FM-15) row on the spring-forward day and repeat one timestamp
  on the fall-back day. This looks like a daylight-saving signature, but it appears at Phoenix and
  Honolulu too, which never change clocks, so it is a pipeline artifact. The files without it
  (HNL_2024, PHX_2024, DFW_2025, DTW_2025, HNL_2025, IAH_2025, MSP_2025, PHX_2025) simply have an extra missing hour that day. We treat DATE as LST.
- Rule in code (src/cutoff.lcd_to_utc_series): UTC = DATE - standard offset of the station (taken in
  mid-January), the same offset all year. A duplicated timestamp maps to one UTC instant; the later
  row (file order) would overwrite the earlier in a join, which is the conservative direction.
- Units in the v2 download are metric: degC, km (visibility 16.093 = 10 statute miles), m/s, mm, and
  sky-condition heights in hundreds of metres. Some rows carry out-of-range values (max dry bulb
  272, max visibility 177); they will be clipped in the weather join.
- Gaps longer than 6 h in routine reports, 2024: FLL 2 gap(s), longest 697 h; JFK 1 gap(s), longest 22 h; LAS 11 gap(s), longest 64 h; MEM 2 gap(s), longest 48 h; SEA 2 gap(s), longest 10 h; TPA 15 gap(s), longest 64 h.

## The cutoff rule

One function, src/cutoff.before_cutoff: keep events with timestamp strictly before the cutoff; both
sides must be timezone-aware UTC. Week out: no time-stamped information. Two hours out: scheduled
departure (UTC) - 2 h. Morning of: the earlier of 06:00 origin clock time on the flight date and
two hours out. An ambiguous clock time in the repeated fall-back hour takes the earlier (daylight)
reading, so a cutoff can only move earlier, never later. Tests: tests/test_cutoff.py.

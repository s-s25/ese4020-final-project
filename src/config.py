"""Shared constants for the ESE 4020 flight-delay project."""
from pathlib import Path

SEED = 4020
ROOT = Path(__file__).resolve().parents[1]
RAW_BTS = ROOT / "data" / "raw" / "bts"
RAW_LCD = ROOT / "data" / "raw" / "lcd"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"

YEARS = [2024, 2025]
TRAIN_YEAR = 2024
TEST_YEAR = 2025

CORE30 = sorted("ATL BOS BWI CLT DCA DEN DFW DTW EWR FLL HNL IAD IAH JFK LAS LAX LGA "
                "MCO MDW MEM MIA MSP ORD PHL PHX SAN SEA SFO SLC TPA".split())

# NOAA LCDv2 WBAN ids for the Core 30 airports (station names checked by hand).
WBAN = {
    "ATL": "13874", "BOS": "14739", "BWI": "93721", "CLT": "13881", "DCA": "13743",
    "DEN": "03017", "DFW": "03927", "DTW": "94847", "EWR": "14734", "FLL": "12849",
    "HNL": "22521", "IAD": "93738", "IAH": "12960", "JFK": "94789", "LAS": "23169",
    "LAX": "23174", "LGA": "14732", "MCO": "12815", "MDW": "14819", "MEM": "13893",
    "MIA": "12839", "MSP": "14922", "ORD": "94846", "PHL": "13739", "PHX": "23183",
    "SAN": "23188", "SEA": "24233", "SFO": "23234", "SLC": "24127", "TPA": "12842",
}

BTS_URL = ("https://transtats.bts.gov/PREZIP/"
           "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip")
LCD_URL = ("https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/"
           "{year}/LCD_USW000{wban}_{year}.csv")

BTS_COLUMNS = [
    "Year", "Month", "DayofMonth", "DayOfWeek", "FlightDate", "Reporting_Airline",
    "Tail_Number", "Origin", "Dest", "CRSDepTime", "DepTime", "DepDelay",
    "CRSArrTime", "ArrTime", "ArrDelay", "ArrDel15", "Cancelled", "Diverted", "Distance",
]

USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/130.0 Safari/537.36")

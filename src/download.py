"""Download raw BTS on-time zips and NOAA LCDv2 station-year CSVs into data/raw/.

Rerunnable: files that already exist with a sane size are skipped.
Usage: python -m src.download [--only bts|lcd]
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

from src.config import BTS_URL, LCD_URL, RAW_BTS, RAW_LCD, USER_AGENT, WBAN, YEARS

MIN_BYTES = 100_000  # anything smaller is an error page, not data


def fetch(url: str, dest: Path, min_bytes: int = MIN_BYTES) -> str:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return "cached"
    tmp = dest.with_suffix(dest.suffix + f".part{os.getpid()}")  # per-process temp name
    for attempt in range(3):
        try:
            with requests.get(url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if tmp.stat().st_size >= min_bytes:
                os.replace(tmp, dest)
                return "requests"
        except Exception as e:  # noqa: BLE001
            print(f"  requests failed ({e}); trying curl", flush=True)
        rc = subprocess.run(["curl", "-sSL", "-A", USER_AGENT, "-o", str(tmp), url]).returncode
        if rc == 0 and tmp.exists() and tmp.stat().st_size >= min_bytes:
            os.replace(tmp, dest)
            return "curl"
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["bts", "lcd"])
    args = ap.parse_args()
    RAW_BTS.mkdir(parents=True, exist_ok=True)
    RAW_LCD.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.only in (None, "bts"):
        for y in YEARS:
            for m in range(1, 13):
                jobs.append((BTS_URL.format(year=y, month=m), RAW_BTS / f"bts_{y}_{m:02d}.zip", 1_000_000))
    if args.only in (None, "lcd"):
        for y in YEARS:
            for ap_code, wban in WBAN.items():
                jobs.append((LCD_URL.format(year=y, wban=wban), RAW_LCD / f"lcd_{ap_code}_{y}.csv", 100_000))
    for url, dest, mn in jobs:
        t0 = time.time()
        how = fetch(url, dest, mn)
        print(f"{dest.name}: {how} {dest.stat().st_size/1e6:.1f} MB {time.time()-t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())

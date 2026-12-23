# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Fetch the published velocities, the responses and a year of records: one request at a time, with
pauses. Files that are there are kept, so a broken download goes on where it stopped."""
import gzip
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from utah import DATA, MONTHS, PERIODS, STATIONS, chosen_months  # noqa: E402

AGENT = {"User-Agent": "python-client"}  # no machine or user details in requests
AUTHOR = "https://www.ldeo.columbia.edu/~ekstrom/Projects/ANT/USANT15"
ARCHIVE = "https://service.earthscope.org/fdsnws"


def fetch(url, path, check=lambda body: None):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=300) as reply:
                body, status = reply.read(), reply.status
            if status == 204 or not body:  # the archive has nothing for this request
                print("nothing:", path.name, flush=True)
                body = b""
            else:
                check(body)
            break
        except (OSError, EOFError, ValueError) as error:  # URLError and timeouts are OSErrors
            if attempt == 5 or (isinstance(error, urllib.error.HTTPError) and error.code in (400, 403, 404)):
                raise
            print("again:", path.name, type(error).__name__, flush=True)
            time.sleep(20 * attempt)
    part = path.with_name(path.name + ".part")
    part.write_bytes(body)
    part.replace(path)
    print(path.name, len(body), flush=True)
    time.sleep(2)


def whole_records(body):
    if len(body) % 512:  # the archive cuts a reply short when it fails in the middle
        raise ValueError("not whole miniSEED records")


# Each period: all windows, the summers and the winters.
for period in PERIODS:
    for part in ("", "_SUM", "_WIN"):
        name = f"R{period:02.0f}_USANT15{part}.txt.gz"
        fetch(f"{AUTHOR}/{name}", DATA / "published" / name, gzip.decompress)

year = f"starttime={MONTHS[0]:%Y-%m-%d}&endtime={MONTHS[-1] + pd.offsets.MonthBegin():%Y-%m-%d}"
networks, stations = (",".join(sorted(set(part))) for part in zip(*(s.split(".") for s in STATIONS), strict=True))
fetch(f"{ARCHIVE}/station/1/query?net={networks}&sta={stations}&loc=--&cha=LHZ&{year}&level=response",
      DATA / "stations.xml")

for month in chosen_months():
    end = month + pd.offsets.MonthBegin()
    for station in STATIONS:
        net, sta = station.split(".")
        fetch(f"{ARCHIVE}/dataselect/1/query?net={net}&sta={sta}&loc=--&cha=LHZ"
              f"&start={month:%Y-%m-%d}T00:00:00&end={end:%Y-%m-%d}T00:00:00",
              DATA / "records" / f"{month:%Y-%m}" / f"{station}.mseed", whole_records)

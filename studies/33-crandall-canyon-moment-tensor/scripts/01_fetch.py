# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Fetch the records of the two events, three hours before to ten minutes after, and the responses. One
request at a time, with pauses. Files that are there are kept."""
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from case import BEFORE, DATA, EVENTS, STATIONS  # noqa: E402

AGENT = {"User-Agent": "python-client"}  # no machine or user details in requests
ARCHIVE = "https://service.earthscope.org/fdsnws"


def fetch(url, path, check=lambda body: None):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=300) as reply:
                body = reply.read()
            check(body)
            break
        except (OSError, ValueError) as error:  # URLError and timeouts are OSErrors
            if attempt == 5 or (isinstance(error, urllib.error.HTTPError) and error.code in (400, 403, 404)):
                raise
            print("again:", path.name, type(error).__name__, flush=True)
            time.sleep(20 * attempt)
    part = path.with_name(path.name + ".part")
    part.write_bytes(body)
    part.replace(path)
    print(path.name, len(body), flush=True)
    time.sleep(1)


def whole_records(body):
    if not body or len(body) % 512:  # the archive cuts a reply short when it fails in the middle
        raise ValueError("not whole miniSEED records")


for event in EVENTS.itertuples():
    start, end = event.time - pd.Timedelta(seconds=BEFORE), event.time + pd.Timedelta(seconds=600)
    span = f"start={start:%Y-%m-%dT%H:%M:%S}&end={end:%Y-%m-%dT%H:%M:%S}"
    for code in STATIONS[event.event_id]:
        net, sta = code.split(".")
        what = f"net={net}&sta={sta}&loc=--&cha=BH?&{span}"
        folder = DATA / "records" / event.event_id
        fetch(f"{ARCHIVE}/dataselect/1/query?{what}", folder / f"{code}.mseed", whole_records)
        fetch(f"{ARCHIVE}/station/1/query?{what}&level=response", folder / f"{code}.xml")

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Fetch two days of the published catalogs, the network's events with their picks, and the records: one
request at a time, with pauses. Files that are there are kept, so a broken download goes on where it stopped."""

import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from case import BEFORE, DATA, DAYS, DETECT, END, NEAREST, PLACE, QUIET, START, TEMPORARY, TEMPORARY_FROM  # noqa: E402

AGENT = {"User-Agent": "python-client"}  # no machine or user details in requests
SCEDC = "https://service.scedc.caltech.edu"
EARTHSCOPE = "https://service.earthscope.org"


def ask(url, part=None):
    """The reply to a request, or to one for the bytes `part` (first, last) with the length of the file."""
    head = AGENT | ({"Range": f"bytes={part[0]}-{part[1]}"} if part else {})
    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=600) as reply:
                body, length = reply.read(), reply.headers.get("Content-Range", "/0").rsplit("/", 1)[1]
            break
        except OSError as error:  # URLError and timeouts are OSErrors
            if attempt == 5 or (isinstance(error, urllib.error.HTTPError) and error.code in (400, 403, 404)):
                raise
            print("again:", type(error).__name__, flush=True)
            time.sleep(20 * attempt)
    time.sleep(0.3 if part else 1.5)
    return (body, int(length)) if part else body


def keep(path, make):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    body = make()
    part = path.with_name(path.name + ".part")
    part.write_bytes(body)
    part.replace(path)
    print(path.relative_to(DATA), len(body), flush=True)


def lines_between(url, first, last):
    """The lines of a file sorted by time (year, month, day, hour, ...), from `first` to `last`, found by
    halving, so that a megabyte is read and not the file of 100 or 200."""
    _, size = ask(url, (0, 10))

    def when(line):
        year, month, day, hour, minute, second = (float(x) for x in line.split()[:6])
        return pd.Timestamp(int(year), int(month), int(day)) + pd.Timedelta(3600 * hour + 60 * minute + second, "s")

    def place(time_):
        low, high = 0, size - 500
        while high - low > 5000:
            middle = (low + high) // 2
            line = ask(url, (middle, middle + 400))[0].decode().split("\n")[1]
            low, high = (middle, high) if when(line) < time_ else (low, middle)
        return low

    body = ask(url, (place(first), min(place(last) + 6000, size - 1)))[0].decode().split("\n")[1:-1]
    return "\n".join(line for line in body if first <= when(line) < last).encode() + b"\n"


def query(service, kind, **options):
    return f"{service}/fdsnws/{kind}/1/query?" + urllib.parse.urlencode(options, safe="?:,*")


for name in ("qtm_final_12dev.hypo", "qtm_final_9.5dev.hypo"):
    keep(DATA / "published" / name, lambda name=name: lines_between(f"{SCEDC}/ftp/QTMcatalog/{name}", BEFORE, START + pd.Timedelta("2D")))

circle = dict(latitude=PLACE[0], longitude=PLACE[1], maxradius=0.14)
for hour in pd.date_range(START, END, freq="3h", inclusive="left"):
    keep(DATA / "network" / f"{hour:%Y-%m-%dT%H}.xml", lambda hour=hour: ask(query(
        SCEDC, "event", starttime=f"{hour:%Y-%m-%dT%H:%M:%S}", endtime=f"{hour + pd.Timedelta('3h'):%Y-%m-%dT%H:%M:%S}",
        **circle, includearrivals="true", orderby="time-asc")))


def records(station, first, last):
    network, code, band = station.split(".")
    service, location = (EARTHSCOPE, {}) if network == "YN" else (SCEDC, {"loc": "--"})
    body = ask(query(service, "dataselect", net=network, sta=code, **location, cha=f"{band}?",
                     starttime=f"{first:%Y-%m-%dT%H:%M:%S}", endtime=f"{last:%Y-%m-%dT%H:%M:%S}"))
    if not body or len(body) % 512:  # an archive cuts a reply short when it fails in the middle
        raise ValueError(f"{station} {first}: {len(body)} bytes, not whole miniSEED records")
    return body


day = pd.Timedelta("1D")
for station in NEAREST:
    for first in [*([BEFORE] if station in DETECT else []), QUIET, *DAYS]:
        keep(DATA / "records" / f"{first:%Y-%m-%d}" / f"{station}.mseed",
             lambda s=station, a=first: records(s, a, a + day))
for station in TEMPORARY:
    for first in DAYS:
        keep(DATA / "records" / f"{first:%Y-%m-%d}" / f"{station}.mseed",
             lambda s=station, a=first: records(s, max(a, TEMPORARY_FROM), a + day))

for service, stations in ((SCEDC, NEAREST), (EARTHSCOPE, TEMPORARY)):
    networks, codes = (",".join(sorted(set(part))) for part in list(zip(*(s.split(".") for s in stations), strict=True))[:2])
    keep(DATA / "network" / f"stations_{'yn' if service == EARTHSCOPE else 'nearest'}.xml", lambda s=service, n=networks, c=codes: ask(
        query(s, "station", net=n, sta=c, cha="HH?,EH?", level="channel", starttime=f"{START:%Y-%m-%dT%H:%M:%S}", endtime=f"{START + day:%Y-%m-%dT%H:%M:%S}")))

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Fetch the station list, the catalogs, the operator's picks and two days of records: one request at a time, with
pauses. Files that are there are kept, so a broken download goes on where it stopped. A refusal ends the script.

Each file is compared with its checksum in requests/files.txt; one that differs is named, as an archive may change."""

import csv
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # scripts/ (python -I)
from case import DATA, DAYS, MODEL_EVENTS, NATIONAL  # noqa: E402

ARCHIVE = "https://eida.ethz.ch/fdsnws"
EVENTS = "http://coseismiq.ethz.ch:8080/fdsnws/event/1/query"
FIGSHARE = "https://api.figshare.com/v2/articles/"
CATALOGS = ["ISOR_manual", "SED_auto_LQ_ALL", "SED_auto_HQ_ALL", "SED_auto_HQ_MEDD"]
AGENT = {"User-Agent": "python-client"}  # no machine or user details in requests


def ask(url, **options):
    """The reply to a request; None if the archive has nothing."""
    url += "?" + urllib.parse.urlencode(options, safe="?:,*") if options else ""
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=900) as reply:
                body = reply.read()
            break
        except urllib.error.HTTPError as error:
            if error.code == 404:
                body = None
                break
            raise  # a refusal: stop here
        except OSError as error:  # a broken connection
            if attempt == 3:
                raise
            print("again:", type(error).__name__, flush=True)
            time.sleep(30 * attempt)
    time.sleep(5 if "dataselect" in url else 2)
    return body


def keep(name, make):
    path = DATA / name
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    body = make() or b""  # an empty file: the archive has nothing
    part = path.with_name(path.name + ".part")
    part.write_bytes(body)
    part.replace(path)
    print(name, len(body), flush=True)


def published(article, name):
    """A file of an article on figshare."""
    files = json.loads(ask(f"{FIGSHARE}{article}"))["files"]
    return ask(next(f["download_url"] for f in files if f["name"] == name))


keep("stations.xml", lambda: ask(f"{ARCHIVE}/station/1/query", net="2C,OR,VI", cha="HH?,EH?", level="response",
                                 starttime="2018-12-01", endtime="2021-01-31", nodata=404))
keep("figshare/catalogue_manual.csv", lambda: published(19217127, "catalogue_manual.csv"))

for day in DAYS:
    end = f"{pd.Timestamp(day) + pd.Timedelta('1D'):%Y-%m-%d}"
    for name in CATALOGS:
        # the operator's picks come with the events, as XML
        picks = dict(format="xml", includearrivals="true") if name == "ISOR_manual" else dict(format="text")
        keep(f"catalogs/{day}/{name}.{picks['format']}", lambda n=name, d=day, e=end, p=picks: ask(
            EVENTS, starttime=d, endtime=e, contributor=n, nodata=404, **p))

months = pd.date_range(MODEL_EVENTS["start"], MODEL_EVENTS["end"], freq="4MS")
for a, b in zip(months[:-1], months[1:], strict=True):
    keep(f"model_events/{a:%Y-%m-%d}.xml", lambda a=a, b=b: ask(
        EVENTS, starttime=f"{a:%Y-%m-%d}", endtime=f"{b:%Y-%m-%d}", contributor="ISOR_manual", format="xml",
        includearrivals="true", minmagnitude=MODEL_EVENTS["min_magnitude"], nodata=404))

import seis  # noqa: E402
from seis import core  # noqa: E402

table = core.channel_table(seis.read_inventory(DATA / "stations.xml"))
near = table[table.network.isin(["2C", "OR"]) | table.station.isin(NATIONAL)]
for day in DAYS:
    for code, station in sorted({(s.network, s.station) for s in near.itertuples()}):
        keep(f"records/{day}/{code}.{station}.mseed", lambda c=code, s=station, d=day: ask(
            f"{ARCHIVE}/dataselect/1/query", net=c, sta=s, cha="HH?,EH?", starttime=f"{d}T00:00:00",
            endtime=f"{pd.Timestamp(d) + pd.Timedelta('1D'):%Y-%m-%dT%H:%M:%S}", nodata=404))

lists = HERE / "requests" / "files.txt"
if lists.exists():
    changed = [row["file"] for row in csv.DictReader(lists.open()) if (DATA / row["file"]).exists()
               and hashlib.sha256((DATA / row["file"]).read_bytes()).hexdigest() != row["sha256"]]
    print("not as in the study's run:", ", ".join(changed) or "none")

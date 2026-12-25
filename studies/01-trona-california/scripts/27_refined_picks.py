# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""An experiment beside the study: P first motions at the network's (SCSN's) picks left where they are, and
at the same picks moved by `pick.refine`, on the raw records and on one copy filtered causally from 1 to
20 Hz or from 2 to 20 Hz, on which they are then measured too. The call of `pick.polarity` is the study's
(scripts/17_polarity.py): an uncertainty of 0.02 s and no offset. The study keeps the picks as they are.

Every P pick is measured on the station's HHZ record, also one that the network made on another channel;
scripts/17_polarity.py leaves those out. Records too short for two tapers of 1 s are left out of the copies.
These are the network's picks, most of them automatic, and not PhaseNet's.

Writes results/refined_picks.json."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import json
import warnings

import numpy as np
import pandas as pd
import seis
from common import OUT, ROOT, batches, load_tables, tapered
from seis import pick

warnings.simplefilter("ignore")
CALL = dict(overwrite=True, pick_uncertainty=0.02, pick_offset=0.0)
COLUMNS = ["event_id", "network", "station", "location", "channel", "time", "phase_hint", "polarity"]
WAYS = ["positive", "negative"]
LEFT, RAW = "left where they are, the study's records", "refined, raw records"
BANDS = {f"refined, one copy from {lo:g} to 20 Hz": lo for lo in (1.0, 2.0)}
events = pd.read_csv(ROOT / "data/waveform_requests/events.csv").event_id.tolist()
picks = load_tables("tables_clean").select(events).picks
picks = picks[picks.phase_hint == "P"].reset_index(drop=True)
picks = picks.rename(columns={"polarity": "network_polarity"}).assign(polarity="", channel="HHZ", location="")


def seconds(patch):
    t = patch.get_array("time")
    return (t[-1] - t[0]) / np.timedelta64(1, "s")


def signs(records, q):
    return pick.polarity(records, q[COLUMNS].copy(), **CALL).polarity.to_numpy()


parts, short, traces = [], 0, 0
for ids, records in batches():
    q = picks[picks.event_id.isin(ids)]
    raw = seis.Spool(records.select(channel="HHZ")).load()
    out = q[["event_id", "network", "station", "time", "network_polarity", "evaluation_mode"]].copy()
    out[LEFT] = signs(tapered(raw.detrend("time")).tr.filter("highpass", freq=1.0).load(), q)
    long = [p for p in raw if seconds(p) > 2.1]
    traces += sum(p.shape[0] for p in raw)
    short += sum(p.shape[0] for p in raw) - sum(p.shape[0] for p in long)
    copies = {RAW: raw} | {name: seis.Spool(long).detrend("time").taper(time=(1.0, "s")).pass_filter(
        time=(lo, 20.0), zerophase=False).load() for name, lo in BANDS.items()}
    for name, copy in copies.items():
        moved = pick.refine(copy, q[COLUMNS].copy())
        assert (moved.event_id.to_numpy() == q.event_id.to_numpy()).all() and (moved.station.to_numpy() == q.station.to_numpy()).all()
        out[name] = signs(copy, moved)
        out[f"moved {name}"] = (moved.time.to_numpy() - q.time.to_numpy()) / np.timedelta64(1, "s")
    parts.append(out)
    print(len(parts), len(out), flush=True)
table = pd.concat(parts, ignore_index=True)
assert len(table) == len(picks)
NAMES = [LEFT, RAW, *BANDS]
network = table.network_polarity.isin(WAYS)
common = network & table[NAMES].isin(WAYS).all(axis=1)
people = table.evaluation_mode == "manual"


def counts(name, rows):
    both = rows & network & table[name].isin(WAYS)
    return dict(compared=int(both.sum()), same=int((table[name] == table.network_polarity)[both].sum()))


result = dict(
    picks=len(table), by_people=int(people.sum()), automatic=int((~people).sum()), traces=traces, records_too_short_for_the_copies=short,
    ways={name: dict(decided=int(table[name].isin(WAYS).sum()), all=counts(name, network), by_people=counts(name, people),
                     automatic=counts(name, ~people), on_the_picks_that_all_decide=counts(name, common),
                     **({} if name == LEFT else dict(moved_s_5_50_95=[
                         float(x) for x in table[f"moved {name}"].quantile([0.05, 0.5, 0.95]).round(4)])))
          for name in NAMES})
(OUT / "refined_picks.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
table.to_pickle(OUT / "refined_picks.pkl")

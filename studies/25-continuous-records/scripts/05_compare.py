# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Picks and catalogs against the truth.

Writes to results/: pickers.csv (true picks found, false ones, errors in time), picks_by_snr.csv,
stated.csv (are probabilities and uncertainties right), chains.csv (events found, false, split
and merged, the magnitude from which on every bin has 90 % found, and the events that the
shifted picks give), events_by_size.csv, and accuracy.csv and
coverage.csv (the places of the events of PhaseNet and Octo, from the picked and the true times).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import matching  # noqa: E402
import records  # noqa: E402
from synthetic import accuracy, coverage, errors  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
SNR = [0, 2, 5, 20, np.inf]
SIZES = np.arange(0, case.LARGEST + 0.1, 0.5)
truth = pd.read_parquet(RESULTS / "arrivals.parquet")
runs = truth.groupby("hour", sort=False).draw.nunique()  # hours of record in each kind

# --- Picks
parts = []
for (hour, draw, picker), p in pd.read_parquet(RESULTS / "picks.parquet").groupby(["hour", "draw", "picker"], sort=False):
    arrivals = truth[(truth.hour == hour) & (truth.draw == draw)].drop(columns=["hour", "draw"])
    parts.append(matching.match_picks(p, arrivals))
picks = pd.concat(parts, ignore_index=True).rename(columns=dict(phase_hint="phase"))
by = ["hour", "picker", "phase"]
strong = truth[truth.snr >= 5].groupby(["hour", "phase"]).size()
rows = []
for key, g in picks.groupby(by, sort=False):
    ok = g[g["first"]]
    rows.append(dict(zip(by, key), picks=len(g), found=len(ok), again=int(((g.event != "") & ~g["first"]).sum()), found_snr_5=(ok.snr >= 5).sum() / strong[key[0], key[2]],
                     false_per_station_hour=(g.event == "").sum() / runs[key[0]] / len(case.STATIONS), error_median=ok.error.abs().median(),
                     error_worst_tenth=ok.error.abs().quantile(0.9), bias=ok.error.mean()))
pickers = pd.DataFrame(rows)
pickers.round(4).to_csv(RESULTS / "pickers.csv", index=False)

there = truth.assign(snr=matching.rounded(truth.snr, SNR)).groupby(["hour", "phase", "snr"], observed=False).size().rename("arrivals")
got = picks[picks["first"]].assign(snr=lambda t: matching.rounded(t.snr, SNR)).groupby(["picker", "hour", "phase", "snr"], observed=False).size().rename("found")
snr = got.reset_index().merge(there.reset_index(), on=["hour", "phase", "snr"])
snr.assign(share=(snr.found / snr.arrivals).round(4)).to_csv(RESULTS / "picks_by_snr.csv", index=False)

# What the pickers state: a probability, or an uncertainty
main = picks[picks.hour.isin(["quiet", "busy"])]
learned = main[main.picker.isin(["PhaseNet", "EQTransformer"])]
learned = learned.assign(stated=matching.rounded(learned.probability, [0.1, 0.3, 0.45, 0.55, 0.7, 0.9, 1.0]))
a = learned.groupby(["hour", "picker", "phase", "stated"], observed=True).agg(
    picks=("event", "size"), mean_stated=("probability", "mean"), share=("event", lambda e: (e != "").mean())).reset_index()
fp = main[(main.picker == "FilterPicker") & main["first"]]
b = fp.assign(ok=fp.error.abs() <= fp.uncertainty).groupby(["hour", "picker", "phase"]).ok.agg(picks="size", share="mean").reset_index().assign(stated="within the uncertainty")
pd.concat([a, b]).round(4).to_csv(RESULTS / "stated.csv", index=False)

# --- Events
catalog = pd.read_parquet(RESULTS / "catalog.parquet")
RUN = ["hour", "picker", "associator"]
chance = pd.read_csv(RESULTS / "shifted.csv").set_index([*RUN, "draw"]).events
false = catalog[catalog.event == ""].groupby([*RUN, "draw"]).size().reindex(chance.index, fill_value=0)
more = (chance > false).groupby(RUN).sum()  # draws in which the shifted picks give more events than are false
chance = chance.groupby(RUN).mean()
events = truth.drop_duplicates(["hour", "draw", "event"])[["hour", "draw", "event", "mw"]]
events["size"] = matching.rounded(events.mw, SIZES)
chains, sizes = [], []
for (hour, picker, associator), g in catalog.groupby(["hour", "picker", "associator"], sort=False):
    names = dict(hour=hour, picker=picker, associator=associator)
    t = events[events.hour == hour].merge(g[g.event != ""].drop_duplicates(["draw", "event"])[["draw", "event"]], on=["draw", "event"], how="left", indicator="in_catalog")
    t["found"] = t.in_catalog == "both"
    s = t.groupby("size", observed=False).found.agg(events="size", found="sum").reset_index()
    s["share"] = s.found / s.events
    sizes.append(s.assign(**names))
    enough = (s.share >= 0.9) | (s.events == 0)
    above = [enough[i:].all() and s.events[i:].sum() > 0 for i in range(len(s))]
    chains.append(dict(names, hours=runs[hour], events=len(t), found=int(t.found.sum()), false_per_hour=(g.event == "").sum() / runs[hour], shifted_per_hour=chance.get((hour, picker, associator), np.nan),
                       split_per_hour=g.split.sum() / runs[hour], merged_per_hour=g.merged[g.event != ""].sum() / runs[hour], shifted_more_draws=more.get((hour, picker, associator), np.nan),
                       complete_from=SIZES[above.index(True)] if any(above) else np.nan))
chains = pd.DataFrame(chains)
chains.round(3).to_csv(RESULTS / "chains.csv", index=False)
pd.concat(sizes).round(4).to_csv(RESULTS / "events_by_size.csv", index=False)

# --- Places
o = pd.read_parquet(RESULTS / "located.parquet")
o = o[(o.event != "") & ~o.split]
found = []
for (hour, draw, _), g in o.groupby(["hour", "draw", "times"], sort=False):
    e, _, _ = records.truth(hour, draw)
    e["time"] = pd.Timestamp(case.START) + pd.to_timedelta(e.seconds, unit="s")
    found.append(errors(g, e, case.to_xy))
found = pd.concat(found)
found["event"] = found.draw.astype(str) + found.event  # other events in each draw
accuracy(found, ["hour", "times"]).round(1).drop(columns=["horizontal_scatter", "depth_scatter"]).to_csv(RESULTS / "accuracy.csv", index=False)
found["epicentre"], found["depth_ratio"] = found.horizontal_error / found.horizontal_uncertainty, found.depth_error.abs() / found.depth_uncertainty
# The events of a draw share the network's delays and noise: the range is of other draws, not other events.
draws = found.assign(event=found.draw)
pd.concat([coverage(draws, r, ["hour", "times"]).assign(what=w) for w, r in (("epicentre", "epicentre"), ("depth", "depth_ratio"))]).round(4).to_csv(
    RESULTS / "coverage.csv", index=False)
for t in (pickers, chains, pd.read_csv(RESULTS / "accuracy.csv"), pd.read_csv(RESULTS / "coverage.csv"), pd.read_csv(RESULTS / "stated.csv")):
    print(t.round(3).to_string())

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The polarities beside the first motions among the network's P picks, by how long after the network's
pick the study's comes; and three experiments beside the study, with HASH on the polarities of each:
`pick.refine`, with its defaults, on the P picks before `pick.polarity`; and `pick.polarity` with a pick
uncertainty of 0.03 s, not 0.02 s, as seis's guide says to raise it for picks farther from their onsets;
and `pick.refine` and `pick.polarity`, both with their defaults, on one copy of the records, filtered
causally from 1 to 20 Hz.

Writes results/polarity_check.json and results/polarity_pairs.csv."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import seis
from seis import pick, source
import seis.associate.octo as octo
import seis.io as sio
import seis.locate.hypoinverse as hypo
import seis.source.hash as hash

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/lahabra-pipeline"
MAIN = 15481673
LATE = 0.04  # s
SEEDS = 40

# --- The study's own polarities, as scripts/02_catalog.py made them -----------------------------
stages = json.loads((OUT / "stages.json").read_text())
inv = seis.read_inventory(DATA / "stations.xml")
z, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = seis.LayeredModel(depth_min=z, vp=vp, vs=vp / 1.73)
picks = pd.read_csv(OUT / "picks.csv", keep_default_na=False, dtype={"location": str}, parse_dates=["time"],
                    usecols=["resource_id", "network", "station", "location", "channel", "phase_hint", "time"])
located = hypo.locate(octo.associate(picks, inv, model, **stages["octo"]).catalog, inv, model).catalog
st = seis.spool(DATA / "waveforms.mseed").select(channel="*Z")
CALL = dict(pick_uncertainty=0.02, pick_offset=0.0)
polar = pick.polarity(st, located, **CALL)
assert polar.picks[["event_id", "station", "time", "phase_hint", "polarity"]].to_csv(index=False) == (
    OUT / "polarity.csv").read_text()

# --- The same call at the picks `pick.refine` moves ----------------------------------------------
p = polar.picks.phase_hint == "P"
# The P picks are on the verticals; PhaseNet's have the channel without its component.
onsets = polar.picks.loc[p, ["network", "station", "location", "channel", "time", "phase_hint"]].assign(channel="HHZ")
refined = pick.refine(st, onsets)
assert len(refined) == len(onsets)
signs = pick.polarity(st, refined.assign(polarity=None), overwrite=True, **CALL)
assert len(signs) == len(onsets)
table = polar.picks.copy()
table.loc[p, "polarity"] = signs.polarity.to_numpy()
polar_refined = polar.replace(picks=table)

# --- The study's picks with a pick uncertainty of 0.03 s ----------------------------------------
polar_wider = pick.polarity(st, located, **CALL | dict(pick_uncertainty=0.03))
assert (polar_wider.picks.resource_id == polar.picks.resource_id).all()

# --- Refined and measured on one filtered copy of the records -------------------------------------
copy = st.detrend("time").taper(time=(1.0, "s")).pass_filter(time=(1.0, 20.0), zerophase=False).load()
refined_copy = pick.refine(copy, onsets)
assert len(refined_copy) == len(onsets)
signs_copy, signs_copy_study = (
    pick.polarity(copy, refined_copy.assign(polarity=None), overwrite=True, **call) for call in ({}, CALL))
assert len(signs_copy) == len(signs_copy_study) == len(onsets)
table = polar.picks.copy()
table.loc[p, "polarity"] = signs_copy.polarity.to_numpy()
polar_copy = polar.replace(picks=table)

# --- Beside the network's first motions: one P pick for each event and station ------------------
matched = pd.read_csv(OUT / "comparison.csv", index_col="id").dropna(subset=["event_id"])
network = sio.read_events(DATA / "scsn_events.xml").picks.query("phase_hint == 'P' and network == 'CI'")
network = network.assign(event_id=network.event_id.str.split("=").str[-1].astype(int).map(matched.event_id),
                         other=network.channel != "HHZ").dropna(subset=["event_id"])
network = network.sort_values("other", kind="stable").drop_duplicates(["event_id", "station"])
ours = polar.picks[p].assign(refined_time=refined.time.to_numpy(), refined=signs.polarity.to_numpy(),
                          wider=polar_wider.picks.polarity[p].to_numpy(),
                          one_copy_time=refined_copy.time.to_numpy(), one_copy=signs_copy.polarity.to_numpy(),
                          one_copy_study_call=signs_copy_study.polarity.to_numpy())
ours = ours.sort_values(["event_id", "station", "location"]).drop_duplicates(["event_id", "station"])
pairs = ours.merge(network, on=["event_id", "station"], suffixes=("", "_network"))
pairs["after_network"] = (pairs.time - pairs.time_network).dt.total_seconds()
pairs = pairs[["event_id", "station", "time", "time_network", "after_network", "refined_time", "polarity", "refined", "wider",
               "polarity_network", "evaluation_mode_network", "one_copy_time", "one_copy", "one_copy_study_call"]]
pairs.to_csv(OUT / "polarity_pairs.csv", index=False)
WAYS = ["positive", "negative"]


def beside_network(column, rows):
    decided = rows[rows[column].isin(WAYS)]
    both = decided[decided.polarity_network.isin(WAYS)]
    same = int((both[column] == both.polarity_network).sum())
    return dict(picks=len(rows), decided=len(decided), compared=len(both), same=same, differ=len(both) - same,
                share_same=same / len(both))


late = pairs.after_network > LATE

# --- HASH on both, over the same seeds ----------------------------------------------------------
graded = matched.dropna(subset=["grade"]).reset_index().set_index("event_id")


def rotations(catalog):
    """The median and the 10th and 90th percentiles over the seeds of the three rotations of the study."""
    rows = []
    for seed in range(SEEDS):
        m = hash.focal_mechanisms(catalog, inv, model, seed=seed, **stages["hash"]).catalog.focal_mechanisms
        m = m.query("preferred").set_index("event_id").join(graded[["id", "grade", "strike", "dip", "rake"]], how="inner")
        angle = pd.Series(source.kagan_angle(*(m[c].to_numpy(float) for c in (
            "strike_1", "dip_1", "rake_1", "strike", "dip", "rake"))), index=m.id)
        main, bc = m.id.to_numpy() == MAIN, m.grade.isin(["B", "C"]).to_numpy()
        rows.append(dict(mainshock=float(angle[main].iloc[0]), other_bc=float(angle[bc & ~main].median()),
                         d=float(angle[(m.grade == "D").to_numpy()].median()), events=[int((bc & ~main).sum()), int((m.grade == "D").sum())]))
    out = {k: dict(seed_0=rows[0][k], median=float(np.median([r[k] for r in rows])),
                   p10=float(np.percentile([r[k] for r in rows], 10)), p90=float(np.percentile([r[k] for r in rows], 90)))
           for k in ("mainshock", "other_bc", "d")}
    return dict(out, events=dict(zip(("other_bc", "d"), rows[0]["events"])))


def counts(column):
    return dict(all=beside_network(column, pairs), later=beside_network(column, pairs[late]),
                others=beside_network(column, pairs[~late]))


def tested(call, column, catalog):
    return dict(call=call, **counts(column), rotations=rotations(catalog))


def on_common_picks(*columns):
    """The picks to which every one of these and the network give a first motion: how many are the network's."""
    common = pairs[pairs[[*columns, "polarity_network"]].isin(WAYS).all(axis=1)]
    same = {c: common[c] == common.polarity_network for c in columns}
    return dict(compared=len(common), same={c: int(v.sum()) for c, v in same.items()},
                only_this_one_same={c: int((v & (sum(same.values()) == 1)).sum()) for c, v in same.items()})


result = dict(
    note="one P pick for each event and station that both have in the matched events; later: the study's own pick more "
         "than later_than_s after the network's, in every variant; compared: the picks for which the network has a "
         "first motion too; the network's first motions and times are no truth",
    later_than_s=LATE, seeds=SEEDS,
    study=tested("pick.polarity(records, catalog, pick_uncertainty=0.02, pick_offset=0.0)", "polarity", polar),
    refined=tested("pick.refine(records, picks), then the study's call", "refined", polar_refined),
    wider=tested("the study's call with pick_uncertainty=0.03", "wider", polar_wider),
    one_copy=tested('copy = records.detrend("time").taper(time=(1.0, "s")).pass_filter(time=(1.0, 20.0), zerophase=False); '
                    "pick.polarity(copy, pick.refine(copy, picks), overwrite=True)", "one_copy", polar_copy),
    one_copy_study_call=dict(call="as one_copy, with the pick_uncertainty and pick_offset of the study's call",
                             **counts("one_copy_study_call")),
    common_picks={" and ".join(c): on_common_picks(*c) for c in (
        ("one_copy", "polarity"), ("one_copy", "refined"), ("one_copy", "wider"),
        ("one_copy", "polarity", "refined", "wider"))})
(OUT / "polarity_check.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=1))

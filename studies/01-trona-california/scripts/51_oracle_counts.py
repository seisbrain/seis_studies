# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Counts of the oracles' tables that the page quotes and no other script wrote: how the Hypoinverse
events pass the sequence of checks of scripts/40_oracle_hypoinverse.py, strictly or by the rule for
iterations that diverge; how many HypoDD events are outside the tolerances of seis's tests; the depth tail
between the two relocators; the side to which the zone dips at 0 km along the profile; and the spectral fits that only one program accepts.

Reads the CSVs of scripts 40, 45, 46 and 48 and writes results/oracle_counts.json."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import json

import numpy as np
import pandas as pd
from common import OUT, rotate, xy
from obspy.geodetics import gps2dist_azimuth

out = {}

# --- Hypoinverse ---------------------------------------------------------------------------------------------
h = pd.read_csv(OUT / "oracle_hypoinverse.csv", low_memory=False)
modes = {m: g.set_index("comcat_id") for m, g in h.groupby("mode")}
own, layers = modes["seis"], modes["seis in the original's layers"]
inside = own.within
by_layers = layers.loc[own.index[own.explanation == "the original's layers"]]
rule = by_layers.index[~by_layers.within]
last = modes["seis on the original's files, legacy mode, against the double-precision original"]
files, legacy = modes["seis on the original's files"], modes["seis on the original's files, legacy mode"]
checks = {}  # the mode in which an event first passes, and whether strictly
for cause, mode in (("the original's layers", layers), ("the original's layers and the files' rounding", files),
                    ("these and the other deviations legacy mode reverts", legacy), ("the original's precision", last)):
    first = mode.loc[own.index[own.explanation == cause]]
    assert (first.within | first.diverged).all(), cause
    checks[cause] = dict(events=len(first), strictly=int(first.within.sum()), by_the_rule=int((~first.within).sum()))
bad = last[~last.within & ~last.diverged]
out["hypoinverse"] = dict(
    checks=checks, within=int(inside.sum()), beyond=int((~inside).sum()),
    median_of_those_within=dict(epicentre_m=float(own.epicentre_km[inside].median() * 1000), depth_m=float(own.depth_below_sea_level_km[inside].median() * 1000)),
    in_the_original_layers=dict(events=len(by_layers), within=int(by_layers.within.sum()), only_by_the_rule_for_divergence=len(rule),
                                of_these_the_rule_holds_before_the_layers_change=int(own.diverged[rule].sum())),
    legacy_against_double_precision_beyond_both={i: dict(epicentre_m=float(r.epicentre_km * 1000), depth_m=float(r.depth_below_sea_level_km * 1000),
                                                         rule_broken=str(r.rule_broken)) for i, r in bad.iterrows()})


# --- HypoDD: tolerances of seis's tests, and events far apart ------------------------------------------------------------
def apart(t, a, b, ca="", cb=""):
    """Horizontal and vertical distances (m) between two sets of places of a table, by event."""
    p, q = ([f"{c} ({x})" for c in ("latitude", "longitude", "depth")] for x in (a, b))
    t = t.dropna(subset=p + q)
    flat = [gps2dist_azimuth(*r)[0] for r in t[[*p[:2], *q[:2]]].to_numpy()]
    return pd.DataFrame(dict(horizontal=flat, depth=(t[p[2]] - t[q[2]]).abs()), index=t.index)


d = pd.read_csv(OUT / "oracle_hypodd_events.csv").set_index("event_id")
pairs = {"seis and hypoDD": apart(d, "seis", "original"), "the two builds of hypoDD": apart(d, "original", "double-precision original")}
far = {k: set(v.index[(v.horizontal > 100) | (v.depth > 100)]) for k, v in pairs.items()}
v = pairs["seis and hypoDD"]
out["hypodd"] = dict(
    in_both=len(v), outside_the_tolerances=int(((v.horizontal >= 0.75) | (v.depth >= 2.05)).sum()),
    more_than_200_m_or_1_km_in_depth=int(((v.horizontal > 200) | (v.depth > 1000)).sum()),
    more_than_100_m=dict({k: len(x) for k, x in far.items()}, both_of_them=len(set.intersection(*far.values()))))

# --- The depth tail between seis's HypoDD and GrowClust -------------------------------------------------------------------
g = pd.read_csv(OUT / "oracle_growclust_events.csv").set_index("event_id")
g = g[g["cluster_size (seis)"] > 1]
z = (d["depth (seis)"].dropna() - g["depth (seis)"]).dropna()
out["hypodd_minus_growclust_depth"] = dict(
    events=len(z), median_m=float(z.median()), median_absolute_m=float(z.abs().median()), more_than_2_km=int((z.abs() > 2000).sum()),
    largest_km=float(z.abs().max() / 1000), largest_at=z.abs().idxmax())

# --- The dip of the zone at 0 km along the profile (scripts/18_relocation_figures.py) without what the figure hides -------------
s = d.dropna(subset=["depth (seis)"])
x, y = xy(s["latitude (seis)"], s["longitude (seis)"])
centre = xy(35.73, -117.56)
along, across = rotate(x - centre[0], y - centre[1], 145.0)
p = pd.DataFrame(dict(along=np.asarray(along), across=np.asarray(across), z=s["depth (seis)"].to_numpy() / 1000))
p = p[(p.along.abs() < 4) & (p.across.abs() < 4)]


def dip(q):
    slope = np.polyfit(q.z, q.across, 1)[0]
    return dict(events=len(q), apparent_dip_deg=round(float(np.degrees(np.arctan2(1, abs(slope)))), 1), dips_to="SW" if slope > 0 else "NE")


kept = json.loads((OUT / "relocator_comparison.json").read_text())["section_HypoDD_+0"]
assert dip(p)["events"] == kept["n"] and dip(p)["dips_to"] == kept["dips_to"]
out["hypodd_section_at_0_km"] = dict(all_depths=dip(p), above_14_km=dip(p[p.z <= 14]))

# --- Spectral fits that one program accepts alone ---------------------------------------------------------------------------
f = pd.read_csv(OUT / "oracle_source_fits.csv")
theirs, ours = f.oracle_status == "fitted", f.status == 0
out["fits_of_one_program_alone"] = dict(
    seis=int((ours & ~theirs).sum()), seis_of_these_without_a_misfit_of_sourcespec=int((ours & ~theirs & f.misfit_ratio.isna()).sum()),
    sourcespec=int((theirs & ~ours).sum()), sourcespec_at_seis_bound_of_fc=int((theirs & (f.status == 4)).sum()))
(OUT / "oracle_counts.json").write_text(json.dumps(out, indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)) + "\n")
print(json.dumps(out, indent=1, default=str))

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Second opinions on the same inputs: SeisLib's phase velocities from our stack of the whole year, and
the curves of our profiles by srfdis96 of Computer Programs in Seismology. Written to
results/oracle_{seislib,srfdis96}.csv and results/oracle_seislib.json."""
import json
import os
import pickle
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import seis
import seis.waveform as wf
from seis import surface

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from published import against, blank, published, scatter, tidy  # noqa: E402
from utah import DATA, MEASURED, OUT, PERIODS, chosen_months, pair_name, song  # noqa: E402

# ---- SeisLib. The stack is the one that 03_measure.py measured: its curves come out again.
months = [OUT / "stacks" / f"{m:%Y-%m}.pickle" for m in chosen_months()]
stack = wf.stack(seis.Spool([pickle.loads(m.read_bytes()) for m in months]))[0]
inventory = seis.read_inventory(DATA / "stations.xml")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # those of 03_measure.py, kept in results/warnings.csv
    again = surface.measure_dispersion(stack, PERIODS, stations=inventory, velocity_model=song())
ours = pd.read_csv(MEASURED / "velocities.csv").query("run == 'defaults'")
assert np.allclose(again.velocity, ours.velocity, atol=0.006), "not the stack that was measured"

ids = [i.split("..")[0] for i in stack.get_array("seed_id").tolist()]
sources = [i.split("..")[0] for i in stack.get_array("source_seed_id").tolist()]
where = inventory.channels.drop_duplicates("station").set_index("station")
zero = stack.data.shape[1] // 2
pairs, lags, distance = [], [], []
for j, a in enumerate(sources):
    for i, b in enumerate(ids):
        if a < b:
            x = stack.data[i, :, j]
            both = (x + x[::-1]) / 2
            ends = where.loc[[a.split(".")[1], b.split(".")[1]], ["latitude", "longitude"]].to_numpy().ravel()
            pairs.append(pair_name(a, b))
            lags.append(np.r_[both[zero:], both[:zero]])
            distance.append(float(seis.core.geo.gps2dist_azimuth(*ends)[0]) / 1000)
grid = np.geomspace(4.0, 50.0, 60)
curve = surface.dispersion(song(), grid).query("velocity_type == 'phase'")
given, made = MEASURED / "seislib.npz", MEASURED / "seislib.csv"
np.savez(given, pairs=pairs, lags=lags, distance=distance, periods=PERIODS,
         reference_periods=grid, reference_velocities=curve.velocity / 1000)
subprocess.run([os.environ["SEIS_DISPERSION_PYTHON"], "-I", Path(__file__).with_name("run_seislib.py"), given, made], check=True)
seislib = pd.read_csv(made).merge(pd.DataFrame(dict(pair=pairs, distance=1000 * np.array(distance))), on="pair")

theirs = published()
phase = ours[(ours.velocity_type == "phase") & ours.cycles_settled]
keys = ["pair", "period"]
s = against(seislib, theirs).merge(phase[[*keys, "velocity"]], on=keys, how="left", suffixes=("", "_seis"))
u = against(phase, theirs)[[*keys, "difference"]].rename(columns=dict(difference="seis_difference"))
s = s.merge(u, on=keys, how="left")
s["apart"] = 100 * (s.velocity / s.velocity_seis - 1)
rows = []
for period in [*PERIODS, "all"]:
    here = s if period == "all" else s[s.period == period]
    shared, alone = here[here.velocity_seis.notna()], here[here.velocity_seis.isna()]
    rows.append(dict(
        period=period, n_published=len(theirs) if period == "all" else (theirs.period == period).sum(), n_seislib=len(here),
        n_both=len(shared), median_from_seis=shared.apart.median(), scatter_from_seis=scatter(shared.apart),
        n_off_both=shared.off.sum(),
        seislib_median=shared.difference.median(), seislib_scatter=scatter(shared.difference),
        seis_median=shared.seis_difference.median(), seis_scatter=scatter(shared.seis_difference),
        n_alone=len(alone), n_off_alone=alone.off.sum(),
        alone_median_without_off=alone[~alone.off].difference.median(),
        alone_scatter_without_off=scatter(alone[~alone.off].difference),
    ))
table = blank(pd.DataFrame(rows), "n_both", ["median_from_seis", "scatter_from_seis", "seislib_median", "seislib_scatter", "seis_median", "seis_scatter"])
table = blank(table, "n_alone", ["alone_median_without_off", "alone_scatter_without_off"])
tidy(table).to_csv(OUT / "oracle_seislib.csv", index=False)
print(table.round(2).to_string(index=False))

shared = s[s.velocity_seis.notna()]
unsettled = against(ours[(ours.velocity_type == "phase") & ~ours.cycles_settled], theirs)
unsettled = unsettled.merge(s[[*keys, "off"]], on=keys, suffixes=("", "_seislib"))
every = against(ours[ours.velocity_type == "phase"], theirs).merge(s, on=keys, suffixes=("_ours", "_seislib"))
nearer = every.difference_ours.abs() < every.difference_seislib.abs()
summary = dict(
    n_both_with_unsettled=len(every), n_seis_nearer_to_published_with_unsettled=int(nearer.sum()),
    n_both=len(shared), n_within_1_percent_of_seis=int((shared.apart.abs() <= 1).sum()),
    n_within_2_percent_of_seis=int((shared.apart.abs() <= 2).sum()),
    n_seis_nearer_to_published=int((shared.seis_difference.abs() < shared.difference.abs()).sum()),
    n_seislib=len(s), n_seislib_off=int(s.off.sum()), share_seislib_within_1=round(float((s.difference.abs() <= 1).mean()), 4),
    n_unsettled_both=len(unsettled), n_unsettled_seis_off=int(unsettled.off.sum()),
    n_unsettled_seislib_off=int(unsettled.off_seislib.sum()),
)
(OUT / "oracle_seislib.json").write_text(json.dumps(summary, indent=1) + "\n")
print(summary)

# ---- srfdis96: the curves that our profiles predict
from seis.test.reference import surface as cps  # noqa: E402  (runs the original, computes nothing itself)

profiles, means = pd.read_csv(OUT / "profiles.csv"), pd.read_csv(OUT / "mean_curves.csv")
rows = []
for (of, start), layers in profiles.groupby(["of", "start"], sort=False):
    predicted = means[(means.of == of) & (means.start == start)]
    layers = layers.rename(columns=dict(depth="top"))[["top", "vp", "vs", "density"]].reset_index(drop=True)
    # with srfdrr96, which corrects the velocities of the flattened layers for the sphere
    original = cps.sensitivity(layers, predicted.period.to_numpy(), spherical=True).query("velocity_type == 'phase'")
    original = original.drop_duplicates("period").velocity.to_numpy()
    off = predicted.predicted.to_numpy() / original - 1
    # the same without the rounding of mean_curves.csv
    again = surface.dispersion(layers.rename(columns=dict(top="depth")), predicted.period.to_numpy(), settings={"spherical": True})
    unrounded = again.query("velocity_type == 'phase'").velocity.to_numpy() / original - 1
    rows.append(dict(of=of, start=start, n_periods=len(off), largest_difference_percent=100 * np.abs(off).max(),
                     largest_without_rounding_percent=100 * np.abs(unrounded).max()))
pd.DataFrame(rows).round(6).to_csv(OUT / "oracle_srfdis96.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))

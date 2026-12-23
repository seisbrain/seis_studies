# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: the original hypoDD and GrowClust on the first draw, for each of the 8 runs.

Both get the inputs that seis's version got: the same first locations, model and differential
times. The original hypoDD is a black box: its source is not read.

Writes results/oracle_faults.csv (the page's numbers from each program), oracle_events.csv (how far
each event is from seis's place, once the shift of all is taken off both; HypoDD's stated errors,
seis's over the original's) and oracle_stated.csv (how often each program's stated errors of HypoDD
hold the truth).
"""

import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measures  # noqa: E402
import relocating  # noqa: E402
import seis.io as sio  # noqa: E402
import seis.locate.hypodd as hdd  # noqa: E402
from seis import locate  # noqa: E402
from seis.core import to_obspy  # noqa: E402
from seis.core._relative import event_numbers  # noqa: E402
from seis.test.reference import growclust as ref_grow  # noqa: E402
from seis.test.reference import hypodd as ref_hdd  # noqa: E402
from seis.test.reference.growclust.core import read_catalog  # noqa: E402
from seis.test.reference.hypodd.core import _read_reloc  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
if not all((Path(os.environ.get("SEIS_BIN_DIR", "")) / p).is_file() for p in ("growclust", "hypoDD")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs, built with SEIS_HYPODD=ON (REPRODUCE.md)")
warnings.simplefilter("ignore")
events = pd.read_csv(STUDY / "results" / "events.csv", parse_dates=["time"])
stations = pd.read_csv(STUDY / "results" / "stations.csv")
tables = sio.read_events(STUDY / "data" / "picks-01.xml")
delays = pd.read_csv(STUDY / "data" / "delays-01.csv")


def original(program, located, model, given):
    """What the original program writes, in the columns of seis's tables."""
    objects = to_obspy(located)
    names = {number: event for event, number in event_numbers(objects).items()}
    start = located.origins[located.origins.preferred].set_index("event_id")
    with tempfile.TemporaryDirectory() as work:
        if program == "hypodd":
            rows = hdd.ph2dt_differential_times(located, stations)
            ref_hdd.relocate(objects, stations, model, catalog_dt=rows, cross_dt=given, workdir=work)
            out = _read_reloc(Path(work) / "hypoDD.reloc")
            wide = np.sqrt(-2 * np.log(0.05)) / 1.96  # of the error in each direction, to hold 95 % of a plane
            out = out.assign(event_id=out.number.map(names), relocated=True, depth_uncertainty=out.z_error,
                             horizontal_uncertainty=out[["x_error", "y_error"]].max(axis=1) * wide)
        else:
            rows = locate.catalog_differential_times(located)
            if given is not None:
                rows = pd.concat([rows, given], ignore_index=True)
            ref_grow.relocate(objects, stations, model, differential_times=rows, fill_cc=relocating.fill_cc(given), workdir=work)
            out = read_catalog(Path(work) / "out.growclust_cat")
            out = out.assign(event_id=out.evid.map(names), relocated=out.n_branch > 1)
    keep = [c for c in ("latitude", "longitude", "depth", "relocated", "cluster", "horizontal_uncertainty", "depth_uncertainty") if c in out]
    out = out.set_index("event_id")[keep].reindex(start.index)
    out["depth"] *= 1000.0
    return out.assign(relocated=out.relocated.eq(True), time=start.time).reset_index()


out = []
for model_name in case.given_models():
    model = relocating.layered(model_name)
    located = relocating.first_locations(tables, stations, model)
    measured = relocating.measured_delays(delays, located, 1)
    for name, pair in case.CASES.items():
        some = relocating.some_of(located, pair, events)
        both = measured.event_id_1.isin(some.events.event_id) & measured.event_id_2.isin(some.events.event_id)
        for data, given in (("picks", None), ("picks and delays", measured[both])):
            for program in relocating.PROGRAMS:
                labels = dict(case=name, model=model_name, data=data, program=program)
                out.append(relocating.rows(relocating.relocate(program, some, stations, model, given), **labels, by="seis"))
                out.append(relocating.rows(original(program, some, model, given), **labels, by="original"))
out = pd.concat(out, ignore_index=True)
table = pd.concat([measures.relative(g, events).assign(by=who) for who, g in out.groupby("by", sort=False)], ignore_index=True)
found = pd.concat([measures.faults(g).assign(by=who) for who, g in table.groupby("by", sort=False)], ignore_index=True)
found.round(4).to_csv(STUDY / "results" / "oracle_faults.csv", index=False)

by = ["case", "model", "data", "program", "event"]
ours, theirs = (table[table.by == s].set_index(by) for s in ("seis", "original"))
theirs = theirs.loc[ours.index]
apart = pd.DataFrame(dict(
    horizontal=np.hypot(ours.east_error - theirs.east_error, ours.north_error - theirs.north_error),
    depth=(ours.depth_error - theirs.depth_error).abs(), seis_relocated=ours.relocated, original_relocated=theirs.relocated,
    **{f"{c}_ratio": ours[c] / theirs[c] for c in ("horizontal_uncertainty", "depth_uncertainty")}))
apart.round(4).reset_index().to_csv(STUDY / "results" / "oracle_events.csv", index=False)
hypodd = table[(table.program == "hypodd") & table.relocated]
stated = hypodd.assign(depth_in=hypodd.depth_error.abs() <= hypodd.depth_uncertainty, epicentre_in=hypodd.horizontal_error <= hypodd.horizontal_uncertainty)
stated = stated.groupby(["case", "model", "data", "by"], sort=False)[["epicentre_in", "depth_in"]].mean().reset_index()
stated.round(4).to_csv(STUDY / "results" / "oracle_stated.csv", index=False)
print(stated.round(3).to_string())
print(apart.filter(like="ratio").groupby(by[:-1], sort=False).describe(percentiles=[0.5]).round(4).to_string())
print(found[measures.RUN[:-1] + ["by", "distance", "own_fault", "lost", "other_clusters"]].round(3).to_string())
print(apart.groupby(by[:-1], sort=False)[["horizontal", "depth"]].describe(percentiles=[0.5, 0.9]).round(1).to_string())

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: the original hypoDD and GrowClust on the first draw, for each of the 8 runs.

Both get the inputs that seis's version got: the same first locations, model and differential
times. The original hypoDD is a black box: its source is not read. Experiments test why they differ:
both originals compiled in double precision (GrowClust by scripts/39_build_growclust_f64.sh, hypoDD
as REPRODUCE.md says); seis's GrowClust with the model rounded as the original rounds it, velocities
to 0.1 m/s and layer tops to whole metres below the mean elevation of the stations; HypoDD with the
picks alone in the mean model whose layer tops are moved 1 km away from the events; and seis's
GrowClust with other seeds, which change the resampling behind its stated errors. (With an `iseed`
other than 0 the original draws the same number again and again.)

Writes results/oracle_faults.csv (the page's numbers from each program), oracle_events.csv (how far
each event is from seis's place, once the shift of all is taken off both), oracle_summary.csv (the
same for each run, with whether it is within TOLERANCE and the depth errors against the truth; in both
`seis_...` is of the program in the column `of`, `original_...` of the one in `by`) and
oracle_stated.csv (how often each program's stated errors hold the truth).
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
import seis  # noqa: E402
import seis.io as sio  # noqa: E402
import seis.locate.hypodd as hdd  # noqa: E402
from seis import locate  # noqa: E402
from seis.core import to_catalog  # noqa: E402
from seis.core._relative import event_numbers  # noqa: E402
from seis.test.reference import growclust as ref_grow  # noqa: E402
from seis.test.reference import hypodd as ref_hdd  # noqa: E402
from seis.test.reference.growclust.core import read_catalog  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
if not all((Path(os.environ.get("SEIS_BIN_DIR", "")) / p).is_file() for p in ("growclust", "hypoDD")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs, built with SEIS_HYPODD=ON (REPRODUCE.md)")
F64 = STUDY / "build" / "growclust_f64"
if not (F64 / "growclust_f64").is_file():
    raise SystemExit("build GrowClust in double precision first: scripts/39_build_growclust_f64.sh")
HYPODD_F64 = Path(os.environ.get("HYPODD_F64_BIN_DIR", ""))
if not (HYPODD_F64 / "hypoDD").is_file():
    raise SystemExit("set HYPODD_F64_BIN_DIR to the build of hypoDD in double precision (REPRODUCE.md)")
#: m, horizontally and in depth: what seis's own tests against the originals allow for made-up events
#: (their PORTING.md): the largest difference with HypoDD (SVD, relative places), and with GrowClust the
#: one that 90 % of the events stay below; both ask for the same events relocated
TOLERANCE = {"hypodd": ("largest", 0.82, 1.05), "growclust": ("90 %", 10.0, 20.0)}
OTHER_SEEDS = (1, 2, 3, 4)  # of the resampling in seis's GrowClust; the study's is the default, 0
AWAY = {5500.0: 4500.0, 8000.0: 9000.0}  # the two layer tops at the events' depths, and where they go
warnings.simplefilter("ignore")
events = pd.read_csv(STUDY / "results" / "events.csv", parse_dates=["time"])
stations = pd.read_csv(STUDY / "results" / "stations.csv")
tables = sio.read_events(STUDY / "data" / "picks-01.xml")
delays = pd.read_csv(STUDY / "data" / "delays-01.csv")


def original(program, located, model, given, n_bootstrap=0):
    """What the original program writes, in the columns of seis's tables (m)."""
    objects = to_catalog(located)
    names = {number: event for event, number in event_numbers(objects).items()}
    start = located.origins[located.origins.preferred].set_index("event_id")
    with tempfile.TemporaryDirectory() as work:
        if program == "hypodd":
            rows = hdd.ph2dt_differential_times(located, stations)
            ref_hdd.relocate(objects, stations, model, catalog_dt=rows, cross_dt=given, workdir=work)
            out = hdd.io.read_reloc(Path(work) / "hypoDD.reloc")
            wide = np.sqrt(-2 * np.log(0.05)) / 1.96  # of the error in each direction, to hold 95 % of a plane
            out = out.assign(event_id=out.id.map(names), relocated=True, depth_uncertainty=out.z_error,
                             max_horizontal_uncertainty=out.x_error * wide, min_horizontal_uncertainty=out.y_error * wide,
                             azimuth_max_horizontal_uncertainty=90.0)
        else:
            rows = locate.catalog_differential_times(located)
            if given is not None:
                rows = pd.concat([rows, given], ignore_index=True)
            try:
                ref_grow.relocate(objects, stations, model, differential_times=rows, fill_cc=relocating.fill_cc(given), n_bootstrap=n_bootstrap, workdir=work)
            except ValueError as error:
                # Where a new origin time passes midnight the original writes a day 32 (PORTING.md, deviation 24),
                # at which seis's wrapper stops once the run is over. The file is whole; its times are not used here.
                # https://github.com/seisbrain/seis/issues/290
                if "day 32 must be in range" not in str(error):
                    raise
            out = read_catalog(Path(work) / "out.growclust_cat")
            out = out.assign(event_id=out.evid.map(names), relocated=out.n_branch > 1, depth=1000 * out.depth, depth_uncertainty=1000 * out.ez if n_bootstrap else np.nan)
    keep = [c for c in ("latitude", "longitude", "depth", "relocated", "cluster", *relocating.STATED) if c in out]
    out = out.set_index("event_id")[keep].reindex(start.index)
    return out.assign(relocated=out.relocated.eq(True), time=start.time).reset_index()


def double_precision(program, located, model, given):
    """The original program, compiled in double precision."""
    usual = os.environ["SEIS_BIN_DIR"]
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "growclust").symlink_to(F64 / "growclust_f64")
        (Path(folder) / "hypoDD").symlink_to(HYPODD_F64 / "hypoDD")
        os.environ["SEIS_BIN_DIR"] = folder
        try:
            return original(program, located, model, given)
        finally:
            os.environ["SEIS_BIN_DIR"] = usual


def rounded(name):
    """The model as the original GrowClust keeps it."""
    tops, vp, vs = case.given_models()[name]
    datum = stations.elevation.mean()
    below = np.r_[tops[0], (tops[1:] + datum).round() - datum]
    return seis.LayeredModel(depth_min=below, vp=vp.round(1), vs=vs.round(1))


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
                n = relocating.N_BOOTSTRAP[model_name]
                out.append(relocating.rows(relocating.relocate(program, some, stations, model, given, n), **labels, by="seis"))
                out.append(relocating.rows(original(program, some, model, given, n), **labels, by="original"))
                out.append(relocating.rows(double_precision(program, some, model, given), **labels, by="double precision"))
                if program == "growclust":
                    for seed in OTHER_SEEDS if n else ():
                        out.append(relocating.rows(relocating.relocate(program, some, stations, model, given, n, seed), **labels, by=f"seis, seed {seed}"))
                    out.append(relocating.rows(relocating.relocate(program, some, stations, rounded(model_name), given), **labels,
                                               by="seis, model rounded"))
        if model_name == "mean":
            tops, vp, vs = case.given_models()["mean"]
            away = seis.LayeredModel(depth_min=np.array([AWAY.get(t, t) for t in tops]), vp=vp, vs=vs)
            labels.update(model="mean, tops 1 km away", data="picks", program="hypodd")
            out.append(relocating.rows(relocating.relocate("hypodd", some, stations, away), **labels, by="seis"))
            out.append(relocating.rows(original("hypodd", some, away, None), **labels, by="original"))
            out.append(relocating.rows(double_precision("hypodd", some, away, None), **labels, by="double precision"))
out = pd.concat(out, ignore_index=True)

# First: the runs of seis here are those of 04_relocate.py, to the last bit
key = ["case", "model", "data", "program", "event"]
places = ["latitude", "longitude", "depth", "relocated", "cluster", *relocating.STATED]
kept = pd.read_parquet(STUDY / "results" / "relocations.parquet").query("draw == 1 and program != 'hypoinverse'")
here = out[(out.by == "seis") & (out.model != "mean, tops 1 km away")]
pd.testing.assert_frame_equal(here.set_index(key)[places].sort_index(), kept.set_index(key)[places].sort_index(), check_exact=True)

table = pd.concat([measures.relative(g, events).assign(by=who) for who, g in out.groupby("by", sort=False)], ignore_index=True)
seeds = table.by.str.startswith("seis, seed")  # other stated errors, the same places
found = pd.concat([measures.faults(g).assign(by=who) for who, g in table[~seeds].groupby("by", sort=False)], ignore_index=True)
found.round(4).to_csv(STUDY / "results" / "oracle_faults.csv", index=False)

apart = []
for who, other in (("seis", "original"), ("seis", "double precision"), ("original", "double precision"), ("seis, model rounded", "double precision")):
    theirs, mine = (table[table.by == by].set_index(key) for by in (other, who))
    theirs = theirs[theirs.index.isin(mine.index)]  # HypoDD has no run with a rounded model
    mine = mine.loc[theirs.index]
    apart.append(pd.DataFrame(dict(
        of=who, by=other, horizontal=np.hypot(mine.east_error - theirs.east_error, mine.north_error - theirs.north_error),
        depth=(mine.depth_error - theirs.depth_error).abs(), seis_relocated=mine.relocated, original_relocated=theirs.relocated,
        depth_error_seis=mine.depth_error.abs(), depth_error_original=theirs.depth_error.abs())))
apart = pd.concat(apart).reset_index()
apart.round(4).to_csv(STUDY / "results" / "oracle_events.csv", index=False)


def summary(g):
    kind, across, down = TOLERANCE[g.name[3]]
    ok = g[g.seis_relocated & g.original_relocated]
    size = ok[["horizontal", "depth"]].quantile(1.0 if kind == "largest" else 0.9)
    same = (g.seis_relocated == g.original_relocated).sum()
    return pd.Series(dict(
        events=len(g), same_relocated=same, tolerance=f"{kind} {across} and {down} m",
        within=same == len(g) and size.horizontal <= across and size.depth <= down,
        horizontal_median=ok.horizontal.median(), horizontal_90=ok.horizontal.quantile(0.9), horizontal_largest=ok.horizontal.max(), depth_median=ok.depth.median(),
        depth_90=ok.depth.quantile(0.9),
        depth_largest=ok.depth.max(), depth_error_seis=ok.depth_error_seis.median(), depth_error_original=ok.depth_error_original.median()))


runs = apart.groupby([*key[:-1], "of", "by"], sort=False)[apart.columns.tolist()].apply(summary).round(4).reset_index()
runs.to_csv(STUDY / "results" / "oracle_summary.csv", index=False)
known = table[table.relocated & table.depth_uncertainty.notna() & (table.by.isin(["seis", "original"]) | seeds)]
stated = known.assign(depth_in=known.depth_error.abs() <= known.depth_uncertainty,
                      epicentre_in=(measures.ellipse_ratio(known) <= 1).where(known.program == "hypodd"))
stated = stated.groupby(["case", "model", "data", "program", "by"], sort=False)[["epicentre_in", "depth_in"]].mean().reset_index()
stated.round(4).to_csv(STUDY / "results" / "oracle_stated.csv", index=False)
print(stated.round(3).to_string(), runs.to_string(), sep="\n")
print(found[measures.RUN[:-1] + ["by", "distance", "own_fault", "lost", "other_clusters"]].round(3).to_string())

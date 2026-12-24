# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the inversion: VELEST, run as a program of its own on what seis was given.

The same picks, first hypocentres and first models, with the control file of seis's oracle test
(tests/velocity/velocity_helpers.py): 20 iterations, dampings of 1 for the velocities and 0.1 for
the delays. The S picks weigh half as much as those of P, as seis is told that their errors are
twice as large. The input of VELEST holds names of 4 letters, and 0.01 km/s, 0.01 s and about 10 m;
it prints velocities to 0.001 km/s.
Three kinds of picks:

    all     every pick, as in seis's run `default`, for every draw in both earths
    clean   without those that seis's first run finds more than case.WRONG_PICK off, its run `clean`
    random  the first CHECKED draws: the picks with their random errors alone, none wrong or late, as
            in seis's oracle test. Both programs are run here.

seis lets a wrong pick count less and adds to the uncertainties what the layers cannot explain;
VELEST does neither. So they should agree best on `random` in the earth of layers: within TOLERANCE
of seis's stated errors. Where they do not, one of them may have stopped at a poorer fit. So on
`random` VELEST also starts from seis's result: if it stays there, where it started made the
difference. And seis runs once more with VELEST's velocities held, to compare the sum that seis
minimises (`running.total`). Where VELEST's is lower, seis also runs with 100 trial models in place
of 20. SEIS_BIN_DIR is the folder of the programs that seis's
scripts/build_reference.sh builds.

Writes results/oracle_velest.csv, a row for each layer and run, results/oracle_velest_summary.csv,
the errors of both programs against the truth and the distance between them in seis's stated errors,
and results/oracle_velest_sums.csv, the sums and the runs from seis's result, with the warnings of seis.
"""

import itertools
import os
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from seis.exceptions import ProgramError
from seis.test.reference._programs import run_program

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import running  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
ITERATIONS, VTHET, STATHET = 20, 1.0, 0.1
S_WEIGHT = case.PICKS["error"]["P"][0] / case.PICKS["error"]["S"][0]  # of S picks beside P: seis is told their errors
CHECKED = min(case.DRAWS, int(os.environ.get("CHECKED", 2)))
TOLERANCE = 3.0  # of seis's stated errors, as in its oracle test (tests/oracle_tests/test_velocity.py)
NUMBER = r" +(-?\d+\.\d+)"
stations = pd.read_csv(STUDY / "results" / "stations.csv")
events = pd.read_csv(STUDY / "results" / "events.csv")
key = ["earth", "draw", "first"]


def degrees(value, width, letters):
    return f"{abs(value):{width}.4f}{letters[int(value < 0)]}"


def velest(origins, picks, vp, vs):
    """The layers (m/s) and depths (m) VELEST ends with; `picks` have the time after 0:00 of their event."""
    control = [
        "made-up earthquakes", f"{stations.latitude.mean():.3f} {-stations.longitude.mean():.3f} 0 0.0 0 0.0 0",
        f"{len(origins)} 0 0.0", "0 0", "500.0 0 0.0 0.2 5.0 0", f"2 {S_WEIGHT} 1.75 2", f"0.01 0.01 0.01 {VTHET} {STATHET}",
        "1 0 0 1 1", "1 1 1 0", "0 0 0 0 0 0 0", f"0.0001 {ITERATIONS} 1", "model.mod", "stations.sta", *[""] * 5,
        "events.cnv", "", "main.out", "", "final.cnv", "stations.out", *[""] * 8]
    tops = case.TOPS / 1e3
    tops[0] = -3.0  # the first layer has to begin above the stations
    model = ["start"]
    for v in (vp, vs):
        model += [f"{len(v):2d}"] + [f"{speed / 1e3:5.2f}     {z:7.2f}  {1.0:7.3f}" for speed, z in zip(v, tops)]
    sites = ["(a4,f7.4,a1,1x,f8.4,a1,1x,i4,1x,i1,1x,i3,1x,f5.2,2x,f5.2,3x,i1)"]
    for i, p in enumerate(stations.itertuples(), 1):
        sites.append(f"{p.station:4}{degrees(p.latitude, 7, 'NS')} {degrees(p.longitude, 8, 'EW')} "
                     f"{round(p.elevation):4d} 1 {i:3d} {0.0:5.2f}  {0.0:5.2f}   1")
    cards = []
    by_event = dict(list(picks.groupby("event_id")))
    for o in origins.itertuples():
        second = o.time.floor("10ms")  # its clock has hundredths of a second
        clock = f"{second:%y%m%d %H%M} {second.second + second.microsecond / 1e6:5.2f}"
        cards.append(f"{clock} {degrees(o.latitude, 7, 'NS')} {degrees(o.longitude, 8, 'EW')}{o.depth / 1e3:7.2f}{1.0:7.2f} 0")
        items = [f"{p.station:4}{p.phase}0{(p.time - second).total_seconds():6.2f}" for p in by_event[o.event].itertuples()]
        cards += ["".join(items[i:i + 6]) for i in range(0, len(items), 6)] + [""]
    with tempfile.TemporaryDirectory() as cwd:
        for name, lines in (("velest.cmn", control), ("model.mod", model), ("stations.sta", sites + [""]), ("events.cnv", cards)):
            Path(cwd, name).write_text("\n".join(lines) + "\n")
        try:
            run_program("velest", cwd=cwd)
        except ProgramError as error:
            return str(error).splitlines()[0]
        main, final = (Path(cwd, n).read_text(errors="replace") for n in ("main.out", "final.cnv"))
    layers = [re.findall(f"^{NUMBER}{NUMBER}{NUMBER} *$", block, re.MULTILINE)[:len(vp)]
              for block in re.split(r"Velocity model +[12]\n", main)[-2:]]
    delays = [re.findall(f"(\\S+){NUMBER}{NUMBER}", block)[:len(stations)]
              for block in re.split(r"stn  [ps]tcor  \S+ *\n", main)[-2:]]
    found = [1e3 * np.array([v for v, *_ in x], float) for x in layers]
    where = re.findall(r"^[\d .]+?(\d+\.\d+)([NS]) +(\d+\.\d+)([EW]) +(-?\d+\.\d+)", final, re.MULTILINE)
    return *found, delays, where


def one(job):
    """VELEST's layers and hypocentres beside seis's, in one table each; `data` is what both got and seis's answer."""
    keys, origins, picks, model, after = job
    origins = origins[origins.event.isin(picks.event_id)]
    _, vp, vs = case.first_models()[keys["first"]]
    out = velest(origins, picks, vp, vs)
    if isinstance(out, str) or len(out[3]) != len(origins) or len(out[0]) != len(vp):
        return pd.DataFrame([keys | dict(failed=out if isinstance(out, str) else "no complete result")]), None
    vp, vs, _, where = out
    model = model.assign(vp_velest=vp, vs_velest=vs, failed="", **keys)
    lat = [float(a) * (1 if b == "N" else -1) for a, b, *_ in where]
    lon = [float(c) * (1 if d == "E" else -1) for _, _, c, d, _ in where]
    theirs = errors(origins.assign(latitude=lat, longitude=lon, depth=[1e3 * float(w[4]) for w in where]), events, case.to_xy)
    both = theirs[["event", "horizontal_error", "depth_error"]].merge(after[["event", "horizontal_error", "depth_error"]], on="event", suffixes=("_velest", ""))
    return model, both.assign(**keys)


places = pd.read_parquet(STUDY / "data" / "hypocentres.parquet").set_index([*key, "when"]).sort_index()
fits = pd.read_parquet(STUDY / "data" / "fit.parquet").set_index(key).sort_index()
layers = pd.read_csv(STUDY / "results" / "models.csv").set_index([*key, "run"]).sort_index()
KEEP = ["depth", "vp", "vp_uncertainty", "vs", "vs_uncertainty"]
jobs = []
for k in fits.index.unique():
    keys, fit = dict(zip(key, k)), fits.loc[k]
    timed = running.read_picks(*k[:2]).rename(columns={"phase_hint": "phase"})[["event_id", "station", "phase", "time"]]
    for data, run, when, used in (("all", "default", "after", fit), ("clean", "clean", "clean", fit[fit.residual.abs() <= case.WRONG_PICK])):
        jobs.append((keys | dict(data=data), places.loc[(*k, "before")], used.merge(timed, on=["event_id", "station", "phase"]),
                     layers.loc[(*k, run), KEEP], places.loc[(*k, when)]))
answers = {}
for earth, draw in itertools.product(("layers", "3d"), range(1, CHECKED + 1)):
    picks = running.tables(running.read_picks(f"{earth}-random", draw), events.event[events.use == "catalog"])
    for name, (_, vp, vs) in case.first_models().items():
        first = running.layers(vp, vs)
        located, _ = running.quietly(running.hypo.locate, picks, stations, first)
        taken = located.select(running.chosen(located))
        model, late, out, fit, row = running.invert(taken, stations, first)
        renamed = taken.picks.rename(columns={"phase_hint": "phase"})
        again = velest(running.origins(out), renamed, model.vp, model.vs)
        answers[earth, draw, name] = first, taken, (model, late, fit), {"P": row["p_unexplained"], "S": row["s_unexplained"]}, row["warnings"], again
        jobs.append((dict(earth=earth, draw=draw, first=name, data="random"), running.origins(taken),
                     renamed, model[KEEP], errors(running.origins(out), events, case.to_xy)))
with ThreadPoolExecutor(4) as pool:
    done = list(pool.map(one, jobs))

models = pd.concat([m for m, _ in done], ignore_index=True)
order = [*key, "data", "depth", "vp_velest", "vs_velest"]
models[order + [c for c in models if c not in order]].round(1).to_csv(STUDY / "results" / "oracle_velest.csv", index=False)
found = models[models.failed == ""]
true = dict(zip(("vp", "vs"), (dict(zip(case.TOPS, v)) for v in case.mean_by_depth())))
v = pd.concat([found[[*key, "data"]].assign(
    velest=100 * (found[f"{w}_velest"] / found.depth.map(true[w]) - 1).abs(), seis=100 * (found[w] / found.depth.map(true[w]) - 1).abs(),
    apart=(found[f"{w}_velest"] - found[w]).abs() / found[f"{w}_uncertainty"]) for w in true])
h = pd.concat([x for _, x in done if x is not None])
h = h.assign(depth_error_velest=h.depth_error_velest.abs(), depth_error=h.depth_error.abs())


def summary(by):
    out = v.groupby(by, sort=False).agg(
        velocities=("seis", "size"), velocity_velest=("velest", "median"), velocity_seis=("seis", "median"),
        velocity_velest_worst_tenth=("velest", lambda x: x.quantile(0.9)), velocity_seis_worst_tenth=("seis", lambda x: x.quantile(0.9)),
        apart_median=("apart", "median"), apart_largest=("apart", "max"), within=("apart", lambda x: (x <= TOLERANCE).sum()))
    return out.join(h.groupby(by).agg(
        events=("event", "size"), depth_velest=("depth_error_velest", "median"), depth_seis=("depth_error", "median"),
        epicentre_velest=("horizontal_error_velest", "median"), epicentre_seis=("horizontal_error", "median"))).join(
        models.assign(failed=models.failed != "").groupby([*by, *[k for k in key if k not in by]]).failed.any().groupby(by).sum().rename("velest_failed"))


together = summary(["earth", "data"]).reset_index().assign(first="together")
table = pd.concat([together, summary(["earth", "data", "first"]).reset_index()])[["first", *together.columns.drop("first")]]
table.insert(table.columns.get_loc("within"), "tolerance", TOLERANCE)
table.round(3).to_csv(STUDY / "results" / "oracle_velest_summary.csv", index=False)
print(table.round(2).to_string())

rows = []
for (earth, draw, name), (first, taken, (model, late, fit), extra, warned, again) in answers.items():
    theirs, apart = (t[(t.data == "random") & (t.earth == earth) & (t.draw == draw) & (t["first"] == name)] for t in (found, v))
    held, late_held, _, fit_held, _ = running.invert(taken, stations, running.layers(theirs.vp_velest.to_numpy(), theirs.vs_velest.to_numpy()),
                                                     vp_uncertainty=0.0, vs_uncertainty=0.0)
    own = taken.picks.set_index("resource_id").uncertainty
    from_seis = np.abs(np.r_[again[0] - model.vp, again[1] - model.vs]) / np.r_[model.vp_uncertainty, model.vs_uncertainty]
    row = dict(earth=earth, draw=draw, first=name, apart_largest=apart.apart.max(), within=(apart.apart <= TOLERANCE).sum(), warnings=warned,
               sum_seis=running.total(model, first, late, fit, own, extra), sum_velest=running.total(held, first, late_held, fit_held, own, extra),
               largest_from_seis=from_seis.max(), within_from_seis=(from_seis <= TOLERANCE).sum())
    if row["sum_velest"] < row["sum_seis"]:
        more, late_more, _, fit_more, _ = running.invert(taken, stations, first, n_trials=100)
        row["sum_seis_100"] = running.total(more, first, late_more, fit_more, own, extra)
    rows.append(row)
sums = pd.DataFrame(rows)
sums.round(2).to_csv(STUDY / "results" / "oracle_velest_sums.csv", index=False)
print(sums.round(1).to_string())

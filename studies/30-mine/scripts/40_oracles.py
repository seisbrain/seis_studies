# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: the original Hypoinverse 1.41 and NonLinLoc on the first draw of the picks, with the
panel in the ground, and SPECFEM2D beside seis's version of it for one event.

Each program (SEIS_BIN_DIR: seis's scripts/build_reference.sh) gets the picks, the stations at the
surface, each model and the settings that seis got. seis is run beside it as 06_locate.py runs it,
which must reproduce data/locations.parquet, and then with what is known to differ taken away, one
thing after the other. Hypoinverse: on the files that the original read, which round the picks to 0.01 s
and the places to 0.01 minute; there in the legacy mode, which has the original's rounding, errors and start; and in the
default mode against the original started where seis starts (effective_start), which takes the start alone away.
NonLinLoc: the original's search and map; then also its travel times; then also picks rounded as in its file.

Writes results/oracle_{events,summary,shares,waves}.csv and results/oracle_tolerances.json (limits, largest
differences, how many are beyond, and the verdicts).
"""

import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seis.io as sio  # noqa: E402
import seis.locate.hypoinverse as hypo  # noqa: E402
import seis.locate.nonlinloc as nll  # noqa: E402
import waves  # noqa: E402
from locating import BOTTOM, GRID, MARGIN, PROGRAMS, SETTINGS, locate, model_of, tables_of  # noqa: E402
from seis.core.tables import to_tables  # noqa: E402
from seis.test.reference import hypoinverse as original_hypoinverse  # noqa: E402
from seis.test.reference import nonlinloc as original_nonlinloc  # noqa: E402
from seis.test.reference.nonlinloc import core as original_control  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
#: The epicentre and depth (m), origin time and RMS (s). Hypoinverse: the limits of seis's oracle tests (tests/oracle_tests).
#: NonLinLoc: the study's limits, rounded from those of these tests.
TOLERANCE = {"hypoinverse": (50.0, 100.0, 0.015, 0.011), "nonlinloc": (0.085, 24.15, 0.0053, 0.0018)}
WAVES_TOLERANCE = 1e-6  # of the largest motion, as in study 29; the files are rounded to 32 bits

events = pd.read_csv(RESULTS / "events.csv").query("use == 'judged'")
picks = pd.read_parquet(STUDY / "data" / "picks.parquet").query("truth == 'panel' and draw == 1 and use == 'judged'")
stations = case.station_table("surface")
picks = picks[picks.station.isin(stations.station)]
tables = tables_of(picks)
order = tables.events.event_id.tolist()
study = pd.read_parquet(STUDY / "data" / "locations.parquet").query(
    "draw == 1 and truth == 'panel' and network == 'surface' and setting == 'plain'")

size_of, control_of = original_control._size_grid, original_control.control_file


def from_the_ground(*args):
    """The box that the original searches, from the ground down, as seis's does in 06_locate.py. (By itself
    the script that runs the original starts it 1 km higher. With one velocity and all stations at one height
    a place as far above the ground as the event is below it has the same times.)"""
    grid = size_of(*args)
    grid.z_min = -GRID / 1000.0
    return grid


def for_a_mine(*args):
    """The original's control file with the study's settings; its script writes those for earthquakes tens of km apart."""
    text, given = control_of(*args), SETTINGS["nonlinloc"]
    fraction, least, most = given["model_uncertainty"]
    for was, now in (("OCT 10 10 5 0.01 ", f"OCT 10 10 5 {given['settings']['min_node_size'] / 1000} "),
                     ("LOCGAU2 0.02 0.05 2.0", f"LOCGAU2 {fraction} {least} {most}")):
        assert text.count(was) == 1
        text = text.replace(was, now)
    return text


original_control._size_grid, original_control.control_file = from_the_ground, for_a_mine
original_control._GRID_SPACING = original_control._SEARCH_SPACING = GRID / 1000.0
original_control._MARGIN = MARGIN / 1000.0


def rows(out, ids=None):
    o = to_tables(out).origins
    o = o[o.preferred].set_index("event_id").reindex(ids or order)
    return pd.DataFrame(dict(
        event=order, time=o.time.to_numpy(), latitude=o.latitude.to_numpy(), longitude=o.longitude.to_numpy(),
        depth=o.depth.to_numpy(), rms=o.standard_error.to_numpy(), radius=o.horizontal_uncertainty.to_numpy(),
        major=o.max_horizontal_uncertainty.to_numpy(), minor=o.min_horizontal_uncertainty.to_numpy(),
        azimuth=o.azimuth_max_horizontal_uncertainty.to_numpy(), depth_stated=o.depth_uncertainty.to_numpy()))


def effective_start(model, asked):
    """Where seis starts (m): 500 m below the deepest layer top within 200 m of the depth asked for, else
    there. If the layer under that top is thinner than 1 km, the next top counts, once; if the layer there
    is thin too, its middle (PORTING.md, "A free trial depth near a layer top starts below it")."""
    tops = [top for top in model.depth_min if top > 0]

    def below(top):
        return min((t for t in tops if t > top + 1e-3), default=np.inf)

    near = [top for top in tops if abs(top - asked) <= 200 + 1e-3]
    if not near:
        return asked
    top = max(near)
    if below(top) - top < 1000 - 1e-3:
        top = below(top)
    return top + min(500.0, (below(top) - top) / 2)


def run_original(program, name, work):
    """The original's origins, and seis's with less and less that differs, {name: (origins, those of the original)}."""
    layers, given = case.MODELS[name][1], SETTINGS[program]
    if program == "hypoinverse":
        model, s = model_of(program, stations, layers)["velocity_model"], given["settings"]
        commands = [f"CON 20 {s['dquit'] / 1000:.4f} {s['drqt']:.6f}", f"RMS 4 {s['rmscut']:.3f} 1.5 3"]
        start, found = effective_start(model, given["trial_depth"]), {}
        for z in (given["trial_depth"], start):
            (work / f"{z:.0f}").mkdir(exist_ok=True)
            found[z] = rows(original_hypoinverse.locate(tables, stations, model, start_from=given["start_from"], workdir=work / f"{z:.0f}",
                                                        commands=commands, trial_depth=z, reading_error=given["reading_error"]))
        theirs, there = found[given["trial_depth"]], found[start]
        work = work / f"{given['trial_depth']:.0f}"
        inputs = hypo.io.read_inputs(work / "seis.sta", work / "seis.phs")
        ids = inputs["catalog"].events.event_id.tolist()
        assert len(ids) == len(order)  # each event has picks, in the order of the phase file
        p, s = (sio.read_velocity_model(work / f"seis_{wave}.crh") for wave in "ps")
        inputs |= given | dict(velocity_model=p.replace(vs=s.to_frame().vp))
        ours = rows(hypo.locate(**inputs).catalog, ids)
        if effective_start(model, start) == start:  # (else seis would move that one again)
            assert ours.equals(rows(hypo.locate(**inputs | dict(trial_depth=start)).catalog, ids))  # seis does start there
        return theirs, {"on the original's files": (ours, theirs), "on its files, the original from seis's start": (ours, there),
                        "on its files, legacy mode": (rows(hypo.legacy.locate(**inputs).catalog, ids), theirs)}
    out = original_nonlinloc.locate(tables, stations, layers, max_depth=BOTTOM, workdir=work)
    control = nll.io.read_inputs(work / "nll_P.in", root=work)["settings"]
    search = dict(search_grid=control["search_grid"], min_node_size=given["settings"]["min_node_size"])
    theirs = [g for f in sorted((work / "time").glob("*.time.hdr")) for g in sio.read_grid(f)]
    rounded = tables.replace(picks=tables.picks.assign(time=tables.picks.time.dt.round("100us")))
    keys = dict(model_uncertainty=given["model_uncertainty"])
    theirs_found = rows(out)
    return theirs_found, {k: (v, theirs_found) for k, v in {
        "the original's search": rows(nll.locate(tables, stations, layers, grid_spacing=GRID, **keys,
                                                 settings=search | dict(projection=control["projection"])).catalog),
        "its search and times": rows(nll.locate(tables, stations, grids=theirs, **keys, settings=search).catalog),
        "its search, times and rounded picks": rows(nll.locate(rounded, stations, grids=theirs, **keys, settings=search).catalog)}.items()}


def difference(mine, theirs):
    """What seis and the original differ by: epicentre and depth (m), origin time and RMS (s)."""
    x, y = case.to_xy(mine.latitude, mine.longitude)
    x0, y0 = case.to_xy(theirs.latitude, theirs.longitude)
    return pd.DataFrame(dict(horizontal=np.hypot(x - x0, y - y0), depth=(mine.depth - theirs.depth).abs(),
                             time=(mine.time - theirs.time).dt.total_seconds().abs(), rms=(mine.rms - theirs.rms).abs()))


group = events.set_index("event").group
table, shares = [], []
for name in case.MODELS:
    for program in PROGRAMS:
        ours, _ = locate(program, tables, stations, model_of(program, stations, case.MODELS[name][1]))
        kept = study[(study.program == program) & (study.model == name)].set_index("event").loc[ours.event]
        for column in ("time", "latitude", "longitude", "depth", "rms", "depth_stated"):
            assert np.array_equal(ours[column], kept[column], equal_nan=True), (program, name, column)
        with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            original, others = run_original(program, name, Path(folder))
        for mode, (mine, theirs) in {"as the study ran it": (ours, original), **others}.items():
            found = difference(mine, theirs)
            within = (found.to_numpy() <= np.array(TOLERANCE[program])).all(1) | (mine.depth.isna() & theirs.depth.isna()).to_numpy()
            table.append(pd.DataFrame(dict(program=program, model=name, mode=mode, event=order, group=group.loc[order].to_numpy(),
                                           **found, located=mine.depth.notna(), located_original=theirs.depth.notna(), within=within)))
        for who, out in (("seis", ours), ("original", original)):
            e = errors(out, events, case.to_xy).assign(group=group.loc[order].to_numpy())
            for g, part in e.groupby("group", sort=False):
                shares.append(dict(program=program, model=name, group=g, by=who, events=len(part), horizontal_median=part.horizontal_error.median(),
                                   depth_bias=part.depth_error.mean(), depth_median=part.depth_error.abs().median(),
                                   depths_inside=int((part.depth_error.abs() <= part.depth_stated).sum())))
table = pd.concat(table, ignore_index=True)
table.round(5).to_csv(RESULTS / "oracle_events.csv", index=False)
summary = table.groupby(["program", "mode"], sort=False).agg(
    locations=("within", "size"), within=("within", "sum"), horizontal_median=("horizontal", "median"), horizontal_largest=("horizontal", "max"),
    depth_median=("depth", "median"), depth_largest=("depth", "max"), time_largest=("time", "max"), rms_largest=("rms", "max")).reset_index()
summary.round(6).to_csv(RESULTS / "oracle_summary.csv", index=False)
shares = pd.DataFrame(shares)
shares.round(3).to_csv(RESULTS / "oracle_shares.csv", index=False)
print(summary.round(3).to_string())
print(shares[shares.group == "below"].round(1).to_string())

theirs, t = waves.load("times below P panel")
ours, t2 = waves.load("times below P panel, by seis")
off = np.abs(ours - theirs).max((0, 2)) / np.abs(theirs).max()
assert np.array_equal(t, t2)
out = pd.DataFrame(dict(x=waves.NEAR[:, 0], depth=waves.NEAR[:, 1], largest_difference=off, within=off <= WAVES_TOLERANCE))
out.to_csv(RESULTS / "oracle_waves.csv", index=False, float_format="%.3g")
print(f"SPECFEM2D: {out.within.sum()} of {len(out)} receivers within {WAVES_TOLERANCE:g}, largest {off.max():.2g} of the largest motion")

# The limits, what is beyond them, and the verdicts: beyond a limit, a documented deviation needs a mode in
# which what PORTING.md documents is taken away and all locations are within the limits.
verdicts = {}
for program, limits in TOLERANCE.items():
    t = table[table.program == program]
    run = t[t["mode"] == "as the study ran it"]
    explained = t.groupby("mode").within.all().any()
    verdicts[program] = dict(
        limits=dict(zip(("horizontal_m", "depth_m", "time_s", "rms_s"), limits)),
        largest={f"{k}_{u}": round(float(run[k].max()), 6) for k, u in (("horizontal", "m"), ("depth", "m"), ("time", "s"), ("rms", "s"))},
        beyond={f"{k}_{u}": run.event[run[k] > limit].tolist() if (run[k] > limit).sum() <= 5 else int((run[k] > limit).sum())
                for (k, u), limit in zip((("horizontal", "m"), ("depth", "m"), ("time", "s"), ("rms", "s")), limits)},
        locations=len(run), identical=int((run[["horizontal", "depth", "time", "rms"]] == 0).all(axis=1).sum()), within=int(run.within.sum()),
        verdict="agrees within tolerance" if run.within.all() else "differs: documented deviation" if explained else "differs: not explained")
verdicts["specfem2d"] = dict(
    limits=dict(largest_difference=WAVES_TOLERANCE), largest=dict(largest_difference=float(f"{off.max():.3g}")), receivers=len(out),
    identical=int((off == 0).sum()), within=int(out.within.sum()),
    verdict="agrees within tolerance" if out.within.all() else "differs: not explained")
(RESULTS / "oracle_tolerances.json").write_text(json.dumps(verdicts, indent=2) + "\n")
print(json.dumps(verdicts, indent=2))

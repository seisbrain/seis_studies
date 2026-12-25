# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: the original Hypoinverse 1.41 and NonLinLoc on the first draw of the picks.

Each program (SEIS_BIN_DIR: seis's scripts/build_reference.sh) gets the QuakeML file, the stations
and each model of depth that seis got, with the default settings. seis is run beside it as
scripts/04_locate.py runs it, which must reproduce results/locations.parquet, and then with what is
known to differ taken away, one thing after the other. Hypoinverse: the original hangs the model from
the stations, where seis counts its depths from sea level, so the original gets for each event the
layers that seis used, from the event's depth datum down; then seis on the station, phase and model
files the original read, which round the input; there in its legacy mode, which reverts seis's
documented deviations; and that against the original compiled in double precision with longer
angle constants (scripts/39_build_hyp2000_double.sh). NonLinLoc: the original's projection and search
grid, then also its travel times (Grid2Time's), then also the picks rounded to 0.1 ms.
The 3D model is left out: the wrapper of the original in seis takes models of depth only.

Writes results/oracle_events.csv, one row for each event and step (``first_within`` is the first step
in which it is within the tolerances), results/oracle_summary.csv, and results/oracle_shares.csv: the
errors against the truth and the shares inside the stated errors, seis's and the original's. For the
events that no step of Hypoinverse brings within the tolerances, results/oracle_starts.csv has where both
programs, as in the last step, put them from starts a few metres higher and lower.
"""

import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import obspy
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seis  # noqa: E402
import seis.io as sio  # noqa: E402
import seis.locate.hypoinverse as hypo  # noqa: E402
import seis.locate.nonlinloc as nll  # noqa: E402
from locating import locate, model_of  # noqa: E402
from seis.core.tables import to_tables  # noqa: E402
from seis.test.reference import hypoinverse as original_hypoinverse  # noqa: E402
from seis.test.reference import nonlinloc as original_nonlinloc  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
#: Of seis's oracle tests (tests/oracle_tests): the epicentre and depth (m), origin time and RMS (s).
#: Hypoinverse: a few units of its archive (0.01 minute, 0.01 km, 0.01 s) and of its truncated
#: times. NonLinLoc: half more than measured there, on the original's search.
TOLERANCE = {"hypoinverse": (50.0, 100.0, 0.015, 0.011), "nonlinloc": (0.085, 24.15, 0.0053, 0.0018)}

#: Hypoinverse's modes, in the order of what they take away; "settled_in" names the first within.
SAME = "the original in seis's layers"
FILES = "in the same layers, on the original's files"
LEGACY = "in the same layers, on its files, legacy mode"
DOUBLE = "in the same layers, on its files, legacy mode, against the original in double precision"
BUILD = STUDY / "build" / "hyp2000-double"
if not (BUILD / "hyp2000").exists():
    raise SystemExit("build the double-precision experiment first: bash scripts/39_build_hyp2000_double.sh")

path = STUDY / "data" / "picks" / "judged-01.xml"
tables = sio.read_events(path)
stations = pd.read_csv(RESULTS / "stations.csv")
events = pd.read_csv(RESULTS / "events.csv")
study = pd.read_parquet(RESULTS / "locations.parquet").query("draw == 1 and setting == 'default'")


def rows(out, events=tables.events):
    """One row for each of `events`, in their order, which all files keep."""
    out = to_tables(out)
    o = out.origins[out.origins.preferred].set_index("event_id").reindex(out.events.event_id)
    assert len(o) == len(events)
    return pd.DataFrame(dict(event=[i[-4:] for i in events.event_id], time=o.time.to_numpy(), latitude=o.latitude.to_numpy(),
                             longitude=o.longitude.to_numpy(), depth=o.depth.to_numpy(), rms=o.standard_error.to_numpy(),
                             radius=o.horizontal_uncertainty.to_numpy(), major=o.max_horizontal_uncertainty.to_numpy(),
                             minor=o.min_horizontal_uncertainty.to_numpy(),
                             azimuth=o.azimuth_max_horizontal_uncertainty.to_numpy(), depth_stated=o.depth_uncertainty.to_numpy()))


def run_hypoinverse(some, model, folder, double=False, **options):
    """The original's origins of the events of `some`; its files stay in ``folder``."""
    kept = os.environ["SEIS_BIN_DIR"]
    os.environ["SEIS_BIN_DIR"] = str(BUILD) if double else kept
    try:
        return rows(original_hypoinverse.locate(some, stations, model, workdir=folder, **options), some.events)
    finally:
        os.environ["SEIS_BIN_DIR"] = kept


def of_events(ids):
    """`tables` with these events alone."""
    return tables.replace(events=tables.events[tables.events.event_id.isin(ids)],
                          picks=tables.picks[tables.picks.event_id.isin(ids)])


def from_datum(model, top):
    """`model` with its first layer reaching up to `top` (m above sea level), as seis extends it there."""
    below = model.to_frame().depth_min[1:]
    assert below.iloc[0] > -top  # only the first layer reaches above sea level
    return model.replace(depth_min=np.r_[-top, below])


def datums(some, model):
    """The height (m) at which seis's layers begin, for each event."""
    return hypo.origin_table(hypo.locate(some, stations, model).catalog).query("preferred").set_index("event_id").depth_datum


def in_the_same_layers(model, folder):
    """The steps in which both programs have the same layers. The original takes one model for a run, so
    the events that have one datum go together: its model begins there, as seis cuts it."""
    datum = datums(tables, model)
    parts = {FILES: [], LEGACY: [], "single": [], "double": []}
    for number, (top, ids) in enumerate(datum.groupby(datum).groups.items()):
        some, layers = of_events(ids), from_datum(model, top)
        work, again = folder / f"single{number}", folder / f"double{number}"
        work.mkdir(), again.mkdir()
        parts["single"].append(run_hypoinverse(some, layers, work))
        parts["double"].append(run_hypoinverse(some, layers, again, double=True))
        for name in ("seis.sta", "seis.phs", "seis_p.crh", "seis_s.crh"):
            assert (work / name).read_bytes() == (again / name).read_bytes(), name
        inputs = hypo.io.read_inputs(work / "seis.sta", work / "seis.phs")
        p_model, s_model = work / "seis_p.crh", work / "seis_s.crh"
        on_file = sio.read_velocity_model(p_model, s_source=s_model)
        on_file = on_file.replace(depth_min=on_file.to_frame().depth_min - top)  # the file's are below the stations
        parts[FILES].append(rows(hypo.locate(**inputs, velocity_model=on_file).catalog, some.events))
        parts[LEGACY].append(rows(hypo.legacy.locate(**inputs, velocity_model=p_model, s_velocity_model=s_model).catalog, some.events))
    order = [i[-4:] for i in tables.events.event_id]
    return {k: pd.concat(v).set_index("event").loc[order].reset_index() for k, v in parts.items()}


def other_starts(name, event, starts=(4980.0, 4990.0, 5000.0, 5010.0, 5020.0)):
    """Where the last step's programs put one event from each start (m below the datum; 5000 is the default)."""
    model = model_of("hypoinverse", stations, case.given_models()[name][1])["velocity_model"]
    some = of_events([i for i in tables.events.event_id if i.endswith(event)])
    layers = from_datum(model, datums(some, model).iloc[0])
    for start in starts:
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            theirs = run_hypoinverse(some, layers, work, double=True, trial_depth=start)
            inputs = hypo.io.read_inputs(work / "seis.sta", work / "seis.phs")
            mine = rows(hypo.legacy.locate(**inputs, velocity_model=work / "seis_p.crh", s_velocity_model=work / "seis_s.crh",
                                           trial_depth=start).catalog, some.events)
        for who, out in (("seis", mine), ("original", theirs)):
            x, y = case.to_xy(out.latitude, out.longitude)
            yield dict(model=name, event=event, start=start, by=who, x=x[0], y=y[0], depth=out.depth[0], rms=out.rms[0])


def run_original(program, layers, folder):
    """The original's origins, and the runs with less and less that differs ({name: (seis's
    origins, the original's)}; None for seis's as the study ran it)."""
    model = model_of("hypoinverse", stations, layers)["velocity_model"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if program == "hypoinverse":
            same = in_the_same_layers(model, Path(folder))
            return run_hypoinverse(tables, model, None), {
                SAME: (None, same["single"]), FILES: (same[FILES], same["single"]),
                LEGACY: (same[LEGACY], same["single"]), DOUBLE: (same[LEGACY], same["double"])}
        out = original_nonlinloc.locate(obspy.read_events(str(path)), stations, model, workdir=folder)
    control = nll.io.read_inputs(Path(folder) / "nll_P.in", root=folder)["settings"]
    files = sorted((Path(folder) / "time").glob("*.time.hdr"))
    theirs = [g for f in files for g in sio.read_grid(f)]
    search = dict(search_grid=control["search_grid"])
    out = rows(out)

    rounded = tables.replace(picks=tables.picks.assign(time=tables.picks.time.dt.round("100us")))
    return out, {name: (locate(program, picks, stations, inputs, settings=settings)[0], out) for name, picks, inputs, settings in (
        ("original's search", tables, dict(velocity_model=model), search | dict(projection=control["projection"])),
        ("original's search and times", tables, dict(grids=theirs), search),
        ("original's search, times and picks", rounded, dict(grids=theirs), search))}


def difference(mine, theirs):
    """What seis and the original differ by: epicentre and depth (m), origin time and RMS (s)."""
    x, y = case.to_xy(mine.latitude, mine.longitude)
    x0, y0 = case.to_xy(theirs.latitude, theirs.longitude)
    return pd.DataFrame(dict(horizontal=np.hypot(x - x0, y - y0), depth=(mine.depth - theirs.depth).abs(),
                             time=(mine.time - theirs.time).dt.total_seconds().abs(), rms=(mine.rms - theirs.rms).abs()))


def inside(program, found, mine, theirs):
    return (found.to_numpy() <= np.array(TOLERANCE[program])).all(1) | (mine.depth.isna() & theirs.depth.isna())


def share_of(program, name, ours, original):
    """Errors against the truth, and how many events are inside the stated errors, by where they are."""
    outside = events.set_index("event").group.loc[ours.event].eq("outside").to_numpy()
    for where, chosen in (("network", ~outside), ("outside", outside)):
        for who, out in (("seis", ours), ("original", original)):
            e = errors(out, events, case.to_xy)[chosen]
            if program == "hypoinverse":
                epicentre = e.horizontal_error / e.radius
            else:
                turn = np.radians(e.azimuth)
                along = e.east_error * np.sin(turn) + e.north_error * np.cos(turn)
                across = e.east_error * np.cos(turn) - e.north_error * np.sin(turn)
                epicentre = np.hypot(along / e.major, across / e.minor)
            yield dict(program=program, model=name, group=where, by=who, events=len(e),
                       horizontal_median=e.horizontal_error.median(), depth_median=e.depth_error.abs().median(),
                       epicentres_inside=int((epicentre <= 1).sum()), depths_inside=int((e.depth_error.abs() <= e.depth_stated).sum()))


table, shares = [], []
for name, (label, layers) in case.given_models().items():
    if layers is None:
        continue
    for program in ("hypoinverse", "nonlinloc"):
        with tempfile.TemporaryDirectory() as folder:
            original, others = run_original(program, layers, folder)
            ours, _ = locate(program, tables, stations, model_of(program, stations, layers))
            kept = study[(study.program == program) & (study.model == name)].set_index("event").loc[ours.event]
            for column in ("time", "latitude", "longitude", "depth", "rms", "depth_stated"):
                assert np.array_equal(ours[column], kept[column], equal_nan=True), (program, name, column)
            modes = []
            for mode, (mine, theirs) in {"as the study ran it": (ours, original), **others}.items():
                mine = ours if mine is None else mine
                own, far = errors(mine, events, case.to_xy), errors(theirs, events, case.to_xy)
                found = difference(mine, theirs)
                modes.append(pd.DataFrame(dict(
                    program=program, model=name, mode=mode, event=mine.event, **found, depth_stated=mine.depth_stated,
                    depth_stated_original=theirs.depth_stated, located=mine.depth.notna(),
                    located_original=theirs.depth.notna(), horizontal_error=own.horizontal_error,
                    horizontal_error_original=far.horizontal_error, depth_error=own.depth_error,
                    depth_error_original=far.depth_error, within=inside(program, found, mine, theirs))))
            within = np.array([m.within for m in modes])
            names = np.array([m["mode"].iloc[0] for m in modes] + ["none"])
            first = names[np.where(within.any(0), within.argmax(0), len(modes))]
            table += [m.assign(first_within=first) for m in modes]
            shares += share_of(program, name, ours, original)
table = pd.concat(table, ignore_index=True)
table.round(5).to_csv(RESULTS / "oracle_events.csv", index=False)
never = table[(table.program == "hypoinverse") & (table.first_within == "none")][["model", "event"]].drop_duplicates()
starts = pd.DataFrame([row for m, e in never.itertuples(index=False) for row in other_starts(m, e)],
                      columns=["model", "event", "start", "by", "x", "y", "depth", "rms"])
starts.round(4).to_csv(RESULTS / "oracle_starts.csv", index=False)
print(starts.round(3).to_string())
shares = pd.DataFrame(shares)
shares.round(4).to_csv(RESULTS / "oracle_shares.csv", index=False)
print(shares.round(2).to_string())


def one(g):
    absolute = g[["depth_error", "depth_error_original"]].abs()
    return pd.Series(dict(
        events=len(g), same_located=int((g.located == g.located_original).sum()), within=int(g.within.sum()),
        horizontal_median=g.horizontal.median(), horizontal_largest=g.horizontal.max(),
        depth_median=g.depth.median(), depth_largest=g.depth.max(), rms_largest=g.rms.max(),
        error_median=g.horizontal_error.median(), error_median_original=g.horizontal_error_original.median(),
        depth_error_median=absolute.depth_error.median(), depth_error_median_original=absolute.depth_error_original.median(),
        depth_stated_median=g.depth_stated.median(), depth_stated_median_original=g.depth_stated_original.median(),
        depth_inside=(absolute.depth_error <= g.depth_stated).sum(),
        depth_inside_original=(absolute.depth_error_original <= g.depth_stated_original).sum()))


summary = table.groupby(["program", "model", "mode"], sort=False)[table.columns.tolist()].apply(one).reset_index()
summary.round(4).to_csv(RESULTS / "oracle_summary.csv", index=False)
print(summary.round(3).to_string())

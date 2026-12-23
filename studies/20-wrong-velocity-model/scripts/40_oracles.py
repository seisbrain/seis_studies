# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: the original Hypoinverse 1.41 and NonLinLoc on the first draw of the picks.

Each program (SEIS_BIN_DIR: seis's scripts/build_reference.sh) gets the QuakeML file, the stations
and each model of depth that seis got, with the default settings. seis is run beside it as
scripts/04_locate.py runs it, which must reproduce results/locations.parquet, and then with what is
known to differ taken away, one thing after the other. Hypoinverse: seis on the station, phase and
model files the original read, which round the input; there in its legacy mode, which reverts seis's
documented deviations; and that against the original compiled in double precision with longer
angle constants (scripts/39_build_hyp2000_double.sh). NonLinLoc: the original's projection and search
grid, then also its travel times (Grid2Time's), then also the picks rounded to 0.1 ms.
The 3D model is left out: the wrapper of the original in seis takes models of depth only.

Writes results/oracle_events.csv, one row for each event and step (``first_within`` is the first step
in which it is within the tolerances), results/oracle_summary.csv, and results/oracle_shares.csv: the
errors against the truth and the shares inside the stated errors, seis's and the original's.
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
FILES = "on the original's files"
LEGACY = "on its files, legacy mode"
DOUBLE = "on its files, legacy mode, against the original in double precision"
BUILD = STUDY / "build" / "hyp2000-double"
if not (BUILD / "hyp2000").exists():
    raise SystemExit("build the double-precision experiment first: bash scripts/39_build_hyp2000_double.sh")

path = STUDY / "data" / "picks" / "judged-01.xml"
tables = sio.read_events(path)
stations = pd.read_csv(RESULTS / "stations.csv")
events = pd.read_csv(RESULTS / "events.csv")
study = pd.read_parquet(RESULTS / "locations.parquet").query("draw == 1 and setting == 'default'")


def rows(out):
    o = to_tables(out).origins
    o = o[o.preferred].set_index("event_id").reindex(tables.events.event_id)
    return pd.DataFrame(dict(event=[i[-4:] for i in o.index], time=o.time.to_numpy(), latitude=o.latitude.to_numpy(),
                             longitude=o.longitude.to_numpy(), depth=o.depth.to_numpy(), rms=o.standard_error.to_numpy(),
                             radius=o.horizontal_uncertainty.to_numpy(), major=o.max_horizontal_uncertainty.to_numpy(),
                             minor=o.min_horizontal_uncertainty.to_numpy(),
                             azimuth=o.azimuth_max_horizontal_uncertainty.to_numpy(), depth_stated=o.depth_uncertainty.to_numpy()))


def on_files(work, legacy):
    """seis on the station, phase and model files the original read, from their trials."""
    data, _ = hypo.io.read_inputs(work / "seis.sta", work / "seis.phs", trials="header")
    _, p_model = hypo.io.read_crh(work / "seis_p.crh")
    _, s_model = hypo.io.read_crh(work / "seis_s.crh")
    out = hypo.locate_arrays(**data, p_model=p_model, s_model=s_model, legacy_hypoinverse141=legacy)
    ids = tables.events.event_id.to_numpy()
    assert len(ids) == len(out["depth"])  # every event has picks, in the order of the phase file
    return pd.DataFrame(dict(
        event=[i[-4:] for i in ids], time=pd.to_datetime(np.round(out["origin_time"] * 1e6).astype("int64"), unit="us"),
        latitude=out["latitude"], longitude=out["longitude"], depth=out["depth"], rms=out["rms"],
        radius=out["erh"], depth_stated=out["erz"])).where(pd.Series(out["status"] == 0))


def run_hypoinverse(model, folder, double=False):
    """The original's origins; its files stay in ``folder``."""
    kept = os.environ["SEIS_BIN_DIR"]
    os.environ["SEIS_BIN_DIR"] = str(BUILD) if double else kept
    try:
        return rows(original_hypoinverse.locate(tables, stations, model, workdir=folder))
    finally:
        os.environ["SEIS_BIN_DIR"] = kept


def run_original(program, layers, folder):
    """The original's origins, and seis's runs with less and less that differs ({name: (seis's
    origins, the original's)})."""
    model = model_of("hypoinverse", stations, layers)["velocity_model"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if program == "hypoinverse":
            work, again = Path(folder) / "single", Path(folder) / "double"
            work.mkdir(parents=True), again.mkdir()
            theirs, exact = run_hypoinverse(model, work), run_hypoinverse(model, again, double=True)
            for name in ("seis.sta", "seis.phs", "seis_p.crh", "seis_s.crh"):
                assert (work / name).read_bytes() == (again / name).read_bytes(), name
            files, legacy = on_files(work, False), on_files(work, True)
            return theirs, {FILES: (files, theirs), LEGACY: (legacy, theirs), DOUBLE: (legacy, exact)}
        out = original_nonlinloc.locate(obspy.read_events(str(path)), stations, model, workdir=folder)
    control = nll.io.read_control_inputs(Path(folder) / "nll_P.in")
    files = sorted((Path(folder) / "time").glob("*.time.hdr"))
    theirs = [g for f in files for g in sio.read_grid(f, mmap=False)]
    search, frame = control["locate"]["search_grid"], control["projection"]
    out = rows(out)

    rounded = tables.replace(picks=tables.picks.assign(time=tables.picks.time.dt.round("100us")))
    return out, {name: (locate(program, picks, stations, inputs, **settings)[0], out) for name, picks, inputs, settings in (
        ("original's search", tables, dict(velocity_model=model), dict(search_grid=search, projection=frame)),
        ("original's search and times", tables, dict(grids=theirs), dict(search_grid=search)),
        ("original's search, times and picks", rounded, dict(grids=theirs), dict(search_grid=search)))}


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

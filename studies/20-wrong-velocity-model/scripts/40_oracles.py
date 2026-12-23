# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: the original Hypoinverse 1.41 and NonLinLoc on the first draw of the picks.

Each program (SEIS_BIN_DIR: seis's scripts/build_reference.sh) gets the QuakeML file, the stations
and each model of depth that seis got, with the default settings. seis is run beside it as
scripts/04_locate.py runs it, which must reproduce results/locations.parquet, and once more with
what is known to differ taken away. Hypoinverse: picks and stations rounded as the original's
files hold them, and seis's legacy mode (the original's rounding and faults). NonLinLoc: the
original's projection and search grid, then also its travel times (Grid2Time's). The 3D model is left out: the
wrapper of the original in seis takes models of depth only.

Writes results/oracle_events.csv, one row for each event, and results/oracle_summary.csv.
"""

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

path = STUDY / "data" / "picks" / "judged-01.xml"
tables = sio.read_events(path)
stations = pd.read_csv(RESULTS / "stations.csv")
events = pd.read_csv(RESULTS / "events.csv")
study = pd.read_parquet(RESULTS / "locations.parquet").query("draw == 1 and setting == 'default'")


def rows(out):
    o = to_tables(out).origins
    o = o[o.preferred].set_index("event_id").reindex(tables.events.event_id)
    major = o.horizontal_uncertainty.fillna(o.max_horizontal_uncertainty)
    return pd.DataFrame(dict(event=[i[-4:] for i in o.index], time=o.time.to_numpy(), latitude=o.latitude.to_numpy(),
                             longitude=o.longitude.to_numpy(), depth=o.depth.to_numpy(), rms=o.standard_error.to_numpy(),
                             horizontal_stated=major.to_numpy(), depth_stated=o.depth_uncertainty.to_numpy()))


def rounded(t):
    """The picks to 0.01 s, as in the original's phase file."""
    return t.replace(picks=t.picks.assign(time=t.picks.time.dt.round("10ms")))


def run_original(program, layers):
    """The original's origins, and seis's runs with less and less that differs: {name: locate's
    picks, model and settings}."""
    model = model_of("hypoinverse", stations, layers)["velocity_model"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if program == "hypoinverse":
            given = dict(velocity_model=model)
            return rows(original_hypoinverse.locate(tables, stations, model)), {
                "picks rounded": (rounded(tables), given, {}),
                "picks rounded, legacy mode": (rounded(tables), given, dict(legacy_hypoinverse141=True))}
        with tempfile.TemporaryDirectory() as folder:
            out = original_nonlinloc.locate(obspy.read_events(str(path)), stations, model, workdir=folder)
            control = nll.io.read_control_inputs(Path(folder) / "nll_P.in")
            files = sorted((Path(folder) / "time").glob("*.time.hdr"))
            theirs = [g for f in files for g in sio.read_grid(f, mmap=False)]
    search, frame = control["locate"]["search_grid"], control["projection"]
    return rows(out), {
        "original's search": (tables, dict(velocity_model=model), dict(search_grid=search, projection=frame)),
        "original's search and times": (tables, dict(grids=theirs), dict(search_grid=search))}


table = []
for name, (label, layers) in case.given_models().items():
    if layers is None:
        continue
    for program in ("hypoinverse", "nonlinloc"):
        theirs, others = run_original(program, layers)
        model = model_of(program, stations, layers)
        ours, _ = locate(program, tables, stations, model)
        kept = study[(study.program == program) & (study.model == name)].set_index("event").loc[ours.event]
        for column in ("latitude", "longitude", "depth", "rms"):
            assert np.array_equal(ours[column], kept[column], equal_nan=True), (program, name, column)
        runs = {"as the study ran it": ours}
        for mode, (picks, inputs, settings) in others.items():
            runs[mode], _ = locate(program, picks, stations, inputs, **settings)
        far = errors(theirs, events, case.to_xy)
        for mode, mine in runs.items():
            x, y = case.to_xy(mine.latitude, mine.longitude)
            x0, y0 = case.to_xy(theirs.latitude, theirs.longitude)
            own = errors(mine, events, case.to_xy)
            table.append(pd.DataFrame(dict(
                program=program, model=name, mode=mode, event=mine.event, horizontal=np.hypot(x - x0, y - y0),
                depth=(mine.depth - theirs.depth).abs(), time=(mine.time - theirs.time).dt.total_seconds().abs(),
                rms=(mine.rms - theirs.rms).abs(), depth_stated=mine.depth_stated, depth_stated_original=theirs.depth_stated,
                located=mine.depth.notna(), located_original=theirs.depth.notna(),
                horizontal_error=own.horizontal_error, horizontal_error_original=far.horizontal_error,
                depth_error=own.depth_error, depth_error_original=far.depth_error)))
table = pd.concat(table, ignore_index=True)
limits = np.array([TOLERANCE[p] for p in table.program])
found = table[["horizontal", "depth", "time", "rms"]].to_numpy()
table["within"] = (found <= limits).all(1) | (~table.located & ~table.located_original)
table.round(5).to_csv(RESULTS / "oracle_events.csv", index=False)


def one(g):
    absolute = g[["depth_error", "depth_error_original"]].abs()
    return pd.Series(dict(
        events=len(g), same_located=int((g.located == g.located_original).sum()), within=int(g.within.sum()),
        horizontal_median=g.horizontal.median(), horizontal_largest=g.horizontal.max(),
        depth_median=g.depth.median(), depth_largest=g.depth.max(), rms_largest=g.rms.max(),
        error_median=g.horizontal_error.median(), error_median_original=g.horizontal_error_original.median(),
        depth_error_median=absolute.depth_error.median(), depth_error_median_original=absolute.depth_error_original.median()))


summary = table.groupby(["program", "model", "mode"], sort=False)[table.columns.tolist()].apply(one).reset_index()
summary.round(4).to_csv(RESULTS / "oracle_summary.csv", index=False)
print(summary.round(3).to_string())

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the locations: the original Hypoinverse 1.41 and NonLinLoc, on the first draw in
the 3D earth, from the good and the too fast first model.

Both get the picks, stations and models that seis got; station delays are taken off the picks, which
is the same. seis is run beside them as scripts/05_locate.py runs it, which must reproduce
results/locations.parquet. Two things are made alike:

- Hypoinverse hangs the top of its model at the height of the stations. seis cuts the model there,
  for each event at the mean height of the stations closest to its start. So the original gets each
  event by itself, with the model cut at the height that seis states (`depth_datum`). `files` is
  seis's legacy mode, which has the original's errors, on the files that the original read, which
  round times to 0.01 s and velocities to 10 m/s; `double` compares that with the original
  compiled in double precision with longer angle constants (scripts/39_build_hyp2000_double.sh).
  For the events that still differ, `nudged` runs the original NUDGES times on picks that are moved
  by up to 5 ms, half the unit of its files, and takes the answer nearest to seis's.
- NonLinLoc has no default search: `search` is seis on the projection and search grid of the
  original, `times` also on its travel times, `rounded` also with the picks rounded to 0.1 ms, as in
  the files of the original.

SEIS_BIN_DIR is the folder of the programs that seis's scripts/build_reference.sh builds.
Writes results/oracle_locations.csv (a row for each event and step), results/oracle_summary.csv (its
errors, and how many have the truth inside the stated errors, are of the 48 events under and near the
network), and results/oracle_tolerances.json, the tolerances and how many locations of each step are
within them.
"""

import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import running  # noqa: E402
import seis.io as sio  # noqa: E402
from seis.core.tables import to_tables  # noqa: E402
from seis.test.reference import hypoinverse as original_hypoinverse  # noqa: E402
from seis.test.reference import nonlinloc as original_nonlinloc  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
OF = ["horizontal", "depth", "time", "rms"]  # what the tolerances of seis's oracle tests are of (m, m, s, s)
TOLERANCE = {"hypoinverse": (50.0, 100.0, 0.015, 0.011), "nonlinloc": (0.085, 24.15, 0.0053, 0.0018)}
NUDGES = 24
warnings.simplefilter("ignore")
DOUBLE = STUDY / "build" / "hyp2000-double"
if not (DOUBLE / "hyp2000").exists():
    raise SystemExit("build the double-precision experiment first: bash scripts/39_build_hyp2000_double.sh")

events = pd.read_csv(RESULTS / "events.csv")
stations = pd.read_csv(RESULTS / "stations.csv")
picks = running.tables(running.read_picks("3d", 1), events.event[events.use == "judged"])
study = pd.read_parquet(RESULTS / "locations.parquet").query("earth == '3d' and draw == 1").set_index(["program", "first", "with"])
key = ["earth", "draw", "first", "run"]
found = pd.read_csv(RESULTS / "models.csv").set_index(key).sort_index()
late = pd.read_csv(RESULTS / "delays.csv").set_index(key).sort_index()


def without(delays):
    """The picks less the station delays."""
    if delays is None:
        return picks
    d = delays.set_index("station")
    p = picks.picks
    off = np.where(p.phase_hint == "S", d.s_delay.reindex(p.station), d.p_delay.reindex(p.station))
    return picks.replace(picks=p.assign(time=p.time - pd.to_timedelta(np.nan_to_num(off), unit="s")))


def differences(program, mine, theirs):
    """What two locations of each event differ by, whether within the tolerances, and their errors."""
    a, b = (running.error_ratios(errors(x, events, case.to_xy).assign(program=program)) for x in (mine, theirs))
    out = pd.DataFrame(dict(
        event=a.event, horizontal=np.hypot(a.east_error - b.east_error, a.north_error - b.north_error),
        depth=(a.depth - b.depth).abs(), time=(a.time_error - b.time_error).abs(), rms=(a.rms - b.rms).abs(),
        horizontal_error=a.horizontal_error, horizontal_error_original=b.horizontal_error,
        depth_error=a.depth_error.abs(), depth_error_original=b.depth_error.abs(),
        epicentre_inside=a.epicentre_ratio <= 1, epicentre_inside_original=b.epicentre_ratio <= 1,
        depth_inside=a.depth_ratio <= 1, depth_inside_original=b.depth_ratio <= 1))
    return out.assign(within=(out[OF].to_numpy() <= np.array(TOLERANCE[program])).all(1))


def original(catalog, model, work, programs):
    """The origins of the original Hypoinverse in the folder `programs`; its files stay in `work`."""
    work.mkdir()
    kept, os.environ["SEIS_BIN_DIR"] = os.environ["SEIS_BIN_DIR"], str(programs)
    try:
        return running.origins(to_tables(original_hypoinverse.locate(catalog, stations, model, workdir=work)))
    finally:
        os.environ["SEIS_BIN_DIR"] = kept


def by_hypoinverse(model, catalog, table):
    """The original, one event at a time, with the model cut at the height that seis used; seis's
    legacy mode on the original's files; and the original in double precision, and with picks nudged."""
    out = {"original": [], "files": [], "double": []}
    nudged, rng = [], np.random.default_rng([case.SEED, 4])
    for event, datum in zip(table.event_id, table.depth_datum):
        one = catalog.select(event)
        if np.isnan(datum):
            for rows in out.values():
                rows.append(running.origins(one))
            continue
        tops = np.r_[0.0, model.depth.to_numpy()[1:] + datum]
        cut = running.velocity.layered_model(tops, model.vp.to_numpy(), model.vs.to_numpy())
        with tempfile.TemporaryDirectory() as folder:
            work, again = Path(folder) / "single", Path(folder) / "double"
            out["original"].append(original(one, cut, work, os.environ["SEIS_BIN_DIR"]))
            out["double"].append(original(one, cut, again, DOUBLE))
            for name in ("seis.sta", "seis.phs", "seis_p.crh", "seis_s.crh"):
                assert (work / name).read_bytes() == (again / name).read_bytes(), name
            read, sites, _ = running.hypo.io.read_inputs(work / "seis.sta", work / "seis.phs")
            legacy = running.hypo.legacy.locate(read, sites, work / "seis_p.crh", s_velocity_model=work / "seis_s.crh")
            out["files"].append(running.origins(legacy).assign(event=event))
            if not differences("hypoinverse", out["files"][-1], out["double"][-1]).within.all():
                found = []
                for k in range(NUDGES):
                    moved = one.picks.time + pd.to_timedelta(rng.uniform(-0.005, 0.005, len(one.picks)), unit="s")
                    found.append(original(one.replace(picks=one.picks.assign(time=moved)), cut, Path(folder) / f"nudged{k}", os.environ["SEIS_BIN_DIR"]))
                far = [(differences("hypoinverse", out["files"][-1], x)[OF].to_numpy() / TOLERANCE["hypoinverse"]).max() for x in found]
                nudged.append((out["files"][-1], found[int(np.argmin(far))]))
    out = {name: pd.concat(rows, ignore_index=True) for name, rows in out.items()}
    steps = {"files": (out["files"], out["original"]), "double": (out["files"], out["double"])}
    if nudged:
        steps["nudged"] = tuple(pd.concat(rows, ignore_index=True) for rows in zip(*nudged))
    return out["original"], steps


def steps(program, model, delays):
    """{step: (seis's origins, the original's)}."""
    if program == "hypoinverse":
        mine = running.hypo.locate(picks, stations, model, delays=delays)
        theirs, others = by_hypoinverse(model, without(delays), running.hypo.origin_table(mine))
        return {"as run": (running.origins(mine), theirs), **others}
    mine = running.locate_with(program, picks, stations, running.input_of(program, stations, model), delays)
    shifted = without(delays)
    with tempfile.TemporaryDirectory() as folder:
        theirs = running.origins(to_tables(original_nonlinloc.locate(shifted, stations, model, workdir=folder)))
        _, _, options = running.nll.io.read_inputs(Path(folder) / "nll_P.in", root=folder)
        search = {k: options["settings"][k] for k in ("projection", "search_grid")}
        grids = [g for f in sorted((Path(folder) / "time").glob("*.time.hdr")) for g in sio.read_grid(f)]
        same = running.nll.locate(shifted, stations, model, settings=search)
        fine = shifted.replace(picks=shifted.picks.assign(time=shifted.picks.time.dt.round("100us")))
        times, rounded = (running.nll.locate(c, stations, grids=grids, settings={"search_grid": search["search_grid"]}) for c in (shifted, fine))
        return {"as run": (mine, theirs), "search": (running.origins(same), theirs), "times": (running.origins(times), theirs),
                "rounded": (running.origins(rounded), theirs)}


rows = []
for program in ("hypoinverse", "nonlinloc"):
    for name in ("good", "fast"):
        _, vp, vs = case.first_models()[name]
        m = found.loc[("3d", 1, name, "default")]
        inverted = running.layers(m.vp.to_numpy(), m.vs.to_numpy())
        for what, model, delays in (("first", running.layers(vp, vs), None), ("inverted", inverted, None),
                                    ("inverted+delays", inverted, late.loc[("3d", 1, name, "default")])):
            for step, (mine, theirs) in steps(program, model, delays).items():
                if step == "as run":
                    kept = study.loc[(program, name, what)].set_index("event").loc[mine.event]
                    assert np.allclose(mine[["latitude", "longitude", "depth"]], kept[["latitude", "longitude", "depth"]], atol=1e-9, rtol=0, equal_nan=True)
                rows.append(differences(program, mine, theirs).assign(program=program, step=step, **{"first": name, "with": what}))
table = pd.concat(rows, ignore_index=True).merge(events[["event", "group"]], on="event")
order = ["program", "first", "with", "step", "event", "group"]
table = table[order + [c for c in table if c not in order]]
table.round(4).to_csv(RESULTS / "oracle_locations.csv", index=False)
network = table[table.group != "outside"]
summary = table.groupby(["program", "first", "with", "step"], sort=False).agg(
    events=("event", "size"), within=("within", "sum"), horizontal=("horizontal", "median"), horizontal_largest=("horizontal", "max"),
    depth=("depth", "median"), depth_largest=("depth", "max"))
network = network.groupby(["program", "first", "with", "step"], sort=False)
summary = summary.join(network[["horizontal_error", "horizontal_error_original", "depth_error", "depth_error_original"]].median().add_suffix("_median")).join(
    network[["epicentre_inside", "epicentre_inside_original", "depth_inside", "depth_inside_original"]].sum())
summary.round(1).reset_index().to_csv(RESULTS / "oracle_summary.csv", index=False)
print(summary.round(1).to_string())
within = table.groupby(["program", "step"], sort=False).within
shares = pd.DataFrame(dict(locations=within.size(), within=within.sum()))
tolerances = {program: {"tolerances": dict(zip(OF, limits)), "steps": shares.loc[program].to_dict("index")} for program, limits in TOLERANCE.items()}
(RESULTS / "oracle_tolerances.json").write_text(json.dumps(tolerances, indent=2) + "\n")
print(shares)

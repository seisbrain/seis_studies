# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: every original program on the first draw of both hours, on the input seis got.

- PhaseNet and EQTransformer: SeisBench's `classify` with the same weights, by its defaults.
- FilterPicker 1.1.0, against seis's legacy mode; ObsPy's recursive STA/LTA and trigger_onset.
- PyOcto 0.2.2, on the stations, picks, table of times and settings that seis's `octo.associate`
  passes to its core.
- REAL, on files of the picks, stations and table of times, against seis's legacy mode on the same
  files; its place in the grid, as its last step starts from the clock.
- Hypoinverse 1.41, on the events of PhaseNet and Octo; then seis in legacy mode on the original's
  files, which round the input.

Every run of seis is made again and has to give the study's own result, in all columns used. Only
the first of the ten draws is compared. `same`: picks or events that both have; `within`: of these,
those within the tolerances below. `found` and `false`: the true events that each program's catalog
has, and its events that are none. Writes results/oracle_picks.csv, oracle_events.csv and
oracle_locations.csv.
"""

import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import seisbench.models as sbm

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import chains  # noqa: E402
import matching  # noqa: E402
import records  # noqa: E402
import seis.associate.octo as octo  # noqa: E402
import seis.associate.octo.core as octo_core  # noqa: E402
import seis.associate.real as real  # noqa: E402
import seis.locate.hypoinverse as hypo  # noqa: E402
from seis import pick  # noqa: E402
from seis.associate.real import compat  # noqa: E402
from seis.core.velocity import velocity_at  # noqa: E402
from seis.test.reference import hypoinverse as original_hypoinverse  # noqa: E402
from seis.test.reference import pick as original_pick  # noqa: E402
from seis.test.reference import pyocto as original_octo  # noqa: E402
from seis.test.reference import real as original_real  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
KEY = ["station", "channel", "phase_hint", "time"]
START = np.datetime64(case.START, "ns")
#: The tolerances of seis's own comparisons: a picker's probability (tests/oracle_tests/test_ml.py), Octo's
#: times (s) and places (m) (PORTING.md of seis-octo), and Hypoinverse's epicentre and depth (m), time and
#: RMS (s) (PORTING.md of seis-hypoinverse); stated errors, 15 m and 3 %.
PROBABILITY, OCTO = 5e-5, dict(time=1e-6, x=1e-3, y=1e-3, depth=1e-3)
HYPOINVERSE = {"as the study ran it": (100.0, 100.0, 0.015, 0.006), "legacy mode, on the original's files": (50.0, 100.0, 0.010, 0.006)}
STATED = 15.0, 0.03


def compared(ours, theirs, on, limits):
    """How many rows both have, only one has, and how many of both are within `limits` (column to
    tolerance), with the largest difference of each."""
    ours, theirs = (t.assign(copy=t.groupby(on).cumcount()) for t in (ours, theirs))  # (of equal rows, one to one)
    m = ours.merge(theirs, on=[*on, "copy"], how="outer", suffixes=("", "_original"), indicator="where")
    both = m[m["where"] == "both"]
    apart = pd.DataFrame({v: (both[v] - both[f"{v}_original"]).abs() for v in limits}, index=both.index)
    return dict(seis=len(ours), original=len(theirs), same=len(both), within=int((apart <= pd.Series(limits, dtype=float)).all(axis=1).sum()), only_seis=int((m["where"] == "left_only").sum()),
                only_original=int((m["where"] == "right_only").sum()),
                **{f"{v}_difference": float(apart[v].max()) for v in limits})


# --- Pickers
def seisbench(model, waves):
    out = model.classify(waves.copy()).picks
    return pd.DataFrame(dict(station=[p.trace_id.split(".")[1] for p in out], phase_hint=[p.phase for p in out],
                             time=np.array([p.peak_time.ns for p in out]).astype("datetime64[ns]"), strength=[float(p.peak_value) for p in out]))


def by_trace(waves, run):
    """The picks of `run(samples)` (indices of samples) of every trace whose component is picked."""
    rows = [pd.DataFrame(dict(station=tr.stats.station, channel=tr.stats.channel, phase_hint=case.PHASES[tr.stats.channel[-1]],
                              time=START + (np.asarray(run(tr.data)) * round(1e9 / case.RATE)).astype("timedelta64[ns]")))
            for tr in waves if case.PHASES.get(tr.stats.channel[-1])]
    return pd.concat(rows, ignore_index=True)


def sta_lta(x):
    on, off = (pick.DEFAULTS["recursive"][k] for k in ("on", "off"))
    onsets = original_pick.trigger(original_pick.characteristic(x, case.RATE, "recursive"), on, off)
    return np.array([o[0] for o in onsets], dtype=np.int64)


def pickers(hour, waves):
    studied = pd.read_parquet(RESULTS / "picks.parquet").query("hour == @hour and draw == 1")
    for picker, cls, version in (("PhaseNet", sbm.PhaseNet, "2"), ("EQTransformer", sbm.EQTransformer, "3")):  # the versions seis takes
        ours = chains.PICKERS[picker](waves)
        same_as_studied(ours, studied, picker)
        model = cls.from_pretrained("original", version_str=version)
        yield dict(hour=hour, picker=picker, mode="as the study ran it",
                   **compared(ours, seisbench(model, waves), ["station", "phase_hint", "time"], dict(strength=PROBABILITY)))
    ours = chains.PICKERS["FilterPicker"](waves)
    same_as_studied(ours, studied, "FilterPicker")
    theirs = by_trace(waves, lambda x: original_pick.filterpicker110(x, case.RATE)[0]["index"])
    legacy = pick.filterpicker(waves, phases=case.PHASES, legacy_filterpicker110=True)
    for mode, mine in (("as the study ran it", ours), ("legacy mode", legacy)):
        yield dict(hour=hour, picker="FilterPicker", mode=mode, **compared(mine[KEY], theirs, KEY, {}))
    ours = chains.PICKERS["STA/LTA"](waves)
    same_as_studied(ours, studied, "STA/LTA")
    yield dict(hour=hour, picker="STA/LTA", mode="as the study ran it", **compared(ours[KEY], by_trace(waves, sta_lta), KEY, {}))


def same_as_studied(ours, studied, picker):
    kept = studied[studied.picker == picker]
    columns = [*KEY, "strength", "uncertainty"]
    pd.testing.assert_frame_equal(ours[columns].reset_index(drop=True), kept[columns].reset_index(drop=True), check_dtype=False, check_exact=True)


# --- Associators. An event is the set of its picks, by station, phase and time: where both horizontals of a
# station have an S pick at the same time, a program may take either.
def texts(picks):
    phase = picks.phase_hint if "phase_hint" in picks else picks.phase
    return (picks.station + "|" + phase + "|" + picks.time.dt.round("10ms").dt.strftime("%H:%M:%S.%f")).to_numpy(str)


def sets(event, text):
    """The picks of each event as one text, in the order of the events."""
    p = pd.DataFrame(dict(event=np.asarray(event), pick=text)).sort_values(["event", "pick"])
    return p.groupby("event").pick.agg(" ".join)


def of_study(hour, picker, associator, events, matched):
    """Whether `events` are the study's, and the true event of each pick as sets() writes it."""
    kept = pd.read_parquet(RESULTS / "catalog.parquet").query("hour == @hour and draw == 1 and picker == @picker and associator == @associator")
    columns = ["picks", "event", "right", "merged", "split"]
    pd.testing.assert_frame_equal(matching.match_events(events, matched)[columns], kept[columns].reset_index(drop=True))


def score(events, matched, name):
    """How many true events a catalog has, by the rule of matching.match_events, and how many false ones."""
    own = []
    for picks in events.picks:
        counts = matched.reindex(picks.split(" ")).value_counts()
        real = counts.drop("", errors="ignore")
        own.append(real.index[0] if len(real) and real.iloc[0] > counts.sum() / 2 else "")
    return {f"{name}found": len(set(own) - {""}), f"{name}false": own.count("")}


def of_octo(picks):
    """seis's events and PyOcto's, on what seis passes to its core."""
    model, core = case.velocity_model(), octo_core.associate_arrays
    asked, got = {}, {}

    def resolve(source, station_ids=None, _original=octo_core.resolve_model, **kwargs):
        asked.update(kwargs, ids=list(station_ids))
        return _original(source, station_ids, **kwargs)

    def both(*arrays, **settings):
        given = (picks.time - START).dt.total_seconds()
        assert np.allclose(arrays[3] - arrays[3][0], given - given.iloc[0], rtol=0, atol=1e-6)  # the picks, in their order
        got["picks"] = texts(picks)
        got["ours"] = core(*arrays, **settings)
        got["theirs"] = pyocto(model, asked, arrays, settings)
        return got["ours"]

    with mock.patch.object(octo_core, "resolve_model", resolve), mock.patch.object(octo_core, "associate_arrays", both):
        studied = chains.ASSOCIATORS["Octo"](picks)
    return studied, *(pd.DataFrame(dict(picks=sets(o["event"], got["picks"][o["pick"]]).to_numpy(), time=o["time"], x=o["x"], y=o["y"], depth=o["depth"]))
                 for o in (events_of(got["ours"]), got["theirs"]))


def events_of(out):
    return dict(event=out["assignment_event"], pick=out["assignment_pick"], **{k: out[k] for k in ("time", "x", "y", "depth")})


def pyocto(model, asked, arrays, settings):
    x, y, z, seconds, station, phase = (np.asarray(a) for a in arrays)
    given = {k: v for k, v in settings.items() if k in octo_core._SETTINGS and v is not None and k != "legacy_pyocto"}
    for k in ("picks", "p_picks", "s_picks", "p_and_s_picks"):  # PyOcto's names, and its km
        if f"min_{k}" in given:
            given[f"n_{k}"] = given.pop(f"min_{k}")
    for k in ("min_node_size", "min_node_size_location"):
        if k in given:
            given[k] /= 1000
    po, ids = original_octo.load(), np.asarray(asked["ids"], dtype=object)
    table = octo.travel_time_table(model, grid_spacing=float(octo_core.DEFAULTS.value("grid_spacing", asked["grid_spacing"])),
                                   max_distance=asked["max_distance"], max_depth=asked["max_depth"],
                                   solver=octo_core.DEFAULTS.value("solver", asked["solver"]))
    tolerance = float(octo_core.DEFAULTS.value("tolerance", None))
    at_top = [float(velocity_at(model, 0.0, p)) for p in "PS"]
    rows = np.flatnonzero(station >= 0)
    with tempfile.TemporaryDirectory() as folder:
        table.write(f"{folder}/table")
        events, taken = original_octo.associate(
            pd.DataFrame(dict(station=ids[station[rows]], time=seconds[rows], phase=np.where(phase[rows] == 0, "P", "S"))),
            pd.DataFrame(dict(id=ids, x=x / 1000, y=y / 1000, z=z / 1000)),
            po.VelocityModel1D(f"{folder}/table", tolerance, None, at_top[0] / 1000, at_top[1] / 1000), n_threads=1,
            **{k: tuple(float(v) / 1000 for v in settings[s]) for k, s in (("xlim", "xlim"), ("ylim", "ylim"), ("zlim", "depth_range"))},
            time_before=float(settings["time_before"]), **given)
    row = pd.Series(np.arange(len(events)), index=events["idx"].to_numpy())
    return dict(event=row[taken.event_idx].to_numpy(), pick=rows[taken.pick_idx], time=events.time.to_numpy(float),
                **{to: events[k].to_numpy(float) * 1000 for to, k in (("x", "x"), ("y", "y"), ("depth", "z"))})


def of_real(picks):
    """seis's events in the grid as the study ran it, in legacy mode, and REAL's, as REAL prints them."""
    day = str(case.START)[:10]
    stations, table, d = case.station_table(), chains.travel_times(), real.DEFAULTS
    degree = 111_190.0
    apart = [float(np.diff(np.unique(table[c]))[0]) for c in ("distance", "depth")]
    options = dict(
        D=f"{day.replace('-', '/')}/{stations.latitude.mean():.4f}", V=f"{case.VP / 1000}/{case.VS / 1000}",
        R=f"{case.SEARCH_RADIUS / degree:.6f}/{d['max_depth'] / 1000}/{case.SEARCH_RADIUS / 5 / degree:.6f}/{d['depth_spacing'] / 1000}/{d['min_interevent_time']}",
        S=f"{d['min_p_picks']}/{d['min_s_picks']}/{d['min_picks']}/{d['min_p_and_s_picks']}/{d['std0']}/{d['dtps']}/{d['nrt']}/{d['drt']}/100/{d['rsel']}",
        G=f"{table.distance.max() / degree:.6f}/{table.depth.max() / 1000}/{apart[0] / degree:.6f}/{apart[1] / 1000}")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        real.io.write_stations(stations, folder / "station.dat")
        real.io.write_picks(picks, folder / "picks", date=day)
        real.io.write_travel_time_table(table, folder / "ttdb.txt")
        files = (folder / "station.dat", folder / "picks", folder / "ttdb.txt")
        theirs = original_real.run(*files, **options, threads=4)
        compat.run(*files, **options, directory=folder / "seis")
        legacy = {n: (folder / "seis" / n).read_text() for n in original_real.FILES}
    out = []
    for text in (legacy, theirs):
        events, taken = real.io.read_phase_sel(text=text["phase_sel.txt"])
        out.append(pd.DataFrame(dict(picks=sets(taken.event_idx, texts(taken)).to_numpy(),
                                     time=(events.time - pd.Timestamp(day)).dt.total_seconds(), latitude=events.latitude,
                                     longitude=events.longitude, depth=events.depth)))
    mine = chains.ASSOCIATORS["REAL"](picks)
    return mine, pd.DataFrame(dict(picks=sets(mine.picks.event_id, texts(mine.picks)).to_numpy())), *out


def associators(hour, arrivals):
    kept = pd.read_parquet(RESULTS / "picks.parquet").query("hour == @hour and draw == 1")
    for picker, p in kept.groupby("picker", sort=False):
        print(hour, picker, len(p), "picks", flush=True)
        p = p.drop(columns=["hour", "draw", "picker"])
        matched = matching.match_picks(p, arrivals)
        true = pd.Series(matched.event.to_numpy(), index=texts(matched))
        true = true[~true.index.duplicated()]  # both horizontals at the same time: the same arrival
        events, ours, theirs = of_octo(p)
        of_study(hour, picker, "Octo", events, matched)
        yield dict(hour=hour, picker=picker, associator="Octo", mode="as the study ran it",
                   **compared(ours, theirs, ["picks"], OCTO), **score(ours, true, ""), **score(theirs, true, "original_"))
        events, studied, legacy, theirs = of_real(p)
        of_study(hour, picker, "REAL", events, matched)
        yield dict(hour=hour, picker=picker, associator="REAL", mode="as the study ran it", **compared(studied, theirs, ["picks"], {}),
                   **score(studied, true, ""), **score(theirs, true, "original_"))
        yield dict(hour=hour, picker=picker, associator="REAL", mode="legacy mode, on REAL's files",  # as printed: equal
                   **compared(legacy, theirs, ["picks"], dict.fromkeys(["time", "latitude", "longitude", "depth"], 0.0)),
                   **score(legacy, true, ""), **score(theirs, true, "original_"))


# --- Hypoinverse
def locations(hour):
    picks = pd.read_parquet(RESULTS / "picks.parquet").query("hour == @hour and draw == 1 and picker == 'PhaseNet'")
    events = chains.ASSOCIATORS["Octo"](picks.drop(columns=["hour", "draw", "picker"]))
    stations, model = case.station_table(), case.velocity_model()
    order = events.events.event_id

    def rows(out):
        o = hypo.origin_table(out).set_index("event_id").reindex(order)  # (not located: empty)
        return pd.DataFrame(dict(time=o.time.to_numpy(), latitude=o.latitude.to_numpy(), longitude=o.longitude.to_numpy(),
                                 depth=o.depth.to_numpy(), rms=o.standard_error.to_numpy(), epicentre_stated=o.horizontal_uncertainty.to_numpy(),
                                 depth_stated=o.depth_uncertainty.to_numpy()))

    ours = rows(hypo.locate(events, stations, model))
    kept = pd.read_parquet(RESULTS / "located.parquet").query("hour == @hour and draw == 1 and times == 'picked'")
    for mine, study in (("time", "time"), ("latitude", "latitude"), ("longitude", "longitude"), ("depth", "depth"),
                        ("epicentre_stated", "horizontal_uncertainty"), ("depth_stated", "depth_uncertainty")):
        pd.testing.assert_series_equal(ours[mine], kept[study].reset_index(drop=True), check_names=False, check_exact=True)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        theirs = rows(original_hypoinverse.locate(events, stations, model, workdir=folder))
        data, _ = hypo.io.read_inputs(folder / "seis.sta", folder / "seis.phs", trials="header")
        layers = {f"{w}_model": hypo.io.read_crh(folder / f"seis_{w}.crh")[1] for w in "ps"}
        out = hypo.locate_arrays(**data, **layers, legacy_hypoinverse141=True)
    legacy = pd.DataFrame(dict(time=pd.to_datetime(np.round(out["origin_time"] * 1e6).astype("int64"), unit="us"), latitude=out["latitude"],
                               longitude=out["longitude"], depth=out["depth"], rms=out["rms"], epicentre_stated=out["erh"], depth_stated=out["erz"]))
    for mode, mine in (("as the study ran it", ours), ("legacy mode, on the original's files", legacy)):
        x, y = case.to_xy(mine.latitude, mine.longitude)
        x0, y0 = case.to_xy(theirs.latitude, theirs.longitude)
        apart = pd.DataFrame(dict(horizontal=np.hypot(x - x0, y - y0), depth=(mine.depth - theirs.depth).abs(),
                                  time=(mine.time - theirs.time).dt.total_seconds().abs(), rms=(mine.rms - theirs.rms).abs()))
        near = (apart <= np.array(HYPOINVERSE[mode])).all(axis=1)
        stated = pd.DataFrame({c: (mine[c] - theirs[c]).abs() - STATED[1] * theirs[c] for c in ("epicentre_stated", "depth_stated")})
        yield dict(hour=hour, mode=mode, events=len(apart), located=int(mine.depth.notna().sum()), original_located=int(theirs.depth.notna().sum()),
                   within=int(near.sum()), stated_within=int((stated <= STATED[0]).all(axis=1).sum()),
                   **{f"{c}_median": apart[c].median() for c in apart}, **{f"{c}_largest": apart[c].max() for c in apart},
                   **{f"{c}_largest_difference": (mine[c] - theirs[c]).abs().max() for c in stated})


tables = {"oracle_picks": [], "oracle_events": [], "oracle_locations": []}
for name in ("quiet", "busy"):
    motion, _, arrivals = records.hour(name, 1)
    tables["oracle_picks"] += pickers(name, records.stream(motion))
    tables["oracle_events"] += associators(name, arrivals)
    tables["oracle_locations"] += locations(name)
for name, rows in tables.items():
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6g")
    print(table.round(5).to_string())

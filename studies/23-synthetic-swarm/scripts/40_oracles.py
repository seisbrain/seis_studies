# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles: other programs on the first draw, each on what seis's step got.

    picks           FilterPicker 1.1.0 on the vertical of one station, and ObsPy's ar_pick in the windows of it
    association     PyOcto 0.2.2 on seis's picks and tables of travel times
    locations       Hypoinverse 1.41 on the associated events
    magnitudes      ObsPy's Wood-Anderson and Hutton and Boore's formula, on the picks of the known events
    detection       EQcorrscan 0.5.2 with the waveforms and thresholds of seis's subspace detectors
    relocation      HypoDD 2.1b on the same differential times
    statistics      SeismoStats 1.0.1: completeness and b
    planes          hypo_fault_imaging 0.1.1 and FaultNVC 0.2.0 on the relocated catalogs

    python -I scripts/40_oracles.py [name ...]     (default: all)

Writes results/oracle_<name>.json.
"""

import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import obspy
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import seis  # noqa: E402
import seis.associate.octo as octo  # noqa: E402
import seis.locate.hypodd as hdd  # noqa: E402
import seis.locate.hypoinverse as hypo  # noqa: E402
import truth  # noqa: E402
import workflow as w  # noqa: E402
from seis import pick  # noqa: E402
from seis.core import to_obspy  # noqa: E402
from seis.core.tables import to_tables  # noqa: E402

HERE, RESULTS = Path(__file__).resolve().parent, case.STUDY / "results"
RECORDS = case.WORK / "records" / "01"
INVENTORY = seis.read_inventory(str(case.WORK / "stations.xml"))
MODEL = w.user_model(case.USER_LAYERS, case.USER_VP_VS)
TRUE = truth.truth(1)
warnings.simplefilter("ignore")


class Kept(dict):
    """What 04_catalogs.py kept of the first draw, read when it is needed."""

    def __missing__(self, name):
        self[name] = pickle.loads((case.WORK / "catalogs" / "kept" / f"{name}.pkl").read_bytes())
        return self[name]


KEPT = Kept()


def spread(x):
    x = np.abs(np.asarray(x, float))
    return {"median": float(np.median(x)), "largest": float(x.max())} if len(x) else {}


def elsewhere(variable, script, *args, given=None):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    run = subprocess.run([os.environ[variable], "-I", str(HERE / script), *map(str, args)], text=True, env=env,
                         input=None if given is None else json.dumps(given), capture_output=True)
    if run.returncode:
        raise RuntimeError(f"{script} {args}: {run.stderr[-3000:]}")
    return json.loads(run.stdout.splitlines()[-1]) if given is not None else None


def picks():
    """The day of station S01, in the band of the picker, and the 40 s windows around its triggers."""
    from seis.test.reference import pick as original

    band = (seis.spool([str(RECORDS / "swarm-S01.mseed")]).chunk(time=None).detrend("time").taper(time=(1.0, "s"))
            .pass_filter(time=(2.0, 20.0), zerophase=False).load())
    ours, legacy, out = pick.filterpicker(band), pick.filterpicker(band, legacy_filterpicker110=True), {"FilterPicker": {}}
    trace = band.to_obspy().select(component="Z")[0]
    theirs, _ = original.filterpicker110(trace.data, case.RATE)
    for name, mine in (("default", ours), ("legacy mode", legacy)):
        at = np.rint((mine.time - trace.stats.starttime.datetime).dt.total_seconds() * case.RATE).astype(int)
        out["FilterPicker"][name] = {"seis": len(at), "original": len(theirs["index"]),
                                     "same_sample": int(np.isin(at, theirs["index"]).sum())}
    apart = {"default": [], "legacy mode": []}
    for p in ours.itertuples():
        window = band.select(time=(p.time - pd.Timedelta("10s"), p.time + pd.Timedelta("30s")))
        traces = window.to_obspy()
        begin = pd.Timestamp(traces[0].stats.starttime.datetime)
        both = original.ar_aic(*(traces.select(component=c)[0].data for c in "ZNE"), case.RATE)
        for name in apart:
            found = pick.ar_aic(window, legacy_obspy=name != "default").set_index("phase_hint").time
            apart[name] += [(found[phase] - begin).total_seconds() - t for phase, t in zip("PS", both) if phase in found]
    out["AR-AIC"] = {name: {"picks": len(x), "difference_s": spread(x), "within_a_sample": int((np.abs(x) <= 0.0201).sum())}
                     for name, x in apart.items()}
    return out


def association():
    from chain_oracle import Octo, compare_octo

    with tempfile.TemporaryDirectory() as folder:
        runs = Octo(folder)
        with runs.record():
            octo.associate(KEPT["picks"], INVENTORY, MODEL)
        with runs.pyocto():
            octo.associate(KEPT["picks"], INVENTORY, MODEL)
    ours, theirs = (call["out"] for call in runs.calls)
    # Two picks of one station, phase and time are the same to PyOcto, which takes either of them.
    same = KEPT["picks"].groupby(["network", "station", "phase_hint", "time"], sort=False).ngroup().to_numpy()
    return compare_octo(ours, theirs, same)


def locations():
    """As the study ran it, with the inputs that the original read from its files, which round them, and in
    the mode that rounds azimuths to whole degrees as the original does."""
    from chain_oracle import compare_locations, hypoinverse, locate_on_files

    events, out = octo.associate(KEPT["picks"], INVENTORY, MODEL), {}
    with tempfile.TemporaryDirectory() as folder:
        theirs = to_obspy(hypoinverse(events, INVENTORY, MODEL, workdir=folder))
        for name, ours in (("as run", hypo.locate(events, INVENTORY, MODEL)),
                           ("on the original's files", locate_on_files(events, INVENTORY, MODEL, folder)),
                           ("on its files, in legacy mode", locate_on_files(events, INVENTORY, MODEL, folder,
                                                                            legacy_hypoinverse141=True))):
            _, result = compare_locations(to_obspy(ours), theirs)
            keep = "events", "events_within", "origins_within", "events_beyond", "largest", "median", "tolerance"
            out[name] = {k: result[k] for k in keep}
    return out


def magnitudes():
    """The Wood-Anderson amplitudes of the known events, from the same records and in the same windows."""
    from obspy.signal.invsim import WOODANDERSON, simulate_seismometer

    inventory = obspy.read_inventory(str(case.WORK / "stations.xml"))
    difference, origins = [], KEPT["known"].origins.query("preferred").set_index("event_id").time
    for (station, channel), rows in KEPT["known"].amplitudes.groupby(["station", "channel"]):
        day = obspy.read(str(RECORDS / f"swarm-{station}.mseed")).select(channel=channel)
        for row in rows.itertuples():
            at = obspy.UTCDateTime(row.reference.isoformat())
            origin = obspy.UTCDateTime(origins[row.event_id].isoformat())
            part = day.slice(origin - 60, origin + 60 - 1 / case.RATE).copy()
            if len(part) != 1:
                continue
            part.remove_response(inventory, output="VEL", pre_filt=(0.15, 0.3, 16, 19), water_level=60)
            part[0].data = simulate_seismometer(part[0].data, case.RATE, paz_simulate={**WOODANDERSON, "zeros": [0j]},
                                                taper=False, zero_mean=False, remove_sensitivity=False, pitsasim=False)
            window = part.slice(at - row.time_begin, at + row.time_end)[0].data
            difference.append(np.log10(np.abs(window).max() / row.generic_amplitude))
    return {"amplitudes": len(difference), "log10_ratio": spread(difference)}


def detection():
    """EQcorrscan's detections of seis's detectors, and the events they make."""
    detectors, ours = KEPT["detectors"], KEPT["detections"]
    records = w.filtered(seis.spool([str(p) for p in sorted(RECORDS.glob("swarm-*.mseed"))]))
    begin, starts, rows = time.time(), [], []
    for station in case.STATIONS.station:
        given, stream = {"rate": case.RATE, "apart": 2.0}, records.select(station=station).load().to_obspy()
        for first in sorted(t.stats.starttime for t in stream.select(component="Z")):  # two pieces where there is a gap
            piece = [next(t for t in stream.select(component=c) if t.stats.starttime == first) for c in "ENZ"]
            given[f"record{len(starts)}"] = np.array([t.data for t in piece], np.float32)
            starts.append(pd.Timestamp(first.datetime))
        for d in detectors.table[detectors.table.station == station].itertuples():
            order = [list(d.components).index(c) for c in "ENZ"]
            given |= {f"basis{d.Index}": detectors.bases[d.Index][:, order].astype(np.float32), f"threshold{d.Index}": d.threshold}
        with tempfile.TemporaryDirectory() as folder:
            np.savez(f"{folder}/given.npz", **given)
            elsewhere("SEIS_EQCORRSCAN_PYTHON", "run_eqcorrscan.py", f"{folder}/given.npz", f"{folder}/out.npz")
            rows.append(np.load(f"{folder}/out.npz")["rows"])
    theirs = pd.DataFrame(np.concatenate(rows), columns=["record", "detector", "sample", "statistic"])
    theirs = theirs.astype({"record": int, "detector": int})
    theirs["time"] = [starts[i] + pd.Timedelta(seconds=k / case.RATE + detectors.pre) for i, k in zip(theirs.record, theirs["sample"])]
    # Each detection of seis, and the one of EQcorrscan with the same detector within a sample of it.
    near = pd.merge_asof(ours.sort_values("time"), theirs.sort_values("time")[["time", "detector", "statistic"]].assign(there=theirs.time),
                         on="time", by="detector", direction="nearest", tolerance=pd.Timedelta("30ms"), suffixes=("", "_there"))
    same = near.there.notna()
    apart = np.abs(near.statistic - near.statistic_there)[same]
    times = near.groupby("station").time
    other = np.fmin(times.diff().dt.total_seconds(), -times.diff(-1).dt.total_seconds())
    # seis keeps one detection of a station in 2 s, of all its detectors, and takes what it explains out of
    # the records (a window of 9 s) before it judges the others; EQcorrscan runs the detectors one by one.
    others = theirs[~theirs.set_index(["detector", "time"]).index.isin(near[same].set_index(["detector", "there"]).index)]
    others = others.assign(station=detectors.table.station.to_numpy()[others.detector]).sort_values("time")
    nearest = pd.merge_asof(others, ours.sort_values("time")[["time", "station"]].assign(near=ours.time), on="time", by="station",
                            direction="nearest")
    away = (nearest.time - nearest.near).abs().dt.total_seconds().to_numpy()
    out = {"detections": {"seis": len(ours), "EQcorrscan": len(theirs), "of_seis_within_30_ms": int(same.sum()),
                          "of_seis_at_the_same_sample": int(((near.time - near.there).abs() < pd.Timedelta(0.5 / case.RATE, "s")).sum()),
                          "others_within_2_s_of_one_of_seis_at_the_station": int((away <= 2).sum()),
                          "others_within_9_s": int(((away > 2) & (away <= 9)).sum()), "others_farther": int((away > 9).sum()),
                          "largest_statistic_farther": float(others.statistic.to_numpy()[away > 9].max(initial=0))},
           "statistic_difference": spread(apart) | {
               "above_0.001": int((apart > 1e-3).sum()),
               "of_these_within_9_s_of_another_of_seis_at_the_station": int(((apart > 1e-3) & (other[same] <= 9)).sum())},
           "seconds": round(time.time() - begin)}
    # Events: detections of three stations whose origin times are within 1 s, those of most stations first.
    origin = KEPT["known"].origins[lambda o: o.preferred].set_index("event_id").time
    travel = (detectors.events.time - detectors.events.event_id.map(origin)).groupby(detectors.events.detector).mean()
    for name, table in (("seis", ours.reset_index(drop=True)), ("EQcorrscan", theirs)):
        at = (table.time - table.detector.map(travel)).astype("datetime64[ns]").astype("int64").to_numpy() / 1e9
        events = grouped(at, detectors.table.station.to_numpy()[table.detector])
        c = truth.matched(pd.DataFrame({"time": pd.to_datetime((events * 1e9).astype("int64"))}), TRUE)
        got = np.isin(np.arange(len(TRUE)), c.true)
        out[f"events_of_{name}_by_a_simple_rule"] = {
            "events": len(c), "true": int((c.true >= 0).sum()), "wrong": int((c.true < 0).sum()),
            "half_found": truth.half_found(TRUE.magnitude.to_numpy(), got)}
    return out


def grouped(at, station, least=3, apart=1.0):
    """Origin times that at least `least` stations give within `apart` seconds, one event after the other."""
    order = np.argsort(at)
    at, station, left, events = at[order], station[order], np.ones(len(at), bool), []
    while True:
        best, members = least - 1, None
        for i in np.flatnonzero(left):
            j = np.flatnonzero(left[i:] & (at[i:] <= at[i] + apart)) + i
            n = len(set(station[j]))
            if n > best:
                best, members = n, j
        if members is None:
            return np.sort(np.array(events))
        middle = np.median(at[members])
        events.append(middle)
        left &= np.abs(at - middle) > apart


def used(catalog):
    """How many differential times HypoDD or seis used to the end, as the comments on their origins say."""
    text = " ".join(c.text for e in catalog for c in e.preferred_origin().comments if "HypoDD" in (c.text or ""))
    return sum(int(p) + int(s) for p, s in re.findall(r"(\d+) P and (\d+) S cross-correlation", text)) // 2


def among(times, events):
    return times[times["event_id_1"].isin(events) & times["event_id_2"].isin(events)]


def last_depth(event, catalog, times, options):
    """The depth (m) of an event that HypoDD drops, after the last iteration in which it still had times."""
    steps = options.get("iterations", hdd.DEFAULTS["iterations"])
    for n in range(int(steps[:, 0].sum()) - 1, 0, -1):
        cut = steps.copy()
        cut[:, 0] = np.clip(n - (np.cumsum(steps[:, 0]) - steps[:, 0]), 0, steps[:, 0])
        table = hdd.relocate_tables(catalog, INVENTORY, MODEL, differential_times=times, **options | {"iterations": cut[cut[:, 0] > 0]})
        row = table.set_index("event_id").loc[event]
        if row.relocated:
            return row.depth
    return np.nan


def relocation():
    """The original takes at most 215 events with SVD, those without a link among them, so it gets the events
    that are linked; seis on these gives what it gave for all. The detection with all times is left out: with
    SVD the original needs a quarter of an hour for its 145 events. `subspace_dd_uncut` is no run of the study:
    without cutoffs of the residuals both programs use the same times to the end."""
    from seis.test.reference import hypodd as original

    uncut = hdd.DEFAULTS["iterations"].copy()
    uncut[:, [3, 7]] = np.inf
    inventory, columns, out = obspy.read_inventory(str(case.WORK / "stations.xml")), ["time", "latitude", "longitude", "depth"], {}
    for name, of, options in (("known_dd", "known", {}), ("known_dd_all", "known", {}), ("subspace_dd", "subspace", {}),
                              ("subspace_dd_uncut", "subspace", {"iterations": uncut}),
                              ("subspace_dd_0", "subspace", {"min_obs": 0, "solver": "lsqr"})):
        begin, times, options = time.time(), KEPT[f"{of}_times"], {"differential_times": KEPT[f"{of}_times"], **options}
        if not name.endswith("all"):
            options["differential_times"] = times[times["cc"] >= KEPT[f"{of}_floor"]]
        table = hdd.relocate_tables(KEPT[of], INVENTORY, MODEL, **options)
        linked, lost = table["cluster"] >= 0, table["event_id"][(table["cluster"] >= 0) & ~table["relocated"]]
        catalog, times = KEPT[of].select(table["event_id"][linked].tolist()), among(options.pop("differential_times"), table["event_id"][linked])
        seis_run = hdd.relocate(catalog, INVENTORY, MODEL, differential_times=times, **options)
        ours = w.rows(seis_run).set_index("event_id")
        if name != "subspace_dd_uncut" and not w.rows(KEPT[name]).set_index("event_id").loc[ours.index, columns].equals(ours[columns]):
            raise RuntimeError(f"{name}: seis on the linked events alone gives other places")
        original_run = original.relocate(to_obspy(catalog), inventory, MODEL, cross_dt=times, use_catalog=False, **options)
        theirs = w.rows(to_tables(original_run)).set_index("event_id")
        both = ours.join(theirs, rsuffix="_there", how="inner")
        moved = both.method_id.str.contains("hypodd") & both.method_id_there.str.contains("hypodd")
        b = both[moved]
        xy = [np.stack([*case.to_xy(b[f"latitude{s}"], b[f"longitude{s}"]), b[f"depth{s}"]]) for s in ("", "_there")]
        d = xy[0] - xy[1]
        apart = np.sqrt(((d - np.median(d, axis=1)[:, None])**2).sum(axis=0))
        out[name] = {"events": len(both), "moved_by_both": int(moved.sum()),
                     "moved_by_seis": int(both.method_id.str.contains("hypodd").sum()),
                     "moved_by_the_original": int(both.method_id_there.str.contains("hypodd").sum()),
                     "times_used_by_seis": used(to_obspy(seis_run)), "times_used_by_the_original": used(original_run),
                     "difference_m": spread(np.sqrt((d**2).sum(axis=0))),
                     "difference_without_the_common_shift_m": spread(apart) | {"events_above_3_m": int((apart > 3).sum())}}
        # How far the whole group moved down, and how far if the events that lose all their times are left out before.
        start = w.rows(catalog).set_index("event_id").depth
        down = {"seis": (b.depth - start[b.index]).median(), "original": (b.depth_there - start[b.index]).median()}
        if len(lost):
            rest = w.rows(hdd.relocate(catalog, INVENTORY, MODEL, differential_times=among(times, set(start.index) - set(lost)), **options))
            rest = rest.set_index("event_id").loc[b.index]
            down |= {"events_lost": len(lost), "these_before_they_were_lost": [last_depth(e, catalog, times, options) - start[e] for e in lost],
                     "seis_without_these": (rest.depth - start[b.index]).median()}
        out[name] |= {"group_moved_down_m": down, "seconds": round(time.time() - begin)}
        for who, table in (("seis", ours), ("original", theirs)):
            c = truth.matched(table.reset_index(), TRUE)
            c = c[c.method_id.str.contains("hypodd") & (c.true >= 0)]
            error = truth.places(c, TRUE)
            away = np.sqrt(((error - error.median()) ** 2).sum(axis=1))
            p = truth.planes(c, TRUE)
            out[name][f"against_the_truth_{who}"] = {
                "relative_median": away.median(), "relative_worst_tenth": away.quantile(0.9),
                "with_a_plane": int(p.strike.notna().sum()), "median_angle": p.angle.median() if p.strike.notna().any() else None}
    return out


def statistics():
    tables = {"truth": TRUE.rename(columns={"event": "event_id"}), "known": w.rows(KEPT["known_dd"]), "subspace": w.rows(KEPT["subspace_dd"])}
    ours = pd.read_csv(RESULTS / "statistics.csv").query("draw == 1").set_index("catalog")
    cases = []
    for name, t in tables.items():
        t = t.dropna(subset=["magnitude"]).sort_values("time")
        bins = (np.floor(t.magnitude / 0.1 + 0.5) * 0.1).round(1)  # seis's rule for an edge
        cases.append({"magnitudes": bins.tolist(), "mc": float(ours.completeness[name])})
    columns = ["completeness", "b", "b_uncertainty", "events_above", "b_positive"]
    theirs = elsewhere("SEIS_SEISMOSTATS_PYTHON", "run_originals.py", "seismostats", given=cases)
    return {name: {"seis": ours.loc[name, columns].to_dict(), "SeismoStats": t} for name, t in zip(tables, theirs)}


def plane_through(points):
    """The normal of the plane with the least squared distances to the points."""
    return np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][-1]


def apart(a, b):
    """Degrees between two normals."""
    return float(np.degrees(np.arccos(min(abs(np.dot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b), 1))))


def planes():
    from seis import catalog

    errors = {"horizontal_uncertainty": 15.0, "depth_uncertainty": 25.0}
    imaging = str(Path(os.environ["SEIS_FAULT_IMAGING_PYTHON"]).parents[1] / "hypo_fault_imaging-0.1.1" / "src")
    faultnvc = str(Path(os.environ["SEIS_FAULTNVC_PYTHON"]).parents[1] / "FaultNVC_v0.2.0" / "FaultNVC")
    out = {}
    for name in ("known_dd", "subspace_dd", "subspace_dd_all", "subspace_dd_0"):
        c = w.rows(KEPT[name])
        c = c[c.method_id.str.contains("hypodd")].drop(columns=["horizontal_uncertainty", "depth_uncertainty"]).reset_index(drop=True)
        x, y = case.to_xy(c.latitude, c.longitude)
        # The plane at each event, with 1000 trials of each program.
        events = pd.DataFrame({"ID": range(len(c)), "LAT": c.latitude, "LON": c.longitude, "DEPTH": c.depth / 1000,
                               "X": x, "Y": y, "Z": c.depth, "EX": 15.0, "EY": 15.0, "EZ": 25.0, "MAG": 1.0,
                               "YR": c.time.dt.year, "MO": c.time.dt.month, "DY": c.time.dt.day, "HR": c.time.dt.hour,
                               "MI": c.time.dt.minute, "SC": c.time.dt.second})
        n = np.array(elsewhere("SEIS_FAULT_IMAGING_PYTHON", "run_originals.py", "planes",
                               given={"events": events.to_dict("list"), "max_separation": 150, "source": imaging}), float)
        mine = catalog.event_planes({"events": c}, 150, min_events=5, **errors)
        theirs = np.isfinite(n[:, 0]) & (n[:, 3] >= 0.8)
        both = mine.strike.notna().to_numpy() & theirs
        a, b = truth.normals(mine.strike, mine.dip)[:, both], n[both][:, [1, 0, 2]].T
        cos = np.abs((a * b).sum(axis=0) / np.linalg.norm(b, axis=0))
        out[name] = {"event_planes": {"seis": int(mine.strike.notna().sum()), "hypo_fault_imaging": int(theirs.sum()),
                                      "both": int(both.sum()), "apart_degrees": spread(np.degrees(np.arccos(np.clip(cos, 0, 1))))}}
        # The planes that events lie on. FaultNVC has no errors and no trials.
        found, members = catalog.fault_planes({"events": c}, **errors)
        given = {"events": {"E": (x / 1000).tolist(), "N": (y / 1000).tolist(), "D": (c.depth / 1000).tolist()},
                 "max_neighbors": min(50, len(c)), "min_events": 10, "source": faultnvc}
        theirs = elsewhere("SEIS_FAULTNVC_PYTHON", "run_originals.py", "faults", given=given)
        table, cluster = pd.DataFrame(theirs["planes"]).set_index("index_cluster"), np.array(theirs["cluster"])
        rows, at = [], np.stack([y, x, -c.depth], axis=1)
        for p in found.itertuples():
            on = members.plane_id.to_numpy() == p.plane_id
            row = {"strike": p.strike, "dip": p.dip, "events": int(on.sum())}
            if (cluster[on] >= 0).any():
                k = np.bincount(cluster[on & (cluster >= 0)]).argmax()
                t = table.loc[k]
                row |= {"events_FaultNVC": int((cluster == k).sum()), "events_of_both": int((on & (cluster == k)).sum()),
                        "apart_degrees": apart(truth.normals(p.strike, p.dip), [t["n_N"], t["n_E"], -t["n_D"]]),
                        # (seis's plane through its own events, and through those of FaultNVC)
                        "apart_degrees_through_the_same_events": apart(plane_through(at[cluster == k]), [t["n_N"], t["n_E"], -t["n_D"]]),
                        "seis_off_the_plane_through_its_events": apart(plane_through(at[on]), truth.normals(p.strike, p.dip))}
            rows.append(row)
        out[name]["fault_planes"] = {"planes_of_FaultNVC": len(table), "planes_of_seis": rows}
    return out


ALL = {f.__name__: f for f in (picks, association, locations, magnitudes, detection, relocation, statistics, planes)}
for name in sys.argv[1:] or ALL:
    result = ALL[name]()
    (RESULTS / f"oracle_{name}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(name, json.dumps(result, indent=1, default=float), flush=True)

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The original programs on the inputs that seis got, as seis's own oracle tests run them (seis.test.reference):
SeisBench for the picks, PyOcto for the events, Hypoinverse and NonLinLoc for the places, GrowClust and HypoDD for the
relocation. VELEST ran in 07_velocity.py.

Writes results/oracles.json."""

import json
import pickle
import sys
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path
from unittest import mock

import numpy as np
import obspy
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records as r  # noqa: E402
import seis.associate.octo.core as octo_core  # noqa: E402
import seis.locate.growclust as grow  # noqa: E402
import seis.locate.hypodd as hdd  # noqa: E402
import seis.locate.hypoinverse as hypo  # noqa: E402
import seis.locate.hypoinverse.legacy as legacy  # noqa: E402
import seis.test.reference.growclust as ref_grow  # noqa: E402
import seis.test.reference.hypodd as ref_hdd  # noqa: E402
import seis.test.reference.hypoinverse as ref_hypo  # noqa: E402
import seis.test.reference.nonlinloc as ref_nll  # noqa: E402
import seis.test.reference.pyocto as ref_pyocto  # noqa: E402
import seisbench.models as sbm  # noqa: E402
from case import BEST, CHAINS, DAYS, M_LAT, M_LON, MEASURED, OUT, WAYS, span  # noqa: E402
from others import PUBLISHED_MODEL  # noqa: E402
from seis import core, locate  # noqa: E402

warnings.simplefilter("ignore")
places = r.stations()
model, cut = r.MODEL, r.model_from(places.elevation.mean())
EVERY = 8  # SeisBench picks every eighth station of the first day


# SeisBench -----------------------------------------------------------------------------------------------------------
def seisbench_picks(network, file, day, half):
    begin, end = (obspy.UTCDateTime(t.isoformat()) for t in span(day))
    stream, zero = obspy.read(file).trim(begin, end), obspy.UTCDateTime(day)
    if half:
        for trace in stream:
            start = trace.stats.starttime
            trace.stats.sampling_rate /= 2
            trace.stats.starttime = zero + 2 * (start - zero)
    out = [(p.phase, zero + (p.peak_time - zero) / 2 if half else p.peak_time, p.peak_value) for p in network.classify(stream).picks]
    return pd.DataFrame({"phase_hint": [p for p, _, _ in out], "time": pd.to_datetime([t.ns for _, t, _ in out]),
                         "probability": [float(v) for _, _, v in out]})


def picks():
    out, networks = {}, {"PhaseNet": sbm.PhaseNet, "EQTransformer": sbm.EQTransformer}
    for name, network in networks.items():
        network = network.from_pretrained("original")
        for half in (False, True):
            ours = theirs = same = 0
            off = [0.0]
            for day in DAYS[:1]:
                mine = r.picks(day, name + ", half speed" * half)
                for station, file in list(r.files(day).items())[::EVERY]:
                    if half and obspy.read(file, headonly=True)[0].stats.sampling_rate < 150:
                        continue
                    a = mine[mine.station == station.split(".")[1]]
                    b = seisbench_picks(network, file, day, half)
                    b = b[(b.time >= span(day)[0]) & (b.time < span(day)[1])]
                    ours, theirs = ours + len(a), theirs + len(b)
                    for phase in "PS":
                        x, y = a[a.phase_hint == phase], b[b.phase_hint == phase]
                        i, j = np.nonzero(np.abs(r.seconds(x.time, y.time)) < 1e-3)
                        same += len(i)
                        off.append(np.abs(x.probability.to_numpy()[i] - y.probability.to_numpy()[j]).max(initial=0.0))
            out[name + ", half speed" * half] = {"seis": ours, "SeisBench": theirs, "same_to_1_ms": same, "largest_difference_of_probability": max(off)}
    return out


# PyOcto --------------------------------------------------------------------------------------------------------------
class PyOcto:
    """In place of the core of seis.associate.octo: notes what it gets and gives, and runs PyOcto on the same."""

    def __init__(self, real):
        self.real, self.table, self.calls = real, None, []

    def __getattr__(self, name):
        return getattr(self.real, name)

    def eikonal_table(self, *args, **options):
        self.table = self.make(*args, **options)
        return self.table

    def associate(self, x, y, z, seconds, station, phase, *, model, xlim, ylim, depth_range, time_before, **params):
        out = self.real.associate(x, y, z, seconds, station, phase, model=model, xlim=xlim, ylim=ylim,
                                  depth_range=depth_range, time_before=time_before, **params)
        top, po = model.datum, ref_pyocto.load()  # PyOcto's table begins at 0: all depths are given below its top
        names = np.array([f"S{k}" for k in range(len(x))])
        rows = np.flatnonzero(station >= 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model"
            self.table.write(str(path))
            earth = po.VelocityModel1D(path, 2.0, None, PUBLISHED_MODEL.vp[0] / 1000, PUBLISHED_MODEL.vs[0] / 1000)
            events, found = ref_pyocto.associate(
                pd.DataFrame({"station": names[station[rows]], "time": seconds[rows], "phase": np.where(phase[rows] == 0, "P", "S")}),
                pd.DataFrame({"id": names, "x": x / 1000, "y": y / 1000, "z": (z - top) / 1000}), earth, n_threads=8,
                xlim=tuple(np.array(xlim) / 1000), ylim=tuple(np.array(ylim) / 1000), time_before=time_before,
                zlim=tuple((np.array(depth_range) - top) / 1000), n_picks=params["min_picks"], n_p_picks=params["min_p_picks"],
                n_s_picks=params["min_s_picks"], n_p_and_s_picks=0, pick_match_tolerance=params["max_residual"])
        ours = pd.DataFrame({"event": out["assignment_event"], "pick": out["assignment_pick"]}).groupby("event").pick.apply(frozenset)
        theirs = found.assign(pick=rows[found.pick_idx.to_numpy()]).groupby("event_idx").pick.apply(frozenset)
        where = {p: k for k, p in theirs.items()}
        at = events.set_index("idx")
        pairs = [(k, where[p]) for k, p in ours.items() if p in where]
        off = [max(abs(out["x"][a] - 1000 * at.x[b]), abs(out["y"][a] - 1000 * at.y[b]), abs(out["depth"][a] - 1000 * at.z[b] - top)) for a, b in pairs]
        self.calls.append({"seis": len(ours), "PyOcto": len(theirs), "same_picks": len(pairs), "largest_distance_m": max(off, default=0.0)})
        return out


def events():
    least = pd.read_csv(OUT / "min_picks.csv").set_index("way").min_picks
    core_ = PyOcto(octo_core._octo)
    core_.make = octo_core.eikonal_table
    out = {}
    with mock.patch.object(octo_core, "_octo", core_), mock.patch.object(octo_core, "eikonal_table", core_.eikonal_table):
        for way in CHAINS:
            core_.calls = []
            for day in DAYS:
                again = octo_core.associate(r.picks(day, WAYS[way][0]), places, model, max_residual=WAYS[way][1].get("max_residual", 1.5),
                                            min_picks=int(least[way])).catalog
                before = pickle.loads((MEASURED / "events" / f"{way}.pkl").read_bytes())[day]
                assert len(again.events) == len(before.events), "not the study's events"
            out[way] = {k: (max if k == "largest_distance_m" else sum)(c[k] for c in core_.calls) for k in core_.calls[0]}
    return out


# The locations -------------------------------------------------------------------------------------------------------
def compare(ours, theirs, program):
    """The origins of seis against the original's, event by event."""
    a, b = (r.origins(core.to_tables(t)).set_index("event_id") for t in (ours, theirs))
    b = b.loc[a.index]
    made = [o.method_id.str.endswith(program) for o in (a, b)]
    both = made[0] & made[1]
    a, b = a[both], b[both]
    far = np.hypot((a.latitude - b.latitude) * M_LAT, (a.longitude - b.longitude) * M_LON)
    deep = (a.depth - b.depth).abs()
    out = {"seis": int(made[0].sum()), "original": int(made[1].sum()), "both": int(both.sum()),
            **{f"{name}_{q}": float(x.quantile(p)) for name, x in (("horizontal_m", far), ("depth_m", deep))
               for q, p in (("median", 0.5), ("p90", 0.9), ("p99", 0.99), ("largest", 1.0))},
           "within_50_and_100_m": int(((far <= 50) & (deep <= 100)).sum()),  # the limits of seis's own test of Hypoinverse
           "rms_s_largest": float((a.standard_error - b.standard_error).abs().max())}
    if program == "nonlinloc":  # in parts of what the event's own uncertainties allow
        out |= {"horizontal_in_uncertainties_largest": float((far / a.max_horizontal_uncertainty).max()),
                "depth_in_uncertainties_largest": float((deep / a.depth_uncertainty).max())}
    return out


def hypoinverse(tables, heights):
    """The original Hypoinverse, with the published model from the height down (m above the sea, of each event) at which
    seis cut it: the original hangs the top of a model at the stations, whatever depth it is given."""
    return obspy.Catalog([
        event for height, some in heights.groupby(heights)
        for event in ref_hypo.locate(core.to_catalog(tables.select(event_ids=list(some.index))), places, r.model_from(height))])


def places_of_events():
    out = {}
    for day in DAYS:
        located = pickle.loads((MEASURED / "located" / f"{BEST}.pkl").read_bytes())[day]
        given = core.to_catalog(located["associated"])
        assert np.allclose(r.origins(hypo.locate(located["associated"], places, model).catalog).depth, r.origins(located["located"]).depth)
        heights = hypo.origin_table(located["located"]).query("preferred").set_index("event_id").depth_datum
        out[f"Hypoinverse, {day}"] = compare(located["located"], hypoinverse(located["associated"], heights), "hypoinverse")
        out[f"Hypoinverse, legacy mode of seis, {day}"] = compare(  # which hangs a model at the stations too
            legacy.locate(given, places, cut).catalog, ref_hypo.locate(given, places, cut), "hypoinverse")
        # how far seis's own locations move when the picks are rounded to 0.01 s, as in the original's files
        rounded = located["associated"].replace(picks=located["associated"].picks.assign(time=lambda p: p.time.dt.round("10ms")))
        out[f"seis, picks rounded to 0.01 s, {day}"] = compare(located["located"], hypo.locate(rounded, places, model).catalog, "hypoinverse")
        # a depth of whole km, as the wrapper's search grid is else deeper than its travel times, which NLLoc refuses
        bottom = 1000.0 * np.ceil(max(40.0, 0.0015 * r.origins(located["associated"]).depth.max() + 10.0))
        out[f"NonLinLoc, {day}"] = compare(located["nonlinloc"], ref_nll.locate(given, places, model, max_depth=bottom), "nonlinloc")
        start = core.to_catalog(located["located"])
        measured = pd.read_parquet(MEASURED / f"correlations_{day}.parquet")
        both = pd.concat([locate.catalog_differential_times(located["located"]), measured], ignore_index=True)
        out[f"GrowClust, {day}"] = compare(located["relocated"], ref_grow.relocate(start, places, model, differential_times=both, fill_cc=0.0), "growclust")
        # HypoDD's event file has hundredths of a second: both get origin times that it can hold, and the differences
        # of the travel times that go with them
        origins = located["located"].origins
        clock = located["located"].replace(origins=origins.assign(time=origins.time.dt.round("20ms")))
        moved = (clock.origins.time - origins.time).dt.total_seconds()[origins.preferred].set_axis(origins.event_id[origins.preferred])
        measured = measured.assign(dt=measured.dt - measured.event_id_1.map(moved) + measured.event_id_2.map(moved))
        chosen = hdd.ph2dt_differential_times(clock, places)
        times = pd.concat([chosen, measured], ignore_index=True)
        ours = hdd.relocate(clock, places, cut, differential_times=times).catalog  # by SVD, as in the study
        assert np.allclose(r.origins(ours).depth, r.origins(located["hypodd"]).depth, atol=0.1), "not the study's relocation"
        again = {"SVD": ours, "LSQR": hdd.relocate(clock, places, cut, differential_times=times, solver="lsqr").catalog}
        for solver, ours in again.items():
            if solver == "SVD" and len(clock.events) > 60:
                continue  # the original takes minutes
            theirs = ref_hdd.relocate(core.to_catalog(clock), places, cut, catalog_dt=chosen, cross_dt=measured, solver=solver.lower())
            out[f"HypoDD by {solver}, {day}"] = compare(ours, theirs, "hypodd")
        again = grow.relocate(located["located"], places, model, differential_times=both, fill_cc=0.0).catalog
        assert np.allclose(r.origins(again).depth, r.origins(located["relocated"]).depth), "not the study's relocation"
    return out


out = {"versions": {k: version(k) for k in ("seisbench", "torch", "pyocto", "obspy")}}
for name, part in (("PyOcto", events), ("places", places_of_events), ("SeisBench", picks)):
    out[name] = part()
    print(name, json.dumps(out[name], indent=1), flush=True)


def plain(x):
    """The same with null for what a program doesn't give (NaN isn't JSON)."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return None if isinstance(x, (float, np.floating)) and np.isnan(x) else x


(OUT / "oracles.json").write_text(json.dumps(plain(out), indent=1, default=float, allow_nan=False) + "\n")

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the Hypoinverse locations: the original Hypoinverse 1.41 (hyp2000) on the picks,
stations, model, delays and settings of scripts/07_hypoinverse.py.

seis's reference wrapper (seis.test.reference.hypoinverse, the module seis's own oracle tests use)
writes the station, crust (CRH) and phase files and the command file from the same tables,
inventory and model, runs hyp2000 and reads its archive back with seis's code. The study's settings
go to both: each event starts below its earliest station, stations count fully to 250 km (the command
DIS 4 250 1 3), depth fixed at a trial depth or free.

The study's model has its top at 1990 m above sea level, and seis cuts it at the mean elevation of the
stations closest to an event (its depth datum). The original hangs the top of its model at that
elevation instead, so it gets the same layers with depths below their top. Where the datum is not
1990 m, the first layer is thicker or thinner by the difference: a documented deviation ("Differences
from the original" in seis's About Hypoinverse), which legacy mode reverts.

Two of the study's inputs need a form the original's files can hold:

- Delays. The study gives each station a P and an S delay. With a separate S model (SAL) the
  original applies a station's P delay to its S readings as well (the wrapper's docstring), so the
  station file gets the P delays and each S pick moves earlier by its S delay minus its P delay. A
  delay adds to the calculated time; moving the pick by the same amount leaves every residual the
  same.
- Several trial depths: the free runs start from 480, 2000 and 5000 m. The original too runs once
  from each, and its composite keeps each event's best solution by the study's rule (located, then the
  lowest RMS, here as printed, to 0.01 s; ties to the first depth). Each single depth is compared as
  well.

Stage by stage, each run gets seis's delays of that run; end to end, the original also iterates the
station terms from its own residuals, as the study does from seis's.

The files are rounded. The original keeps pick times and station delays in whole hundredths of a
second whatever its files hold (hyphs.for, KP; hysta.for, JPD) and station coordinates in 0.01
minutes; the wrapper writes the CRH velocities and layer tops to 0.001 km/s and 0.001 km below 10,
and to 0.01 from 10 on, all that the file's five columns hold. So seis also locates from exactly the
files hyp2000 read (hypo.io.read_inputs), in two steps: in its default mode, which isolates that
rounding, and then with hypo.legacy.locate, which restores the original's truncated calculated times, whole-degree azimuths, rounded station coordinates and depth datum
(PORTING.md, "Deliberate differences"): the documented deviations of the default mode. The counts
are given at each step.

Writes results/oracle_hypoinverse.csv (per run, mode and event), oracle_hypoinverse_summary.csv (the
page's numbers from each program) and oracle_hypoinverse.json (tolerances, observed values,
verdicts).
"""

from pathlib import Path
import json
import os
import pickle
import re
import sys
import tempfile
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from obspy.geodetics import gps2dist_azimuth  # noqa: E402
import seis  # noqa: E402
import seis.locate.hypoinverse as hypo  # noqa: E402
from seis import core  # noqa: E402
from seis.test.reference.hypoinverse import locate as hyp2000  # noqa: E402
from common import DETAIL_START, OUT, km_xy, load_inventory, load_tables, p_picks_with_phase, uuss_model  # noqa: E402

BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not (BIN / "hyp2000").is_file():
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (scripts/build_reference.sh, REPRODUCE.md)")
DOUBLE = Path(__file__).resolve().parents[1] / "build" / "hyp2000-double"
if not (DOUBLE / "hyp2000").is_file():
    raise SystemExit("build the double-precision experiment first: bash scripts/39_build_hyp2000_double.sh")
warnings.simplefilter("ignore")


def strict(x):
    """NaN as null, so the file is strict JSON."""
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: strict(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [strict(v) for v in x]
    return x


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        strict(value), indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


# --- seis, as scripts/07_hypoinverse.py runs it ------------------------------------------------
tables, cid = load_tables()
inv = load_inventory()
model = uuss_model()
MINE, DATUM = 480.0, 1990.0
stab = core.channel_table(inv)
multi = stab.groupby("station").network.nunique()
multi = set(multi[multi > 1].index)
st1 = stab.drop_duplicates("station").set_index("station").elevation
cos_i = np.sqrt(1 - (3.4 / 5.9) ** 2)
ELEV = {(s, ph): (z - DATUM) * cos_i / v for s, z in st1.items() if s not in multi
        for ph, v in (("P", 3400.0), ("S", 1954.0))}
BASE = dict(full_weight_distance=250000.0, start_from="station")
COMMANDS = ["DIS 4 250 1 3"]  # the same weighting in the original's units (km)
TRIALS = (MINE, 2000.0, 5000.0)
ZS = (0.0, 100.0, 250.0, 480.0, 750.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0, 6000.0, 8000.0, 12000.0)
COLUMNS = ["standard_error", "used_phase_count", "latitude", "longitude", "depth", "depth_datum", "time"]
# the result columns (the ids and creation times are new on every run)
RESULT = COLUMNS + ["model_depth", "horizontal_uncertainty", "depth_uncertainty", "azimuthal_gap", "minimum_distance",
                    "remark", "quality"]


def preferred(catalog):
    tab = hypo.origin_table(catalog)
    return tab[tab.preferred & tab.method_id.str.contains("hypoinverse")].set_index("event_id")


def seis_locate(delays, **kw):
    catalog = hypo.locate(tables, inv, model, delays=[(s, p, d) for (s, p), d in delays.items()], **BASE,
                          **kw).catalog
    return catalog, preferred(catalog)


def best(candidates):
    """Each event's solution from several trial depths: the lowest RMS (the original's as printed),
    ties to the first."""
    out, source = {}, {}
    for k, tab in enumerate(candidates):
        for eid, row in tab.iterrows():
            if eid not in out or row.standard_error < candidates[source[eid]].standard_error[eid]:
                out[eid], source[eid] = row, k
    return pd.DataFrame(out).T.rename_axis("event_id").infer_objects(), source


def residuals(catalog):
    tb = core.to_tables(catalog)
    pref = tb.origins.loc[tb.origins.preferred & tb.origins.method_id.str.contains("hypoinverse"), ["resource_id", "time"]]
    arr = tb.arrivals.merge(pref.rename(columns={"resource_id": "origin_id"}))
    arr = arr[arr.time >= DETAIL_START]
    picks = tb.picks[["resource_id", "network", "station"]].rename(columns={"resource_id": "pick_id"})
    return arr.merge(picks)


def station_medians(catalog):
    r = residuals(catalog)
    g = r.groupby(["station", "phase"]).time_residual.agg(["median", "size"])
    return g[g["size"] >= 5]


def iterate(locate_fixed):
    """The study's station-term iterations with a locator: the delays given to each iteration and
    the terms after the fourth, and the history the study records."""
    delays, given, history = dict(ELEV), [], []
    for it in range(4):
        given.append(dict(delays))
        catalog, tab = locate_fixed(delays)
        g = station_medians(catalog)
        history.append({"iteration": it, "rms_median": float(tab[tab.time >= DETAIL_START].standard_error.median()),
                        "abs_station_median_max": float(g["median"].abs().max())})
        for (s, ph), row in g.iterrows():
            if s not in multi:
                delays[(s, ph)] = delays.get((s, ph), 0.0) + row["median"]
    return given, delays, history


study = pickle.load(open(OUT / "hypo.pkl", "rb"))
given, TERMS, history = iterate(lambda d: seis_locate(d, trial_depth=MINE, fix_depth=True))
assert history == study["history"] and TERMS == study["terms"] and ELEV == study["elev"]
seis_runs = {}
for name, dl in (("elev", ELEV), ("terms", TERMS)):
    for z in TRIALS:  # each trial depth of the free runs alone
        seis_runs[f"free_{name} from {z:g}"] = seis_locate(dl, trial_depth=z)
    composite_, _ = best([seis_runs[f"free_{name} from {z:g}"][1] for z in TRIALS])
    seis_runs[f"free_{name}"] = study["catalogs"][f"free_{name}"], composite_
    seis_runs[f"fixed_{name}"] = seis_locate(dl, trial_depth=MINE, fix_depth=True)
    for k in ("free", "fixed"):
        want = study["results"][f"{k}_{name}"][RESULT]
        pd.testing.assert_frame_equal(seis_runs[f"{k}_{name}"][1].loc[want.index, RESULT], want)
        assert len(seis_runs[f"{k}_{name}"][1]) == len(want)
    for z in ZS:
        seis_runs[f"scan_{name} {z:g}"] = seis_locate(dl, trial_depth=z, fix_depth=True)
        pd.testing.assert_frame_equal(seis_runs[f"scan_{name} {z:g}"][1][COLUMNS], study["scan"][name][z])
for it in range(4):
    seis_runs[f"terms iteration {it}"] = seis_locate(given[it], trial_depth=MINE, fix_depth=True)

# --- The original, on the same inputs ----------------------------------------------------------
pp = p_picks_with_phase(tables)
assert (pp.resource_id.to_numpy() == tables.picks.resource_id.to_numpy()).all()
IS_S = (pp.phase_hint == "S").to_numpy()
NUMBERED = {str(n): eid for n, eid in enumerate(tables.events.event_id, 1)}  # the files' event numbers
TOP = uuss_model(datum=0.0)  # depths below the top, where the original hangs its model


def file_inputs(delays, base=None):
    """The tables (``base``, else the study's) and station-file P delays the original gets for the
    study's P and S delays."""
    base = tables if base is None else base
    p = {s: d for (s, ph), d in delays.items() if ph == "P"}
    shift = {s: d - p.get(s, 0.0) for (s, ph), d in delays.items() if ph == "S"}
    picks = base.picks.copy()
    assert (picks.resource_id.to_numpy() == tables.picks.resource_id.to_numpy()).all()
    move = np.array([shift.get(s, 0.0) if is_s else 0.0 for s, is_s in zip(picks.station, IS_S)])
    ns = picks["time"].to_numpy("datetime64[ns]").astype("int64") - np.round(move * 1e9).astype("int64")
    picks["time"] = pd.to_datetime(ns, unit="ns")
    return base.replace(picks=picks), p


_readings = {}


def readings(catalog, eid):
    """The readings of an event's preferred Hypoinverse origin: station, phase, residual, weight,
    distance, azimuth and takeoff angle."""
    if id(catalog) not in _readings:
        tb = core.to_tables(catalog)
        o = tb.origins[tb.origins.preferred & tb.origins.method_id.str.contains("hypoinverse")]
        arr = tb.arrivals[tb.arrivals.origin_id.isin(o.resource_id)]
        picks = tb.picks[["resource_id", "station"]].rename(columns={"resource_id": "pick_id"})
        a = arr.merge(picks)
        _readings[id(catalog)] = (catalog, {k: g for k, g in pd.DataFrame(dict(
            event_id=a.event_id, station=a.station, phase=a.phase.str[0], residual=a.time_residual, weight=a.time_weight,
            distance_km=a.distance * 111.19492664455873, azimuth=a.azimuth, takeoff=a.takeoff_angle)).groupby("event_id")})
    return _readings[id(catalog)][1][eid]


def on_files(work, p, depth, fix, legacy):
    """seis on the station, phase and CRH files the original read, with the station file's P delays
    (to 0.01 s) for P and S, as the original applies them: the located events, their readings by
    event, and the events left out because they stopped far from the stations."""
    # (seis reads no fixed depth from a phase file: it is the option fix_depth)
    phases = re.sub(r"(?m)^( {34})-", r"\1 ", (work / "seis.phs").read_text())
    (work / "free.phs").write_text(phases)
    inputs = hypo.io.read_inputs(work / "seis.sta", work / "free.phs")
    # Readings of weight code 4 have no weight, but the original's steps depend on them. read_inputs
    # rejects them, which leaves them out: they get an uncertainty of that code, as the study's have.
    picks = inputs["catalog"].picks
    none = picks.evaluation_status == "rejected"
    picks = picks.assign(uncertainty=picks.uncertainty.mask(none, 1.0),
                         evaluation_status=picks.evaluation_status.mask(none, ""))
    catalog, stations = inputs["catalog"].replace(picks=picks), inputs["stations"]
    delays = [(s, ph, float(f"{p[s]:5.2f}")) for s in stations.station.unique() if s in p for ph in ("P", "S")]
    how = dict(delays=delays, trial_depth=depth, fix_depth=fix, **BASE)
    crusts = [work / f"seis_{ph}.crh" for ph in "ps"]
    if legacy:
        out = hypo.legacy.locate(catalog, stations, crusts[0], s_velocity_model=crusts[1], **how).catalog
    else:
        vp, vs = (np.genfromtxt(c, delimiter=(5, 5), skip_header=1) for c in crusts)  # velocity (km/s), top (km)
        layers = seis.LayeredModel(depth_min=vp[:, 1] * 1000 - DATUM, vp=vp[:, 0] * 1000, vs=vs[:, 0] * 1000)
        out = hypo.locate(catalog, stations, layers, **how).catalog
    comments = out.events.set_index("event_id").comments.astype(str)
    far = {NUMBERED[n] for n in comments.index[comments.str.contains("farther than d2far")]}
    tab = preferred(out)
    read = {NUMBERED[n]: readings(out, n) for n in tab.index}
    return tab.rename(index=NUMBERED), read, far


def original(delays, depth, fix, tmp, label, double=False, start=None):
    """The original (or, with ``double``, its double-precision build) on the study's inputs, and seis
    on the files it read, in both modes; with ``start`` (a catalog), from its preferred origins."""
    work = Path(tmp) / (label.replace(" ", "_") + ("_double" if double else "") + ("_start" if start else ""))
    work.mkdir()
    t, p = file_inputs(delays, None if start is None else core.to_tables(start))
    os.environ["SEIS_BIN_DIR"] = str(DOUBLE if double else BIN)
    try:
        catalog = hyp2000(t, inv, TOP, start_from="station" if start is None else "catalog", trial_depth=depth,
                          fix_depth=fix, commands=COMMANDS, delays=[(s, ph, d) for s, d in p.items() for ph in ("P", "S")], workdir=work)
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)
    files = {} if double or start else {legacy: on_files(work, p, depth, fix, legacy) for legacy in (False, True)}
    return catalog, preferred(catalog), files


CONFIGS = {f"terms iteration {it}": (given[it], MINE, True) for it in range(4)}
for name, dl in (("elev", ELEV), ("terms", TERMS)):
    CONFIGS[f"fixed_{name}"] = (dl, MINE, True)
    for z in TRIALS:
        CONFIGS[f"free_{name} from {z:g}"] = (dl, z, False)
    for z in ZS:
        CONFIGS[f"scan_{name} {z:g}"] = (dl, z, True)
SEIS, FILES, LEGACY, DOUBLED = ("seis", "seis on the original's files", "seis on the original's files, legacy mode",
                                "the original in double precision")
MATCHED = LEGACY + ", against the double-precision original"
runs = {"original": {}, FILES: {}, LEGACY: {}, DOUBLED: {}}
file_readings = {FILES: {}, LEGACY: {}}
stopped_far = {}
catalogs, catalogs_double, again = {}, {}, {}
with tempfile.TemporaryDirectory() as tmp:
    for label, (dl, z, fix) in CONFIGS.items():
        catalogs[label], runs["original"][label], files = original(dl, z, fix, tmp, label)
        for mode, legacy in ((FILES, False), (LEGACY, True)):
            runs[mode][label], file_readings[mode][label], stopped_far[(mode, label)] = files[legacy]
        # the experiments: the same files with the original's arithmetic in double precision, and
        # the original started from its own solutions (written as trials, to its print precision)
        catalogs_double[label], runs[DOUBLED][label], _ = original(dl, z, fix, tmp, label, double=True)
        again[label] = original(dl, z, fix, tmp, label, start=catalogs[label])[1]
    # end to end: the original's own station terms, from its own residuals
    calls = iter(range(4))
    own_given, own_terms, own_history = iterate(
        lambda d: original(d, MINE, True, tmp, f"own iteration {next(calls)}")[:2])
    own = {z: original(own_terms, z, False, tmp, f"own free from {z:g}")[1] for z in TRIALS}
ties, chosen = {}, {"original": {}, DOUBLED: {}}  # events with tied trial depths; the one each original's composite takes
for name in ("elev", "terms"):
    parts = [runs["original"][f"free_{name} from {z:g}"] for z in TRIALS]
    runs["original"][f"free_{name}"], src = best(parts)
    chosen["original"][f"free_{name}"] = {e: TRIALS[k] for e, k in src.items()}
    runs[DOUBLED][f"free_{name}"], src = best([runs[DOUBLED][f"free_{name} from {z:g}"] for z in TRIALS])
    chosen[DOUBLED][f"free_{name}"] = {e: TRIALS[k] for e, k in src.items()}
    # events whose printed RMS ties between trial depths that end in different places
    tied = 0
    for eid in runs["original"][f"free_{name}"].index:
        have = [k for k, tab in enumerate(parts) if eid in tab.index]
        r = {k: parts[k].loc[eid] for k in have}
        low = min(x.standard_error for x in r.values())
        at_low = [k for k in have if r[k].standard_error == low]
        far = any(gps2dist_azimuth(r[a].latitude, r[a].longitude, r[b].latitude, r[b].longitude)[0] > 100
                  or abs(r[a].depth - r[b].depth) > 100 for a in at_low for b in at_low)
        tied += far
    ties[name] = tied
    for mode in (FILES, LEGACY):  # seis's rule, as in the study: the RMS in full
        runs[mode][f"free_{name}"], _ = best([runs[mode][f"free_{name} from {z:g}"] for z in TRIALS])
        stopped_far[(mode, f"free_{name}")] = set.intersection(
            *(stopped_far[(mode, f"free_{name} from {z:g}")] for z in TRIALS))
runs[SEIS] = {label: tab for label, (_, tab) in seis_runs.items()}
seis_catalogs = {label: catalog for label, (catalog, _) in seis_runs.items()}
# --- Event by event, against the tolerances of seis's differential tests of the port ------------
# (crates/seis-hypoinverse/PORTING.md, "Tolerances"): readings are compared when either program
# weights them 0.1 or more; the error-axis comparison is left out (the tables have no axes), and so
# is the rule's first case, which needs the true hypocentre.
TOL = dict(epicentre_km=0.1, depth_below_model_top_km=0.1, depth_below_sea_level_km=0.1 + 0.005 + 0.0005,
           datum_m=0.5, origin_time_s=0.015, rms_s=0.006, erh_km="0.015 km + 3 %", erz_km="0.015 km + 3 %",
           remark="equal", weighted_p=2, weighted_s=2, gap_deg=2, closest_km=0.6, residual_s=0.025, weight=0.04,
           distance_km=0.1, azimuth_deg=2, takeoff_deg=2)
# what PORTING.md states otherwise for legacy mode, which has the original's truncations; the original against
# its double-precision build is held to these too
TOL_LEGACY = TOL | dict(epicentre_km=0.05, depth_below_sea_level_km=0.1 + 0.005, datum_m=0, origin_time_s=0.01,
                        weighted_p=1, weighted_s=1, gap_deg=1, residual_s=0.03, weight=0.02)
# and for fixed depths, where residuals are large and weights lie on the residual taper
TOL_FIXED = TOL | dict(rms_s=0.012, residual_s=0.03, weight=0.12)
TOL_LEGACY_FIXED = TOL_LEGACY | dict(rms_s=0.012, residual_s=0.03, weight=0.03)


def counts(r, phase):
    return int((r.weight.ge(0.1) & (r.phase == phase)).sum())


def closest_km(row):
    return row.closest_m / 1000 if "closest_m" in row and pd.notna(row.get("closest_m")) else row.minimum_distance * 111.19492664455873


def composite(name):
    """Whether a run is a free run's composite over the trial depths, whose readings are compared
    in the runs from each depth."""
    return name in ("free_elev", "free_terms")


def mode_readings(mode, label, eid):
    if mode in file_readings:
        return file_readings[mode][label][eid]
    return readings({SEIS: seis_catalogs, "original": catalogs, DOUBLED: catalogs_double}[mode][label], eid)


def compare(mode, first, second):
    """Rows of every solution of the runs of ``first`` against those of ``second``, as ``mode``."""
    for label in runs["original"]:
        fixed = label in CONFIGS and CONFIGS[label][2]
        tol = ((TOL_FIXED if fixed else TOL) if mode in (SEIS, FILES) else TOL_LEGACY_FIXED if fixed else TOL_LEGACY)
        a_tab, b_tab = runs[first][label], runs[second][label]
        for eid in b_tab.index.union(a_tab.index):
            if eid not in b_tab.index or eid not in a_tab.index:
                one = a_tab if eid in a_tab.index else b_tab
                yield dict(mode=mode, run=label, event_id=eid, located_by="compared" if one is a_tab else "original",
                           detail=one.loc[eid].time >= DETAIL_START)
                continue
            a, b = a_tab.loc[eid], b_tab.loc[eid]
            epi = gps2dist_azimuth(a.latitude, a.longitude, b.latitude, b.longitude)[0] / 1000
            # a fixed depth has no ERZ: no difference where neither has one
            erh, erz = (0.0 if pd.isna(a[c]) and pd.isna(b[c]) else abs(a[c] - b[c]) / 1000
                        for c in ("horizontal_uncertainty", "depth_uncertainty"))
            observed = dict(
                epicentre_km=epi, depth_below_model_top_km=abs(a.model_depth - b.model_depth) / 1000,
                depth_below_sea_level_km=abs(a.depth - b.depth) / 1000, datum_m=abs(a.depth_datum - b.depth_datum),
                origin_time_s=abs((pd.Timestamp(a.time) - pd.Timestamp(b.time)).total_seconds()),
                rms_s=abs(a.standard_error - b.standard_error), erh_km=erh, erz_km=erz,
                remark=str(a.remark).strip() == str(b.remark).strip(), gap_deg=abs(a.azimuthal_gap - b.azimuthal_gap),
                closest_km=abs(closest_km(a) - closest_km(b)))
            unmatched = 0
            if not composite(label):  # readings: residuals, weights and geometry
                ra, rb = mode_readings(first, label, eid), mode_readings(second, label, eid)
                m = ra.merge(rb, on=["station", "phase"], how="outer", suffixes=("", "_o"), indicator=True)
                m = m[m.weight.ge(0.1) | m.weight_o.ge(0.1)]
                both = m[m["_merge"] == "both"]
                unmatched = int((m["_merge"] != "both").sum())
                observed |= dict(
                    weighted_p=abs(counts(ra, "P") - counts(rb, "P")), weighted_s=abs(counts(ra, "S") - counts(rb, "S")),
                    residual_s=float((both.residual - both.residual_o).abs().max()),
                    weight=float((both.weight - both.weight_o).abs().max()),
                    distance_km=float((both.distance_km - both.distance_km_o).abs().max()),
                    azimuth_deg=float(((both.azimuth - both.azimuth_o + 180) % 360 - 180).abs().max()),
                    takeoff_deg=float((both.takeoff - both.takeoff_o).abs().max()))
            limit = dict(tol, erh_km=0.015 + 0.03 * np.nan_to_num(b.horizontal_uncertainty) / 1000,
                         erz_km=0.015 + 0.03 * np.nan_to_num(b.depth_uncertainty) / 1000)
            beyond = [k for k, v in observed.items() if (not v if k == "remark" else v > limit[k] + 1e-12)]
            rule = dict(  # the tolerances' rule for an event outside them ("diverged"), second case
                geometry=observed.get("weighted_p", 0) <= 3 and observed.get("weighted_s", 0) <= 3
                and observed["gap_deg"] <= 15 and observed["closest_km"] <= 0.6 + epi,
                no_unmatched_reading=unmatched == 0,
                within_1_5_km_2_km_0_1_s=epi <= 1.5 and observed["depth_below_model_top_km"] <= 2
                and observed["origin_time_s"] <= 0.1,
                same_remark=observed["remark"], rms_at_most_1_2_times_plus_tolerance=a.standard_error <= 1.2 * b.standard_error + tol["rms_s"],
                erh_erz_within_40_percent=erh <= 0.4 * np.nan_to_num(b.horizontal_uncertainty) / 1000 + 0.015
                and erz <= 0.4 * np.nan_to_num(b.depth_uncertainty) / 1000 + 0.015)
            # the same hypocentre, origin time and RMS as the original prints them (0.01 minute, 0.01 km, 0.01 s)
            same = (abs(a.latitude - b.latitude) * 60 < 0.005 and abs(a.longitude - b.longitude) * 60 < 0.005
                    and abs(a.model_depth - b.model_depth) < 5 and observed["origin_time_s"] < 0.005 and observed["rms_s"] < 0.005)
            yield dict(mode=mode, run=label, event_id=eid, located_by="both", detail=b.time >= DETAIL_START,
                       readings_unmatched=unmatched, beyond=" ".join(beyond), within=not beyond and unmatched == 0,
                       diverged=bool(beyond) and all(rule.values()), rule_broken=" ".join(k for k, v in rule.items() if not v),
                       identical_to_the_print=bool(same), **observed)


per_event = pd.DataFrame([row for mode, first, second in (
    (SEIS, SEIS, "original"), (FILES, FILES, "original"), (LEGACY, LEGACY, "original"), (DOUBLED, DOUBLED, "original"),
    (MATCHED, LEGACY, DOUBLED)) for row in compare(mode, first, second)])


def restart_moves(label, eid):
    """The original, started from its own solution (as a trial, to its print precision), ends beyond
    the hypocentre tolerances of it (epicentre, depth below the model top, origin time, RMS), or
    fails; None where the run has no such control (the free runs' composites)."""
    if label not in again:
        return None
    a, b = (tab.loc[eid] if eid in tab.index else None for tab in (again[label], runs["original"][label]))
    if b is None:
        return None
    if a is None:
        return True
    return bool(gps2dist_azimuth(a.latitude, a.longitude, b.latitude, b.longitude)[0] / 1000 > TOL["epicentre_km"]
                or abs(a.model_depth - b.model_depth) / 1000 > TOL["depth_below_model_top_km"]
                or abs((pd.Timestamp(a.time) - pd.Timestamp(b.time)).total_seconds()) > TOL["origin_time_s"]
                or abs(a.standard_error - b.standard_error) > TOL["rms_s"])


def rms_tie(run, eid, first, second, agrees):
    """Whether a free run's composite takes another trial depth in ``first`` (seis) than in ``second``
    (the original), only because the original prints its RMS to 0.01 s: there the two depths tie, and
    ``agrees`` holds for seis's solution from its depth. seis compares its RMS in full."""
    if eid not in runs[first][run].index:
        return False
    a, taken = runs[first][run].loc[eid], chosen[second][run][eid]
    for z in TRIALS:
        label = f"{run} from {z:g}"
        tab = runs[first][label]
        if eid in tab.index and (tab.loc[eid, ["latitude", "longitude", "model_depth", "standard_error"]]
                                 == a[["latitude", "longitude", "model_depth", "standard_error"]]).all():
            theirs_ = runs[second][label]
            return (z != taken and eid in theirs_.index and agrees((label, eid))
                    and theirs_.standard_error[eid] == runs[second][run].standard_error[eid])
    return False


def explanation(row):
    """Why a solution of seis differs from the original's, from the experiments, in this order: within
    the tolerances; diverged by their rule; left out by seis because it stopped far from the stations
    (the event's comment says so, on the original's files in both modes); for the others, which seis's
    default mode may leave out for its readings' weights, in a composite, another trial depth
    through a tie of the printed RMS; within or diverged on the original's files in legacy mode, which
    is due to the files' rounding where seis's default mode gets there on those files too, and
    otherwise to the documented deviations that legacy mode reverts; or within them or diverged there
    against the original compiled in double precision, where that build moves the original's own solution
    beyond the tolerances (the original's precision). A composite may also differ through a tie of the
    printed RMS on the original's files in legacy mode, or against the double-precision build."""
    if row.located_by == "both" and row.within:
        return "within"
    if row.located_by == "both" and row.diverged:
        return "diverged"
    key = (row.run, row.event_id)
    if row.located_by == "original":
        far = all(row.event_id in stopped_far[(mode, row.run)] for mode in (FILES, LEGACY))
        if far:
            return "stopped far, left out by seis"
    if row.located_by == "both" and composite(row.run) and rms_tie(*key, SEIS, "original", lambda k: single.get(k, "not explained") != "not explained"):
        return "a tie of the original's printed RMS"
    if key in settled[LEGACY]:
        return ("the files' rounding" if key in settled[FILES] else
                "the files' rounding and the deviations legacy mode reverts")
    if composite(row.run) and rms_tie(*key, LEGACY, "original", settled[LEGACY].__contains__):
        return "the files' rounding and the deviations legacy mode reverts, and a tie of the printed RMS"
    if key in moved and (key in settled[MATCHED] or composite(row.run)
                         and rms_tie(*key, LEGACY, DOUBLED, settled[MATCHED].__contains__)):
        return "the original's precision"
    return "not explained"


both_rows = per_event[per_event.located_by == "both"]
settled = {m: set(zip(g.run, g.event_id)) for m, g in both_rows[both_rows.within | both_rows.diverged].groupby("mode")}
# event and run where the double-precision original's solution is not within the tolerances of its own
d = per_event[per_event["mode"] == DOUBLED]
d_within = d[(d.located_by == "both") & d.within.fillna(False).astype(bool)]
moved = set(zip(d.run, d.event_id)) - set(zip(d_within.run, d_within.event_id))
as_run_rows = [r for r in per_event.itertuples() if r.mode == SEIS]
single = {(r.run, r.event_id): explanation(r) for r in as_run_rows if not composite(r.run)}
found = single | {(r.run, r.event_id): explanation(r) for r in as_run_rows if composite(r.run)}
per_event["explanation"] = [found[(r.run, r.event_id)] if r.mode == SEIS else "" for r in per_event.itertuples()]
# the control: does the original keep its own solutions when started from them?
per_event["original_restart_moves"] = [restart_moves(r.run, r.event_id) if r.mode == SEIS else None
                                       for r in per_event.itertuples()]
per_event.to_csv(OUT / "oracle_hypoinverse.csv", index=False, float_format="%.6g")


# --- The page's numbers from each program (scripts/07_hypoinverse.py's summary) ----------------
uu = tables.origins[tables.origins.preferred].set_index("event_id")


def page_numbers(results, scans):
    out = {}
    for name in ("free_elev", "free_terms", "fixed_elev", "fixed_terms"):
        t = results[name]
        j = t.join(uu[["latitude", "longitude", "time", "standard_error"]], rsuffix="_uu", how="inner")
        j = j[j.time_uu >= DETAIL_START]
        x, y = km_xy(j.latitude, j.longitude)
        xu, yu = km_xy(j.latitude_uu, j.longitude_uu)
        h = np.hypot(x - xu, y - yu)
        out[name] = dict(n=len(j), epicentre_shift_km_p5_50_95=np.percentile(h, [5, 50, 95]).round(2).tolist(),
                         rms_s_median=round(float(j.standard_error.median()), 3),
                         remarks={str(k): int(v) for k, v in j.remark.astype(str).str.strip().replace("", "none").value_counts().items()},
                         quality={str(k): int(v) for k, v in j.quality.value_counts().items()},
                         erh_m_median=round(float(j.horizontal_uncertainty.median()), 0),
                         erz_m_median=round(float(j.depth_uncertainty.median()), 0),
                         frac_at_surface_lt50m=round(float((j.model_depth < 50).mean()), 3))
    for name in ("elev", "terms"):
        rms = pd.DataFrame({z: scans[f"scan_{name} {z:g}"].standard_error for z in ZS})
        tt = scans[f"scan_{name} {MINE:g}"].time
        rms = rms[rms.index.isin(tt[tt >= DETAIL_START].index)].dropna()
        rel = rms.sub(rms.min(axis=1), axis=0)
        out[f"scan_{name}"] = dict(n_events=len(rms), median_rms_above_min_by_depth=rel.median().round(4).to_dict())
    return out


summary = {"seis": page_numbers(runs["seis"], runs["seis"]), "original": page_numbers(runs["original"], runs["original"])}
committed = json.loads((OUT / "hypo_summary.json").read_text())
for name in ("free_elev", "free_terms", "fixed_elev", "fixed_terms"):
    for k in ("n", "epicentre_shift_km_p5_50_95", "rms_s_median", "erh_m_median", "erz_m_median", "frac_at_surface_lt50m"):
        mine, theirs = summary["seis"][name][k], committed[name][k]  # NaN is null in the strict JSON
        assert mine == theirs or (theirs is None and np.isnan(mine)), (name, k)
# section 2's deep ComCat events (scripts/18_report_checks.py): the RMS at 480 m and at 12 km, with
# station terms; section 3's station medians with elevation delays only (fixed depth)
checks = json.loads((OUT / "report_checks.json").read_text())
deep = {}
for prog in ("seis", "original"):
    a, b = (runs[prog][f"scan_terms {z:g}"].standard_error for z in (MINE, 12000.0))
    for comcat_id, row in checks["deep_events_depth_scan"].items():
        eid = next(e for e, c in cid.items() if c == comcat_id)
        deep.setdefault(comcat_id, {})[prog] = dict(rms_480m=float(a.get(eid, np.nan)), rms_12km=float(b.get(eid, np.nan)))
        if prog == "seis":
            assert round(deep[comcat_id]["seis"]["rms_480m"] - deep[comcat_id]["seis"]["rms_12km"], 3) == row["lower_at_12km"]
before = {}
for prog, catalog in (("seis", seis_catalogs["fixed_elev"]), ("original", catalogs["fixed_elev"])):
    g = station_medians(catalog)
    before[prog] = g["median"]
before = pd.DataFrame(before).dropna(how="all")
assert {(r["station"], r["phase"]): r["residual_s"] for r in checks["residuals_elevation_delays_only"]} == \
    before.seis.dropna().round(2).to_dict()
flat = []
for prog in ("seis", "original"):
    for name, value in summary[prog].items():
        for k, v in value.items():
            flat.append(dict(program=prog, run=name, quantity=k, value=json.dumps(v)))
pd.DataFrame(flat).to_csv(OUT / "oracle_hypoinverse_summary.csv", index=False)

# --- Tolerances, observed values and verdicts --------------------------------------------------
report = {"settings": dict(commands=COMMANDS, trial_depths=list(TRIALS), scan_depths=list(ZS), fixed_depth=MINE),
          "printed_rms_ties_between_trial_depths": ties,
          "station_terms": {
              "seis_history": history, "original_own_history": own_history,
              "largest_term_difference_s": float(max(abs(TERMS.get(k, 0.0) - own_terms.get(k, 0.0))
                                                     for k in set(TERMS) | set(own_terms))),
              "terms_compared": len(set(TERMS) | set(own_terms))},
          "tolerances": [dict(mode=m, criterion=k, tolerance=v if isinstance(v, str) else f"<= {v}")
                         for m, t in (("default", TOL), ("legacy", TOL_LEGACY), ("default, fixed depth", TOL_FIXED),
                                      ("legacy, fixed depth", TOL_LEGACY_FIXED)) for k, v in t.items()],
          "summary": summary,
          "deep_events_rms": deep,
          "deep_events_rms_largest_difference_s": float(max(
              abs(v["seis"][k] - v["original"][k]) for v in deep.values() for k in ("rms_480m", "rms_12km"))),
          "station_medians_elevation_delays_only": dict(
              compared=int(before.notna().all(axis=1).sum()), only_one=int(before.isna().any(axis=1).sum()),
              largest_difference_s=float((before.seis - before.original).abs().max()))}
# the free runs from the original's own terms against seis's from its own
own_best, _ = best([own[z] for z in TRIALS])
j = runs["seis"]["free_terms"].join(own_best, rsuffix="_o", how="inner")
j = j[j.time >= DETAIL_START]
report["station_terms"]["free_terms_end_to_end"] = dict(
    events=len(j), epicentre_m_median=float(np.median([gps2dist_azimuth(r.latitude, r.longitude, r.latitude_o, r.longitude_o)[0]
                                                       for r in j.itertuples()])),
    rms_s_median_seis=float(j.standard_error.median()), rms_s_median_original=float(j.standard_error_o.median()))
stats = {}
for (mode, run), g in per_event.groupby(["mode", "run"]):
    both = g[g.located_by == "both"]
    stats.setdefault(mode, {})[run] = dict(
        events=len(g), located_by_both=len(both), only_compared=int((g.located_by == "compared").sum()),
        only_original=int((g.located_by == "original").sum()), within=int(both.within.astype(bool).sum()),
        diverged=int(both.diverged.astype(bool).sum()),
        outside=int((~both.within.astype(bool) & ~both.diverged.astype(bool)).sum()),
        epicentre_m_median=float(both.epicentre_km.median() * 1000), epicentre_m_largest=float(both.epicentre_km.max() * 1000),
        depth_m_largest=float(both.depth_below_sea_level_km.max() * 1000), time_s_largest=float(both.origin_time_s.max()),
        rms_s_largest=float(both.rms_s.max()))
report["comparisons"] = stats
top = per_event[(per_event["mode"] == SEIS) & (per_event.located_by == "both")].sort_values("epicentre_km").iloc[-1]
report["largest_difference"] = {k: top[k] for k in ("run", "event_id", "epicentre_km", "depth_below_model_top_km",
                                                    "origin_time_s", "explanation")}
# the free solutions with terms that end within 50 m of the model's top in either program
a, b = (runs[k]["free_terms"] for k in (SEIS, "original"))
j = a[a.time >= DETAIL_START].join(b, rsuffix="_original", how="inner")
j = j[(j.model_depth < 50) | (j.model_depth_original < 50)]
shallow = per_event[(per_event["mode"] == SEIS) & (per_event.run == "free_terms")].set_index("event_id").explanation
report["within_50_m_of_the_top"] = [dict(
    event=cid[e], seis_model_depth_m=float(r.model_depth), original_model_depth_m=float(r.model_depth_original),
    comparison=shallow[e]) for e, r in j.iterrows()]


mine = per_event[per_event["mode"] == SEIS]
report["explanations"] = {
    window: {str(k): int(v) for k, v in g.explanation.value_counts().items()}
    for window, g in (("all", mine), ("detail", mine[mine.detail.astype(bool)]))}
# step by step, over the solutions that both programs have as run: as run, on the original's files,
# on them in legacy mode, and that against the double-precision original; `left` and `joined` count
# the solutions that were within the tolerances or the rule as run and are not, and the reverse
keys = set(zip(*[mine[mine.located_by == "both"][c] for c in ("run", "event_id")]))
stepwise = per_event[per_event["mode"].isin([SEIS, FILES, LEGACY, MATCHED])
                     & np.array([k in keys for k in zip(per_event.run, per_event.event_id)])]
assert all(len(g) == len(keys) for _, g in stepwise.groupby("mode"))
report["steps"] = {}
for window, rows in (("all", stepwise), ("detail", stepwise[stepwise.event_id.isin(set(mine[mine.detail.astype(bool)].event_id))])):
    ok = {mode: set(zip(g.run, g.event_id)) for mode, g in rows[rows.within.eq(True) | rows.diverged.eq(True)].groupby("mode")}
    report["steps"][window] = {
        mode: dict(solutions=len(g), located_by_both=int((g.located_by == "both").sum()), within=int(g.within.eq(True).sum()),
                   diverged=int(g.diverged.eq(True).sum()), identical_to_the_print=int(g.identical_to_the_print.eq(True).sum()),
                   left=len(ok[SEIS] - ok[mode]), joined=len(ok[mode] - ok[SEIS]))
        for mode, g in rows.groupby("mode")}
report["within_at_free_depth_limits"] = {  # the wider limits of fixed depths, taken back
    "within": int(mine.within.eq(True).sum()),
    "also_at_free_depth_limits": int((mine.within.eq(True) & (mine.rms_s <= TOL["rms_s"]) & ~(mine.residual_s > TOL["residual_s"])
                                      & ~(mine.weight > TOL["weight"])).sum())}
report["solutions"] = {"original": int(mine.located_by.isin(["both", "original"]).sum()), "both": int((mine.located_by == "both").sum()),
                       "only_original": {str(k): int(v) for k, v in mine[mine.located_by == "original"].explanation.value_counts().items()},
                       "both_by_cause": {str(k): int(v) for k, v in mine[mine.located_by == "both"].explanation.value_counts().items()}}
report["explanations"]["events_not_within_or_diverged"] = int(mine[~mine.explanation.isin(["within", "diverged"])].event_id.nunique())
restart = per_event[(per_event["mode"] == SEIS) & per_event.original_restart_moves.notna()]
report["original_restarted_from_its_own_solutions"] = dict(
    solutions=len(restart), moved_beyond_the_tolerances=int(restart.original_restart_moves.astype(bool).sum()),
    events=int(restart[restart.original_restart_moves.astype(bool)].event_id.nunique()),
    of_the_not_explained=int(restart[restart.explanation == "not explained"].original_restart_moves.astype(bool).sum()),
    not_explained_with_a_control=int((restart.explanation == "not explained").sum()))
dd = per_event[(per_event["mode"] == DOUBLED)]
report["double_precision_original"] = dict(
    solutions=len(dd), within=int(dd.within.fillna(False).astype(bool).sum()),
    not_within=len(moved), events_not_within=len({e for _, e in moved}),
    epicentre_m_largest=float(dd.epicentre_km.max() * 1000), depth_m_largest=float(dd.depth_below_sea_level_km.max() * 1000))
def verdict(rows):
    """Within the tolerances or the rule for diverged iterations; else explained by documented
    deviations (solutions that stopped far are left out, those that legacy mode reverts, double
    precision) or by what the original's files and prints round; else not explained."""
    found = set(rows.explanation)
    if found <= {"within", "diverged"}:
        return "agrees within tolerance"
    return "differs: documented deviation" if "not explained" not in found else "differs: not explained"


# section 2's deep events: their scan solutions at 480 m and 12 km
deep_ids = {next(e for e, c in cid.items() if c == comcat_id) for comcat_id in checks["deep_events_depth_scan"]}
deep_rows = mine[mine.event_id.isin(deep_ids) & mine.run.isin([f"scan_terms {MINE:g}", "scan_terms 12000"])]
report["explanations"]["deep_events_scan"] = {str(k): int(v) for k, v in deep_rows.explanation.value_counts().items()}
report["verdicts"] = {
    "hypoinverse": verdict(mine),
    "hypoinverse_detail": verdict(mine[mine.detail.astype(bool)]),
    "hypoinverse_deep_events_scan": verdict(deep_rows)}
save("oracle_hypoinverse", report)
pd.set_option("display.width", 250)
print(pd.DataFrame({m: {r: f"{v['within']}+{v['diverged']}/{v['located_by_both']} out {v['outside']} only {v['only_compared']}/{v['only_original']} "
                         f"med {v['epicentre_m_median']:.1f} m max {v['epicentre_m_largest']:.0f} m"
                         for r, v in s.items()} for m, s in stats.items()}).to_string())
print(json.dumps({k: report[k] for k in ("printed_rms_ties_between_trial_depths", "explanations", "steps", "double_precision_original",
                                         "original_restarted_from_its_own_solutions", "verdicts")}, indent=1))

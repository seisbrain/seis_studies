# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the Hypoinverse locations: the original Hypoinverse 1.41 (hyp2000) on the picks,
stations, model, trials and settings of scripts/05_locate.py.

seis's reference wrapper (seis.test.reference.hypoinverse, the module seis's own oracle tests use)
writes the station, crust (CRH) and phase files and the command file from the same tables,
inventory and model, runs hyp2000 and reads its archive back with seis's code. The study ran seis
with its defaults: the SCSN origin as each event's trial and a free depth.

The experiments, as in study 02 (scripts/40_oracle_hypoinverse.py there):

- The files are rounded. The original keeps pick times in whole hundredths of a second whatever its
  files hold (hyphs.for, KP) and station coordinates in 0.01 minutes, and its archive header gives
  the trial to 0.01 s, 0.01 minute and 0.01 km; the wrapper writes the CRH velocities to 0.001 km/s.
  So seis also locates from exactly the files hyp2000 read (hypo.io.read_inputs, read_crh), in two
  steps: in its default mode, which isolates that rounding, and then with
  legacy_hypoinverse141=True, which reverts the documented deviations of the default mode: truncated
  calculated times, whole-degree azimuths, rounded station coordinates and depth datum
  (crates/seis-hypoinverse/PORTING.md, "Deliberate differences").
- hyp2000 with every real in double precision (scripts/39_build_hyp2000_double.sh) on the same files,
  against the original and against seis on those files in legacy mode: where only the second agrees,
  the original's single precision is what separates the two programs.
- hyp2000 started again from its own solutions, written as trials to their print precision.

Writes results/oracle_hypoinverse.csv (per mode and event), and oracle_hypoinverse.json (the page's
numbers from each program, tolerances, observed values, verdicts).
"""

from pathlib import Path
import json
import os
import sys
import tempfile
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from obspy.geodetics import gps2dist_azimuth  # noqa: E402
import seis.locate.hypoinverse as hypo  # noqa: E402
from seis import core  # noqa: E402
from seis.locate.hypoinverse import DEFAULTS, _catalog  # noqa: E402
from seis.test.reference.hypoinverse import locate as hyp2000  # noqa: E402
from common import OUT, comcat_id, hk_model, inventory, load_tables, xy  # noqa: E402

BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not (BIN / "hyp2000").is_file():
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (scripts/build_reference.sh, REPRODUCE.md)")
DOUBLE = Path(__file__).resolve().parents[1] / "build" / "hyp2000-double"
if not (DOUBLE / "hyp2000").is_file():
    raise SystemExit("build the double-precision experiment first: bash scripts/39_build_hyp2000_double.sh")
warnings.simplefilter("ignore")


def strict(x):
    """NaN as null, so the file is strict JSON."""
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    return x.item() if isinstance(x, (np.integer, np.bool_)) else x


# --- seis, as scripts/05_locate.py runs it -------------------------------------------------------
tables, inv, model = load_tables("tables_clean"), inventory(), hk_model()
scsn = tables.origins.query("preferred").set_index("event_id")


def preferred(catalog):
    tab = hypo.origin_table(catalog)
    return tab[tab.preferred & tab.method_id.str.contains("hypoinverse")].set_index("event_id")


located = hypo.locate(tables, inv, model)
mine = preferred(located)
study = pd.read_pickle(OUT / "hypo_origin_table.pkl")
study = study[study.preferred & study.method_id.str.contains("hypoinverse")].set_index("event_id")
RESULT = ["time", "latitude", "longitude", "depth", "depth_datum", "model_depth", "standard_error", "used_phase_count",
          "horizontal_uncertainty", "depth_uncertainty", "azimuthal_gap", "minimum_distance", "remark", "quality"]
pd.testing.assert_frame_equal(mine[RESULT], study[RESULT])

# --- The original, on the same inputs -------------------------------------------------------------
collected = _catalog.collect(tables, inv, weight_thresholds=DEFAULTS.value("weight_thresholds", None),
                             use_catalog_trial=True)
offsets = np.asarray(collected.offsets)
FILE_EVENTS = collected.events.event_id.to_numpy()[offsets[1:] > offsets[:-1]]  # the phase file's events


def original(work, double=False, start=None):
    """The original (or, with ``double``, its double-precision build) on the study's inputs, or from the
    preferred origins of ``start``."""
    work.mkdir()
    os.environ["SEIS_BIN_DIR"] = str(DOUBLE if double else BIN)
    try:
        return hyp2000(tables if start is None else core.to_tables(start), inv, model, workdir=work)
    finally:
        os.environ["SEIS_BIN_DIR"] = str(BIN)


def on_files(work, legacy):
    """seis on the station, phase and CRH files the original read, from their trials: the located
    events and their readings, by event. As the original lists them, events that stopped far from the
    stations are among them, with ``stopped_far``; the catalog API leaves them out (PORTING.md,
    "Catalog results")."""
    data, _ = hypo.io.read_inputs(work / "seis.sta", work / "seis.phs", trials="header")
    _, p_model = hypo.io.read_crh(work / "seis_p.crh")
    _, s_model = hypo.io.read_crh(work / "seis_s.crh")
    out = hypo.locate_arrays(**data, p_model=p_model, s_model=s_model, trial_depth=5000.0, min_picks=4,
                             reading_error=0.1, legacy_hypoinverse141=legacy)
    tab = pd.DataFrame(dict(
        time=pd.to_datetime(np.round(out["origin_time"] * 1e6).astype("int64"), unit="us"), latitude=out["latitude"],
        longitude=out["longitude"], depth=out["depth"], model_depth=out["model_depth"], depth_datum=out["depth_datum"],
        standard_error=out["rms"], horizontal_uncertainty=out["erh"], depth_uncertainty=out["erz"],
        remark=out["remark"], quality=out["quality"], azimuthal_gap=out["gap"], closest_m=out["min_distance"],
        weighted=out["n_weighted"] - out["n_s_weighted"], weighted_s=out["n_s_weighted"],
        located=out["status"] == 0, stopped_far=out["stopped_far"]), index=FILE_EVENTS)
    tab = tab[tab.located]
    rows_ = hypo.io.read_stations(work / "seis.sta")
    codes = np.array([f"{n}.{c}".replace(" ", "") for n, c in zip(rows_["network"], rows_["station"])])
    read = pd.DataFrame(dict(
        event_id=np.repeat(FILE_EVENTS, np.diff(data["event_offsets"])), station=codes[data["pick_station"]],
        phase=np.where(np.asarray(data["pick_phase"]) == 0, "P", "S"), residual=out["pick_residual"],
        weight=out["pick_weight"], distance_km=out["pick_distance"] / 1000, azimuth=out["pick_azimuth"],
        takeoff=out["pick_takeoff"]))[~out["pick_skipped"]]
    return tab, dict(tuple(read[read.event_id.isin(tab.index)].groupby("event_id")))


SEIS, FILES, LEGACY, DOUBLED = ("seis", "seis on the original's files", "seis on the original's files, legacy mode",
                                "the original in double precision")
MATCHED = LEGACY + ", against the double-precision original"
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    oracle = original(tmp / "run")
    runs, reads = {SEIS: mine}, {}
    for mode, legacy in ((FILES, False), (LEGACY, True)):
        runs[mode], reads[mode] = on_files(tmp / "run", legacy)
    crh = {w: (tmp / "run" / f"seis_{w}.crh").read_text().splitlines()[1:] for w in "ps"}
    doubled = original(tmp / "double", double=True)
    runs[DOUBLED] = preferred(doubled)
    again = preferred(original(tmp / "again", start=oracle))
theirs = runs["original"] = preferred(oracle)

# --- Event by event, against the tolerances of seis's differential tests of the port --------------
# (crates/seis-hypoinverse/PORTING.md, "Tolerances", free depths): readings are compared when either
# program weights them 0.1 or more; the error-axis comparison is left out (the tables have no axes),
# and so is the rule's first case, which needs the true hypocentre.
TOL = dict(epicentre_km=0.1, depth_below_model_top_km=0.1, depth_below_sea_level_km=0.1 + 0.005 + 0.0005,
           datum_m=0.5, origin_time_s=0.015, rms_s=0.006, erh_km="0.015 km + 3 %", erz_km="0.015 km + 3 %",
           remark="equal", weighted_p=2, weighted_s=2, gap_deg=2, closest_km=0.6, residual_s=0.025, weight=0.04,
           distance_km=0.1, azimuth_deg=2, takeoff_deg=2)
# what PORTING.md states otherwise for legacy mode, which has the original's truncations; the original against
# its double-precision build is held to these too
TOL_LEGACY = TOL | dict(epicentre_km=0.05, depth_below_sea_level_km=0.1 + 0.005, datum_m=0, origin_time_s=0.01,
                        weighted_p=1, weighted_s=1, gap_deg=1, residual_s=0.03, weight=0.02)
KM = 111.19492664455873


def readings(catalog):
    """By event, the readings of the preferred Hypoinverse origin: station, phase, residual, weight,
    distance, azimuth and takeoff angle."""
    tb = core.to_tables(catalog)
    o = tb.origins[tb.origins.preferred & tb.origins.method_id.str.contains("hypoinverse")]
    arr = tb.arrivals[tb.arrivals.origin_id.isin(o.resource_id)]
    a = arr.merge(tb.picks[["resource_id", "network", "station"]].rename(columns={"resource_id": "pick_id"}))
    return {k: g for k, g in pd.DataFrame(dict(
        event_id=a.event_id, station=a.network + "." + a.station, phase=a.phase.str[0], residual=a.time_residual,
        weight=a.time_weight, distance_km=a.distance * KM, azimuth=a.azimuth,
        takeoff=a.takeoff_angle)).groupby("event_id")}


reads |= {SEIS: readings(located), DOUBLED: readings(doubled), "original": readings(oracle)}


def counts(r, phase):
    return int((r.weight.ge(0.1) & (r.phase == phase)).sum())


def closest_km(row):
    return row.closest_m / 1000 if "closest_m" in row else row.minimum_distance * KM


rows = []
for mode, first, second in ((SEIS, SEIS, "original"), (FILES, FILES, "original"), (LEGACY, LEGACY, "original"),
                            (DOUBLED, DOUBLED, "original"), (MATCHED, LEGACY, DOUBLED)):
    a_tab, b_tab = runs[first], runs[second]
    for eid in b_tab.index.union(a_tab.index):
        if eid not in b_tab.index or eid not in a_tab.index:
            rows.append(dict(mode=mode, event_id=eid, located_by="compared" if eid in a_tab.index else "original"))
            continue
        a, b = a_tab.loc[eid], b_tab.loc[eid]
        epi = gps2dist_azimuth(a.latitude, a.longitude, b.latitude, b.longitude)[0] / 1000
        erh, erz = (0.0 if pd.isna(a[c]) and pd.isna(b[c]) else abs(a[c] - b[c]) / 1000
                    for c in ("horizontal_uncertainty", "depth_uncertainty"))
        observed = dict(
            epicentre_km=epi, depth_below_model_top_km=abs(a.model_depth - b.model_depth) / 1000,
            depth_below_sea_level_km=abs(a.depth - b.depth) / 1000, datum_m=abs(a.depth_datum - b.depth_datum),
            origin_time_s=abs((pd.Timestamp(a.time) - pd.Timestamp(b.time)).total_seconds()),
            rms_s=abs(a.standard_error - b.standard_error), erh_km=erh, erz_km=erz,
            remark=str(a.remark).strip() == str(b.remark).strip(), gap_deg=abs(a.azimuthal_gap - b.azimuthal_gap),
            closest_km=abs(closest_km(a) - closest_km(b)))
        # the same hypocentre, origin time and RMS as the original prints them (0.01 minute, 0.01 km, 0.01 s)
        same = (abs(a.latitude - b.latitude) * 60 < 0.005 and abs(a.longitude - b.longitude) * 60 < 0.005
                and abs(a.model_depth - b.model_depth) < 5 and observed["origin_time_s"] < 0.005 and observed["rms_s"] < 0.005)
        ra, rb = reads[first][eid], reads[second][eid]  # readings: residuals, weights and geometry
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
        limit = dict(TOL if mode in (SEIS, FILES) else TOL_LEGACY, erh_km=0.015 + 0.03 * np.nan_to_num(b.horizontal_uncertainty) / 1000,
                     erz_km=0.015 + 0.03 * np.nan_to_num(b.depth_uncertainty) / 1000)
        beyond = [k for k, v in observed.items() if (not v if k == "remark" else v > limit[k] + 1e-12)]
        rule = dict(  # the tolerances' rule for an event outside them ("diverged"), second case
            geometry=observed["weighted_p"] <= 3 and observed["weighted_s"] <= 3 and observed["gap_deg"] <= 15
            and observed["closest_km"] <= 0.6 + epi,
            no_unmatched_reading=unmatched == 0,
            within_1_5_km_2_km_0_1_s=epi <= 1.5 and observed["depth_below_model_top_km"] <= 2
            and observed["origin_time_s"] <= 0.1,
            same_remark=observed["remark"],
            rms_at_most_1_2_times_plus_tolerance=a.standard_error <= 1.2 * b.standard_error + 0.006,
            erh_erz_within_40_percent=erh <= 0.4 * np.nan_to_num(b.horizontal_uncertainty) / 1000 + 0.015
            and erz <= 0.4 * np.nan_to_num(b.depth_uncertainty) / 1000 + 0.015)
        rows.append(dict(mode=mode, event_id=eid, located_by="both", readings_unmatched=unmatched,
                         beyond=" ".join(beyond), within=not beyond and unmatched == 0,
                         diverged=bool(beyond) and all(rule.values()),
                         rule_broken=" ".join(k for k, v in rule.items() if not v), identical_to_the_print=bool(same),
                         **observed))
per_event = pd.DataFrame(rows)


def hypocentre_moves(eid, other):
    """The original's solution of ``eid`` in ``other`` is beyond the hypocentre tolerances of its own."""
    if eid not in theirs.index:
        return None
    if eid not in other.index:
        return True
    a, b = other.loc[eid], theirs.loc[eid]
    return bool(gps2dist_azimuth(a.latitude, a.longitude, b.latitude, b.longitude)[0] / 1000 > TOL["epicentre_km"]
                or abs(a.model_depth - b.model_depth) / 1000 > TOL["depth_below_model_top_km"]
                or abs((pd.Timestamp(a.time) - pd.Timestamp(b.time)).total_seconds()) > TOL["origin_time_s"]
                or abs(a.standard_error - b.standard_error) > TOL["rms_s"])


def flagged(frame, *columns):
    """The events of ``frame`` located by both with any of ``columns`` true."""
    frame = frame[frame.located_by == "both"]
    return set(frame.event_id[frame[list(columns)].astype(bool).any(axis=1)])


settled = {m: flagged(per_event[per_event["mode"] == m], "within", "diverged") for m in (SEIS, FILES, LEGACY, MATCHED)}
d = per_event[per_event["mode"] == DOUBLED]
moved = set(d.event_id) - flagged(d, "within")  # the original's own precision moves them


def explanation(row):
    """Why a solution of seis differs from the original's, from the experiments, in this order: within
    the tolerances; diverged by their rule; left out by seis because it stopped far from the stations
    (its solution on the original's files says so, and agrees); within or diverged on those in legacy
    mode, which is due to the files' rounding where seis's default mode gets there on those files too,
    and otherwise to the documented deviations that legacy mode reverts; or within them or diverged
    there against the original compiled in double precision (the original's precision: it alone
    separates the two)."""
    if row.located_by == "both" and row.within:
        return "within"
    if row.located_by == "both" and row.diverged:
        return "diverged"
    if row.located_by == "original":
        far = row.event_id in runs[FILES].index and runs[FILES].stopped_far[row.event_id]
        agrees = row.event_id in settled[FILES] | settled[LEGACY] | settled[MATCHED]
        return "stopped far, left out by seis" if far and agrees else "not explained"
    if row.event_id in settled[LEGACY]:
        return ("the files' rounding" if row.event_id in settled[FILES] else
                "the files' rounding and the deviations legacy mode reverts")
    return "the original's precision" if row.event_id in settled[MATCHED] else "not explained"


is_seis = per_event["mode"] == SEIS
per_event.loc[is_seis, "explanation"] = [explanation(r) for r in per_event[is_seis].itertuples()]
per_event.loc[is_seis, "original_restart_moves"] = [hypocentre_moves(e, again) for e in per_event.event_id[is_seis]]
per_event.insert(2, "comcat_id", per_event.event_id.map(comcat_id))
per_event.drop(columns="event_id").to_csv(OUT / "oracle_hypoinverse.csv", index=False, float_format="%.6g")


# --- The page's numbers from each program (scripts/06_compare_locations.py) ------------------------
def q(s):
    return {str(k): round(float(v), 3) for k, v in s.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).items()}


def page_numbers(t):
    k = scsn[["time", "latitude", "longitude", "depth", "standard_error"]].join(t, rsuffix="_h", how="inner")
    x0, y0 = xy(k.latitude, k.longitude)
    x1, y1 = xy(k.latitude_h, k.longitude_h)
    dh, dz = np.hypot(x1 - x0, y1 - y0), (k.depth_h - k.depth) / 1000
    return {"n": len(k), "dh_km": q(pd.Series(dh)), "dz_km": q(dz), "dt_s": q((k.time_h - k.time).dt.total_seconds()),
            "rms_hypo": q(k.standard_error_h), "depth_hypo_km": q(k.depth_h / 1000),
            "frac_dh_lt_1km": float((dh < 1).mean()), "frac_absdz_lt_1km": float((dz.abs() < 1).mean()),
            "erh_median_m": float(k.horizontal_uncertainty.median()), "erz_median_m": float(k.depth_uncertainty.median()),
            "datum_median_m": float(k.depth_datum.median()),
            "depth_3.6_to_4.6_km": int(k.depth_h.between(3600, 4600).sum())}


page = {"seis": page_numbers(mine), "original": page_numbers(theirs)}
committed = json.loads((OUT / "hypo_vs_scsn.json").read_text())
for k, v in page["seis"].items():
    assert k not in committed or v == committed[k], k

# --- Tolerances, observed values and verdict -------------------------------------------------------
stats = {}
for mode, g in per_event.groupby("mode", sort=False):
    both = g[g.located_by == "both"]
    within, diverged = both.within.astype(bool), both.diverged.astype(bool)
    stats[mode] = dict(
        left=len(settled[SEIS] - settled[mode]) if mode in settled else None,
        joined=len(settled[mode] - settled[SEIS]) if mode in settled else None,
        identical_to_the_print=int(both.identical_to_the_print.astype(bool).sum()), events=len(g), located_by_both=len(both), only_compared=int((g.located_by == "compared").sum()),
        only_original=int((g.located_by == "original").sum()), within=int(within.sum()), diverged=int(diverged.sum()),
        outside=int((~within & ~diverged).sum()), epicentre_m_median=float(both.epicentre_km.median() * 1000),
        epicentre_m_p95=float(both.epicentre_km.quantile(0.95) * 1000),
        epicentre_m_largest=float(both.epicentre_km.max() * 1000),
        depth_m_median=float(both.depth_below_sea_level_km.median() * 1000),
        depth_m_largest=float(both.depth_below_sea_level_km.max() * 1000), time_s_largest=float(both.origin_time_s.max()),
        rms_s_largest=float(both.rms_s.max()))
s = per_event[is_seis]
found = set(s.explanation)
restart = s[s.original_restart_moves.notna()]
unexplained = s[s.explanation == "not explained"]
report = {
    "settings": {"trial": "the SCSN origin", "depth": "free", "other settings": "Hypoinverse's defaults in seis"},
    "crh_layers": crh,
    "tolerances": [dict(mode=m, criterion=k, tolerance=v if isinstance(v, str) else f"<= {v}")
                   for m, t in (("default", TOL), ("legacy", TOL_LEGACY)) for k, v in t.items()],
    "comparisons": stats,
    "explanations": {str(k): int(v) for k, v in s.explanation.value_counts().items()},
    "original_restarted_from_its_own_solutions": dict(
        solutions=len(restart), moved_beyond_the_tolerances=int(restart.original_restart_moves.astype(bool).sum()),
        of_the_not_explained=int(unexplained.original_restart_moves.fillna(False).astype(bool).sum())),
    "double_precision_original_beyond_a_tolerance": len(moved),
    "not_explained": strict(unexplained[["comcat_id", "beyond", "epicentre_km", "depth_below_model_top_km", "origin_time_s",
                                         "rms_s", "gap_deg", "original_restart_moves"]].to_dict("records")),
    "page": page,
    "verdicts": {"hypoinverse": "agrees within tolerance" if found <= {"within", "diverged"}
                 else "differs: documented deviation" if "not explained" not in found else "differs: not explained"}}
(OUT / "oracle_hypoinverse.json").write_text(
    json.dumps(strict(report), indent=1, ensure_ascii=False, allow_nan=False) + "\n")
print(json.dumps(strict({k: v for k, v in report.items() if k != "tolerances"}), indent=1))

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the NonLinLoc locations: the original Vel2Grid, Grid2Time and NLLoc on the arrays
seis located in scripts/08_nonlinloc.py.

As in study 09, the arrays seis's `nll.locate` and `nll.locate_arrays` hand to their locator
(station labels, phases, times, errors, events, delays and settings) are captured during the
study's own calls and written as an NLLOC_OBS file; the control file sets seis's projection, its
travel-time grid geometry, layers and stations (Vel2Grid, Grid2Time with Podvin-Lecomte, P and S,
2D grids with angles), its search grid, its defaults (oct-tree, EDT_OT_WT, LOCGAU, LOCGAU2...)
and the station terms as LOCDELAY lines at full precision. Three calls: the catalog runs with and
without the station terms, and the arrays run that keeps the pdf samples.

Compared with the original:

- seis as the study ran it (its own travel-time grids): maximum-likelihood hypocentres, origin
  times, RMS and phases, event by event;
- seis's locator on Grid2Time's grids, the like-for-like check of the locator;
- both again with only the arrivals' order changed. NLLoc sorts the arrivals it locates by time
  with the delays subtracted (NLLoc1.c, SortArrivalsTime after SortArrivalsIgnore), seis at
  bbe14a0 by the pick times, and EDT_OT_WT's origin-time variance weights each arrival by its
  pairs with the later ones (NLLocLib.c, CalcSolutionQuality_EDT), so the order changes the
  likelihood. seis therefore also locates picks at t - d + 1 s with a delay of 1 s everywhere: the
  corrected times t - d are the same and so is the code that applies the delays, but the picks sort
  as the corrected times do, NLLoc's order. The control, t + 1 s with delays d + 1 s, keeps
  seis's order and changes the arithmetic alone;
- seis's travel times against Grid2Time's at each pick's station, from the original's hypocentre;
- the page's numbers from each program, the pdf statistics from each program's scatter samples.
  The samples are random, from different generators (PORTING.md, deviation 13), so both programs
  also run with four other seeds, to see how far the statistics move by chance.

Writes results/oracle_nonlinloc.csv (per call, comparison and event), oracle_nonlinloc_pdf.csv
(the pdf statistics per program and seed) and oracle_nonlinloc.json (tolerances, observed values,
verdicts).
"""

from pathlib import Path
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seis.io as sio  # noqa: E402
import seis.locate.nonlinloc as nll  # noqa: E402
import seis.locate.nonlinloc.core as nll_core  # noqa: E402
from seis import core  # noqa: E402
from seis.core import grid as G, proj, tables as ctables, times  # noqa: E402
from seis.test.reference.nonlinloc.core import _layer_lines  # noqa: E402
from common import DETAIL_START, OUT, km_xy, load_inventory, load_tables, uuss_model  # noqa: E402

BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not all((BIN / p).is_file() for p in ("Vel2Grid", "Grid2Time", "NLLoc")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (scripts/build_reference.sh, REPRODUCE.md)")
SEEDS = (1, 2, 3, 4)  # besides the study's
warnings.simplefilter("ignore")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


# --- seis, as scripts/08_nonlinloc.py runs it, with its locator's inputs captured --------------
tables, cid = load_tables()
inv = load_inventory()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
P = proj.Projection.from_trans("AZIMUTHAL_EQUIDIST WGS-84 41.6 -109.8 0.0")
DATUM = 1990.0
model = uuss_model(datum=DATUM)
rec_ids = tables.origins[tables.origins.preferred & (tables.origins.time >= DETAIL_START)].event_id.tolist()
rec = tables.select(rec_ids)
struct = {k: v - hyp["elev"].get(k, 0.0) for k, v in hyp["terms"].items()}
CODES = [(s, ph, d) for (s, ph), d in struct.items() if d]
labels = core.channel_table(inv).drop_duplicates(["network", "station", "location"])
labels = {s: [G.station_label(r.network, r.station, r.location) for r in g.itertuples()]
          for s, g in labels.groupby("station")}
DELAYS = [(lab, ph, d) for s, ph, d in CODES for lab in labels.get(s, [])]
SEARCH = ((121, 121, 69), (-30000.0, -30000.0, -2600.0), (500.0, 500.0, 250.0))
grids = nll.travel_time_angle_grids(inv, model, projection=P, grid_spacing=250.0, max_depth=30000.0)

captured = []
_locate = nll_core._locate


def capture(*args, **kwargs):
    captured.append((args, kwargs))
    return _locate(*args, **kwargs)


nll_core._locate = capture
try:
    runs = {name: core.to_tables(nll.locate(rec, inv, grids=grids, search_grid=SEARCH, delays=dl))
            for name, dl in (("terms", CODES), ("none", []))}
    picks = rec.picks.merge(rec.arrivals[["pick_id", "phase"]].rename(columns={"pick_id": "resource_id"}), how="left")
    picks["phase_hint"] = picks["phase_hint"].where(picks["phase_hint"] != "", picks["phase"])
    ids = rec.events["event_id"]
    picks = picks.set_index("event_id").loc[ids].reset_index()
    n = picks.groupby("event_id", sort=False).size()[ids].to_numpy()
    arrays = nll.locate_arrays(
        [G.station_label(*c) for c in zip(picks.network, picks.station, picks.location)], picks["phase_hint"].tolist(),
        times.epoch_seconds(picks["time"]), picks["uncertainty"].fillna(0.05).to_numpy(),
        np.concatenate([[0], np.cumsum(n)]), grids, SEARCH, projection=P, stream=ctables.stream_ids(rec),
        keep_scatter=True, delays=DELAYS)
finally:
    nll_core._locate = _locate
calls = dict(zip(("terms", "none", "arrays"), captured, strict=True))
EVENT_IDS = ids.tolist()

# the study's own results (results/nll.pkl), reproduced
study = pickle.load(open(OUT / "nll.pkl", "rb"))
COLS = ["latitude", "longitude", "depth", "time", "standard_error"]


def ml_table(t):
    o = t.origins[t.origins.preferred]
    return o[o.method_id.astype(str).str.contains("nonlinloc")].set_index("event_id")


for name in runs:
    pd.testing.assert_frame_equal(ml_table(runs[name])[COLS], ml_table(core.to_tables(study["runs"][name]))[COLS])
for k in ("hypocenter", "rms", "scatter", "scatter_event"):
    np.testing.assert_array_equal(arrays[k], study["arrays"][k])
assert study["event_ids"] == EVENT_IDS


# --- The original on the same inputs -----------------------------------------------------------
def control(params, stations, search, phase="P", seed=None):
    """An NLLoc control file with seis's settings (study 09's, with LOCDELAY and angles)."""
    (_, z0), (dx, _), (ny, nz) = GEOMETRY
    shape, origin, spacing = search
    oct_ = params["octree"]
    lines = [
        f"CONTROL 1 {params['seed'] if seed is None else seed}",
        f"TRANS {P.trans}",
        "VGOUT ./model/layer", "VGTYPE P", "VGTYPE S",
        f"VGGRID 2 {ny} {nz} 0.0 0.0 {z0 / 1000:.4f} {dx / 1000} {dx / 1000} {dx / 1000} SLOW_LEN",
        *_layer_lines(model, z0 / 1000),
        f"GTFILES ./model/layer ./time/layer {phase}",
        "GTMODE GRID2D ANGLES_YES",
        *(f"GTSRCE {label} LATLON {lat:.6f} {lon:.6f} {depth / 1000:.4f} {elev / 1000:.4f}"
          for label, (lat, lon, elev, depth) in stations.items()),
        "GT_PLFD 1.0e-3 0",
        "LOCSIG seis_studies oracle",
        "LOCFILES ./seis.obs NLLOC_OBS ./time/layer ./loc/seis",
        "LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2 FILENAME_PUBLIC_ID",
        f"LOCSEARCH OCT {oct_[0]} {oct_[1]} {oct_[2]} {oct_[3] / 1000} {oct_[4]} {params['num_scatter']} 0 {int(oct_[5])}",
        f"LOCGRID {shape[0]} {shape[1]} {shape[2]} {origin[0] / 1000} {origin[1] / 1000} {origin[2] / 1000} "
        f"{spacing[0] / 1000} {spacing[1] / 1000} {spacing[2] / 1000} PROB_DENSITY SAVE",
        f"LOCMETH {params['method']} {params['max_station_distance'] / 1000} {params['min_phases']} -1 "
        f"{params['min_s_phases'] or -1} -1 6 {params['min_station_distance'] / 1000} {int(params['duplicates'] == 'reject')}",
        f"LOCGAU {params['sigma_time']} {params['correlation_length'] / 1000}",
        "LOCGAU2 {} {} {}".format(*params["gau2"]),
        *(f"LOCPHASEID {p} {' '.join(ids_)}" for p, ids_ in params["phase_ids"]),
        "LOCQUAL2ERR {} {} {} {} {}".format(*params["qual2err"]),
        "LOCANGLES ANGLES_YES 5",
        # the station terms at full precision (%lf); float() so that a numpy scalar prints as a number
        *(f"LOCDELAY {label} {ph} 1 {float(d)!r}" for label, ph, d in (params.get("delays") or [])),
    ]
    return "\n".join(lines) + "\n"


def run(work, program, ctl):
    proc = subprocess.run([str(BIN / program), ctl], cwd=work, capture_output=True, text=True, timeout=7200)
    if proc.returncode:
        raise RuntimeError(f"{program} failed: {proc.stderr[-500:]}{proc.stdout[-500:]}")
    return proc.stdout


# the settings the control file states; any other setting must be the default
STATED = {"projection", "seed", "octree", "num_scatter", "method", "max_station_distance", "min_phases",
          "min_s_phases", "min_station_distance", "duplicates", "sigma_time", "correlation_length", "gau2",
          "phase_ids", "qual2err", "delays", "keep_scatter"}


def params_of(call):
    args, kwargs = call
    params = dict(nll.DEFAULTS) | {k: v for k, v in kwargs.items()
                                   if k not in ("weight", "instrument", "stream", "_debug_input_addresses")}
    assert kwargs.get("weight") is None and kwargs.get("instrument") is None
    defaults = dict(nll.DEFAULTS)
    other = {k for k in params if k not in STATED and params[k] != defaults.get(k)}
    assert not other, f"settings the control file does not state: {sorted(other)}"
    return params


GEOMETRY = nll_core.geometry(next(iter(grids.values())))
assert all(nll_core.geometry(g) == GEOMETRY for g in grids.values())
channels = core.channel_table(inv)
used = sorted({label for args, _ in calls.values() for label in args[0]})
STATIONS = {}
for label in used:
    net, sta, loc = label.split("_")
    c = channels[(channels.network == net) & (channels.station == sta)
                 & (channels.location == ("" if loc == "--" else loc))].iloc[0]
    STATIONS[label] = (c.latitude, c.longitude, c.elevation, c.depth)


def grids_folder(tmp):
    """Vel2Grid and Grid2Time (P and S) for every station any call uses."""
    work = Path(tmp) / "grids"
    for d in ("model", "time"):
        (work / d).mkdir(parents=True)
    params = params_of(calls["terms"])
    for ph in ("P", "S"):
        (work / f"grid_{ph}.in").write_text(control(params, STATIONS, SEARCH, ph))
    run(work, "Vel2Grid", "grid_P.in")
    for ph in ("P", "S"):
        run(work, "Grid2Time", f"grid_{ph}.in")
    return work


def nlloc(tmp, name, call, gridwork, seed=None):
    """NLLoc on a call's arrays, with the grids of ``gridwork``; the located events by index."""
    args, _ = call
    station, phase, time, error, offsets = args[:5]
    params = params_of(call)
    work = Path(tmp) / f"nll-{name}"
    (work / "loc").mkdir(parents=True)
    (work / "time").symlink_to(gridwork / "time", target_is_directory=True)
    nll.io.write_obs(station, phase, time, error, offsets, work / "seis.obs",
                     public_id=[str(i + 1) for i in range(len(offsets) - 1)])
    (work / "nll.in").write_text(control(params, STATIONS, SEARCH, seed=seed))
    run(work, "NLLoc", "nll.in")
    out = {}
    for path in (work / "loc").glob("seis.*.grid0.loc.hyp"):
        if ".sum." in path.name:
            continue
        (h,) = nll.io.read_hyp(path)
        k = int(h["text"]["PUBLIC_ID"]) - 1
        scat = path.with_suffix(".scat")
        h["scatter"] = nll.io.read_scatter(scat)[1] if scat.exists() else None
        out[k] = h
    shutil.rmtree(work)
    return out


def reordered(call, corrected_order):
    """``call`` with other picks and delays that give the same corrected times: the picks with their
    own delay d (the first of their label and phase, as NLLoc matches them) subtracted and 1 s added,
    and 1 s as every delay, so that they sort as the corrected times; or (``corrected_order`` False)
    1 s added to the picks and to every delay, so that they sort as they did."""
    args, kwargs = call
    assert set(args[1]) <= {"P", "S"} and kwargs.get("phase_ids") is None
    keys = list(zip(args[0], args[1]))
    first = dict.fromkeys(keys, 0.0)
    for label, ph, d in reversed(kwargs.get("delays") or []):
        first[(label, ph)] = float(d)
    own = np.array([first[k] for k in keys])
    time = np.asarray(args[2], float) + 1.0 - (own if corrected_order else 0.0)
    delays = [(*k, 1.0 if corrected_order else d + 1.0) for k, d in first.items()]
    return (*args[:2], time, *args[3:]), dict(kwargs, delays=delays)


def corrected_times(call):
    """Each pick's time with its delay subtracted."""
    return np.asarray(reordered(call, True)[0][2]) - 1.0


def seis_arrays(call, grids_, seed=None):
    """seis's locator on a call's arrays, with ``grids_`` (and another seed)."""
    args, kwargs = call
    kw = {k: v for k, v in kwargs.items() if k != "_debug_input_addresses"}
    if seed is not None:
        kw["seed"] = seed
    if grids_ is not grids and kw.get("delays"):
        # Grid2Time ran for the picked stations only; seis refuses delays of stations it has neither
        # a pick nor a grid of (they change nothing)
        kw["delays"] = [d for d in kw["delays"] if d[0] in set(args[0])]
    return nll.locate_arrays(*args[:5], grids_, args[6], **kw)


def located_original(hyps, n_events):
    rows = {}
    for k in range(n_events):
        h = hyps.get(k)
        if h is None or h["status"] != "LOCATED":
            continue
        v = h["values"]
        rows[EVENT_IDS[k]] = dict(latitude=v["GEOGRAPHIC.Lat"], longitude=v["GEOGRAPHIC.Long"], depth=v["GEOGRAPHIC.Depth"],
                                  x=v["HYPOCENTER.x"], y=v["HYPOCENTER.y"], time=h["origin_time"], rms=v["QUALITY.RMS"],
                                  phases=int(v["QUALITY.Nphs"]), depth_uncertainty=float(np.sqrt(v["STATISTICS.ZZ"])))
    return pd.DataFrame(rows).T.infer_objects()


def located_seis(out):
    ok = np.asarray(out["status"]) == 0  # located
    rows = {}
    for k in np.flatnonzero(ok):
        rows[EVENT_IDS[k]] = dict(latitude=out["latitude"][k], longitude=out["longitude"][k],
                                  depth=out["hypocenter"][k, 2], x=out["hypocenter"][k, 0], y=out["hypocenter"][k, 1],
                                  time=out["origin_time"][k], rms=out["rms"][k], phases=int(out["used_phase_count"][k]))
    return pd.DataFrame(rows).T.infer_objects()


THEIRS = "seis on the original's grids"
ORDERED, SHIFTED = ", in the corrected times' order", ", the picks and delays 1 s later"
COMPARISONS = tuple(f"{a}{b}" for b in ("", ORDERED, SHIFTED) for a in ("seis", THEIRS))
reports = {}
with tempfile.TemporaryDirectory() as tmp:
    gridwork = grids_folder(tmp)
    original_grids = [sio.read_grid(h) for h in sorted((gridwork / "time").glob("layer.*.time.hdr"))]
    by_key = {(g["time"].attrs["station"], g["time"].attrs["phase"]): g for g in original_grids}
    hyps, tabs = {}, {}
    for name, call in calls.items():
        hyps[name] = nlloc(tmp, name, call, gridwork)
        n_events = len(call[0][4]) - 1
        tabs[(name, "original")] = located_original(hyps[name], n_events)
        for suffix, variant in (("", call), (ORDERED, reordered(call, True)), (SHIFTED, reordered(call, False))):
            tabs[(name, f"seis{suffix}")] = located_seis(seis_arrays(variant, grids))
            tabs[(name, f"{THEIRS}{suffix}")] = located_seis(seis_arrays(variant, original_grids))
    # the pdf samples with other seeds: each program's own random draws
    pdf_runs = {("seis", None): arrays}
    for seed in SEEDS:
        pdf_runs[("seis", seed)] = seis_arrays(calls["arrays"], grids, seed)
        pdf_runs[("original", seed)] = nlloc(tmp, f"arrays-seed-{seed}", calls["arrays"], gridwork, seed)
    pdf_runs[("original", None)] = hyps["arrays"]
    pdf_runs[("seis on the original's grids", None)] = seis_arrays(calls["arrays"], original_grids)
    # each pick's travel time from both programs' grids at the original's hypocentres (terms run)
    args = calls["terms"][0]
    pick_times = []
    for k, h in hyps["terms"].items():
        if h["status"] != "LOCATED":
            continue
        v = h["values"]
        for j in range(args[4][k], args[4][k + 1]):
            key = (args[0][j], "S" if args[1][j].startswith("S") else "P")
            pick_times.append(dict(event_id=EVENT_IDS[k], station=key[0], phase=key[1],
                                   seis_s=float(G.travel_time(grids[key], v["HYPOCENTER.x"], v["HYPOCENTER.y"], v["HYPOCENTER.z"])),
                                   original_s=float(G.travel_time(by_key[key], v["HYPOCENTER.x"], v["HYPOCENTER.y"],
                                                                   v["HYPOCENTER.z"]))))
    # the grids themselves: the station positions and the times, node by node
    grid_rows = []
    for key, g in by_key.items():
        a = np.asarray(grids[key]["time"].values, float)
        b = np.asarray(g["time"].values, float).reshape(a.shape)
        rel = np.abs(a - b) / (1 + b)
        grid_rows.append(dict(station=key[0], phase=key[1], largest_rel=float(np.nanmax(rel)), mean_rel=float(np.nanmean(rel)),
                              largest_s=float(np.nanmax(np.abs(a - b))),
                              source_difference_m=float(np.abs(np.asarray(grids[key].attrs["source"])
                                                               - np.asarray(g["time"].attrs["source"])).max())))
    control_text = (gridwork / "grid_P.in").read_text().splitlines()

# --- Event by event -----------------------------------------------------------------------------
rows = []
for name in calls:
    o = tabs[(name, "original")]
    for mine in COMPARISONS:
        s = tabs[(name, mine)]
        for eid in o.index.union(s.index):
            if eid not in o.index or eid not in s.index:
                rows.append(dict(call=name, comparison=mine, event_id=eid, located_by="original" if eid in o.index else mine))
                continue
            a, b = s.loc[eid], o.loc[eid]
            rows.append(dict(call=name, comparison=mine, event_id=eid, located_by="both",
                             horizontal_m=float(np.hypot(a.x - b.x, a.y - b.y)), depth_m=float(a.depth - b.depth),
                             time_s=float(a.time - b.time), rms_s=float(a.rms - b.rms),
                             phases_seis=int(a.phases), phases_original=int(b.phases)))
per_event = pd.DataFrame(rows)
per_event.to_csv(OUT / "oracle_nonlinloc.csv", index=False)
pt = pd.DataFrame(pick_times)
gr = pd.DataFrame(grid_rows)


# --- The page's numbers from each program ------------------------------------------------------
SURF = 1990.0
MINE_BSL = -(SURF - 480.0)
uu = tables.origins[tables.origins.preferred].set_index("event_id")
uu = uu[uu.time >= DETAIL_START]
H = hyp["results"]["free_terms"]


def epi_km(a, b):
    j = a[["latitude", "longitude"]].join(b[["latitude", "longitude"]], rsuffix="_b", how="inner")
    x, y = km_xy(j.latitude, j.longitude)
    xb, yb = km_xy(j.latitude_b, j.longitude_b)
    return np.hypot(x - xb, y - yb)


def page_numbers(terms, none):
    out = {f"nll_vs_{k}": dict(n=len(h), epicentre_km_p5_50_90=np.percentile(h, [5, 50, 90]).round(2).tolist())
           for k, h in (("hypo", epi_km(terms, H)), ("uu", epi_km(terms, uu)))}
    out |= dict(terms_events=len(terms), nll_depth_below_surface_median_m=float(np.median(terms.depth + SURF)),
                nll_rms_median=float(terms.rms.median()), none_events=len(none),
                none_depth_m_bsl_median=round(float(none.depth.median()), 0),
                none_rms_s_median=round(float(none.rms.median()), 3))
    j = uu[["latitude", "longitude"]].join(H[["latitude", "longitude"]], rsuffix="_h", how="inner").join(
        terms[["latitude", "longitude"]].add_suffix("_n"), how="left")
    la = j[(j.latitude.between(41.53, 41.60)) & (j.longitude.between(-109.93, -109.83))]
    out["little_america_nll_centroid"] = [round(float(np.nanmedian(la.latitude_n)), 4),
                                          round(float(np.nanmedian(la.longitude_n)), 4)]
    return out


def pdf_numbers(samples):
    """The page's pdf statistics (scripts/09_location_figures.py) from (event index, depths) pairs."""
    q = []
    for _, z in samples:
        q.append((*np.percentile(z, [16, 50, 84]), np.mean((z > MINE_BSL - 500) & (z < MINE_BSL + 500))))
    q = pd.DataFrame(q, columns=["z16", "z50", "z84", "p_mine_pm500"])
    return dict(events=len(q), width68_m_median=float((q.z84 - q.z16).median()),
                median_depth_below_surface_m=float((q.z50 + SURF).median()),
                prob_within_500m_of_mine_level_median=float(q.p_mine_pm500.median()),
                events_z84_above_sea_level=int((q.z84 < 0).sum()))


def samples_seis(out):
    ev = np.asarray(out["scatter_event"])
    return [(k, out["scatter"][ev == k, 2]) for k in np.unique(ev)]


def samples_original(hyps_):
    return [(k, h["scatter"][:, 2]) for k, h in sorted(hyps_.items()) if h["scatter"] is not None and len(h["scatter"])]


summary = {prog: page_numbers(tabs[("terms", prog)], tabs[("none", prog)]) for prog in ("seis", "original")}
committed = json.loads((OUT / "location_summary.json").read_text())
checks = json.loads((OUT / "report_checks.json").read_text())
s = summary["seis"]
assert s["nll_vs_hypo"] == committed["nll_vs_hypo"] and s["nll_vs_uu"] == committed["nll_vs_uu"]
assert np.isclose(s["nll_depth_below_surface_median_m"], committed["nll_depth_below_surface_median_m"], rtol=0, atol=1e-6)
assert np.isclose(s["nll_rms_median"], committed["nll_rms_median"], rtol=0, atol=1e-12)
assert s["little_america_nll_centroid"] == committed["little_america_nll_centroid"]
assert (s["none_events"], s["none_depth_m_bsl_median"], s["none_rms_s_median"]) == (
    checks["nonlinloc"]["none"]["events"], checks["nonlinloc"]["none"]["depth_m_bsl_median"],
    checks["nonlinloc"]["none"]["rms_s_median"])
pdf = []
for (prog, seed), out in pdf_runs.items():
    samples = samples_original(out) if prog == "original" else samples_seis(out)
    pdf.append(dict(program=prog, seed="study" if seed is None else seed, **pdf_numbers(samples)))
pdf = pd.DataFrame(pdf)
pdf.to_csv(OUT / "oracle_nonlinloc_pdf.csv", index=False)
mine = pdf[(pdf.program == "seis") & (pdf.seed == "study")].iloc[0]
assert np.isclose(mine.width68_m_median, committed["nll_pdf_68pct_depth_width_m_median"], rtol=0, atol=1e-6)
assert np.isclose(mine.prob_within_500m_of_mine_level_median, committed["nll_pdf_prob_within_500m_of_mine_level_median"],
                  rtol=0, atol=1e-12)


# --- Tolerances and verdicts -------------------------------------------------------------------
def stats(g):
    b = g[g.located_by == "both"]
    return dict(events=len(g), located_by_both=len(b), only_original=int((g.located_by == "original").sum()),
                only_seis=int((~g.located_by.isin(["both", "original"])).sum()),
                largest_horizontal_m=float(b.horizontal_m.abs().max()), largest_depth_m=float(b.depth_m.abs().max()),
                median_horizontal_m=float(b.horizontal_m.abs().median()), median_depth_m=float(b.depth_m.abs().median()),
                largest_time_s=float(b.time_s.abs().max()), largest_rms_s=float(b.rms_s.abs().max()),
                # the hypocentre as the original prints it (x and y to 0.1 m, depth to 1 mm)
                identical_hypocentres=int(((b.horizontal_m.abs() < 0.0708) & (b.depth_m.abs() < 0.00051)).sum()),
                same_phase_counts=int((b.phases_seis == b.phases_original).sum()),
                within_1m=int(((b.horizontal_m.abs() <= 1) & (b.depth_m.abs() <= 1)).sum()))


comparisons = {f"{c}, {m}": stats(g) for (c, m), g in per_event.groupby(["call", "comparison"])}


def criteria(suffix=""):
    """seis's oracle-test tolerances for NonLinLoc (tests/oracle_tests/test_nonlinloc.py at bbe14a0,
    as studies 07 and 09 use them), on the comparisons of ``suffix``."""
    theirs = per_event[per_event.comparison == f"{THEIRS}{suffix}"]
    own = per_event[per_event.comparison == f"seis{suffix}"]
    tb, ob = theirs[theirs.located_by == "both"], own[own.located_by == "both"]
    a, b = f"seis on the original's grids{suffix}", f"seis's own grids{suffix}"
    hyp_t = float(max(tb.horizontal_m.abs().max(), tb.depth_m.abs().max()))
    crit = [
        (f"{a}: the same events located", "the same", int((theirs.located_by != "both").sum()),
         bool((theirs.located_by == "both").all())),
        (f"{a}: hypocentre", "within 1 m", hyp_t, bool(hyp_t <= 1.0)),
        (f"{a}: origin time", "within 1 ms", float(tb.time_s.abs().max()), bool(tb.time_s.abs().max() <= 1e-3)),
        (f"{a}: used phases", "the same", int((tb.phases_seis != tb.phases_original).sum()),
         bool((tb.phases_seis == tb.phases_original).all())),
        (f"{b}: the same events located", "the same", int((own.located_by != "both").sum()),
         bool((own.located_by == "both").all())),
        (f"{b}: epicentre", "within 0.085 m", float(ob.horizontal_m.abs().max()), bool(ob.horizontal_m.abs().max() <= 0.085)),
        (f"{b}: depth", "within 24.2 m", float(ob.depth_m.abs().max()), bool(ob.depth_m.abs().max() <= 24.15)),
        (f"{b}: origin time", "within 5.3 ms", float(ob.time_s.abs().max()), bool(ob.time_s.abs().max() <= 5.325e-3)),
        (f"{b}: RMS", "within 1.8 ms", float(ob.rms_s.abs().max()), bool(ob.rms_s.abs().max() <= 1.845e-3)),
    ]
    return [dict(criterion=a, tolerance=b, observed=v, met=ok) for a, b, v, ok in crit]


tolerances = criteria()
met = {t["criterion"]: t["met"] for t in tolerances}
# the same with the arrivals in the original's order, and with the arithmetic changed alone
tolerances_corrected_order = criteria(ORDERED)
met_ordered = all(t["met"] for t in tolerances_corrected_order)


def arrival_order():
    """The events whose arrivals the delays reorder, those that differ from the original on either
    grids with their used arrivals in both orders, and how far each change moves seis's solutions."""
    call = calls["terms"]
    (label, phase, time, _, offsets), corrected = call[0][:5], corrected_times(call)
    differ = per_event[(per_event.call == "terms") & per_event.comparison.isin(("seis", THEIRS))
                       & ~((per_event.horizontal_m.abs() <= 1) & (per_event.depth_m.abs() <= (
                           per_event.comparison.map({"seis": 24.15, THEIRS: 1.0}))))].event_id
    moved, events = 0, {}
    for k, eid in enumerate(EVENT_IDS):
        lo, hi = offsets[k], offsets[k + 1]
        by_pick, by_corrected = (lo + np.argsort(np.asarray(t[lo:hi], float), kind="stable") for t in (time, corrected))
        moved += not np.array_equal(by_pick, by_corrected)
        if eid in set(differ):
            events[cid[eid]] = dict(
                by_pick_time=[f"{label[j]} {phase[j]}" for j in by_pick],
                by_corrected_time=[f"{label[j]} {phase[j]}" for j in by_corrected],
                differences_m={c: [float(g.horizontal_m.iloc[0]), float(g.depth_m.iloc[0])] for c, g in
                               per_event[(per_event.call == "terms") & (per_event.event_id == eid)].groupby("comparison")})
    base = {a: tabs[("terms", a)] for a in ("seis", THEIRS)}
    shift = {}
    for a, tab in base.items():
        other = tabs[("terms", f"{a}{SHIFTED}")]
        assert tab.index.equals(other.index)
        shift[a] = float(np.abs(tab[["x", "y", "depth"]].to_numpy(float) - other[["x", "y", "depth"]].to_numpy(float)).max())
    return dict(events_reordered_by_the_delays=moved, events_that_differ=events,
                largest_move_m_with_the_arithmetic_changed_alone=shift)


order = arrival_order()


# the pdf statistics: each program's spread over the five seeds, and whether the two overlap
def spread(prog, col):
    v = pdf[pdf.program == prog][col]
    return [float(v.min()), float(v.max())]


PDF_COLS = ("width68_m_median", "median_depth_below_surface_m", "prob_within_500m_of_mine_level_median")
pdf_spread = {col: {prog: spread(prog, col) for prog in ("seis", "original")} for col in PDF_COLS}
overlap = {col: bool(r["seis"][0] <= r["original"][1] and r["original"][0] <= r["seis"][1]) for col, r in pdf_spread.items()}
report = dict(
    control=control_text, delays=len(params_of(calls["terms"]).get("delays") or []), stations=len(STATIONS),
    comparisons=comparisons, tolerances=tolerances, tolerances_in_the_corrected_order=tolerances_corrected_order,
    tolerances_with_the_arithmetic_changed_alone=criteria(SHIFTED),
    arrival_order=dict(
        **order,
        note="NLLoc sorts the arrivals it locates by time with the delays subtracted (NLLoc1.c), seis at "
             "bbe14a0 by pick time; EDT_OT_WT weights each arrival's origin time by its pairs with the later "
             "arrivals (NLLocLib.c, CalcSolutionQuality_EDT), so the order changes the likelihood"),
    pick_times=dict(picks=len(pt), largest_s=float((pt.seis_s - pt.original_s).abs().max()),
                    median_abs_s=float((pt.seis_s - pt.original_s).abs().median()),
                    mean_s=float((pt.seis_s - pt.original_s).mean())),
    grids=dict(grids=len(gr), largest_rel=float(gr.largest_rel.max()), mean_rel=float(gr.mean_rel.mean()),
               largest_s=float(gr.largest_s.max()), largest_source_difference_m=float(gr.source_difference_m.max())),
    summary=summary, pdf_spread_over_seeds=pdf_spread, pdf_overlap=overlap,
    pdf_on_the_original_grids=pdf[pdf.program == "seis on the original's grids"].iloc[0].drop(["program", "seed"]).to_dict(),
)
report["verdicts"] = {
    # a documented deviation (PORTING.md, "Eikonal solver" and the Podvin-Lecomte differences 1-4:
    # seis's own travel-time solver) where seis's locator on the original's grids meets every tolerance
    # a seis defect where seis meets every tolerance once its arrivals are in the original's order
    "nonlinloc": "agrees within tolerance" if all(met.values()) else "differs: documented deviation"
    if all(v for k, v in met.items() if "original's grids" in k) else "differs: seis defect"
    if met_ordered else "differs: not explained",
    # the samples are random, from different generators (deviation 13)
    "nonlinloc_pdf": "agrees within random variation" if all(overlap.values()) else "differs: not explained",
}
save("oracle_nonlinloc", report)
pd.set_option("display.width", 250)
print(pd.DataFrame(comparisons).T.to_string())
print(pdf.to_string())
print(json.dumps({k: report[k] for k in ("tolerances", "tolerances_in_the_corrected_order", "arrival_order", "pick_times",
                                         "grids", "summary", "pdf_overlap", "verdicts")}, indent=1))

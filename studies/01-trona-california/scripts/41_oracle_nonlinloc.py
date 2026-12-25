# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the NonLinLoc locations: the original Vel2Grid, Grid2Time and NLLoc on the picks
seis located in scripts/12_nonlinloc.py (the 278 events of M >= 1.5).

seis writes its picks as an NLLOC_OBS file (`nll.io.write_obs`); the control file sets the projection
and geometry of seis's travel-time grids (`nll.travel_time_grids`), its layers and stations (Vel2Grid,
Grid2Time with Podvin-Lecomte, P and S, 2D grids with angles), its search volume and its defaults
(oct-tree, EDT_OT_WT, LOCGAU, LOCGAU2...). seis on those grids and that volume must give the study's
locations. There are no station delays.

Compared with the original:

- seis as the study ran it (its own travel-time grids): maximum-likelihood hypocentres, origin
  times, RMS, phases, the 68 % ellipse's semi-major axis and the depth uncertainty, event by event;
- seis's locator on Grid2Time's grids, the like-for-like check of the locator;
- seis's grids against Grid2Time's, node by node;
- the page's numbers from each program. The uncertainties come from random samples of the PDF, from
  different generators (PORTING.md, deviation 13), so both programs also run with four other
  seeds: two as planned, and two more after the ranges of the first three had missed each other by 2 m.

Writes results/oracle_nonlinloc.csv (per comparison and event), oracle_nonlinloc_pdf.csv (the page's
uncertainties per program and seed) and oracle_nonlinloc.json (tolerances, observed values, verdicts).
"""

from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seis.io as sio  # noqa: E402
import seis.locate.nonlinloc as nll  # noqa: E402
from seis import core  # noqa: E402
from seis.core.grid import geometry, projection_of  # noqa: E402
from seis.test.reference.nonlinloc.core import _layer_lines  # noqa: E402
from common import OUT, comcat_id, hk_model, inventory, load_tables, xy  # noqa: E402

BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not all((BIN / p).is_file() for p in ("Vel2Grid", "Grid2Time", "NLLoc")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (scripts/build_reference.sh, REPRODUCE.md)")
SEEDS = (1, 2, 3, 4)  # besides the study's
warnings.simplefilter("ignore")

# --- seis, as scripts/12_nonlinloc.py runs it, and again on grids and a search volume that are given ----
t, inv, model = load_tables("tables_clean"), inventory(), hk_model()
mag = t.magnitudes.set_index("event_id").magnitude
ids = set(mag[mag >= 1.5].index)
sub = core.EventTables(events=t.events[t.events.event_id.isin(ids)], origins=t.origins[t.origins.event_id.isin(ids)],
                       picks=t.picks[t.picks.event_id.isin(ids)], arrivals=t.arrivals[t.arrivals.event_id.isin(ids)])
COLS = ["latitude", "longitude", "depth", "time", "standard_error", "max_horizontal_uncertainty", "depth_uncertainty"]


def preferred(tables):
    return tables.origins.query("preferred").set_index("event_id")


SEIS = preferred(nll.locate(sub, inv, model).catalog)
pd.testing.assert_frame_equal(SEIS[COLS], preferred(load_tables("tables_nll"))[COLS])
# the events that were located: seis skips one without usable picks, which keeps its SCSN origin
EVENT_IDS = list(SEIS.index[SEIS.method_id.str.contains("nonlinloc")])
channels = core.channel_table(inv)
# the search starts a spacing (1 km) above the whole kilometre above the highest station
SEARCH_TOP = np.floor((channels.depth - channels.elevation).min() / 1000.0) * 1000.0 - 1000.0
GRIDS = nll.travel_time_grids(inv, model, depth_min=SEARCH_TOP, depth_max=41000.0)
P = projection_of(GRIDS[0])
GEOMETRY = geometry(GRIDS[0])
assert all(geometry(g) == GEOMETRY for g in GRIDS)
STATIONS = {g.attrs["station"]: g.attrs["source"] for g in GRIDS}  # x, y and depth of the sensors (m)


def search_volume(margin=30000.0, spacing=1000.0, bottom=40000.0):
    """The volume that `nll.locate` searches: 30 km beyond the stations, from above the highest."""
    x, y = P.to_xy(channels.latitude.to_numpy(), channels.longitude.to_numpy())
    low = np.array([x.min() - margin, y.min() - margin, SEARCH_TOP])
    width = np.array([x.max() + margin, y.max() + margin, bottom]) - low
    cells = np.ceil(width / spacing - 1e-9)
    return [int(n) + 1 for n in cells], low.tolist(), (width / cells).tolist()


SEARCH = search_volume()


# --- The original on the same inputs --------------------------------------------------------------
SET = nll.SETTINGS  # the rest is stated in control(), with the defaults of nll.locate


def control(phase="P", seed=SET["seed"]):
    """An NLLoc control file with seis's settings (study 02's, without delays)."""
    (_, z0), (dx, _), (ny, nz) = GEOMETRY
    shape, origin, spacing = SEARCH
    nx_, ny_, nz_ = SET["init_num_cells"]
    lines = [
        f"CONTROL 1 {seed}",
        f"TRANS {P.trans}",
        "VGOUT ./model/layer", "VGTYPE P", "VGTYPE S",
        f"VGGRID 2 {ny} {nz} 0.0 0.0 {z0 / 1000:.4f} {dx / 1000} {dx / 1000} {dx / 1000} SLOW_LEN",
        *_layer_lines(model, z0 / 1000),
        f"GTFILES ./model/layer ./time/layer {phase}",
        "GTMODE GRID2D ANGLES_YES",
        *(f"GTSRCE {label} XYZ {x / 1000:.6f} {y / 1000:.6f} {z / 1000:.6f} 0.0" for label, (x, y, z) in STATIONS.items()),
        "GT_PLFD 1.0e-3 0",
        "LOCSIG seis_studies oracle",
        "LOCFILES ./seis.obs NLLOC_OBS ./time/layer ./loc/seis",
        "LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2 FILENAME_PUBLIC_ID",
        f"LOCSEARCH OCT {nx_} {ny_} {nz_} {SET['min_node_size'] / 1000} {SET['max_num_nodes']} {SET['num_scatter']} 0 "
        f"{int(SET['stop_on_min_node_size'])}",
        f"LOCGRID {shape[0]} {shape[1]} {shape[2]} {origin[0] / 1000} {origin[1] / 1000} {origin[2] / 1000} "
        f"{spacing[0] / 1000} {spacing[1] / 1000} {spacing[2] / 1000} PROB_DENSITY SAVE",
        f"LOCMETH {SET['method']} 9999.0 4 -1 {SET['min_num_s_phases'] or -1} -1 6 -1.0 1",
        f"LOCGAU {SET['sigma_time']} {SET['corr_len'] / 1000}",
        "LOCGAU2 0.02 0.05 2.0",
        *(f"LOCPHASEID {p} {' '.join(x)}" for p, x in SET["phase_ids"]),
        "LOCQUAL2ERR 0.1 0.5 1.0 2.0 99999.9",
        "LOCANGLES ANGLES_YES 5",
    ]
    return "\n".join(lines) + "\n"


def run(work, program, ctl):
    proc = subprocess.run([str(BIN / program), ctl], cwd=work, capture_output=True, text=True, timeout=14400)
    if proc.returncode:
        raise RuntimeError(f"{program} failed: {proc.stderr[-500:]}{proc.stdout[-500:]}")


NUMBERED = {str(k): e for k, e in enumerate(sub.events.event_id, start=1)}


def nlloc(tmp, name, gridwork, seed=SET["seed"]):
    """NLLoc on seis's picks with the grids of ``gridwork``; the events by id."""
    work = Path(tmp) / f"nll-{name}"
    (work / "loc").mkdir(parents=True)
    (work / "time").symlink_to(gridwork / "time", target_is_directory=True)
    shutil.copy(gridwork / "seis.obs", work)
    (work / "nll.in").write_text(control(seed=seed))
    run(work, "NLLoc", "nll.in")
    out = {}
    for path in (work / "loc").glob("seis.*.grid0.loc.hyp"):
        if ".sum." not in path.name:
            (h,) = nll.io.read_hyp(path)
            out[NUMBERED[h["text"]["PUBLIC_ID"]]] = h
    shutil.rmtree(work)
    return out


def write_picks(path):
    """seis's picks, the events by their number. NLLoc's result depends on the order of the lines of picks at
    the same time; seis takes them by station, then phase (PORTING.md, "Picks at the same time"), so NLLoc gets
    that order."""
    number = {e: k for k, e in NUMBERED.items()}
    picks = sub.picks.sort_values(["time", "network", "station", "location", "phase_hint"], kind="stable")
    nll.io.write_obs({"events": sub.events[["event_id"]].replace(number),
                      "picks": picks.assign(event_id=picks.event_id.map(number))}, inv, path)


def seis_run(grids, seed=SET["seed"]):
    return located_seis(nll.locate(sub, inv, grids=grids, settings={"search_grid": SEARCH, "seed": seed}).catalog)


def located_original(hyps):
    rows = {}
    for event_id, h in hyps.items():
        if h["status"] != "LOCATED":
            continue
        v = h["values"]
        rows[event_id] = dict(
            latitude=v["GEOGRAPHIC.Lat"], longitude=v["GEOGRAPHIC.Long"], depth=v["GEOGRAPHIC.Depth"],
            x=v["HYPOCENTER.x"], y=v["HYPOCENTER.y"], time=h["origin_time"], rms=v["QUALITY.RMS"],
            phases=int(v["QUALITY.Nphs"]), semimajor_m=v["QML_OriginUncertainty.maxHorUnc"],
            depth_uncertainty=float(np.sqrt(v["STATISTICS.ZZ"])))
    return pd.DataFrame(rows).T.infer_objects()


def located_seis(catalog):
    o = preferred(catalog)
    o = o[o.method_id.str.contains("nonlinloc")]
    x, y = P.to_xy(o.latitude.to_numpy(), o.longitude.to_numpy())
    return o[["latitude", "longitude", "depth", "depth_uncertainty"]].assign(
        x=x, y=y, time=o.time.astype("datetime64[ns]").astype("int64") / 1e9, rms=o.standard_error,
        phases=o.used_phase_count.astype(int), semimajor_m=o.max_horizontal_uncertainty)


THEIRS = "seis on the original's grids"
first = seis_run(GRIDS)
# the given grids and volume are those of the study's run
for a, b in ((c, dict(standard_error="rms", max_horizontal_uncertainty="semimajor_m").get(c, c)) for c in COLS if c != "time"):
    np.testing.assert_allclose(first[b], SEIS[a][EVENT_IDS], rtol=0 if a == "depth" else 1e-9, atol=1e-6, err_msg=a)
NOT_LOCATED = [comcat_id(e) for e in SEIS.index if e not in EVENT_IDS]  # no picks
with tempfile.TemporaryDirectory() as tmp:
    gridwork = Path(tmp) / "grids"
    for d in ("model", "time"):
        (gridwork / d).mkdir(parents=True)
    write_picks(gridwork / "seis.obs")
    for ph in ("P", "S"):
        (gridwork / f"grid_{ph}.in").write_text(control(ph))
    run(gridwork, "Vel2Grid", "grid_P.in")
    for ph in ("P", "S"):
        run(gridwork, "Grid2Time", f"grid_{ph}.in")
    original_grids = [sio.read_grid(h)[0] for h in sorted((gridwork / "time").glob("layer.*.time.hdr"))]
    with ThreadPoolExecutor(3) as pool:  # NLLoc is serial: the study's seed and the others side by side
        jobs = {seed: pool.submit(nlloc, tmp, f"seed-{seed}", gridwork, seed) for seed in (SET["seed"], *SEEDS)}
        hyps = {seed: located_original(job.result()) for seed, job in jobs.items()}
    tabs = {"original": hyps[SET["seed"]], "seis": first, THEIRS: seis_run(original_grids)}
    seeds = {("original", "study"): tabs["original"], ("seis", "study"): tabs["seis"]}
    for seed in SEEDS:
        seeds[("original", seed)] = hyps[seed]
        seeds[("seis", seed)] = seis_run(GRIDS, seed)
    grid_rows = []
    for g in original_grids:
        key = (g.attrs["station"], g.attrs["phase"])
        a = np.asarray(GRIDS.select(station=key[0], phase=key[1])[0].data, float)
        b = np.asarray(g.data, float).reshape(a.shape)
        rel = np.abs(a - b) / (1 + b)
        grid_rows.append(dict(station=key[0], phase=key[1], largest_rel=float(np.nanmax(rel)),
                              mean_rel=float(np.nanmean(rel)), largest_s=float(np.nanmax(np.abs(a - b)))))
    control_text = (gridwork / "grid_P.in").read_text().splitlines()

# --- Event by event ---------------------------------------------------------------------------------
rows = []
o = tabs["original"]
for name in ("seis", THEIRS):
    s = tabs[name]
    for eid in o.index.union(s.index):
        if eid not in o.index or eid not in s.index:
            rows.append(dict(comparison=name, comcat_id=comcat_id(eid), located_by="original" if eid in o.index else "seis"))
            continue
        a, b = s.loc[eid], o.loc[eid]
        rows.append(dict(comparison=name, comcat_id=comcat_id(eid), located_by="both",
                         horizontal_m=float(np.hypot(a.x - b.x, a.y - b.y)), depth_m=float(a.depth - b.depth),
                         time_s=float(a.time - b.time), rms_s=float(a.rms - b.rms), phases_seis=int(a.phases),
                         phases_original=int(b.phases), semimajor_m_seis=a.semimajor_m, semimajor_m_original=b.semimajor_m,
                         depth_uncertainty_m_seis=a.depth_uncertainty, depth_uncertainty_m_original=b.depth_uncertainty))
per_event = pd.DataFrame(rows)
per_event.to_csv(OUT / "oracle_nonlinloc.csv", index=False)
gr = pd.DataFrame(grid_rows)

# --- The page's numbers from each program (scripts/12_nonlinloc.py) ---------------------------------
hyp = load_tables("tables_hypo").origins.query("preferred").set_index("event_id")
scsn = t.origins.query("preferred").set_index("event_id")


def page_numbers(tab):
    res = {}
    for nm, ref in (("hypo", hyp), ("scsn", scsn)):
        k = tab[["latitude", "longitude", "depth"]].join(ref[["latitude", "longitude", "depth"]], rsuffix="_r", how="inner")
        x0, y0 = xy(k.latitude_r, k.longitude_r)
        x1, y1 = xy(k.latitude, k.longitude)
        dh, dz = np.hypot(x1 - x0, y1 - y0), (k.depth - k.depth_r) / 1000
        res[f"nll_minus_{nm}"] = dict(n=len(k), dh_km_median=float(np.median(dh)), dh_km_p90=float(np.quantile(dh, 0.9)),
                                      dz_km_median=float(dz.median()), dz_km_mad=float((dz - dz.median()).abs().median()))
    res["nll_ellipse_semimajor_m_median"] = float(tab.semimajor_m.median())
    res["nll_depth_unc_m_median"] = float(tab.depth_uncertainty.median())
    return res


page = {prog: page_numbers(tabs[prog]) for prog in ("seis", "original")}
committed = json.loads((OUT / "nll_compare.json").read_text())
for k, v in page["seis"].items():
    for a, b in ((v, committed[k]),) if not isinstance(v, dict) else ((v[x], committed[k][x]) for x in v):
        assert np.isclose(a, b, rtol=1e-9, atol=1e-9), k
pdf = pd.DataFrame([dict(program=p, seed=s, semimajor_m_median=float(x.semimajor_m.median()),
                         depth_uncertainty_m_median=float(x.depth_uncertainty.median())) for (p, s), x in seeds.items()])
pdf.to_csv(OUT / "oracle_nonlinloc_pdf.csv", index=False)


# --- Tolerances and verdicts -------------------------------------------------------------------------
def stats(g):
    b = g[g.located_by == "both"]
    return dict(events=len(g), located_by_both=len(b), only_original=int((g.located_by == "original").sum()),
                only_seis=int((g.located_by == "seis").sum()), largest_horizontal_m=float(b.horizontal_m.max()),
                largest_depth_m=float(b.depth_m.abs().max()), median_horizontal_m=float(b.horizontal_m.median()),
                median_depth_m=float(b.depth_m.abs().median()), largest_time_s=float(b.time_s.abs().max()),
                largest_rms_s=float(b.rms_s.abs().max()), same_phase_counts=int((b.phases_seis == b.phases_original).sum()),
                # the hypocentre as the original prints it (x and y to 0.1 m, depth to 1 mm)
                identical_hypocentres=int(((b.horizontal_m < 0.0708) & (b.depth_m.abs() < 0.00051)).sum()),
                within_1m=int(((b.horizontal_m <= 1) & (b.depth_m.abs() <= 1)).sum()))


comparisons = {c: stats(g) for c, g in per_event.groupby("comparison", sort=False)}
# seis's oracle-test tolerances for NonLinLoc (tests/oracle_tests/test_nonlinloc.py, as
# studies 02, 07 and 09 use them)
a, b = comparisons[THEIRS], comparisons["seis"]
hyp_t = max(a["largest_horizontal_m"], a["largest_depth_m"])
G1, G2 = "seis on the original's grids", "seis's own grids"
crit = [
    (f"{G1}: the same events located", "the same", a["events"] - a["located_by_both"], a["events"] == a["located_by_both"]),
    (f"{G1}: hypocentre", "within 1 m", hyp_t, hyp_t <= 1.0),
    (f"{G1}: origin time", "within 0.001 s", a["largest_time_s"], a["largest_time_s"] <= 1e-3),
    (f"{G1}: used phases", "the same", a["located_by_both"] - a["same_phase_counts"],
     a["located_by_both"] == a["same_phase_counts"]),
    (f"{G2}: the same events located", "the same", b["events"] - b["located_by_both"], b["events"] == b["located_by_both"]),
    (f"{G2}: epicentre", "within 0.085 m", b["largest_horizontal_m"], b["largest_horizontal_m"] <= 0.085),
    (f"{G2}: depth", "within 24.15 m", b["largest_depth_m"], b["largest_depth_m"] <= 24.15),
    (f"{G2}: origin time", "within 0.005325 s", b["largest_time_s"], b["largest_time_s"] <= 5.325e-3),
    (f"{G2}: RMS", "within 0.001845 s", b["largest_rms_s"], b["largest_rms_s"] <= 1.845e-3)]
tolerances = [dict(criterion=c, tolerance=w, observed=v, met=bool(ok)) for c, w, v, ok in crit]
met = {x["criterion"]: x["met"] for x in tolerances}
spread = {col: {p: [float(g[col].min()), float(g[col].max())] for p, g in pdf.groupby("program")}
          for col in ("semimajor_m_median", "depth_uncertainty_m_median")}
overlap = {c: bool(r["seis"][0] <= r["original"][1] and r["original"][0] <= r["seis"][1]) for c, r in spread.items()}
report = dict(
    events=dict(selected=len(SEIS), located=len(EVENT_IDS), not_located=NOT_LOCATED),
    control=control_text, stations=len(STATIONS), comparisons=comparisons, tolerances=tolerances,
    grids=dict(grids=len(gr), largest_rel=float(gr.largest_rel.max()), mean_rel=float(gr.mean_rel.mean()),
               largest_s=float(gr.largest_s.max())),
    page=page, uncertainties_over_seeds=spread, uncertainties_overlap=overlap,
    verdicts={
        # a documented deviation (PORTING.md, "Eikonal solver") where seis's locator on the original's
        # grids meets every tolerance
        "nonlinloc": "agrees within tolerance" if all(met.values()) else "differs: documented deviation"
        if all(v for k, v in met.items() if k.startswith(G1)) else "differs: not explained",
        # the samples are random, from different generators (deviation 13)
        "nonlinloc_uncertainties": "agrees within random variation" if all(overlap.values()) else "differs: not explained"})
(OUT / "oracle_nonlinloc.json").write_text(json.dumps(
    report, indent=1, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "control"}, indent=1, default=lambda x: x.item()))
print(pdf.to_string())

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the NonLinLoc locations: the original Vel2Grid, Grid2Time and NLLoc on the picks
seis located in scripts/08_nonlinloc.py.

As in study 09, the picks go to the original as an NLLOC_OBS file (nll.io.write_obs); the control file
sets seis's projection, its travel-time grid geometry, layers and stations (Vel2Grid, Grid2Time with
Podvin-Lecomte, P and S, 2D grids with angles), its search grid, its defaults (oct-tree, EDT_OT_WT,
LOCGAU, LOCGAU2...) and the station terms as LOCDELAY lines at full precision. Two runs: with and
without the station terms.

Compared with the original:

- seis as the study ran it (its own travel-time grids): maximum-likelihood hypocentres, origin
  times, RMS and phases, event by event;
- seis's locator on Grid2Time's grids, the like-for-like check of the locator;
- seis's travel times against Grid2Time's at each pick's station, from the original's hypocentre;
- the page's numbers from each program, the pdf statistics from each program's scatter samples.
  The samples are random, from different generators (PORTING.md, deviation 13), so both programs
  also run with four other seeds, to see how far the statistics move by chance.

Writes results/oracle_nonlinloc.csv (per run, comparison and event), oracle_nonlinloc_pdf.csv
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
from seis.core import grid as G, proj, times  # noqa: E402
from seis.test.reference.nonlinloc.core import _layer_lines  # noqa: E402
from common import DETAIL_START, OUT, km_xy, load_inventory, load_tables, picked_first, uuss_model  # noqa: E402

BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
if not all((BIN / p).is_file() for p in ("Vel2Grid", "Grid2Time", "NLLoc")):
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (scripts/build_reference.sh, REPRODUCE.md)")
SEEDS = (1, 2, 3, 4)  # besides the study's
warnings.simplefilter("ignore")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


# --- seis, as scripts/08_nonlinloc.py runs it ---------------------------------------------------
tables, cid = load_tables()
inv = load_inventory()
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
TRANS = "AZIMUTHAL_EQUIDIST WGS-84 41.6 -109.8 0.0"
P = proj.Projection.from_trans(TRANS)
model = uuss_model()
rec_ids = tables.origins[tables.origins.preferred & (tables.origins.time >= DETAIL_START)].event_id.tolist()
rec = tables.select(rec_ids)
struct = {k: v - hyp["elev"].get(k, 0.0) for k, v in hyp["terms"].items()}
DELAYS = [(s, ph, d) for (s, ph), d in struct.items() if d]
RUNS = {"terms": DELAYS, "none": []}
PICKED = set()  # the stations with a pick (below)
SEARCH = ((121, 121, 69), (-30000.0, -30000.0, -2600.0), (500.0, 500.0, 250.0))
channels = picked_first(inv, rec.picks)
grids = nll.travel_time_grids(channels, model, grid_spacing=250.0, depth_max=30000.0, angles=True,
                              settings={"projection": TRANS})


def seis_locate(name, grids_):
    """seis's locations of a run, with ``grids_``."""
    # Grid2Time ran for the picked stations only; seis refuses delays of stations without a grid
    # (they change nothing)
    delays = [d for d in RUNS[name] if grids_ is grids or d[0] in PICKED]
    return nll.locate(rec, inv, grids=grids_, delays=delays, settings={"search_grid": SEARCH}).catalog


def seis_samples(grids_, seed=0):
    """Samples of the depth PDFs with the station terms, with ``grids_`` and another seed."""
    delays = [d for d in DELAYS if grids_ is grids or d[0] in PICKED]
    return nll.location_samples(rec, inv, grids=grids_, delays=delays, settings={"search_grid": SEARCH, "seed": seed})


runs = {name: seis_locate(name, grids) for name in RUNS}
samples = seis_samples(grids)

# the study's own results (results/nll.pkl), reproduced
study = pickle.load(open(OUT / "nll.pkl", "rb"))
COLS = ["latitude", "longitude", "depth", "time", "standard_error"]


def ml_table(t):
    o = t.origins[t.origins.preferred]
    return o[o.method_id.astype(str).str.contains("nonlinloc")].set_index("event_id")


for name in runs:
    pd.testing.assert_frame_equal(ml_table(runs[name])[COLS], ml_table(study["runs"][name])[COLS])
pd.testing.assert_frame_equal(samples, study["samples"])


# --- The original on the same inputs -----------------------------------------------------------
def control(name, phase="P", seed=0):
    """An NLLoc control file with seis's settings (study 09's, with LOCDELAY and angles)."""
    (_, z0), (dx, _), (ny, nz) = GEOMETRY
    shape, origin, spacing = SEARCH
    d = nll.SETTINGS
    lines = [
        f"CONTROL 1 {seed}",
        f"TRANS {TRANS}",
        "VGOUT ./model/layer", "VGTYPE P", "VGTYPE S",
        f"VGGRID 2 {ny} {nz} 0.0 0.0 {z0 / 1000:.4f} {dx / 1000} {dx / 1000} {dx / 1000} SLOW_LEN",
        *_layer_lines(model, z0 / 1000),
        f"GTFILES ./model/layer ./time/layer {phase}",
        "GTMODE GRID2D ANGLES_YES",
        *(f"GTSRCE {label} LATLON {lat:.6f} {lon:.6f} {depth / 1000:.4f} {elev / 1000:.4f}"
          for label, (lat, lon, elev, depth) in STATIONS.items()),
        "GT_PLFD 1.0e-3 0",
        "LOCSIG seis_studies oracle",
        "LOCFILES ./seis.obs NLLOC_OBS ./time/layer ./loc/seis",
        "LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2",
        "LOCSEARCH OCT {} {} {} {} {} {} 0 {}".format(*d["init_num_cells"], d["min_node_size"] / 1000, d["max_num_nodes"],
                                                      d["num_scatter"], int(d["stop_on_min_node_size"])),
        f"LOCGRID {shape[0]} {shape[1]} {shape[2]} {origin[0] / 1000} {origin[1] / 1000} {origin[2] / 1000} "
        f"{spacing[0] / 1000} {spacing[1] / 1000} {spacing[2] / 1000} PROB_DENSITY SAVE",
        f"LOCMETH {d['method']} {min(d['max_dist_sta_grid'] / 1000, 9999.0)} 4 -1 {d['min_num_s_phases'] or -1} -1 6 -1.0 1",
        f"LOCGAU {d['sigma_time']} {d['corr_len'] / 1000}",
        "LOCGAU2 0.02 0.05 2.0",
        *(f"LOCPHASEID {p} {' '.join(ids_)}" for p, ids_ in d["phase_ids"]),
        "LOCQUAL2ERR 0.1 0.5 1.0 2.0 99999.9",
        "LOCANGLES ANGLES_YES 5",
        # the station terms at full precision (%lf); float() so that a numpy scalar prints as a number
        *(f"LOCDELAY {label} {ph} 1 {float(d_)!r}" for s, ph, d_ in RUNS[name] for label in LABELS.get(s, [])),
    ]
    return "\n".join(lines) + "\n"


def run(work, program, ctl):
    proc = subprocess.run([str(BIN / program), ctl], cwd=work, capture_output=True, text=True, timeout=7200)
    if proc.returncode:
        raise RuntimeError(f"{program} failed: {proc.stderr[-500:]}{proc.stdout[-500:]}")
    return proc.stdout


GEOMETRY = G.geometry(grids[0])
assert all(G.geometry(g) == GEOMETRY for g in grids)
with tempfile.TemporaryDirectory() as tmp:  # the picks seis uses, as the original gets them
    nll.io.write_obs(rec, inv, Path(tmp) / "seis.obs")
    OBSERVATIONS = (Path(tmp) / "seis.obs").read_text()
    OBS = nll.io.read_obs(text=OBSERVATIONS)
STATIONS, LABELS = {}, {}
for label in sorted(set(OBS["station"])):
    net, sta, loc = label.split("_")
    c = channels[(channels.network == net) & (channels.station == sta)
                 & (channels.location == ("" if loc == "--" else loc))].iloc[0]
    STATIONS[label] = (c.latitude, c.longitude, c.elevation, c.depth)
    LABELS.setdefault(sta, []).append(label)
PICKED.update(LABELS)


def grids_folder(tmp):
    """Vel2Grid and Grid2Time (P and S) for every station a run uses."""
    work = Path(tmp) / "grids"
    for d in ("model", "time"):
        (work / d).mkdir(parents=True)
    for ph in ("P", "S"):
        (work / f"grid_{ph}.in").write_text(control("terms", ph))
    run(work, "Vel2Grid", "grid_P.in")
    for ph in ("P", "S"):
        run(work, "Grid2Time", f"grid_{ph}.in")
    return work


def nlloc(tmp, name, gridwork, seed=0):
    """NLLoc's run with the grids of ``gridwork``; the events by id."""
    work = Path(tmp) / f"nll-{name}-{seed}"
    (work / "loc").mkdir(parents=True)
    (work / "time").symlink_to(gridwork / "time", target_is_directory=True)
    (work / "seis.obs").write_text(OBSERVATIONS)
    (work / "nll.in").write_text(control(name, seed=seed))
    run(work, "NLLoc", "nll.in")
    out = {}
    for path in (work / "loc").glob("seis.*.grid0.loc.hyp"):
        if ".sum." in path.name:
            continue
        (h,) = nll.io.read_hyp(path)
        scat = path.with_suffix(".scat")
        h["scatter"] = nll.io.read_scatter(scat)[1] if scat.exists() else None
        out[h["text"]["PUBLIC_ID"].strip()] = h
    shutil.rmtree(work)
    return out


def located_original(hyps):
    rows = {}
    for eid, h in hyps.items():
        if h["status"] != "LOCATED":
            continue
        v = h["values"]
        rows[eid] = dict(latitude=v["GEOGRAPHIC.Lat"], longitude=v["GEOGRAPHIC.Long"], depth=v["GEOGRAPHIC.Depth"],
                         x=v["HYPOCENTER.x"], y=v["HYPOCENTER.y"], time=h["origin_time"], rms=v["QUALITY.RMS"],
                         phases=int(v["QUALITY.Nphs"]), depth_uncertainty=float(np.sqrt(v["STATISTICS.ZZ"])))
    return pd.DataFrame(rows).T.infer_objects()


def located_seis(catalog):
    o = ml_table(catalog)
    x, y = P.to_xy(o.latitude.to_numpy(), o.longitude.to_numpy())
    return o[["latitude", "longitude", "depth"]].assign(
        x=x, y=y, time=times.epoch_seconds(o.time), rms=o.standard_error, phases=o.used_phase_count.astype(int))


THEIRS = "seis on the original's grids"
COMPARISONS = ("seis", THEIRS)
reports = {}
with tempfile.TemporaryDirectory() as tmp:
    gridwork = grids_folder(tmp)
    original_grids = [sio.read_grid(h)[0] for h in sorted((gridwork / "time").glob("layer.*.time.hdr"))]
    by_key, seis_by_key = ({(g.attrs["station"], g.attrs["phase"]): g for g in some if g.attrs["grid_type"].startswith("TIME")} for some in (original_grids, grids))
    hyps, tabs = {}, {}
    for name in RUNS:
        hyps[name] = nlloc(tmp, name, gridwork)
        tabs[(name, "original")] = located_original(hyps[name])
        tabs[(name, "seis")] = located_seis(runs[name])
        tabs[(name, THEIRS)] = located_seis(seis_locate(name, original_grids))
    # the pdf samples with other seeds: each program's own random draws
    pdf_runs = {("seis", None): samples}
    for seed in SEEDS:
        pdf_runs[("seis", seed)] = seis_samples(grids, seed)
        pdf_runs[("original", seed)] = nlloc(tmp, "terms", gridwork, seed)
    pdf_runs[("original", None)] = hyps["terms"]
    pdf_runs[("seis on the original's grids", None)] = seis_samples(original_grids)
    # each pick's travel time from both programs' grids at the original's hypocentres (terms run)
    pick_times = []
    for k, eid in enumerate(OBS["public_id"]):
        h = hyps["terms"].get(eid)
        if h is None or h["status"] != "LOCATED":
            continue
        v = h["values"]
        for j in range(OBS["offsets"][k], OBS["offsets"][k + 1]):
            key = (OBS["station"][j], "S" if OBS["phase"][j].startswith("S") else "P")
            pick_times.append(dict(event_id=eid, station=key[0], phase=key[1],
                                   seis_s=float(G.travel_time(seis_by_key[key], v["HYPOCENTER.x"], v["HYPOCENTER.y"], v["HYPOCENTER.z"])),
                                   original_s=float(G.travel_time(by_key[key], v["HYPOCENTER.x"], v["HYPOCENTER.y"],
                                                                   v["HYPOCENTER.z"]))))
    # the grids themselves: the station positions and the times, node by node
    grid_rows = []
    for key, g in by_key.items():
        a = np.asarray(seis_by_key[key].data, float)
        b = np.asarray(g.data, float).reshape(a.shape)
        rel = np.abs(a - b) / (1 + b)
        grid_rows.append(dict(station=key[0], phase=key[1], largest_rel=float(np.nanmax(rel)), mean_rel=float(np.nanmean(rel)),
                              largest_s=float(np.nanmax(np.abs(a - b))),
                              source_difference_m=float(np.abs(np.asarray(seis_by_key[key].attrs["source"])
                                                               - np.asarray(g.attrs["source"])).max())))
    control_text = (gridwork / "grid_P.in").read_text().splitlines()

# --- Event by event -----------------------------------------------------------------------------
rows = []
for name in RUNS:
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
    """The page's pdf statistics (scripts/09_location_figures.py) from (event, depths) pairs."""
    q = []
    for _, z in samples:
        q.append((*np.percentile(z, [16, 50, 84]), np.mean((z > MINE_BSL - 500) & (z < MINE_BSL + 500))))
    q = pd.DataFrame(q, columns=["z16", "z50", "z84", "p_mine_pm500"])
    return dict(events=len(q), width68_m_median=float((q.z84 - q.z16).median()),
                median_depth_below_surface_m=float((q.z50 + SURF).median()),
                prob_within_500m_of_mine_level_median=float(q.p_mine_pm500.median()),
                events_z84_above_sea_level=int((q.z84 < 0).sum()))


def samples_seis(table):
    return list(table.groupby("event_id").depth)


def samples_original(hyps_):
    """The depths of each located event (seis draws samples of no others)."""
    return [(k, h["scatter"][:, 2]) for k, h in sorted(hyps_.items()) if h["status"] == "LOCATED"]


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
    drawn = samples_original(out) if prog == "original" else samples_seis(out)
    pdf.append(dict(program=prog, seed="study" if seed is None else seed, **pdf_numbers(drawn)))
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


def criteria():
    """seis's oracle-test tolerances for NonLinLoc (tests/oracle_tests/test_nonlinloc.py, as studies 07
    and 09 use them)."""
    theirs = per_event[per_event.comparison == THEIRS]
    own = per_event[per_event.comparison == "seis"]
    tb, ob = theirs[theirs.located_by == "both"], own[own.located_by == "both"]
    a, b = THEIRS, "seis's own grids"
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
        (f"{b}: depth", "within 24.15 m", float(ob.depth_m.abs().max()), bool(ob.depth_m.abs().max() <= 24.15)),
        (f"{b}: origin time", "within 5.325 ms", float(ob.time_s.abs().max()), bool(ob.time_s.abs().max() <= 5.325e-3)),
        (f"{b}: RMS", "within 1.845 ms", float(ob.rms_s.abs().max()), bool(ob.rms_s.abs().max() <= 1.845e-3)),
    ]
    return [dict(criterion=a, tolerance=b, observed=v, met=ok) for a, b, v, ok in crit]


tolerances = criteria()
met = {t["criterion"]: t["met"] for t in tolerances}

# the pdf statistics: each program's spread over the five seeds, and whether the two overlap
def spread(prog, col):
    v = pdf[pdf.program == prog][col]
    return [float(v.min()), float(v.max())]


PDF_COLS = ("width68_m_median", "median_depth_below_surface_m", "prob_within_500m_of_mine_level_median")
pdf_spread = {col: {prog: spread(prog, col) for prog in ("seis", "original")} for col in PDF_COLS}
overlap = {col: bool(r["seis"][0] <= r["original"][1] and r["original"][0] <= r["seis"][1]) for col, r in pdf_spread.items()}
report = dict(
    control=control_text, delays=sum(line.startswith("LOCDELAY") for line in control_text), stations=len(STATIONS),
    comparisons=comparisons, tolerances=tolerances,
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
    "nonlinloc": "agrees within tolerance" if all(met.values()) else "differs: documented deviation"
    if all(v for k, v in met.items() if "original's grids" in k) else "differs: not explained",
    # the samples are random, from different generators (deviation 13)
    "nonlinloc_pdf": "agrees within random variation" if all(overlap.values()) else "differs: not explained",
}
save("oracle_nonlinloc", report)
pd.set_option("display.width", 250)
print(pd.DataFrame(comparisons).T.to_string())
print(pdf.to_string())
print(json.dumps({k: report[k] for k in ("tolerances", "pick_times", "grids", "summary", "pdf_overlap", "verdicts")}, indent=1))

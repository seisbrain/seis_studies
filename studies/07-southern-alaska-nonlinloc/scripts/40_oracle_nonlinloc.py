# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle: the original NonLinLoc programs on the sample, compared with seis stage by stage.

Vel2Grid, Grid2Time and NLLoc (SEIS_BIN_DIR: seis's scripts/build_reference.sh, NonLinLoc
vendored unmodified) run on the sample's own files, unchanged: run/nlloc_sample.in, the
observations and the station file it names. Then

- the original's files against the sample's bundled ones (model grids, hyp and hdr files);
- seis as scripts/01_peaks.py runs it (it must reproduce results/peaks.csv), against the
  original's locations, block by block: the study's table;
- seis's travel times (its own Podvin-Lecomte solver) against Grid2Time's, node by node;
- seis's locator on Grid2Time's grids, against the original's locations, phases and residuals;
- both programs with other seeds, to see whether the maximum-likelihood points are random.

Writes results/oracle_nonlinloc.json and results/oracle_peaks.csv.
"""

from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.geodetics import gps2dist_azimuth
import seis.io as sio
import seis.locate.nonlinloc as nll
from seis.core import velocity

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY / "data" / "nonlinloc"
OUT = STUDY / "results"
BIN = Path(os.environ.get("SEIS_BIN_DIR", ""))
PROGRAMS = ("Vel2Grid", "Grid2Time", "NLLoc")
if not all((BIN / p).is_file() for p in PROGRAMS):
    raise SystemExit("set SEIS_BIN_DIR to the reference programs (seis's scripts/build_reference.sh)")
CONTROL = "run/nlloc_sample.in"
SEEDS = (1, 2, 3)  # other seeds (CONTROL), besides the sample's 54321


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


def run_original(tmp, name, control=None):
    """Vel2Grid, Grid2Time and NLLoc in a copy of the sample's run/ and obs/ folders."""
    work = Path(tmp) / name
    for d in ("run", "obs"):
        shutil.copytree(ROOT / d, work / d, copy_function=shutil.copyfile)  # writable copies
    for d in ("model", "time", "loc"):
        (work / d).mkdir()
    if control is not None:
        (work / CONTROL).write_text(control)
    logs = {}
    for program in PROGRAMS if control is None else ("NLLoc",):
        if program == "NLLoc" and control is not None:  # the grids of the first run
            shutil.rmtree(work / "time")
            shutil.copytree(Path(tmp) / "sample" / "time", work / "time")
        proc = subprocess.run([str(BIN / program), CONTROL], cwd=work, capture_output=True, text=True, timeout=3600)
        if proc.returncode:
            raise RuntimeError(f"{program} failed in {name}: {proc.stderr[-500:]}")
        logs[program] = proc.stdout
    return work, logs


def hyp_events(folder):
    """The event hyp files of a loc folder (or the bundled original_output), in block order."""
    return [nll.io.read_hyp(p)[0] for p in sorted(Path(folder).glob("alaska.2018*.grid0.loc.hyp"))]


def hyp_lines(path):
    """A hyp file's lines without the SIGNATURE line (program version and run time)."""
    return [s for s in Path(path).read_text().splitlines() if not s.startswith("SIGNATURE")]


def seis_inputs():
    """As scripts/01_peaks.py reads them."""
    control = ROOT / CONTROL
    c = nll.io.read_control_inputs(control, root=ROOT)
    files = dict(nll.io.read_control(control, root=ROOT))
    p = nll.io.read_obs_inputs(ROOT / files["LOCFILES"]["obs_files"], qual2err=c["qual2err"], phase_ids=c["phase_ids"])
    layers = c["layers"]
    model = velocity.layered_model(*layers[:, [0, 1, 3]].T)
    rows = []
    for keyword, f in nll.io.read_control(ROOT / "obs/station_coordinates.txt"):
        if keyword == "GTSRCE":
            net, sta, loc = f["label"].split("_")
            lat, lon, d, e = f["coordinates"]
            rows.append((net, sta, loc.replace("--", ""), lat, lon, d * 1000, e * 1000))
    stations = pd.DataFrame(rows, columns="network station location latitude longitude depth elevation".split())
    return c, p, model, stations


def locate(c, p, grids, **change):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return nll.locate_arrays(**p, grids=grids, **(c["locate"] | change))


def compare(events, out, p, label):
    """seis's result `out` against the original's hyp events, block by block."""
    rows = []
    for i, h in enumerate(events):
        v = h["values"]
        lat, lon, depth = v["GEOGRAPHIC.Lat"], v["GEOGRAPHIC.Long"], v["GEOGRAPHIC.Depth"]
        ph = h["phases"]
        used_o = {(s, t) for s, t, w in zip(ph["station"], np.round(ph["time"], 4), ph["weight"]) if w > 0}
        sel = out["arrival_event"] == i
        used_s = {(p["station"][k], round(float(p["time"][k]), 4)) for k in out["arrival_pick"][sel]}
        rows.append(dict(
            comparison=label, block=i + 1, status=nll.STATUS[out["status"][i]],
            horizontal_m=gps2dist_azimuth(lat, lon, out["latitude"][i], out["longitude"][i])[0],
            depth_m=out["hypocenter"][i, 2] - depth, depth_original_km=depth / 1000,
            depth_seis_km=out["hypocenter"][i, 2] / 1000, depth_sd_original_km=np.sqrt(v["STATISTICS.ZZ"]) / 1000,
            origin_time_s=out["origin_time"][i] - h["origin_time"],
            rms_s=out["rms"][i] - v["QUALITY.RMS"], phases_original=int(v["QUALITY.Nphs"]),
            phases_seis=int(out["used_phase_count"][i]), same_phases_used=used_o == used_s))
    return rows


def residuals(events, out, p):
    """Largest |difference| of the used phases' residuals (s), matched by station and time."""
    worst = 0.0
    for i, h in enumerate(events):
        ph = h["phases"]
        ref = {(s, round(float(t), 4)): r for s, t, r, w in zip(ph["station"], ph["time"], ph["residual"], ph["weight"]) if w > 0}
        sel = np.flatnonzero(out["arrival_event"] == i)
        for j in sel:
            k = out["arrival_pick"][j]
            worst = max(worst, abs(out["arrival_residual"][j] - ref[(p["station"][k], round(float(p["time"][k]), 4))]))
    return worst


# seis as the study ran it, before any original runs: the same results, block by block
c, p, model, stations = seis_inputs()
grids = nll.travel_time_grids(stations, model, projection=c["projection"], phases=["P"], grid_spacing=1000,
                              max_distance=400000, top=-5000, max_depth=100000)
seis = locate(c, p, grids)
study = pd.read_csv(OUT / "peaks.csv")
assert [nll.STATUS[x] for x in seis["status"]] == study.status.tolist()
for column, values in (("latitude", seis["latitude"]), ("longitude", seis["longitude"]),
                       ("depth_km", seis["hypocenter"][:, 2] / 1000), ("rms", seis["rms"])):
    assert np.array_equal(values, study[column]), column
# the study wrote origin times as text, to the microsecond
assert all(abs(t - float(UTCDateTime(u))) < 1e-6 for t, u in zip(seis["origin_time"], study.time))

report, rows = {"program": {}}, []
with tempfile.TemporaryDirectory() as tmp:
    work, logs = run_original(tmp, "sample")
    signature = next(s for s in (work / "loc" / "last.hyp").read_text().splitlines() if s.startswith("SIGNATURE"))
    report["program"]["NLLoc"] = signature.split("NLLoc:")[1].split()[0]  # e.g. v7.1.07(25Jun2026)
    original = hyp_events(work / "loc")
    bundled = hyp_events(ROOT / "original_output")
    assert len(original) == len(bundled) == 7

    # 1. The original's files against the bundled ones
    files = {}
    for f in sorted((ROOT / "model").iterdir()):
        files[f"model/{f.name}: byte for byte"] = (work / "model" / f.name).read_bytes() == f.read_bytes()
    hyps = sorted((ROOT / "original_output").glob("alaska.2018*.grid0.loc.hyp"))
    files["hyp files: same lines apart from SIGNATURE"] = sum(hyp_lines(work / "loc" / f.name) == hyp_lines(f) for f in hyps)
    files["hyp files: same lines apart from SIGNATURE, in any order"] = sum(
        sorted(hyp_lines(work / "loc" / f.name)) == sorted(hyp_lines(f)) for f in hyps)
    files["hdr files: byte for byte"] = sum((work / "loc" / f.with_suffix(".hdr").name).read_bytes()
                                            == f.with_suffix(".hdr").read_bytes() for f in hyps)
    files["hyp files"] = len(hyps)
    report["files"] = files

    # 2. seis as the study ran it (checked above), against the original
    rows += compare(original, seis, p, "seis / original here (the oracle)")
    rows += compare(bundled, seis, p, "seis / bundled files (the study)")

    # 3. The travel times: seis's grids against Grid2Time's, at every node of the 2D grids
    tt = []
    for g in grids:
        label, phase = g.attrs["station"], g.attrs["phase"]
        r = sio.read_grid(work / "time" / f"layer.{phase}.{label}.time.hdr")[0]
        a, b = np.asarray(g.data, float), np.asarray(r.data, float).reshape(g.shape)
        ok = np.isfinite(a) & np.isfinite(b)
        rel = np.abs(a - b)[ok] / (1 + b[ok])
        tt.append(dict(station=label, nodes=int(ok.sum()), largest_rel=float(rel.max()), mean_rel=float(rel.mean()),
                       largest_s=float(np.abs(a - b)[ok].max())))
    tt = pd.DataFrame(tt)
    report["travel_times"] = dict(grids=len(tt), same_shape=True, nodes=int(tt.nodes.sum()),
                                  largest_rel=float(tt.largest_rel.max()), mean_rel=float((tt.mean_rel * tt.nodes).sum() / tt.nodes.sum()),
                                  largest_s=float(tt.largest_s.max()), worst_station=tt.station[tt.largest_rel.idxmax()])

    # 4. seis's locator on Grid2Time's grids
    original_grids = [sio.read_grid(h)[0] for h in sorted((work / "time").glob("layer.P.*.time.hdr"))]
    on_original = locate(c, p, original_grids)
    rows += compare(original, on_original, p, "seis on the original's grids / original here")
    report["residuals_on_original_grids_largest_s"] = residuals(original, on_original, p)

    # 5. Other seeds: the original (NLLoc on the same grids) and seis
    text = (ROOT / CONTROL).read_text()
    assert "CONTROL 1 54321" in text
    seeds = {}
    for seed in SEEDS:
        w, _ = run_original(tmp, f"seed{seed}", text.replace("CONTROL 1 54321", f"CONTROL 1 {seed}"))
        ev = hyp_events(w / "loc")
        geo = [[e["values"][k] for k in ("GEOGRAPHIC.Lat", "GEOGRAPHIC.Long", "GEOGRAPHIC.Depth")] + [e["origin_time"]] for e in ev]
        ref = [[e["values"][k] for k in ("GEOGRAPHIC.Lat", "GEOGRAPHIC.Long", "GEOGRAPHIC.Depth")] + [e["origin_time"]] for e in original]
        s = locate(c, p, grids, seed=seed)
        seeds[seed] = dict(original_same_maximum_likelihood=geo == ref,
                           seis_same_maximum_likelihood=bool(np.array_equal(s["hypocenter"], seis["hypocenter"])
                                                             and np.array_equal(s["origin_time"], seis["origin_time"])))
    report["seeds"] = seeds

table = pd.DataFrame(rows)
table.to_csv(OUT / "oracle_peaks.csv", index=False)
summary = {}
for label, g in table.groupby("comparison", sort=False):
    summary[label] = dict(blocks=len(g), located=int((g.status == "located").sum()),
                          largest_horizontal_m=float(g.horizontal_m.abs().max()), largest_depth_m=float(g.depth_m.abs().max()),
                          largest_origin_time_s=float(g.origin_time_s.abs().max()), largest_rms_s=float(g.rms_s.abs().max()),
                          same_phase_counts=int((g.phases_original == g.phases_seis).sum()),
                          same_phases_used=int(g.same_phases_used.sum()))
report["comparisons"] = summary

# Tolerances: seis's oracle tests of NonLinLoc (tests/oracle_tests/test_nonlinloc.py at a7a8943)
o = summary["seis on the original's grids / original here"]
s = summary["seis / original here (the oracle)"]
t = report["travel_times"]
crit = [
    ("seis on the original's grids: hypocentre", "within 1 m", max(o["largest_horizontal_m"], o["largest_depth_m"]),
     max(o["largest_horizontal_m"], o["largest_depth_m"]) <= 1.0),
    ("seis on the original's grids: origin time", "within 1 ms", o["largest_origin_time_s"], o["largest_origin_time_s"] <= 1e-3),
    ("seis on the original's grids: used phases", "the same", o["same_phases_used"], o["same_phases_used"] == 7),
    ("seis on the original's grids: residuals", "within 2 ms", report["residuals_on_original_grids_largest_s"],
     report["residuals_on_original_grids_largest_s"] <= 2e-3),
    ("seis's own grids: epicentre", "within 0.085 m (1.5 x 0.0567 m)", s["largest_horizontal_m"], s["largest_horizontal_m"] <= 0.085),
    ("seis's own grids: depth", "within 24.2 m (1.5 x 16.1 m)", s["largest_depth_m"], s["largest_depth_m"] <= 24.15),
    ("seis's own grids: origin time", "within 5.3 ms (1.5 x 3.55 ms)", s["largest_origin_time_s"], s["largest_origin_time_s"] <= 5.325e-3),
    ("seis's own grids: RMS", "within 1.8 ms (1.5 x 1.23 ms)", s["largest_rms_s"], s["largest_rms_s"] <= 1.845e-3),
    ("travel times: largest |dt| / (1 + t)", "3.5e-3 (1.15 x 3.05e-3)", t["largest_rel"], t["largest_rel"] <= 1.15 * 3.05e-3),
    ("travel times: mean |dt| / (1 + t)", "1.31e-4 (1.15 x 1.14e-4)", t["mean_rel"], t["mean_rel"] <= 1.15 * 1.14e-4),
]
report["tolerances"] = [dict(criterion=a, tolerance=b, observed=v, met=bool(ok)) for a, b, v, ok in crit]
# The verdict (CONTRIBUTING.md, "Oracles"): within seis's tolerances on its own grids, or a
# documented deviation (PORTING.md, deviation 1: seis's own travel-time solver) where seis's
# locator on the original's grids meets every tolerance
met = {t["criterion"]: t["met"] for t in report["tolerances"]}
report["verdicts"] = {"NonLinLoc": "agrees within tolerance" if all(met.values()) else "differs: documented deviation"
                      if all(v for k, v in met.items() if k.startswith("seis on the original's grids"))
                      else "differs: not explained"}
save("oracle_nonlinloc", report)
print(table.to_string())
print(json.dumps({k: v for k, v in report.items() if k != "tolerances"}, indent=1))
print(json.dumps(report["tolerances"], indent=1))

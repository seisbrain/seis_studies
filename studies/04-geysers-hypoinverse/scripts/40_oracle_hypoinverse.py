# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle: the original Hypoinverse 1.41 on the testone files, compared with seis.

hyp2000 (Hypoinverse 1.41, from SEIS_BIN_DIR: seis's scripts/build_reference.sh builds it from
the vendored sources) runs the example as its readme says, `@testone.hyp` then `LOC`, on the
example's own station, phase, delay and model files: the files seis read. seis's solution is
recomputed as scripts/01_datum.py computes it, and once more in seis's legacy mode
(`hypo.legacy.locate`), which restores the original's precision accidents, to isolate
their effect on the differences.
"""

from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile

import pandas as pd
from obspy import UTCDateTime
from obspy.geodetics import gps2dist_azimuth
from seis import core
import seis.io as sio
import seis.locate.hypoinverse as hypo

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
root = STUDY / "data" / "hypoinverse"
BIN = Path(os.environ.get("SEIS_BIN_DIR", "")) / "hyp2000"
if not BIN.is_file():
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (hyp2000): seis's scripts/build_reference.sh")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item()) + "\n")


# --- seis, as scripts/01_datum.py runs it, and in legacy mode ---------------------------------
inputs = hypo.io.read_inputs(root / "allseed.sta", root / "testone.phs", delays=root / "gey4.del")
# A CRH file has its depths below the datum (710 m above sea level), seis's models have them below sea level.
model = sio.read_velocity_model(root / "gey.crh").to_frame()
model["depth_min"] -= 710.0
options = dict(start_from="station", vp_vs_ratio=1.78, trial_depth=5000.0, reading_error=.1,
               full_weight_distance=15000.0,
               settings=dict(itrdis=4, disw1=3.5, disw2=7.0, itrdi1=1, discu1=50000.0, disw11=3.0, disw21=6.0,
                             itrres=4, rmscut=.10, rmsw1=2.0, rmsw2=3.0, wtvals=(1.0, .5, .2, .1)))
located = dict(default=hypo.locate(**inputs, velocity_model=model, **options).catalog,
               legacy=hypo.legacy.locate(**inputs, velocity_model=hypo.io.read_crh(root / "gey.crh"),
                                         **options).catalog)


def solved(catalog):
    """The origin, and the arrivals with the codes and times of their picks."""
    picks = catalog.picks.rename(columns={"resource_id": "pick_id"})
    picks = picks[["pick_id", "network", "station", "location", "channel", "time"]]
    arrivals = catalog.arrivals.merge(picks, on="pick_id")
    arrivals["id"] = (arrivals.network + "." + arrivals.station + "." + arrivals.location.replace("", "--")
                      + "." + arrivals.channel)
    arrivals["phase"] = arrivals.phase.str.lower()
    arrivals["time"] = core.times.epoch_seconds(arrivals.time).round(2)
    origin = hypo.origin_table(catalog).query("preferred").iloc[0]
    return dict(latitude=origin.latitude, longitude=origin.longitude, time=UTCDateTime(origin.time),
                depth=origin.depth, model_depth=origin.model_depth, depth_datum=origin.depth_datum,
                rms=origin.standard_error, erh=origin.horizontal_uncertainty, erz=origin.depth_uncertainty,
                n_weighted=int((arrivals.time_weight > .1).sum())), arrivals


runs, arrivals = {}, {}
for mode, catalog in located.items():
    runs[mode], arrivals[mode] = solved(catalog)
study = json.loads((OUT / "solution.json").read_text())
for k in ("latitude", "longitude", "depth", "model_depth", "rms", "erh", "erz", "n_weighted"):
    assert runs["default"][k] == study[k], k  # the same seis, the same result

# --- The oracle -------------------------------------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    for f in root.iterdir():
        if f.is_file() and not f.name.startswith("."):
            shutil.copy(f, tmp)
    for f in ("testone.arc", "testone.prt", "testone.sum"):  # the bundled outputs are kept apart
        Path(tmp, f).unlink(missing_ok=True)
    proc = subprocess.run([str(BIN)], input="@testone.hyp\nLOC\nSTO\n", cwd=tmp,
                          capture_output=True, text=True, timeout=300)
    if proc.returncode:
        raise RuntimeError(f"hyp2000 failed: {proc.stderr[-500:]}")
    produced = {f: Path(tmp, f).read_text() for f in ("testone.arc", "testone.prt", "testone.sum")}
for f, text in produced.items():
    (OUT / f"oracle_{f.replace('.', '_')}.txt").write_text(text)  # kept with the run (not committed)


def same_except_run_date(a, b):
    a, b = a.splitlines(), b.splitlines()
    return len(a) == len(b) and all(x == y or (" RUN ON " in x and " RUN ON " in y) for x, y in zip(a, b))


bundled = dict(
    archive=produced["testone.arc"] == (root / "testone.arc").read_text(),
    summary=produced["testone.sum"] == (root / "testone.sum2").read_text(),
    print_listing=same_except_run_date(produced["testone.prt"], (root / "testone.prt").read_text()))
arc_path = OUT / "oracle_testone_arc.txt"
arc = hypo.io.read_archive(arc_path)
printed = produced["testone.prt"].split("GEOID-DEP\n")[1].splitlines()[0].split()


# The oracle's cards are sorted by distance: join on codes, phase and time, as 01_datum.py does.
ids = [".".join(map(str, c)) for c in zip(*(arc[f"phase_{k}"] for k in ("network", "station", "location", "channel")))]
df = pd.concat(pd.DataFrame(dict(id=ids, phase=p, time=arc[f"{p}_time"].round(2), distance=arc["phase_distance"],
                                 oracle_residual=arc[f"{p}_residual"], oracle_weight=arc[f"{p}_weight"]))[arc[f"has_{p}"]]
               for p in "ps")
for m, a in arrivals.items():
    a = a.rename(columns={"time_residual": f"{m}_residual", "time_weight": f"{m}_weight"})
    df = df.merge(a[["id", "phase", "time", f"{m}_residual", f"{m}_weight"]], on=["id", "phase", "time"])
    df[f"{m}_difference"] = df[f"{m}_residual"] - df.oracle_residual
assert len(df) == len(arrivals["default"]) == len(arrivals["legacy"])
df.drop(columns="time").to_csv(OUT / "oracle_residuals.csv", index=False)

# --- The solution against the oracle's printed values ----------------------------------------
t_oracle = UTCDateTime(arc["header_minute"][0] + arc["header_seconds"][0])
solution = dict(
    oracle=dict(latitude=arc["header_latitude"][0], longitude=arc["header_longitude"][0],
                time=str(t_oracle), model_depth_km=arc["header_depth"][0] / 1000,
                depth_km=arc["header_geoid_depth"][0] / 1000, datum_m=float(arc["header_datum"][0]),
                rms=arc["header_rms"][0], erh_km=arc["header_erh"][0] / 1000, erz_km=arc["header_erz"][0] / 1000,
                n_weighted=int(arc["header_n_weighted"][0]), printed=printed),
    bundled_outputs_reproduced=bundled)
precision = dict(epicentre_km=0.5 * 0.01 / 60 * 111.19, time_s=0.005, depth_km=0.005, rms_s=0.005,
                 errors_km=0.005, residual_s=0.005, weight=0.005)
solution["half_printed_unit"] = precision
for m, r in runs.items():
    weighted = df[f"{m}_weight"] > 0
    compared = (df[f"{m}_weight"] >= .1) | (df.oracle_weight >= .1)
    solution[m] = dict(
        epicentre_km=gps2dist_azimuth(r["latitude"], r["longitude"], arc["header_latitude"][0],
                                      arc["header_longitude"][0])[0] / 1000,
        time_s=abs(r["time"] - t_oracle),
        time_signed_s=r["time"] - t_oracle,  # seis's origin time minus the oracle's
        model_depth_km=abs(r["model_depth"] / 1000 - solution["oracle"]["model_depth_km"]),
        depth_km=abs(r["depth"] / 1000 - solution["oracle"]["depth_km"]),
        datum_m=r["depth_datum"] - solution["oracle"]["datum_m"],
        rms_s=abs(r["rms"] - arc["header_rms"][0]),
        erh_km=abs(r["erh"] / 1000 - solution["oracle"]["erh_km"]),
        erz_km=abs(r["erz"] / 1000 - solution["oracle"]["erz_km"]),
        n_weighted=r["n_weighted"],
        readings_weighted=int(weighted.sum()), readings_weighted_oracle=int((df.oracle_weight > 0).sum()),
        largest_residual_difference_s=df.loc[weighted, f"{m}_difference"].abs().max(),
        residuals_within_print=int((df.loc[weighted, f"{m}_difference"].abs() <= 0.005 + 1e-9).sum()),
        largest_weight_difference=(df[f"{m}_weight"] - df.oracle_weight).abs().max(),
        weights_within_print=int(((df[f"{m}_weight"] - df.oracle_weight).abs() <= 0.005 + 1e-9).sum()),
        readings=len(df),
        # the readings seis's differential tests compare: all but those both programs weight below 0.1
        compared=int(compared.sum()),
        compared_largest_residual_difference_s=df.loc[compared, f"{m}_difference"].abs().max(),
        compared_largest_weight_difference=(df[f"{m}_weight"] - df.oracle_weight)[compared].abs().max(),
        unweighted_largest_residual_difference_s=df.loc[~weighted, f"{m}_difference"].abs().max())
    o = solution["oracle"]
    solution[m]["relative"] = {k: solution[m][k] / o[v] for k, v in (
        ("model_depth_km", "model_depth_km"), ("depth_km", "depth_km"), ("rms_s", "rms"), ("erh_km", "erh_km"),
        ("erz_km", "erz_km"))}  # differences relative to the oracle's printed values
    # A residual crosses zero, so relative to itself it means nothing: relative to the observed
    # travel time (the pick time minus the oracle's origin time) instead. A weight relative to the
    # oracle's, where the oracle's is at least 0.1 (smaller ones print with one or no digit).
    travel = df.time - t_oracle.timestamp
    heavy = df.oracle_weight >= .1
    solution[m]["relative"].update(
        residual_of_travel_time=(df.loc[weighted, f"{m}_difference"].abs() / travel[weighted]).max(),
        weight=((df[f"{m}_weight"] - df.oracle_weight).abs()[heavy] / df.oracle_weight[heavy]).max())
    # seis's differential-test tolerances of the port (PORTING.md, "Differential tests"), this mode's
    legacy = m == "legacy"
    x = solution[m]
    limits = dict(
        epicentre_km=(0.05 if legacy else 0.1, x["epicentre_km"]),
        model_depth_km=(0.1, x["model_depth_km"]),
        depth_km=(0.1 + 0.005 + (0 if legacy else 0.0005), x["depth_km"]),
        datum_m=(0 if legacy else 0.5, abs(x["datum_m"])),
        time_s=(0.01 if legacy else 0.015, x["time_s"]),
        rms_s=(0.006, x["rms_s"]),
        erh_km=(0.015 + 0.03 * o["erh_km"], x["erh_km"]),
        erz_km=(0.015 + 0.03 * o["erz_km"], x["erz_km"]),
        n_weighted=(1 if legacy else 2, abs(x["n_weighted"] - o["n_weighted"])),
        residual_s=(0.03 if legacy else 0.025, x["compared_largest_residual_difference_s"]),
        weight=(0.02 if legacy else 0.04, x["compared_largest_weight_difference"]))
    x["tolerances"] = {k: dict(tolerance=t, observed=v, met=bool(v <= t + 1e-12)) for k, (t, v) in limits.items()}


def printed_fields(lat, lon, seconds, model_depth_km, depth_km, rms, erh_km, erz_km, n_weighted):
    """A solution as the archive's summary line prints it (minutes of arc, s, km to 0.01)."""
    return dict(latitude=f"{int(lat)} {60 * (abs(lat) % 1):5.2f}",
                longitude=f"{int(-lon)}W{60 * (abs(lon) % 1):5.2f}", seconds=f"{seconds:5.2f}",
                model_depth=f"{model_depth_km:.2f}", depth=f"{depth_km:.2f}", rms=f"{rms:.2f}",
                erh=f"{erh_km:.2f}", erz=f"{erz_km:.2f}", n_weighted=str(n_weighted))


o = solution["oracle"]
mine = printed_fields(o["latitude"], o["longitude"], arc["header_seconds"][0], o["model_depth_km"],
                      o["depth_km"], o["rms"], o["erh_km"], o["erz_km"], o["n_weighted"])
for m, r in runs.items():
    t = r["time"]
    theirs = printed_fields(r["latitude"], r["longitude"], t.second + t.microsecond / 1e6,
                            r["model_depth"] / 1000, r["depth"] / 1000, r["rms"],
                            r["erh"] / 1000, r["erz"] / 1000, r["n_weighted"])
    solution[m]["printed"] = theirs
    solution[m]["printed_like_oracle"] = [k for k in mine if mine[k] == theirs[k]]
    solution[m]["printed_unlike_oracle"] = [k for k in mine if mine[k] != theirs[k]]
solution["oracle"]["printed_fields"] = mine
save("oracle_solution", solution)

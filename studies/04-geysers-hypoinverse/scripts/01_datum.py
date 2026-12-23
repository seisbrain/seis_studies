# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Locate the Geysers event and reconcile the archive and print depths."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
from io import StringIO
from obspy import UTCDateTime
import seis.locate.hypoinverse as hypo

STUDY = Path(__file__).resolve().parents[1]
DATA = STUDY / "data"
OUT = STUDY / "results"
FIG = STUDY / "fig"
checks = []


def check(criterion, limit, observed, passed, reason):
    verdict = "not run" if passed is None else "met" if passed else "missed"
    checks.append(dict(criterion=criterion, limit=limit, observed=observed,
                       verdict=verdict, reason=reason))


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item()) + "\n")


def distance(a, b, c, d):
    return gps2dist_azimuth(a, b, c, d)[0] / 1000


root = DATA / "hypoinverse"
def cards(name):
    return StringIO((root / name).read_text())

args, lines = hypo.io.read_inputs(cards("allseed.sta"), cards("testone.phs"), delays=cards("gey4.del"))
_, model = hypo.io.read_crh(root / "gey.crh")
settings = dict(vp_vs_ratio=1.78, trial_depth=5000, reading_error=.1,
    residual_weighting=(4,.10,2,3), initial_distance_weighting=(1,50000,3,6),
    distance_weighting=(4,15000,3.5,7), code_weights=(1,.5,.2,.1))
out = hypo.locate_arrays(**args, p_model=model, **settings)
arc = hypo.io.read_archive(root/"testone.arc")
phs = hypo.io.read_archive(root/"testone.phs")
summary = (root/"testone.sum2").read_text().split()
printed = (root/"testone.prt").read_text().split("GEOID-DEP\n")[1].splitlines()[0].split()
assert float(summary[6]) == float(printed[6]) == arc["header_depth"][0]/1000
assert float(printed[-1]) == arc["header_geoid_depth"][0]/1000
assert float(summary[12]) == arc["header_rms"][0]

# Output cards are sorted again by distance. Join on codes, phase and UTC.
def arrival(a, i, phase):
    codes = [str(a["phase_"+k][i]) for k in ("network","station","location","channel")]
    return ".".join(codes), phase, float(a[phase+"_time"][i])

reference = {arrival(arc,i,p):arc[p+"_residual"][i] for p in "ps"
             for i in np.flatnonzero(arc["has_"+p])}
rows = []
for j,i in enumerate(lines["pick_line"]):
    key = arrival(phs,i,"ps"[args["pick_phase"][j]])
    rows.append((*key,out["pick_weight"][j],out["pick_residual"][j],reference.get(key)))
df = pd.DataFrame(rows,columns="id phase time weight residual reference".split())
df["difference"] = df.residual-df.reference
df.to_csv(OUT/"residuals.csv",index=False)
row = {k:out[k][0] for k in "status latitude longitude depth model_depth depth_datum datum_stations rms erh erz n_weighted".split()}
t = UTCDateTime(out["origin_time"][0])
assert int(summary[16])==71329580
assert int(summary[0])==20100103 and summary[1]=="0833" and float(summary[2])==arc["header_seconds"][0]
assert np.isclose(float(summary[3])+float(summary[4])/60,arc["header_latitude"][0])
degrees,minutes=map(float,summary[5].split("W"))
assert np.isclose(-degrees-minutes/60,arc["header_longitude"][0])
row.update(reference_weighted=int(summary[9]),event=71329580,time=str(t),reference_time=str(UTCDateTime(arc["header_minute"][0]+arc["header_seconds"][0])),
           reference_model_km=float(printed[6]),reference_geoid_km=float(printed[-1]),
           reference_rms=float(summary[12]), reference_lat=arc["header_latitude"][0],
           reference_lon=arc["header_longitude"][0], matched=df.reference.count(),
           total=len(df), skipped=len(lines["skipped_line"]), max_weighted_error=df.query("weight>0").difference.abs().max(),settings=settings)
save("solution",row)
for label,err,limit in [
    ("Epicentral error (km)",distance(row["latitude"],row["longitude"],row["reference_lat"],row["reference_lon"]),.15),
    ("Absolute origin error (s)",abs(t-UTCDateTime(row["reference_time"])),.05),
    ("Sea-level depth error (km)",abs(row["depth"]/1000-1.74),.20),
    ("Model depth error (km)",abs(row["model_depth"]/1000-2.45),.20),
    ("RMS difference (s)",abs(row["rms"]-.06),.02)]:
    check(label,f"≤{limit}",err,err<=limit,"Compared with archive and print listing")
df.loc[df.weight > 0, ["reference", "residual"]].to_csv(FIG / "residuals.csv", index=False)
save("acceptance", checks)

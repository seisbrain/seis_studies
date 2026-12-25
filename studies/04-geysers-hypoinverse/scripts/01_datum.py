# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Locate the Geysers event and reconcile the archive and print depths."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
from obspy import UTCDateTime
from seis import core
import seis.io as sio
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
inputs = hypo.io.read_inputs(root / "allseed.sta", root / "testone.phs", delays=root / "gey4.del")
# A CRH file has its depths below the datum (m above sea level), seis's models have them below sea level.
DATUM = 710.0
model = sio.read_velocity_model(root / "gey.crh").to_frame()
model["depth_min"] -= DATUM
# The commands POS, ZTR, ERR, DIS, DI1, RMS and WET of testone.hyp
options = dict(start_from="station", vp_vs_ratio=1.78, trial_depth=5000.0, reading_error=.1,
    full_weight_distance=15000.0, settings=dict(itrdis=4, disw1=3.5, disw2=7.0,
    itrdi1=1, discu1=50000.0, disw11=3.0, disw21=6.0, itrres=4, rmscut=.10, rmsw1=2.0, rmsw2=3.0,
    wtvals=(1.0,.5,.2,.1)))
located = hypo.locate(**inputs, velocity_model=model, **options).catalog
out = hypo.origin_table(located).query("preferred").iloc[0]
arc = hypo.io.read_archive(root/"testone.arc")
summary = (root/"testone.sum2").read_text().split()
printed = (root/"testone.prt").read_text().split("GEOID-DEP\n")[1].splitlines()[0].split()
assert float(summary[6]) == float(printed[6]) == arc["header_depth"][0]/1000
assert float(printed[-1]) == arc["header_geoid_depth"][0]/1000
assert arc["header_datum"][0] == DATUM
assert float(summary[12]) == arc["header_rms"][0]

# Output cards are sorted again by distance. Join on codes, phase and UTC.
def cards(a):
    """The readings of an archive, by codes, phase and time."""
    ids = [".".join(map(str, c)) for c in zip(*(a["phase_"+k] for k in ("network","station","location","channel")))]
    return pd.concat(pd.DataFrame(dict(id=ids,phase=p,time=a[p+"_time"],reference=a[p+"_residual"]))[a["has_"+p]]
                     for p in "ps")

picks = located.picks.rename(columns={"resource_id":"pick_id"})[["pick_id","network","station","location","channel","time"]]
df = located.arrivals.merge(picks,on="pick_id")
df["id"] = df.network+"."+df.station+"."+df.location.replace("","--")+"."+df.channel
df["phase"] = df.phase.str.lower()
df["time"] = core.times.epoch_seconds(df.time).round(2)
df = df.rename(columns={"time_weight":"weight","time_residual":"residual"})[["id","phase","time","weight","residual"]]
df = df.merge(cards(arc).round({"time":2}),how="left",on=["id","phase","time"])
df["difference"] = df.residual-df.reference
df.to_csv(OUT/"residuals.csv",index=False)
row = dict(latitude=out.latitude,longitude=out.longitude,depth=out.depth,model_depth=out.model_depth,
           depth_datum=out.depth_datum,rms=out.standard_error,erh=out.horizontal_uncertainty,erz=out.depth_uncertainty,
           n_weighted=int((df.weight>.1).sum()))
t = UTCDateTime(out.time)
assert int(summary[16])==71329580
assert int(summary[0])==20100103 and summary[1]=="0833" and float(summary[2])==arc["header_seconds"][0]
assert np.isclose(float(summary[3])+float(summary[4])/60,arc["header_latitude"][0])
degrees,minutes=map(float,summary[5].split("W"))
assert np.isclose(-degrees-minutes/60,arc["header_longitude"][0])
row.update(reference_weighted=int(summary[9]),event=71329580,time=str(t),reference_time=str(UTCDateTime(arc["header_minute"][0]+arc["header_seconds"][0])),
           reference_model_km=float(printed[6]),reference_geoid_km=float(printed[-1]),
           reference_rms=float(summary[12]), reference_lat=arc["header_latitude"][0],
           reference_lon=arc["header_longitude"][0], matched=df.reference.count(),
           total=len(df), rejected=int((located.picks.evaluation_status=="rejected").sum()), max_weighted_error=df.query("weight>0").difference.abs().max(),settings=options)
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

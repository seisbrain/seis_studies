# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Regenerate Southern Alaska travel times and check maximum-likelihood depths."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
from obspy import UTCDateTime
import seis.locate.nonlinloc as nll
import seis.io as sio
from seis.core import velocity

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


root=DATA/"nonlinloc"
control=root/"run/nlloc_sample.in"
c=nll.io.read_control_inputs(control,root=root)
files=dict(nll.io.read_control(control,root=root))
p=nll.io.read_obs_inputs(root/files["LOCFILES"]["obs_files"],qual2err=c["qual2err"],phase_ids=c["phase_ids"])
layers=c["layers"]
model=velocity.layered_model(*layers[:,[0,1,3]].T)
audit=[]
for phase,col in [("P",1),("S",3)]:
    [g]=sio.read_grid(root/f"model/layer.{phase}.mod.hdr")
    assert g.attrs["grid_type"]=="SLOW_LEN"
    for z in g.get_array("depth"):
        values=1000/g.select(depth=(z,z)).data
        expected=layers[max(0,layers[:,0].searchsorted(z,side="right")-1),col]
        audit.append((phase,z,expected,values.min(),values.max(),abs(values-expected).max()))
pd.DataFrame(audit,columns="phase depth expected min_speed max_speed max_error".split()).to_csv(OUT/"layers.csv",index=False)

rows=[]
for keyword,f in nll.io.read_control(root/"obs/station_coordinates.txt"):
    if keyword=="GTSRCE":
        net,sta,loc=f["label"].split("_")
        lat,lon,d,e=f["coordinates"]
        rows.append((net,sta,loc.replace("--",""),lat,lon,d*1000,e*1000))
stations=pd.DataFrame(rows,columns="network station location latitude longitude depth elevation".split())
grids=nll.travel_time_grids(stations,model,projection=c["projection"],phases=["P"],
    grid_spacing=1000,max_distance=400000,top=-5000,max_depth=100000)
out=nll.locate_arrays(**p,grids=grids,**c["locate"])
save("settings",dict(seed=c["locate"]["seed"],method=c["locate"]["method"],
    octree=c["locate"]["octree"],grid=c["locate"]["search_grid"],vp_vs=c["locate"]["vp_vs_ratio"],
    phases=["P"],max_distance=400000,stations=len(stations),picks=len(p["time"]),dropped=len(out["dropped_pick"]),
    reasons=nll.DROP_REASONS))
pd.DataFrame([(i,p["station"][i],p["phase"][i],nll.DROP_REASONS[r]) for i,r in zip(out["dropped_pick"],out["dropped_reason"])],
             columns=["index","station","phase","reason"]).to_csv(OUT/"dropped.csv",index=False)

def utc(date,hm,sec):
    return UTCDateTime(date+"T"+hm+"00")+float(sec)

rows=[]
for i,path in enumerate(sorted((root/"original_output").glob("alaska.2018*.hyp"))):
    lines=path.read_text().splitlines()
    geo=next(l for l in lines if l.startswith("GEOGRAPHIC")).split()
    q=next(l for l in lines if l.startswith("QUALITY")).split()
    j=next(j for j,l in enumerate(lines) if l.startswith("PHASE "))
    first=min((utc(x[6],x[7],x[8]),x[0]) for x in (l.split() for l in lines[j+1:lines.index("END_PHASE")]))
    lo,hi=p["offsets"][i:i+2]
    k=min(range(lo,hi),key=lambda k:p["time"][k])
    assert abs(first[0]-UTCDateTime(p["time"][k]))<.001 and first[1]==p["station"][k],(first,k,p["station"][k])
    t=utc("".join(geo[2:5]),"".join(geo[5:7]),geo[7])
    lat,lon,z=map(float,geo[9:14:2])
    a,b=out["latitude"][i],out["longitude"][i]
    depth=out["hypocenter"][i,2]/1000
    dt=out["origin_time"][i]-float(t)
    h=distance(a,b,lat,lon)
    status=nll.STATUS[out["status"][i]]
    rms=float(q[q.index("RMS")+1])
    rows.append(dict(block=i+1,file=path.name,first_station=first[1],first_time=str(first[0]),
        status=status,time=str(UTCDateTime(out["origin_time"][i])),latitude=a,longitude=b,depth_km=depth,
        ref_time=str(t),ref_lat=lat,ref_lon=lon,ref_depth_km=z,ref_rms=rms,rms=out["rms"][i],
        rms_difference=out["rms"][i]-rms,time_error=dt,horizontal_km=h,vertical_km=depth-z,
        joint=status=="located" and h<=2 and abs(depth-z)<=3 and abs(dt)<=.5,
        flag=abs(z+5)<=1.1,top_distance_km=abs(depth+5),suspect=depth<0))
df=pd.DataFrame(rows)
df.to_csv(OUT/"peaks.csv",index=False)
for label,limit,value,n in [
    ("Located","7",df.status.eq("located").sum(),7),
    ("Joint agreement","≥6 within 2 km horizontal, 3 km vertical and 0.5 s",df.joint.sum(),6),
    ("Reference boundary flags","5 within 1.1 km",df.flag.sum(),5),
    ("Flagged estimates near top","5 within 3 km", (df.flag & df.top_distance_km.le(3) & df.status.eq("located")).sum(),5)]:
    check(label,limit,value,value>=n,"Matched by block and first observed arrival")
df[["block", "depth_km", "ref_depth_km"]].assign(top=-5, near_top=-2).to_csv(
    FIG / "peaks.csv", index=False
)
save("acceptance", checks)

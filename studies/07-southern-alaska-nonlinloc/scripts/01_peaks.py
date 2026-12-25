# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Regenerate Southern Alaska travel times and check maximum-likelihood depths."""

from pathlib import Path
import json
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
from obspy import UTCDateTime
import seis
import seis.io as sio
import seis.locate.nonlinloc as nll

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
inputs=nll.io.read_inputs(control,root=root)
settings,picks,stations=inputs["settings"],inputs["catalog"].picks,inputs["stations"]
# The control file's LAYER statements: depths in km, velocities in km/s
layers=1000*pd.DataFrame([f for key,f in nll.io.read_control(control,root=root) if key=="LAYER"])[["depth","vp","vs"]]
model=seis.LayeredModel(depth_min=layers.depth,vp=layers.vp,vs=layers.vs)
audit=[]
for phase,col in [("P","vp"),("S","vs")]:
    [g]=sio.read_grid(root/f"model/layer.{phase}.mod.hdr")
    assert g.attrs["grid_type"]=="SLOW_LEN"
    for z in g.get_array("depth"):
        values=1000/g.select(depth=(z,z)).data
        expected=model.at(depth=z)[col]
        audit.append((phase,z,expected,values.min(),values.max(),abs(values-expected).max()))
pd.DataFrame(audit,columns="phase depth expected min_speed max_speed max_error".split()).to_csv(OUT/"layers.csv",index=False)

grids=nll.travel_time_grids(stations,model,phases=["P"],grid_spacing=1000,depth_min=-5000,depth_max=100000,
    settings=dict(projection=settings["projection"]))
# The control's grids end at 400 km: a station whose grid doesn't reach across the search volume is left out.
grids=[g.select(distance=(0,400000)) for g in grids]
located=nll.locate(**inputs,grids=grids).catalog
origins=located.origins.query("preferred").set_index("event_id").reindex(located.events.event_id)

codes=["network","station","location"]
picks=picks.assign(label=picks.station.where(picks.network=="",picks.network+"_"+picks.station+"_"+picks.location.replace("","--")))
dropped=picks[~picks.resource_id.isin(located.arrivals.pick_id)]
known=pd.MultiIndex.from_frame(dropped[codes]).isin(pd.MultiIndex.from_frame(stations[codes]))
pd.DataFrame(dict(block=dropped.event_id,index=dropped.index,station=dropped.label,phase=dropped.phase_hint,
                  reason=["grid_too_small" if k else "no_grid" for k in known])).to_csv(OUT/"dropped.csv",index=False)
save("settings",{k:v for k,v in settings.items() if k!="projection"}|dict(vp_vs=inputs["vp_vs_ratio"],
    phases=["P"],max_distance=400000,stations=len(stations),picks=len(picks),dropped=len(dropped)))

def utc(date,hm,sec):
    return UTCDateTime(date+"T"+hm+"00")+float(sec)

rows=[]
for i,path in enumerate(sorted((root/"original_output").glob("alaska.2018*.hyp"))):
    lines=path.read_text().splitlines()
    geo=next(l for l in lines if l.startswith("GEOGRAPHIC")).split()
    q=next(l for l in lines if l.startswith("QUALITY")).split()
    j=next(j for j,l in enumerate(lines) if l.startswith("PHASE "))
    first=min((utc(x[6],x[7],x[8]),x[0]) for x in (l.split() for l in lines[j+1:lines.index("END_PHASE")]))
    event=located.events.event_id[i]
    k=picks[picks.event_id==event].sort_values("time",kind="stable").iloc[0]
    assert abs(first[0]-UTCDateTime(k.time))<.001 and first[1]==k.label,(first,k)
    t=utc("".join(geo[2:5]),"".join(geo[5:7]),geo[7])
    lat,lon,z=map(float,geo[9:14:2])
    o=origins.loc[event]
    a,b=o.latitude,o.longitude
    depth=o.depth/1000
    dt=o.time.value/1e9-float(t)
    h=distance(a,b,lat,lon)
    status="located" if pd.notna(o.depth) else "not located"
    rms=float(q[q.index("RMS")+1])
    rows.append(dict(block=i+1,file=path.name,first_station=first[1],first_time=str(first[0]),
        status=status,time=str(UTCDateTime(ns=o.time.value)),latitude=a,longitude=b,depth_km=depth,
        ref_time=str(t),ref_lat=lat,ref_lon=lon,ref_depth_km=z,ref_rms=rms,rms=o.standard_error,
        rms_difference=o.standard_error-rms,time_error=dt,horizontal_km=h,vertical_km=depth-z,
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

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Test depth resolution with blind starts, then add S readings."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
import obsplus
import obspy
import seis
from seis import core
import seis.locate.hypoinverse as hypo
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


ds=obsplus.load_dataset("crandall_test")
inv=ds.station_client
cat=ds.event_client.get_events()
cat.events.sort(key=lambda e:e.preferred_origin().time)
channels=core.channel_table(inv)
channels.to_csv(OUT/"stations.csv",index=False)
collapse="smi:local/248839"
audit=[]
refs=[]
selected={}
for e in cat:
    eid=str(e.resource_id)
    o=e.preferred_origin()
    linked=[m for m in e.magnitudes if m.origin_id==o.resource_id and
            m.magnitude_type.lower()=="ml" and m.creation_info.agency_id=="UUSS"]
    assert len(linked)==1
    refs.append(dict(event_id=eid,origin=str(o.resource_id),time=str(o.time),
        latitude=o.latitude,longitude=o.longitude,depth=o.depth/1000,rms=o.quality.standard_error,
        ml=linked[0].mag,magnitude_id=str(linked[0].resource_id)))
    first={}
    for p in sorted(e.picks,key=lambda p:p.time):
        w=p.waveform_id
        n,s=w.network_code,w.station_code
        active=bool(inv.select(network=n,station=s,time=p.time).get_contents()["stations"])
        phase=p.phase_hint
        key=(n,s,phase[0])
        if p.evaluation_status=="rejected":
            status="rejected"
        elif phase not in {"P","Pb","Pg","Pn","S","Sb","Sg","Sn"}:
            status="unknown phase"
        elif not active:
            status="inactive or absent"
        elif key in first:
            status="later reading"
        else:
            status="kept"
            first[key]=p
        audit.append(dict(event_id=eid,id=w.get_seed_string(),phase=phase,time=str(p.time),
            evaluation=p.evaluation_status,active=active,selection=status))
    selected[eid]=first
pd.DataFrame(audit).to_csv(OUT/"audit.csv",index=False)
reference=pd.DataFrame(refs).set_index("event_id")
reference.to_csv(OUT/"reference.csv")

save("selection",dict(readings=len(audit),stations=len(channels.drop_duplicates(["network","station"])),
    decisions=pd.DataFrame(audit).selection.value_counts().to_dict(),collapse=collapse,
    datum=3100,paper_interval=[.14,.85],paper_master=.6,paper_dd=.5,
    paper_range=[0,1.29],paper_events=150,paper_percent=90))

# Arabasz et al. (2005), Table 1, expressed in metres and m/s.
# Pechmann et al. (2008), p. 12, raised the datum from 2600 to 3100 m.
tops = np.array([0, 100, 360, 2040, 2480, 3880, 4140, 30700, 45000])
vp = np.array([3500, 4000, 4300, 4400, 4840, 5810, 6200, 6800, 7900])
vs = np.array([1780, 2040, 2190, 2530, 2780, 3340, 3560, 3910, 4540])
model = seis.LayeredModel(depth_min=tops - 3100, vp=vp, vs=vs)
model.to_frame().assign(top_below_datum=tops, vp_vs=vp / vs).to_csv(OUT / "model.csv", index=False)

# Pechmann et al. (2008), Table 3. Preserve the printed minutes and depths.
paper = pd.DataFrame([
    ("Standard UUSS", "08:48:40.39", 27.92, 14.19, 1.6),
    ("Master event", "08:48:39.88", 28.17, 13.39, 0.6),
    ("Double difference", "08:48:39.87", 28.05, 13.49, 0.5),
], columns=["solution", "utc", "minutes_n", "minutes_w", "depth_km"])
paper["utc"] = "2007-08-06T" + paper.utc + "Z"
paper["latitude"] = 39 + paper.minutes_n / 60
paper["longitude"] = -(111 + paper.minutes_w / 60)
paper["datum_m"] = 3100
paper["original_datum_m"] = 2600
paper.to_csv(OUT / "pechmann.csv", index=False)
dd = paper.set_index("solution").loc["Double difference"]


def model_check(name, limit, value, passed):
    check(name, limit, value, passed, "Trail Mountain layers with the Crandall Canyon datum")


grids=nll.travel_time_grids(inv,model,depth_min=-3100,depth_max=40000,
    grid_spacing=500,margin=200000)
save("settings",dict(trial_depth=5000,grid_spacing=500,depth_min=-3100,depth_max=40000,
    margin=200000,flag_km=.5,search_spacing=[1000,1000,500]))
records=[]
residuals=[]
for phases in ("P","PS"):
    blind=obspy.Catalog([obspy.core.event.Event(resource_id=eid,
        picks=[p for (_,_,ph),p in first.items() if ph in phases]) for eid,first in selected.items()])
    for name in ("Hypoinverse","NonLinLoc"):
        if name=="Hypoinverse":
            result=hypo.locate(blind,inv,model,start_from="station",trial_depth=5000).catalog
            details=hypo.origin_table(result).set_index("event_id")
        else:
            result=nll.locate(blind,inv,grids=grids,
                settings=dict(search_grid=((401,401,81),(-200000,-200000,-3100),(1000,1000,500)))).catalog
        for event in result:
            eid=str(event.resource_id)
            r=reference.loc[eid]
            o=event.preferred_origin()
            row=dict(program=name,phases=phases,event_id=eid,located=o is not None,
                     p=sum(p.phase_hint.startswith("P") for p in event.picks),total=len(event.picks))
            records.append(row)
            if o is None:
                continue
            datum=details.loc[eid,"depth_datum"] if name=="Hypoinverse" else 3100
            remark=details.loc[eid,"remark"] if name=="Hypoinverse" else ""
            row.update(time=str(o.time),lat=o.latitude,lon=o.longitude,depth=o.depth/1000,
                paper_depth=(o.depth+3100)/1000,datum=datum,top_km=(o.depth+datum)/1000,
                remark=remark,flag=bool(remark.strip()) or o.depth+datum<=500,
                depth_uncertainty=o.depth_errors.uncertainty,used=o.quality.used_phase_count,
                rms=o.quality.standard_error,dt=o.time-obspy.UTCDateTime(r.time),
                paper_horizontal_km=distance(o.latitude,o.longitude,dd.latitude,dd.longitude),
                horizontal=distance(o.latitude,o.longitude,r.latitude,r.longitude),dz=o.depth/1000-r.depth)
            for a in o.arrivals:
                residuals.append(dict(event_id=eid,program=name,phases=phases,phase=a.phase,
                    station=next(p.waveform_id.station_code for p in event.picks if p.resource_id==a.pick_id),
                    residual=a.time_residual,weight=a.time_weight))
df=pd.DataFrame(records)
df.to_csv(OUT/"locations.csv",index=False)
pd.DataFrame(residuals).to_csv(OUT/"arrivals.csv",index=False)
summary=[]
for (name,phases),group in df.groupby(["program","phases"]):
    g=group.set_index("event_id")
    main=g.loc[collapse,"paper_depth"]
    joint=(g.horizontal.le(5.5)&g.dt.abs().le(1)).sum()
    summary.append(dict(program=name,phases=phases,located=g.located.sum(),joint=joint,
        paper_horizontal_km=g.loc[collapse,"paper_horizontal_km"],
        median_horizontal=g.horizontal.median(),median_abs_time=g.dt.abs().median(),
        median_abs_depth=g.dz.abs().median(),collapse=main,median=g.paper_depth.median(),
        in_interval=g.paper_depth.between(.14,.85).sum(),flagged=g.flag.sum()))
    if phases=="P":
        for metric,limit,value,passed in [
            ("new origins","8",g.located.sum(),g.located.sum()==8),
            ("joint matches","≥6 within 5.5 km and 1 s",joint,joint>=6),
            ("median absolute depth error (km)","≤6",g.dz.abs().median(),g.dz.abs().median()<=6),
            ("collapse below paper datum (km)","0.6 ± 1",main,abs(main-.6)<=1),
            ("median below paper datum (km)","0.6 ± 1",g.paper_depth.median(),abs(g.paper_depth.median()-.6)<=1)]:
            model_check(name+" "+metric,limit,value,passed)
pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)

plot = df[["program", "phases", "event_id", "paper_depth", "flag"]].copy()
plot["event_id"] = plot.event_id.str.split("/").str[-1]
plot["low_km"], plot["high_km"] = 0.14, 0.85
plot.to_csv(FIG / "depths.csv", index=False)

save("acceptance", checks)

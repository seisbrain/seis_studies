# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Detect P arrivals and locate the Delta event before opening the catalog."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
import obspy
import seis
from seis import core, pick
from seis.core import velocity
import seis.associate.octo as octo
import seis.locate.hypoinverse as hypo
import seis.io as sio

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


def each_channel(spool):
    """The records of a spool, a patch of one channel each, by channel and time."""
    return [patch for i in sorted(set(spool.get_channels().seed_id)) for patch in spool.select(seed_id=i)]


root=DATA/"fdsn"
st=seis.spool(root/"waveforms.mseed")
inv=seis.read_inventory(root/"stations.xml")
minimum=6
zlim=(0,30000)
control=(DATA/"hypodd/example2/hypoDD.inp").read_text().splitlines()
i=next(i for i,s in enumerate(control) if s.split()==["21","1.73"])
z,vp=[np.fromstring(line,sep=" ")*1000 for line in control[i+2:i+4]]
table=model=velocity.layered_model(z,vp,vp/1.73)
# Resolve epochs at both ends of each contiguous span.
coverage=[]
for patch in each_channel(st):
    codes={k:patch.get_array(k)[0].as_py() for k in ("network","station","channel","location")}
    start,end=patch.get_coord("time").min(),patch.get_coord("time").max()
    for t in (start,end):
        inv.get_response(patch.get_array("seed_id")[0].as_py(),t)
    coverage.append(dict(codes,start=pd.Timestamp(start),end=pd.Timestamp(end),rate=patch.tr.sampling_rate))
spans=pd.DataFrame(coverage)
spans.to_csv(OUT/"coverage.csv",index=False)
assert not len(st.get_gaps())
assert spans.rate.eq(100).all()
response=dict(output="VEL",pre_filt=(.3,.6,25,40),water_level=60,zero_mean=False,taper=False)
# (A taper of 0.99 s has 100 samples at each end, those of ObsPy's max_length=1.)
vel=st.detrend("time").taper(time=(.99,"s")).remove_response(inv,**response).load()
motion=pd.DataFrame([dict(id=p.get_array("seed_id")[0].as_py(),station=p.get_array("station")[0].as_py(),
    peak=abs(p.data).max(),usable=np.isfinite(p.data).all() and np.any(p.data!=0)) for p in each_channel(vel)])
motion.to_csv(OUT/"velocity.csv",index=False)

# Prefer the broadband vertical. Keep the accelerometer where it is the only one.
chosen=vel.select(channel="*Z").get_channels().sort_values(["channel","seed_id"]).drop_duplicates("station").seed_id
vertical=seis.Spool(vel.select(seed_id=i)[0] for i in chosen)
reference=obspy.read(root/"waveforms.mseed")
ref=obspy.Stream([reference.select(id=i)[0] for i in chosen]).detrend("linear").taper(.05,max_length=1)
ref.remove_response(obspy.read_inventory(root/"stations.xml"),**response)
errors=pd.DataFrame([dict(id=y.id,peak=abs(y.data).max(),relative=abs(x.data[0]-y.data).max()/abs(y.data).max())
                    for x,y in zip(vertical,ref)])
errors.to_csv(OUT/"response.csv",index=False)
filtered=vertical.tr.filter("bandpass",freqmin=2,freqmax=15,corners=4)
raw=pick.filterpicker(filtered).sort_values("time").reset_index(drop=True)
cols=["network","station","location","channel","time","phase_hint","uncertainty","strength"]
raw[cols].to_csv(OUT/"triggers.csv",index=False)
associations=octo.associate(raw,inv,table,depth_range=zlim,min_picks=minimum,min_p_picks=minimum,
    min_s_picks=0,min_p_and_s_picks=0)
catalog=core.to_catalog(associations)
located=hypo.locate(catalog,inv,model)
details=hypo.origin_table(located).set_index("event_id")
origins=[]
for e,before in zip(located,catalog):
    o=e.preferred_origin()
    new=o is not None and o.resource_id!=before.preferred_origin_id
    sta={(p.waveform_id.network_code,p.waveform_id.station_code) for p in e.picks}
    assert len(sta)>=minimum
    origins.append(dict(event_id=str(e.resource_id),new=new,stations=len(sta),
        time=pd.Timestamp(o.time.datetime),lat=o.latitude,lon=o.longitude,depth=o.depth/1000,
        depth_error=(o.depth_errors.uncertainty or np.nan)/1000,
        datum=float(details.loc[str(e.resource_id),"depth_datum"]) if new else None,
        rms=o.quality.standard_error,remark=str(details.loc[str(e.resource_id),"remark"]) if new else ""))
pred=pd.DataFrame(origins)
assigned=associations.picks[["event_id"]+cols[:6]].reset_index(drop=True)
pred.to_csv(OUT/"predictions.csv",index=False)
assigned.to_csv(OUT/"assigned.csv",index=False)
print(pred.to_string(index=False))


truth=core.to_tables(sio.read_events(root/"event.xml"))
# Keep the public numeric event key in the study tables.
truth_origins,truth_picks=(frame.assign(event_id=frame.event_id.str.split("/").str[-1])
    for frame in (truth.origins,truth.picks))
ar=truth.arrivals
use=ar[ar.origin_id.isin(truth_origins.query("preferred").resource_id)&ar.phase.eq("P")]
review=truth_picks[truth_picks.resource_id.isin(use.pick_id)]
event_window=np.inf
save("target",dict(latitude=38.127,longitude=-121.6428333,time="2023-10-18T16:29:14.990Z",depth=8.46,magnitude=4.2,vp_vs=1.73))
# The analysts' epicentre, from the catalog just read; stop if the query found another event.
epi=truth_origins.query("preferred").iloc[0]
lat0,lon0=float(epi.latitude),float(epi.longitude)
if distance(lat0,lon0,38.127,-121.6428333)>1:
    raise SystemExit(f"the catalog's preferred origin ({lat0}, {lon0}) is not the story's M4.2")

core.channel_table(inv).to_csv(OUT/"stations.csv",index=False)
# Network geometry around the analysts' epicentre, for the report.
sta=core.channel_table(inv).drop_duplicates("station")
km=[gps2dist_azimuth(lat0,lon0,r.latitude,r.longitude) for r in sta.itertuples()]
dist=pd.Series([k[0]/1000 for k in km],index=sta.station.to_numpy())
az=np.sort([k[1] for k in km])
save("geometry",dict(networks=sorted(sta.network.unique()),
    bands=sorted({c[:2] for c in core.channel_table(inv).channel}),
    latitude=[sta.latitude.min(),sta.latitude.max()],
    distance_km=dict(min=dist.min(),median=dist.median(),max=dist.max(),farthest=dist.idxmax()),
    azimuthal_gap=float(np.max(np.diff(np.r_[az,az[0]+360])))))
model.to_csv(OUT/"model.csv",index=False)
save("settings",dict(zlim=zlim,min_total=minimum,min_p=minimum,min_s=0,min_paired=0,
    response=response,band=[2,15],corners=4,zerophase=False,taper_max_s=1,
    stations=spans.station.nunique(),channels=len(spans.drop_duplicates(["network","station","location","channel"])),
    filterpicker=dict(pick.DEFAULTS["filterpicker"])))
# Only now inspect the reviewed catalog.
ref=truth_origins.query("preferred").reset_index(drop=True)
truth_rows=ref[["event_id","time","latitude","longitude","depth","depth_uncertainty"]].copy()
truth_rows.to_csv(OUT/"reference.csv",index=False)
verticals=spans[spans.channel.str.endswith("Z")]
def covered(r,exact=False):
    x=verticals[(verticals.network==r.network)&(verticals.station==r.station)&
        (verticals.start<=r.time)&(verticals.end>=r.time)]
    return (x.channel==r.channel).any() if exact else len(x)>0

review=review[review.apply(covered,axis=1)].copy()
review["exact_available"]=review.apply(covered,axis=1,exact=True)
review=review.reset_index(drop=True)
review[["event_id","network","station","channel","time","exact_available","uncertainty"]].to_csv(OUT/"reviewed.csv",index=False)

def nearest(candidates):
    used=set()
    pairs={}
    for _,i,j in sorted(candidates):
        if i not in pairs and j not in used:
            pairs[i]=j
            used.add(j)
    return pairs

pairs=nearest((abs((r.time-p.time).total_seconds()),i,j)
    for i,r in ref.iterrows() for j,p in pred[pred.new].iterrows()
    if abs((r.time-p.time).total_seconds())<=event_window)
events=[]
mapping={}
for i,j in pairs.items():
    r,p=ref.loc[i],pred.loc[j]
    mapping[p.event_id]=r.event_id
    events.append(dict(reference=r.event_id,prediction=p.event_id,
        dt=(p.time-r.time).total_seconds(),horizontal=distance(r.latitude,r.longitude,p.lat,p.lon),
        vertical=p.depth-r.depth/1000,depth=p.depth,depth_error=p.depth_error,datum=p.datum))
matches=pd.DataFrame(events)
matches.to_csv(OUT/"matched_events.csv",index=False)

def match_picks(frame,stage,exact=False):
    candidates=[]
    for i,r in review.iterrows():
        available=frame[(frame.network==r.network)&(frame.station==r.station)]
        if exact:
            available=available[available.channel==r.channel]
        for j,p in available.iterrows():
            if "event_id" in frame and mapping.get(p.event_id)!=r.event_id:
                continue
            candidates.append((abs((p.time-r.time).total_seconds()),i,j))
    selection=nearest(c for c in candidates if c[0]<=1)
    out=review[["event_id","network","station","channel","time"]].copy()
    out["prediction"]=[frame.loc[selection[i],"time"] if i in selection else pd.NaT for i in out.index]
    out["error"]=(out.prediction-out.time).dt.total_seconds()
    out["auto_channel"]=[frame.loc[selection[i],"channel"] if i in selection else "" for i in out.index]
    out.to_csv(OUT/f"{stage}.csv",index=False)
    extra=frame.drop(index=list(selection.values()))
    extra[[k for k in ("event_id","network","station","channel","time") if k in extra]].to_csv(OUT/f"{stage}_extra.csv",index=False)
    return out.error.dropna()

raw_errors=match_picks(raw,"raw")
errors_p=match_picks(assigned,"associated")
exact=match_picks(assigned,"exact",True)
save("score",dict(traces=len(spans),gaps=len(st.get_gaps()),all_catalog_picks=len(truth_picks),
    reference=len(review),exact_available=review.exact_available.sum(),raw=len(raw),raw_matches=len(raw_errors),
    associated=len(assigned),matched=len(errors_p),exact_matches=len(exact),extra_picks=len(assigned)-len(errors_p),
    missed=ref.loc[~ref.index.isin(pairs.keys()),"event_id"].tolist(),
    extra=pred.loc[pred.new & ~pred.index.isin(pairs.values()),"event_id"].tolist()))
points = review.loc[errors_p.index, ["station"]].assign(error=errors_p)
points.sort_values(["station", "error"]).to_csv(FIG / "picks.csv", index=False)


assert not review.duplicated(["network","station"]).any()
usable=motion.groupby("station").usable.all().sum()
check("Usable stations","12",usable,usable==12,"All components finite and nonzero")
check("New locations","1",pred.new.sum(),pred.new.sum()==1,"Preferred origin changed")
check("Largest relative velocity error","≤0.001",errors.relative.max(),errors.relative.max()<=.001,"Selected verticals vs ObsPy")
check("Associated stations","≥8",len(errors_p),len(errors_p)>=8,"Nearest P within one second")
r=pred[pred.new].iloc[0]
for label,v,limit in [
    ("Median absolute P error (s)",errors_p.abs().median(),.4),
    ("Absolute origin time error (s)",abs((r.time-pd.Timestamp("2023-10-18 16:29:14.990")).total_seconds()),2),
    ("Epicentral error (km)",distance(r.lat,r.lon,lat0,lon0),10),
    ("Depth error (km)",abs(r.depth-8.46),10)]:
    check(label,f"≤{limit}",v,v<=limit,"Compared with preferred P picks and fixed story origin")

save("acceptance", checks)

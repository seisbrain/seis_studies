# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Find events from the unlabeled Bingham Canyon recording spans."""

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
import obsplus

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


ds=obsplus.load_dataset("bingham_test")
inv=ds.station_client
root=DATA/"obsplus/bingham_test/waveforms"
# Merge only identical overlaps. Keep discontinuities as separate spans.
records=obspy.Stream()
for path in sorted(root.rglob("*.mseed")):
    records+=obspy.read(path,format="MSEED")
records.sort()
assert len(records)>0
pieces=[]
overlaps=[]
for tr in records:
    if pieces and pieces[-1].id==tr.id:
        a=pieces[-1]
        k=round((tr.stats.starttime-a.stats.starttime)*a.stats.sampling_rate)
        n=min(len(a)-k,len(tr))
        if n>0:
            conflicts=np.count_nonzero(a.data[k:k+n]!=tr.data[:n])
            overlaps.append(dict(id=tr.id,time=str(tr.stats.starttime),samples=n,conflicts=conflicts))
            if conflicts:
                raise ValueError(f"Conflicting samples on {tr.id} at {tr.stats.starttime}")
        if n>=0:
            pieces[-1]=a+tr
            continue
    pieces.append(tr)
pd.DataFrame(overlaps).to_csv(OUT/"overlaps.csv",index=False)
save("merge",dict(raw=len(records),merged=len(pieces),overlaps=len(overlaps),
    duplicate_samples=sum(o["samples"] for o in overlaps),conflicts=sum(o["conflicts"] for o in overlaps),
    vp_vs=1.74,regional_datum=1500,max_distance=200000))
st=seis.spool(obspy.Stream(pieces))
minimum=4
zlim=(-3000,20000)
vp=np.array([3400,5900,6400,7500,7900])
model=velocity.layered_model(np.array([0,1400,15500,25400,42000])-1500,vp,vp/1.74)
table=octo.station_tables(model,inv,max_distance=200000,depth_range=zlim)
# Resolve epochs at both ends of each contiguous span.
coverage=[]
for patch in each_channel(st):
    codes={k:patch.get_array(k)[0].as_py() for k in ("network","station","channel","location")}
    start,end=patch.get_coord("time").min(),patch.get_coord("time").max()
    for t in (start,end):
        inv.get_response(patch.get_array("seed_id")[0].as_py(),obspy.UTCDateTime(pd.Timestamp(t)))
    coverage.append(dict(codes,start=pd.Timestamp(start),end=pd.Timestamp(end),rate=patch.tr.sampling_rate))
spans=pd.DataFrame(coverage)
spans.to_csv(OUT/"coverage.csv",index=False)
assert st.get_gaps().duration.gt(0).all()
assert spans.rate.eq(100).all()
response=dict(output="VEL",pre_filt=(.3,.6,25,40),water_level=60,zero_mean=False,taper=False)
# (A taper of 0.99 s has 100 samples at each end, those of ObsPy's max_length=1.)
vel=st.detrend("time").taper(time=(.99,"s")).remove_response(inv,**response).load()
motion=pd.DataFrame([dict(id=p.get_array("seed_id")[0].as_py(),station=p.get_array("station")[0].as_py(),
    peak=abs(p.data).max(),usable=np.isfinite(p.data).all() and np.any(p.data!=0)) for p in each_channel(vel)])
motion.to_csv(OUT/"velocity.csv",index=False)

vertical=vel.select(channel="*Z")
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

truth=core.to_tables(ds.event_client.get_events())
review=truth.picks.query("phase_hint=='P' and evaluation_status=='reviewed'").sort_values(["time","station","channel"])
event_window=2

core.channel_table(inv).to_csv(OUT/"stations.csv",index=False)
model.to_csv(OUT/"model.csv",index=False)
save("settings",dict(zlim=zlim,min_total=minimum,min_p=minimum,min_s=0,min_paired=0,
    response=response,band=[2,15],corners=4,zerophase=False,taper_max_s=1,
    stations=spans.station.nunique(),channels=len(spans.drop_duplicates(["network","station","location","channel"])),
    filterpicker=dict(pick.DEFAULTS["filterpicker"])))
# Only now inspect the reviewed catalog.
ref=truth.origins.query("preferred").sort_values("time").reset_index(drop=True)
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
# Per reviewed event: where it was lost. Octo needs min_total picks of one event.
rawm=pd.read_csv(OUT/"raw.csv")
pd.DataFrame([dict(event_id=e,found=e in set(matches.reference),
    reviewed_stations=g.station.nunique(),stations_with_exact_record=g[g.exact_available].station.nunique(),
    filterpicker_matches=int(rawm[rawm.event_id==e].prediction.notna().sum()),
    filterpicker_stations=" ".join(sorted(rawm[(rawm.event_id==e)&rawm.prediction.notna()].station.unique())))
    for e,g in review.groupby("event_id",sort=False)]).to_csv(OUT/"events.csv",index=False)
errors_p=match_picks(assigned,"associated")
exact=match_picks(assigned,"exact",True)
save("score",dict(traces=len(spans),gaps=len(st.get_gaps()),all_catalog_picks=len(truth.picks),
    reference=len(review),exact_available=review.exact_available.sum(),raw=len(raw),raw_matches=len(raw_errors),
    associated=len(assigned),matched=len(errors_p),exact_matches=len(exact),extra_picks=len(assigned)-len(errors_p),
    missed=ref.loc[~ref.index.isin(pairs.keys()),"event_id"].tolist(),
    extra=pred.loc[pred.new & ~pred.index.isin(pairs.values()),"event_id"].tolist()))
points = review.loc[errors_p.index, ["station"]].assign(error=errors_p)
points.sort_values(["station", "error"]).to_csv(FIG / "picks.csv", index=False)


check("Matched locations","≥6 of 11",len(pairs),len(pairs)>=6,"Closest unused origin within 2 s")
extra=pred.new.sum()-len(pairs)
check("Extra locations","≤2",extra,extra<=2,"Unpaired new origins")
check("Associated P matches","≥26 of 51",len(errors_p),len(errors_p)>=26,"Nearest station pick within 1 s")
for label,v,limit in [
    ("P error (s)",errors_p.abs().median(),.2),
    ("Origin time (s)",matches.dt.abs().median(),1),
    ("Horizontal (km)",matches.horizontal.median(),5),
    ("Vertical (km)",matches.vertical.abs().median(),10.4)]:
    check("Median absolute "+label,f"≤{limit}",v,v<=limit,"Matched events only, depths as encoded")

save("acceptance", checks)

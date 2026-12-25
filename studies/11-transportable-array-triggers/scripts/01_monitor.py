# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Compare ten days of long-period motion and two-station coincidences."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import time
import obsplus
from obspy import UTCDateTime
from obspy.signal.trigger import recursive_sta_lta,trigger_onset
import seis
from seis import pick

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


ds=obsplus.load_dataset("ta_test")
inv=ds.station_client
start,end=map(UTCDateTime,["2007-02-15","2007-02-25"])
bank=ds.waveform_client
idx=bank.read_index().sort_values("starttime")
counts=bank.get_waveforms(starttime=start,endtime=end).sort()
assert not counts.get_gaps()
audit=[]
for tr in counts:
    h=tr.stats
    pieces=idx[(idx.station==h.station)&(idx.channel==h.channel)]
    indexed=len(pieces)
    pieces=pieces.drop_duplicates(["starttime","endtime"])
    offsets=(pieces.starttime-pieces.endtime.shift()).dt.total_seconds().dropna()-10
    assert (offsets==-10).all()
    n=h.npts
    # Compare sample epochs directly to avoid nearest-sample inclusion of the endpoint.
    tr.data=tr.data[(tr.times()+float(h.starttime)>=float(start)) & (tr.times()+float(h.starttime)<float(end))]
    for t in (h.starttime,h.endtime):
        inv.get_response(tr.id,t)
    audit.append(dict(id=tr.id,begin=str(h.starttime),last=str(h.endtime),before=n,
        after=h.npts,rate=h.sampling_rate,start_offset=h.starttime-start,
        index_rows=indexed,unique_spans=len(pieces),shared_endpoints=len(offsets),peak_counts=abs(tr.data).max()))
pd.DataFrame(audit).to_csv(OUT/"coverage.csv",index=False)

# ObsPy's "cosine" taper of 1 % of the 86,400 samples: its 864 samples span 862 steps from zero.
TAPER=(8620.0,"s")
RESPONSE=dict(output="VEL",zero_mean=False,taper=False,water_level=60,pre_filt=(.002,.004,.035,.045))
seis_inv=seis.Inventory.from_obspy(inv)

def process(native):
    # A spool computes a step when its samples are used: load() has each step timed by itself.
    st=seis.spool(counts.copy()).load() if native else counts.copy()
    t0=time.perf_counter()
    st=st.demean("time").taper(time=TAPER).load() if native else st.detrend("demean").taper(.01,type="cosine")
    t1=time.perf_counter()
    velocity=st.remove_response(seis_inv,**RESPONSE).load() if native else st.remove_response(inv,**RESPONSE)
    t2=time.perf_counter()
    if native:
        band=velocity.pass_filter(time=(.005,.03),corners=4).load()
    else:
        band=velocity.filter("bandpass",freqmin=.005,freqmax=.03,corners=4,zerophase=True)
    t3=time.perf_counter()
    z=band.select(channel="*Z") if native else band.select(component="Z")
    if native:
        functions=[f.data[0] for f in pick.characteristic(z,method="recursive",sta=60,lta=600)]
        table=pick.trigger(z,method="recursive",sta=60,lta=600,trigger_threshold=3.5,detrigger_threshold=1.5,phases={"Z":None})
        pairs=[]
        for p in z:
            times=table[table.station==p.get_array("station")[0]][["time","time_max"]]
            pairs.append(np.rint((times.to_numpy("datetime64[ns]")-p.get_coord("time").min())/np.timedelta64(10,"s")).astype(int))
    else:
        functions=[recursive_sta_lta(tr.data,6,60) for tr in z]
        pairs=[trigger_onset(f,3.5,1.5) for f in functions]
    t4=time.perf_counter()
    return dict(preprocess=t1-t0,response=t2-t1,filter=t3-t2,detect=t4-t3,total=t4-t0),band,functions,pairs

save("settings",dict(begin=str(start),end_exclusive=str(end),worker=1,warmup=1,repeats=7,
    taper_fraction=.01,water_level=60,prefilter=[.002,.004,.035,.045],band=[.005,.03],
    corners=4,zerophase=True,sta=60,lta=600,on=3.5,off=1.5,coincidence=80,shifts=199))
runs=[]
last={}
for repeat in range(8):
    for native in ([True,False] if repeat%2 else [False,True]):
        timing,*last[native]=process(native)
        if repeat:
            runs.append(dict(repeat=repeat,path="seis" if native else "ObsPy",**timing))
timings=pd.DataFrame(runs)
timings.to_csv(OUT/"runs.csv",index=False)
def mad(x):
    return np.median(abs(x-np.median(x)))
stats=timings.drop(columns="repeat").groupby("path").agg(["median",mad,"min","max"])
stats.columns=["_".join(x) for x in stats.columns]
stats.to_csv(OUT/"timing.csv")
tot=timings.pivot(index="repeat",columns="path",values="total")
slack=2*mad(tot.seis-tot.ObsPy)
limit=tot.ObsPy.median()+slack
def error(x,y):
    return abs(x-y).max()/abs(y).max()

# Keep the intermediate ObsPy velocity outside the timer because filter mutates it.
ref=counts.copy().detrend("demean").taper(.01,type="cosine").remove_response(inv,**RESPONSE)
vel=seis.spool(counts).demean("time").taper(time=TAPER).remove_response(seis_inv,**RESPONSE).to_obspy()
band,cf,triggers=last[True]
band=band.to_obspy()
other,ocf,otriggers=last[False]
rows=[]
for a,b,c,d in zip(vel,ref,band,other):
    hdr=all(x.id==a.id and x.stats.starttime.ns==a.stats.starttime.ns and
        x.stats.sampling_rate==a.stats.sampling_rate and len(x)==len(a) for x in (b,c,d))
    rows.append(dict(id=a.id,headers=hdr,usable=all(np.isfinite(x.data).all() and x.data.any()
        for x in (a,b,c,d)),velocity=error(a.data,b.data),filtered=error(c.data,d.data)))
df=pd.DataFrame(rows)
df.to_csv(OUT/"agreement.csv",index=False)
onsets=[]
signals=[]
edges=[]
for tr,x,y,u,v in zip(band.select(component="Z"),cf,ocf,triggers,otriggers):
    name=tr.stats.station
    offset=(tr.stats.starttime.ns-start.ns)/1e9
    edges.append((offset+600,offset+len(tr)*10-600))
    onsets.append(offset+10*u[:,0])
    warm=np.isfinite(x)  # seis's function is NaN while the averages warm up, ObsPy's is 0
    signals.append(dict(station=name,seis=len(u),obspy=len(v),cf=error(x[warm],y[warm]),
        max_index_error=abs(u-v).max() if len(u)==len(v) else None))
    pd.DataFrame(u,columns=["on","off"]).assign(time=[str(start+t) for t in onsets[-1]],
        ref_on=pd.Series(v[:,0]),ref_off=pd.Series(v[:,1])).to_csv(OUT/f"{name}.csv",index=False)
sig=pd.DataFrame(signals)
sig.to_csv(OUT/"triggers.csv",index=False)
for label,val in [("Matching headers",df.headers.sum()),("Finite nonzero channels",df.usable.sum())]:
    check(label,"6",val,val==6,"Both stages on identical input")
for label,val in [("Velocity",df.velocity.max()),("Filtered velocity",df.filtered.max()),("Characteristic function",sig.cf.max())]:
    check(label+" relative error","≤1e-6",val,val<=1e-6,"Maximum absolute difference divided by ObsPy peak")
check("Trigger counts","equal per station",sig.seis.eq(sig.obspy).sum(),sig.seis.eq(sig.obspy).all(),"Number of agreeing stations")
check("On/off index difference","≤1 sample",sig.max_index_error.max(),sig.max_index_error.le(1).all(),"Maximum paired discrepancy")
check("Median seis wall time (s)",f"≤{limit:.6g}",tot.seis.median(),tot.seis.median()<=limit,"ObsPy median plus twice paired MAD")

# Intersect two live intervals on the ten-day circle, including wrapped pieces.
duration=end-start
edges=[(lo,min(hi,duration-600)) for lo,hi in edges]
def compare(shift):
    (lo,hi),(a,b)=edges
    windows=[(max(lo,a+s),min(hi,b+s)) for s in (shift,shift-duration)]
    live=sum(max(0,y-x) for x,y in windows)
    def covered(t):
        return t[np.logical_or.reduce([(x<=t)&(t<y) for x,y in windows])]
    one=covered(onsets[0])
    two=covered((onsets[1]+shift)%duration)
    candidates=sorted((abs(y-x),x,y) for x in one for y in two if abs(y-x)<=80)
    pairs=[]
    for _,x,y in candidates:
        if all(x!=u and y!=v for u,v in pairs):
            pairs.append((x,y))
    return dict(shift=shift,live=live,n1=len(one),n2=len(two),pairs=len(pairs),rate_per_day=len(pairs)*86400/live),pairs
obs,pairs=compare(0)
null=pd.DataFrame([compare(duration*i/200)[0] for i in range(1,200)])
null.to_csv(OUT/"shifts.csv",index=False)
pd.DataFrame([(str(start+x),str(start+y),y-x) for x,y in pairs],columns=["M11A","M14A","lag"]).to_csv(OUT/"pairs.csv",index=False)
q=null.rate_per_day.quantile(.95)
save("summary",dict(**obs,p95=q,paired_mad=slack/2,speed_ratio=tot.ObsPy.median()/tot.seis.median(),
    median_lag=np.median([y-x for x,y in pairs]),fractions=[len(pairs)/obs[k] for k in ("n1","n2")],unmatched=[obs[k]-len(pairs) for k in ("n1","n2")]))
check("Coincident onsets","≥3",len(pairs),len(pairs)>=3,"Greedy nearest UTC pairs within 80 s")
check("Pairs per live day",f">{q:.6g}",obs["rate_per_day"],obs["rate_per_day"]>q,"95th percentile of 199 shifts")
counts_by_bin, edges = np.histogram(null.rate_per_day, bins=16)
pd.DataFrame(dict(left=edges[:-1], right=edges[1:], count=counts_by_bin,
                  observed=obs["rate_per_day"], p95=q)).to_csv(FIG / "shifts.csv", index=False)
save("acceptance", checks)

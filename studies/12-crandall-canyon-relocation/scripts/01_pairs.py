# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Check signed waveform delays and compare collapse-relative locations."""

from pathlib import Path
import warnings
import json
import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
import obsplus
import obspy
import seis
from seis import core
from seis.core import times as clock, velocity
from itertools import combinations
from obspy.signal.cross_correlation import correlate_template
from seis import locate
import seis.waveform as wf
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd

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
model = velocity.layered_model(tops - 3100, vp, vs)
model.assign(top_below_datum=tops, vp_vs=vp / vs).to_csv(OUT / "model.csv", index=False)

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
    reason = "Trail Mountain layers with the Crandall Canyon datum"
    if not passed and value == 0 and "members" in name:
        reason = "No relocated group includes the collapse"
    if value == "0 comparable events":
        reason = "Skipped collapse counts as a miss. No relative distance can be measured."
    if "_kept" in name:
        reason = "vshiftmax=5000 m" if name.startswith("GrowClust") else "SVD with remove_airquakes=False"
        name = name.replace("_kept", "") + " (collapse kept)"
    check(name, limit, value, passed, reason)


# Restrict picks and arrival links together to retain the original time weights.
for event in cat:
    event.picks=list(selected[str(event.resource_id)].values())
    ids={p.resource_id for p in event.picks}
    for o in event.origins:
        o.arrivals=[a for a in o.arrivals if a.pick_id in ids]
raw=ds.waveform_client.get_waveforms()
filtered=seis.spool(raw).pass_filter(time=(2,12),corners=4).load()
selection=dict(max_separation=100000,min_observations=1)
settings=dict(**selection,pre=.25,post=1.,max_lag=.30,combine="mean",channels={"P":"Z","S":"NE"})
ct=locate.catalog_differential_times(cat,**selection)
cc=wf.correlation_differential_times(cat,filtered,**settings)
noise=cat.copy()
for e in noise:
    for p in e.picks:
        p.time=e.preferred_origin().time-3
null=wf.correlation_differential_times(noise,filtered,**settings)
keys=["event_id_1","event_id_2","network","station","phase"]
expected=[]
for a,b in combinations(cat,2):
    i,j=str(a.resource_id),str(b.resource_id)
    for key in sorted(selected[i].keys() & selected[j].keys()):
        ta=selected[i][key].time-a.preferred_origin().time
        tb=selected[j][key].time-b.preferred_origin().time
        expected.append((i,j,*key,ta,tb,ta-tb))
direct=pd.DataFrame(expected,columns=keys+["travel1","travel2","direct"])
df=direct.merge(ct[keys+["dt","weight"]],how="outer",on=keys,indicator=True)
df=df.merge(cc[keys+["cc","dt","lag","weight"]],how="left",on=keys,suffixes=("_ct","_cc"))
df=df.merge(null[keys+["cc"]].rename(columns={"cc":"noise"}),on=keys,how="left")

def integer_peak(row):
    # Independent normalized template match, retaining the fractional pick offsets.
    key=row.network,row.station,row.phase
    functions=[]
    shifts=[]
    for component in ("Z" if row.phase=="P" else "NE"):
        data=[]
        offsets=[]
        for eid,padding in [(row.event_id_1,0),(row.event_id_2,.3)]:
            p=selected[eid][key]
            wid=p.waveform_id
            seed=wid.get_seed_string()[:-1]+component
            time=np.datetime64(p.time.ns,"ns")
            record=next((x for x in filtered.select(seed_id=seed) if x.get_coord("time").min()<=time<=x.get_coord("time").max()),None)
            if record is None:
                break
            samples=record.data[0]
            rate=record.tr.sampling_rate
            center=(time-record.get_coord("time").min()).astype(int)*rate/1e9
            k=int(np.floor(center+.5))
            offsets.append(center-k)
            pad=round(padding*rate)
            lo=k-round(.25*rate)-pad
            hi=k+round(rate)+pad+1
            if lo<0 or hi>len(samples):
                break
            data.append(samples[lo:hi])
        if len(data)!=2:
            continue
        shifts.append(offsets[0]-offsets[1])
        f=correlate_template(data[1],data[0],mode="valid",normalize="full",demean=True)
        grid=np.arange(len(f))
        functions.append(np.interp(grid+shifts[0]-shifts[-1],grid,f))
    if not functions:
        return np.nan,np.nan
    lag=(np.argmax(np.mean(functions,axis=0))-pad+shifts[0])/rate
    return lag,rate

df[["integer_lag","rate"]]=[integer_peak(r) for r in df.itertuples()]
df["sample_error"]=abs(df.integer_lag-df.lag)*df.rate
df["loss"]=np.select([df.cc.notna(),df.rate.isna()],["measured","missing trace/window"],default="no accepted peak")
df.to_csv(OUT/"pairs.csv",index=False)
good=cc[cc.cc>=.6]
links=good.drop_duplicates(keys[:4]).groupby(keys[:2]).size()
links.reindex(pd.MultiIndex.from_frame(direct[keys[:2]].drop_duplicates()),fill_value=0).rename("stations").to_csv(OUT/"support.csv")
summaries=[]
for ph,g in df.groupby("phase"):
    accepted=g[g.cc>=.6]
    summaries.append(dict(phase=ph,common=len(g),measured=g.cc.count(),missing=g.rate.isna().sum(),
        passing=len(accepted),noise_measured=g.noise.count(),noise_pass=g.noise.ge(.6).sum(),
        median_cc=g.cc.median(),median_abs_lag=g.lag.abs().median(),median_pass_abs_lag=accepted.lag.abs().median(),
        within_02=accepted.lag.abs().le(.2).mean(),checked=g.sample_error.count()))
pd.DataFrame(summaries).to_csv(OUT/"by_phase.csv",index=False)
def maximum(label,value,limit):
    check(label,f"≤{limit:g}",value,value<=limit,"Worst absolute discrepancy across available pairs")
check("Exact catalog keys",len(direct),len(ct),df._merge.eq("both").all() and len(ct)==len(direct),"All common active station phases")
maximum("Catalog time error (s)",abs(df.dt_ct-df.direct).max(),1e-6)
matched=cc.merge(ct[keys],on=keys)
check("Unique matching correlation keys",len(cc),len(matched.drop_duplicates(keys)),len(matched.drop_duplicates(keys))==len(cc),"One per station phase and event pair")
valid=cc.cc.between(0,1.01,inclusive="right")
check("Coefficients in (0, 1.01]","all",int(valid.sum()),valid.all(),"Finite positive peaks")
maximum("Squared weight error",abs(cc.weight-cc.cc**2).max(),1e-9)
maximum("Corrected time error (s)",abs(df.dt_cc-df.dt_ct+df.lag).max(),1e-6)
tested=df.dropna(subset=["sample_error"])
check("Independent lag checks","≥20",len(tested),len(tested)>=20,"Fully normalized ObsPy peaks")
check("Phase coverage","2",tested.phase.nunique(),tested.phase.nunique()==2,"P and mean horizontal S")
maximum("Lag discrepancy (samples)",tested.sample_error.max(),.5)
signal=len(good)/len(cc)
baseline=null.cc.ge(.6).mean()
check("Screened fraction",f">{baseline:.6g}",signal,signal>baseline,"Measured signal vs measured pre-event pairs")
check("Median absolute correction (s)","≤0.1",good.lag.abs().median(),good.lag.abs().median()<=.1,"cc ≥ 0.60")
fraction=good.lag.abs().le(.2).mean()
check("Corrections within 0.20 s","≥0.9",fraction,fraction>=.9,"cc ≥ 0.60")
check("Independent station support","≥4 on a pair",links.max(),links.max()>=4,"Only pairs reaching four can stand alone")

save("settings",dict(correlation=settings,threshold=.6,band=[2,12],zero_phase=True,
    noise_offset=-3,catalog=len(ct),measured=len(cc),noise=len(null),passing=len(good),
    noise_passing=null.cc.ge(.6).sum(),strong_pairs=links.ge(4).sum(),event_pairs=len(links),
    max_station_distance=200000,max_rms=.3,rmedmax=.2,distmax=15000,distmax2=12000,
    min_obs_ct=4,min_obs_cc=0,iterations=8,damping=70,primary_solver="svd",sensitivity_solver="lsqr"))
# Follow the array interfaces to get the accepted merge and iteration histories.
# Replay exactly the station set, datum, grid and observation order used above.
ev = locate.events_table(cat)
idx = pd.Index(ev.event_id)
station_keys = ["network", "station"]
receivers = channels.drop_duplicates(station_keys).copy()
receivers["elevation"] -= receivers.depth
station_idx = pd.MultiIndex.from_frame(receivers[station_keys])
used_stations = receivers.merge(ct[station_keys].drop_duplicates(), on=station_keys)
datum = float(used_stations.elevation.mean())
events = dict(time=clock.epoch_seconds(ev.time), latitude=ev.latitude,
              longitude=ev.longitude, depth=ev.depth)
stations = dict(latitude=receivers.latitude, longitude=receivers.longitude,
                elevation=receivers.elevation)
grow_options = dict(max_pair_station_distance=200000, max_rms=.3, rmedmax=.2,
                    distmax=15000, distmax2=12000)
schedule = [(4,1,.5,-9,-9000,1,.5,-9,-9000,70), (4,1,.5,6,-9000,1,.5,6,-9000,70)]
dd_options = dict(max_centroid_distance=200000, min_obs_ct=4, min_obs_cc=0,
                  iterations=schedule, solver="svd")
inputs = {"catalog": ct, "combined": pd.concat([ct,good], ignore_index=True)}
save("diagnostics", dict(grow_datum_m=datum, grow_sensors=len(used_stations),
    grow_limits=grow_options, vshiftmax=grow.DEFAULTS["vshiftmax"], kept_vshiftmax=5000,
    hshiftmax=grow.DEFAULTS["hshiftmax"], min_good=grow.DEFAULTS["min_good"],
    min_cc=grow.DEFAULTS["min_cc"], tdifmax=grow.DEFAULTS["tdifmax"],
    hypodd=dd_options, surface_m=-3100, kept_remove_airquakes=False))


def indices(rows):
    a = dict(event_1=idx.get_indexer(rows.event_id_1), event_2=idx.get_indexer(rows.event_id_2),
             station=station_idx.get_indexer(pd.MultiIndex.from_frame(rows[station_keys])),
             phase=np.where(rows.phase=="S", 1, 0))
    assert min(v.min() for v in a.values()) >= 0
    return a


def arrays(**fields):
    integers = {"id", "event_1", "event_2", "station", "phase"}
    return {k: np.ascontiguousarray(v, dtype=np.int64 if k in integers else float)
            for k, v in fields.items()}


def history(rows, table, limit):
    grid = table.attrs["travel_time_grid"]
    tables = grow.travel_time_tables(model, ev.depth.max(), grid["max_distance"], datum=datum, **grid)
    out = grow.relocate_arrays(**events, station_latitude=receivers.latitude,
        station_longitude=receivers.longitude, station_elevation=receivers.elevation,
        **indices(rows), dt=rows.dt, cc=rows.cc.fillna(1.), tables=tables, datum=datum,
        **grow_options, vshiftmax=limit)
    np.testing.assert_allclose(out["events"]["depth"], table.depth, atol=1e-6, rtol=0)
    merges = pd.DataFrame(out["merges"])
    # delta_depth is the signed separation after merging (second minus first).
    # Clusters preserve their mean catalog depth. Reconstruct the two shifts.
    group = {i: {i} for i in range(len(ev))}
    records = []
    for m in merges.itertuples():
        a, b = group[m.event_1], group[m.event_2]
        assert (len(a),len(b)) == (m.size1,m.size2)
        dz = ev.depth.iloc[sorted(b)].mean() - ev.depth.iloc[sorted(a)].mean()
        shift = (dz-m.delta_depth) / (len(a)+len(b))
        records.append(dict(first=idx[m.event_1], second=idx[m.event_2],
            shift1_m=len(b)*shift, shift2_m=-len(a)*shift,
            members=" ".join(idx[sorted(a|b)])))
        for i in a|b:
            group[i] = a|b
    detail = pd.concat([merges, pd.DataFrame(records)], axis=1)
    assert detail[["shift1_m", "shift2_m"]].abs().max().max() <= limit + 1e-6
    assert detail.rms.max() <= grow_options["max_rms"]
    assert detail.rmed.max() <= grow_options["rmedmax"]
    return detail


def double_difference(mode, table, remove):
    rows = ct.merge(direct, on=keys, validate="1:1")
    out = hdd.relocate_arrays(arrays(id=np.arange(1,len(ev)+1), **events), arrays(**stations),
        model, catalog_dt=arrays(**indices(rows), travel_time_1=rows.travel1,
        travel_time_2=rows.travel2, weight=rows.weight),
        cross_dt=None if mode=="catalog" else arrays(**indices(good), dt=good.dt, weight=good.weight),
        **dd_options, remove_airquakes=remove)
    np.testing.assert_array_equal(out["events"]["status"], table.status)
    for i, status in enumerate(out["clusters"]["status"]):
        number = out["clusters"]["number"][i]
        which = out["events"]["cluster"] == number
        cluster_status.append(dict(mode=mode, remove_airquakes=remove, cluster=number,
            n_events=out["clusters"]["n_events"][i], code=status,
            status=hdd.CLUSTER_STATUS[status], message=out["clusters"]["message"][i].as_py(),
            relocated=int(np.sum(which & (out["events"]["status"] == 0))),
            finite_depths=int(np.sum(which & np.isfinite(out["events"]["depth"])))))
    return pd.DataFrame(out["iterations"])


def snapshot(program, mode, test, result):
    row = result.set_index("event_id").loc[collapse]
    return dict(program=program, mode=mode, test=test, relocated=row.relocated,
                cluster=row.cluster, size=row.cluster_size, moved=result.relocated.sum(),
                depth_m=row.depth if row.relocated else None, reason=row.get("reason", ""))


solutions = {}
cluster_status = []
pair_support, merges, iterations, tests, notices, selections = [], [], [], [], [], []
for mode, times in inputs.items():
    # The catalog has no coefficient. GrowClust treats those entries as 1.
    for (a, b), pair in times.groupby(keys[:2]):
        catalog = pair[pair.kind=="ct"]
        wave = pair[pair.kind=="cc"]
        lat, lon = reference.loc[[a,b], ["latitude","longitude"]].mean()
        sensors = pair.merge(receivers, on=station_keys, suffixes=("", "_sensor"))
        far = max(distance(lat, lon, s.latitude, s.longitude) for s in sensors.itertuples())
        assert far < grow_options["max_pair_station_distance"]/1000
        pair_support.append(dict(mode=mode, event_1=a, event_2=b, collapse=collapse in (a,b),
            ct_p=catalog.phase.eq("P").sum(), ct_s=catalog.phase.eq("S").sum(),
            cc_p=wave.phase.eq("P").sum(), cc_s=wave.phase.eq("S").sum(),
            stations=len(pair.drop_duplicates(station_keys)), cc_stations=len(wave.drop_duplicates(station_keys)),
            links=len(pair), similarity=pair.cc.fillna(1.).sum(), max_abs_dt=pair.dt.abs().max(),
            max_station_km=far, meets_min_obs=len(pair)>=dd_options["min_obs_ct"]+dd_options["min_obs_cc"]))

    def solve(program, test, **opts):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if program=="GrowClust":
                result = grow.relocate_tables(ev, inv, model, differential_times=times, **(grow_options|opts))
            else:
                result = hdd.relocate_tables(cat, inv, model, differential_times=times, **(dd_options|opts))
        for w in caught:
            notices.append(dict(program=program, mode=mode, test=test,
                                warning=w.category.__name__, message=str(w.message)))
            print(w.category.__name__, w.message)
        tests.append(snapshot(program, mode, test, result))
        return result

    for test, limit, remove, suffix in [("primary", 2000, True, ""),
                                        ("collapse kept", 5000, False, "_kept")]:
        g = solve("GrowClust", test, vshiftmax=limit)
        h = solve("HypoDD", test, remove_airquakes=remove)
        solutions["GrowClust"+suffix,mode] = g
        solutions["HypoDD"+suffix,mode] = h
        merges.append(history(times, g, limit).assign(mode=mode, test=test))
        iterations.append(double_difference(mode, h, remove).assign(mode=mode, test=test))
        selections.append(dict(mode=mode, test=test, **h.attrs["selection"]))
    solutions["HypoDD_LSQR",mode] = solve("HypoDD", "LSQR", solver="lsqr")

    # One-setting controls. Bracket the required centroid shifts to a metre.
    for limit in ([4266,4267,4997,4998] if mode=="catalog" else [3071,3072]):
        solve("GrowClust", f"vshiftmax={limit}", vshiftmax=limit)
    for param, value in [("max_rms", 1.), ("rmedmax", 1.), ("hshiftmax", 10000)]:
        solve("GrowClust", f"{param}={value}", **{param:value})
    solve("HypoDD", "no residual cutoff", iterations=[(8,*schedule[0][1:])])
    for n in range(1,9):
        prefix = [(min(n,4),*schedule[0][1:])]
        if n>4:
            prefix.append((n-4,*schedule[1][1:]))
        solve("HypoDD", f"schedule through {n}", iterations=prefix)

# Keep the original program order in both the geometry and acceptance records.
solutions = {(name, mode): solutions[name, mode]
             for name in ("GrowClust", "HypoDD", "HypoDD_LSQR", "GrowClust_kept", "HypoDD_kept")
             for mode in inputs}
for (name,mode), result in solutions.items():
    result.to_csv(OUT/f"{name}_{mode}.csv", index=False)
for filename, records in [("links",pair_support), ("controls",tests), ("warnings",notices),
                          ("selection_counts",selections), ("cluster_status",cluster_status)]:
    pd.DataFrame(records).to_csv(OUT/f"{filename}.csv", index=False)
pd.concat(merges).to_csv(OUT/"merges.csv", index=False)
pd.concat(iterations).to_csv(OUT/"iterations.csv", index=False)


# An input row retained after failed relocation cannot be a relative origin.
geometry, sizes = [], []
groups = {}
offsets = ["east", "north", "relative_depth"]
for (name, mode), result in solutions.items():
    r = result.set_index("event_id")
    moved = r[r.relocated]
    main = r.loc[collapse]
    counts = moved.groupby("cluster").size()
    if name in ("GrowClust", "HypoDD"):
        sizes.append(pd.DataFrame(dict(program=name, mode=mode,
            event=r.index.str.split("/").str[-1],
            members=r.cluster.map(counts).where(r.relocated, 0).astype(int))))
    members = moved[moved.cluster.eq(main.cluster)].copy() if main.relocated else moved.iloc[:0].copy()
    if name != "HypoDD_LSQR":
        model_check(name+" "+mode+" members", "≥6 including collapse", len(members), len(members)>=6)
    for col in offsets:
        members[col] = np.nan
    for eid, row in members.iterrows():
        metres, az, _ = gps2dist_azimuth(main.latitude, main.longitude, row.latitude, row.longitude)
        members.loc[eid, offsets] = [metres/1000*np.sin(np.radians(az)),
            metres/1000*np.cos(np.radians(az)), (row.depth-main.depth)/1000]
    members["paper_depth"] = (members.depth+3100)/1000
    groups[name, mode] = members
    # Keep every real subcluster for the descriptive comparison.
    for cluster, g in list(moved.groupby("cluster")) or [(None, moved)]:
        coords = list(zip(g.latitude, g.longitude))
        anchored = collapse in g.index
        geometry.append(dict(program=name, mode=mode, cluster=cluster, n=len(g),
            ids=" ".join(g.index), skipped=" ".join(r.index[~r.relocated]),
            horizontal_extent=max((distance(*a, *b) for a,b in combinations(coords, 2)), default=None),
            depth_range=(g.depth.max()-g.depth.min())/1000,
            in_interval=(g.depth/1000+3.1).between(.14,.85).sum(),
            max_delta_z=members.relative_depth.abs().max() if anchored else None,
            paper_horizontal_km=distance(main.latitude, main.longitude, dd.latitude, dd.longitude) if anchored else None,
            collapse_depth=main.depth/1000+3.1 if anchored else None))

pd.DataFrame(geometry).to_csv(OUT / "geometry.csv", index=False)
relative = pd.concat(groups, names=["program","mode"])
relative[offsets+["paper_depth"]].to_csv(OUT / "relative.csv")
changes = []
for name in ("GrowClust", "HypoDD", "HypoDD_LSQR", "GrowClust_kept", "HypoDD_kept"):
    a, b = groups[name,"catalog"], groups[name,"combined"]
    delta = (b[offsets]-a[offsets]).dropna()
    delta["horizontal"] = np.hypot(delta.east, delta.north)
    changes.append(delta.assign(program=name))
    if name != "HypoDD_LSQR":
        model_check(name+" common members", "≥6", len(delta), len(delta)>=6)
        model_check(name+" median relative shift (km)", "≤0.62",
                    delta.horizontal.median() if len(delta) else "0 comparable events",
                    len(delta)>=6 and delta.horizontal.median()<=.62)
changes = pd.concat(changes)
changes.to_csv(OUT / "changes.csv")
changes.groupby("program").horizontal.agg(["count","median"]).to_csv(OUT / "stability.csv")
for (name, mode), members in groups.items():
    if name != "HypoDD_LSQR":
        spread = members.relative_depth.abs().max()
        model_check(name+" "+mode+" maximum vertical offset (km)", "≤0.80",
                    spread if len(members)>1 else "0 comparable events", len(members)>1 and spread<=.8)

pd.concat(sizes).to_csv(FIG / "clusters.csv", index=False)
df.loc[df.cc.notna(), ["phase", "lag", "cc"]].assign(threshold=.6).to_csv(
    FIG / "delays.csv", index=False
)
kept = relative.reset_index()
kept = kept[kept.program.str.endswith("_kept")].copy()
kept["program"] = kept.program.str.removesuffix("_kept")
kept["event"] = kept.event_id.str.split("/").str[-1]
kept["limit"] = .8
kept[["program","mode","event","relative_depth","limit"]].to_csv(FIG/"offsets.csv", index=False)

# Keep the original story order and pair each counterfactual with its primary score.
suffix = " (collapse kept)"
extra = {r["criterion"].removesuffix(suffix):r for r in checks if r["criterion"].endswith(suffix)}
ordered = []
for r in checks:
    if not r["criterion"].endswith(suffix):
        ordered.append(r)
        if r["criterion"] in extra:
            ordered.append(extra.pop(r["criterion"]))
assert not extra and len(ordered)==len(checks)
save("acceptance", ordered)

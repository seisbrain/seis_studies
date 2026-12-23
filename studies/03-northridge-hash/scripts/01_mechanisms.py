# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Compare HASH solutions by minimum double-couple rotation."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import re
import seis.source.hash as hash
import seis.io as sio
from seis import source
import warnings
from seis import core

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


root=DATA/"hash"
controls=[(root/f"example{i}.inp").read_text().splitlines() for i in (1,2,3)]
models=[s for s in controls[1] if s.startswith("vz.")]
available=[s for s in models if (root/s).exists()]
# The story supplies vz.socal only. HASH v1.2 ships all five models; the runs ending in
# "_all" use them, beyond the story, and are reported but not scored.
story_models=["vz.socal"]
options=dict(n_trials=30,grid_spacing=5,max_mechanisms=500,bad_fraction=.1,
             cutoff_angle=45,min_multiple_probability=.25,legacy_hash_v12=True)
rev=hash.io.read_reversals(root/"scsn.reverse")
events,raw=hash.io.read_fpfit_phase(root/"north1.phase")
p=hash.io.apply_reversals(raw,events,rev)
flips=[(p.polarity!=raw.polarity).sum()]
p=p[p.polarity.isin(["positive","negative"]) & (p.weight<=1)]
counts=p.groupby("event_id",sort=False).size().reindex(events.event_id)
r=hash.focal_mechanisms_arrays(p.azimuth.to_numpy()%360,p.epicentral_distance.to_numpy(),
    p.polarity.map({"positive":1,"negative":-1}).to_numpy(int),p.onset.eq("impulsive").to_numpy(),
    np.r_[0,counts.cumsum()],takeoff=p.takeoff.to_numpy(),
    azimuth_sigma=p.azimuth_uncertainty.fillna(0).to_numpy(),
    takeoff_sigma=p.takeoff_uncertainty.fillna(0).to_numpy(),
    event_id=events.event_id.to_numpy(),max_output=300,max_station_distance=120000,**options)
rows=[]
for j,i in enumerate(r["solution_event"]):
    rows.append(dict(event_id=events.event_id.iloc[i],grade=str(r["solution_quality"][j]),
        n=r["n_polarities"][i],ratios=0,misfit=r["misfit_fraction"][j],
        **{k:r[k][j] for k in ("strike","dip","rake","probability")}))
solutions={"1":pd.DataFrame(rows)}

events,raw=hash.io.read_scedc_phase(root/"north2.phase")
fixed=hash.io.apply_reversals(raw,events,rev)
flips.append((fixed.polarity!=raw.polarity).sum())
cat=sio.read_events(root/"north2.phase")
cat=cat.replace(picks=cat.picks.assign(polarity=cat.picks.resource_id.map(fixed.set_index("resource_id").polarity)))
stations=hash.io.read_stations(root/"scsn.stations")
# Count conflicting repeated rows separately from the picks actually used.
with warnings.catch_warnings(record=True) as messages:
    warnings.simplefilter("always")
    core.channel_table(stations)
save("warnings",[str(w.message) for w in messages])
amp=hash.io.read_amplitudes(root/"north3.amp")
cor=hash.io.read_corrections(root/"north3.statcor")
assert cor.network.eq("XX").all()
# Historical CI short-period bands appear as E in observations and V in corrections.
amp["observed_channel"]=amp.channel
alias=amp.station.isin(["NHL","GRH","SMF","SYL"]) & amp.channel.str.startswith("E")
amp.loc[alias,"channel"]="V"+amp.loc[alias,"channel"].str[1:]
a=amp[amp.event_id.isin(events.event_id)].merge(cor.drop(columns="network"),on=["station","channel"],validate="m:1")
a=a[(a.p_amplitude.abs()>=3*a.p_noise)&(a.s_amplitude>=3*a.s_noise)&(a.p_amplitude!=0)].copy()
a["sp_ratio"]=a.s_amplitude/a.p_amplitude.abs()*10**(-a.correction)
a.to_csv(OUT/"ratios.csv",index=False)
for run in ("2","3","3_open","2_all","3_all"):
    kwargs=dict(max_station_distance=120000)
    if run[0]=="3":
        kwargs=dict(sp_ratios=a,min_observations=0,sp_noise=.3,max_station_distance=1000000)
    if run=="3_open":
        kwargs.update(max_azimuthal_gap=360,max_takeoff_gap=180)
    if run.endswith("_all") and len(available)<5:
        raise SystemExit(f"the five-model runs need HASH's five models; found {available}: rerun scripts/fetch_examples.sh")
    use=available if run.endswith("_all") else story_models
    result=hash.focal_mechanisms(cat,stations,[sio.read_velocity_model(root/f,vp_vs_ratio=1.73) for f in use],**options,**kwargs)
    fm=result.focal_mechanisms
    fm=fm[fm.preferred]
    rows=[]
    for f in fm.itertuples():
        comment=str(f.comments)
        match=re.search(r"S/P ratios (\d+)",comment)
        rows.append(dict(event_id=f.event_id,grade=f.quality,n=f.station_polarity_count,
            ratios=int(match[1]) if match else 0,
            sp_misfit=float(re.search(r"misfit ([0-9.]+)",comment)[1]) if match else np.nan,misfit=f.misfit,probability=f.probability,
            strike=f.strike_1,dip=f.dip_1,rake=f.rake_1,comment=comment))
    solutions[run]=pd.DataFrame(rows)
positions=stations.merge(fixed[["network","station","channel"]].drop_duplicates())
positions=positions.drop_duplicates()
positions[positions.duplicated(["network","station","channel"],keep=False)].to_csv(OUT/"positions.csv",index=False)
save("inputs",dict(controls=controls,models=story_models,models_all=available,reversals=flips,settings=options,
    vp_vs=1.73,ratio_max_distance=1000000,open_gaps=[360,180],alias_rows=alias.sum(),
    station_rows=len(stations),seed=0))
summaries=[]
plot = []
for run, s in solutions.items():
    ref=[]
    for line in (root/f"example{run[0]}.out").read_text().splitlines():
        x=line.split()
        ref.append(dict(event_id=x[0],ref_strike=float(x[21]),ref_dip=float(x[22]),ref_rake=float(x[23]),
            ref_n=int(x[26]),ref_misfit=int(x[27])/100,ref_grade=x[28],ref_probability=int(x[29])/100,
            ref_ratios=int(x[31]) if run.startswith("3") else 0,
            ref_sp_misfit=int(x[32])/100 if run.startswith("3") else np.nan))
    reference=pd.DataFrame(ref).sort_values("ref_probability",ascending=False)
    reference["secondary"]=reference.duplicated("event_id")
    preferred=s.sort_values("probability",ascending=False).drop_duplicates("event_id")
    df=reference.merge(preferred,on="event_id",how="left")
    df["rotation"]=[source.kagan_angle(f.strike,f.dip,f.rake,f.ref_strike,f.ref_dip,f.ref_rake)
                    if pd.notna(f.strike) else np.nan for f in df.itertuples()]
    df.to_csv(OUT/f"example{run}.csv",index=False)
    df=df[~df.secondary]
    rot=df.rotation
    med,tail=(10,25) if run=="1" else (15,35)
    summaries.append(dict(run=run,solutions=rot.count(),median=rot.median(),largest=rot.max(),
        positive_rake=df.rake.between(0,180).sum(),polarities=df.n.sum(),ratios=df.ratios.sum(),
        median_misfit=df.misfit.median(),**{grade:df.grade.eq(grade).sum() for grade in "ABCD"},
        **{"reference_"+grade:df.ref_grade.eq(grade).sum() for grade in "ABCD"},
        within_tail=rot.le(tail).sum()))
    if run.endswith("_all"):
        continue
    plot.append(pd.DataFrame(dict(run=run, rank=np.arange(1, len(rot) + 1),
                                  rotation=rot.sort_values().to_numpy(), limit=tail)))
    if run=="3_open":
        continue
    def score(metric,limit,value,ok):
        check("Example "+run+" "+metric,limit,value,ok,"Preferred solutions joined by event ID")
    score("solutions","24",rot.count(),rot.count()==24)
    if run=="1":
        score("exact polarity counts","24",df.n.eq(df.ref_n).sum(),df.n.eq(df.ref_n).all())
    score("median rotation (°)",f"≤{med}",rot.median(),rot.median()<=med)
    score("tail",f"≥22 within {tail}°",rot.le(tail).sum(),rot.le(tail).sum()>=22)
    if run=="3":
        score("exact S/P counts","24",df.ratios.eq(df.ref_ratios).sum(),df.ratios.eq(df.ref_ratios).all())
pd.DataFrame(summaries).to_csv(OUT/"summary.csv",index=False)
check("Full model ensemble for examples 2 and 3","5",len(story_models),len(story_models)==5,"The story supplies vz.socal only")
pd.concat(plot).to_csv(FIG / "rotations.csv", index=False)
save("acceptance", checks)

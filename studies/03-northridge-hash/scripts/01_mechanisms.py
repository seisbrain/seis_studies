# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Compare HASH solutions by minimum double-couple rotation."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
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
options=dict(n_trials=30,bad_fraction=.1,settings=dict(dang=5,nmax0=500,cangle=45,prob_max=.25))
rev=hash.io.read_reversals(root/"scsn.reverse")
flips=[]


def read_phases(path,format):
    """The catalog of a phase file, its polarities reversed as scsn.reverse says."""
    cat=sio.read_events(path,format)
    polarity=hash.io.apply_reversals(cat.picks,cat.origins,rev).polarity
    flips.append((polarity!=cat.picks.polarity).sum())
    return cat.replace(picks=cat.picks.assign(polarity=polarity))


def rows(result):
    """The solutions of HASH, one row each."""
    fm=result.catalog.focal_mechanisms
    ratios=fm.comments.astype(str).str.extract(r"S/P ratios (\d+)")[0].fillna("0").astype(int)
    return pd.DataFrame(dict(event_id=fm.event_id,grade=fm.quality,n=fm.station_polarity_count,ratios=ratios,
        sp_misfit=fm.sp_misfit,misfit=fm.misfit,probability=fm.probability,strike=fm.strike_1,dip=fm.dip_1,rake=fm.rake_1))


# Example 1's rays come with the picks. The file gives them errors of 10 degrees (takeoff angle) and 1
# degree (azimuth), and in three events none: HASH takes those rays as they are, which is one trial.
example1=read_phases(root/"north1.phase","hash.fpfit_phase")
arrivals=example1.arrivals
assert arrivals.takeoff_angle_uncertainty.isna().groupby(arrivals.event_id).nunique().eq(1).all()
exact=arrivals.event_id[arrivals.takeoff_angle_uncertainty.isna()].unique()
varied=example1.events.event_id[~example1.events.event_id.isin(exact)]
solutions={"1":pd.concat([
    rows(hash.legacy.focal_mechanisms(example1.select(varied),max_station_distance=120000,
        **options|dict(settings=options["settings"]|dict(sazi=1)))),
    rows(hash.legacy.focal_mechanisms(example1.select(exact),max_station_distance=120000,
        **options|dict(n_trials=1)))],ignore_index=True)}

cat=read_phases(root/"north2.phase","hash.scedc_phase")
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
a=amp[amp.event_id.isin(cat.events.event_id)].merge(cor.drop(columns="network"),on=["station","channel"],validate="m:1")
a=a[(a.p_amplitude.abs()>=3*a.p_noise)&(a.s_amplitude>=3*a.s_noise)&(a.p_amplitude!=0)].copy()
a["sp_ratio"]=a.s_amplitude/a.p_amplitude.abs()*10**(-a.correction)
a.to_csv(OUT/"ratios.csv",index=False)
for run in ("2","3","3_open","2_all","3_all"):
    kwargs=dict(max_station_distance=120000)
    if run[0]=="3":
        kwargs=dict(sp_ratios=a[["event_id","network","station","sp_ratio"]],min_picks=0,max_station_distance=1000000)
    if run=="3_open":
        kwargs.update(max_azimuthal_gap=360,max_takeoff_gap=180)
    if run.endswith("_all") and len(available)<5:
        raise SystemExit(f"the five-model runs need HASH's five models; found {available}: rerun scripts/fetch_examples.sh")
    use=available if run.endswith("_all") else story_models
    velocity=[sio.read_velocity_model(root/f,"hash.velocity") for f in use]
    solutions[run]=rows(hash.legacy.focal_mechanisms(cat,stations,velocity,**options,**kwargs))
positions=stations.merge(cat.picks[["network","station","channel"]].drop_duplicates())
positions=positions.drop_duplicates()
positions[positions.duplicated(["network","station","channel"],keep=False)].to_csv(OUT/"positions.csv",index=False)
save("inputs",dict(controls=controls,models=story_models,models_all=available,reversals=flips,settings=options,
    ratio_max_distance=1000000,open_gaps=[360,180],alias_rows=alias.sum(),
    station_rows=len(stations),seed=0,example1_events_without_errors=list(exact)))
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

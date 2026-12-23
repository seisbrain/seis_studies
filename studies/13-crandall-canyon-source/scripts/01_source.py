# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Compare local magnitudes, spectral fits and shaking across the mine sequence."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
from scipy.signal import butter,sosfiltfilt
import obsplus
import obspy
from seis import core
from seis.core import velocity
import seis
from seis import source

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

model=velocity.layered_model([0.],[6100.],[3500.])
response=dict(output="VEL",pre_filt=(.15,.3,16,19),water_level=60)
band=dict(freqmin=.3,freqmax=16,corners=4)
all_records=ds.waveform_client.get_waveforms()
peaks=[]
fits=[]
magnitudes=[]
wood_peaks=[]
windows=[]
for e in cat:
    eid=str(e.resource_id)
    o=e.preferred_origin()
    records=obspy.Stream([tr for tr in all_records if tr.stats.starttime<=o.time<=tr.stats.endtime])
    raw=seis.spool(records)
    clipped=source.clipped_traces(raw)
    vel=raw.remove_response(inv,**response).pass_filter(time=(band["freqmin"],band["freqmax"]),corners=band["corners"]).load()
    independent=records.copy().remove_response(inv,**response)
    for tr in independent:
        # SciPy's zero-phase filter pads the ends of a record as seis's does; ObsPy's does not.
        tr.data=sosfiltfilt(butter(band["corners"],[band["freqmin"],band["freqmax"]],"band",output="sos",
                                   fs=tr.stats.sampling_rate),tr.data)
    motion=source.peak_ground_motion(vel)
    for r in motion.itertuples():
        seed=".".join([r.network,r.station,r.location,r.channel])
        tr=independent.select(id=seed)[0]
        j=abs(tr.data).argmax()
        expected=abs(tr.data[j])
        sample=(r.time.value-tr.stats.starttime.ns)*1e-9*tr.stats.sampling_rate
        peaks.append(dict(event_id=eid,network=r.network,station=r.station,channel=r.channel,
            component=r.channel[-1],time=r.time,ppv=r.peak,reference=expected,
            reference_index=j,relative=abs(r.peak-expected)/expected,sample_error=abs(sample-j)))
    # Require both phases at a recorded station, matching by network and station.
    first=selected[eid]
    keep={}
    for n,s in sorted(set(zip(clipped.network,clipped.station))):
        if (n,s,"P") in first and (n,s,"S") in first:
            keep[n,s]={ph:first[n,s,ph].time for ph in "PS"}
            windows.append(dict(event_id=eid,network=n,station=s,
                p=str(keep[n,s]["P"]),s=str(keep[n,s]["S"])))
    event=obspy.core.event.Event(resource_id=eid,origins=[obspy.core.event.Origin(
        time=o.time,latitude=o.latitude,longitude=o.longitude,depth=o.depth)])
    event.preferred_origin_id=event.origins[0].resource_id
    event.picks=[p for (n,s,ph),p in first.items() if (n,s) in keep]
    sample_cat=obspy.Catalog([event])
    clean=seis.Spool([vel.select(network=r.network,station=r.station,location=r.location,channel=r.channel)[0]
                      for r in clipped.itertuples() if not r.clipped and (r.network,r.station) in keep])
    wa=source.wood_anderson(clean)
    local=source.local_magnitudes(sample_cat,inv,wa)[0]
    for amp in local.amplitudes:
        wood_peaks.append(dict(event_id=eid,seed=amp.waveform_id.get_seed_string(),
            displacement=amp.generic_amplitude))
    m=next((m for m in local.magnitudes if str(m.method_id).endswith("/ML")),None)
    magnitudes.append(dict(event_id=eid,ml=m.mag if m else np.nan,
        ml_stations=m.station_count if m else 0,uuss=reference.loc[eid,"ml"],
        sites=len(keep),clipped=clipped.clipped.sum()))
    spec=source.spectra(sample_cat,clean,phase="S",window_length=5,signal_pre_time=1,
        noise_pre_time=6,freqmin=.5,freqmax=14)
    fit=source.fit_spectra(sample_cat,inv,model,spec,weighting="noise",density=2500,
        free_surface=2,s_radiation=.62,geometric_spreading="r_power_n",spreading_exponent=1,
        fc_min=.5,fc_max=14,t_star_min=.001,t_star_max=.25)
    fits.append(fit)
    if eid==collapse:
        collapse_data=(o,clean.to_obspy(),keep)
pd.DataFrame(wood_peaks).to_csv(OUT/"wood_anderson.csv",index=False)
save("settings",dict(response=response,band=dict(**band,zerophase=True),ml_window=15,noise_pre=6,signal_pre=1,
    window=5,band_fit=[.5,14],t_star=[.001,.25],vp=6100,vs=3500,density=2500,
    radiation=.62,free_surface=2,spreading_exponent=1,radius_constant=.3724,
    weak_snr=3,scaling_MPa=[.1,1,10],reference="SourceSpec 1.8 TNC"))
ppv=pd.DataFrame(peaks)
ppv.to_csv(OUT/"peaks.csv",index=False)
ppv.loc[ppv.groupby(["event_id","network","station"]).ppv.idxmax()].sort_values(
    ["event_id","ppv"],ascending=[True,False]).to_csv(OUT/"station_peaks.csv",index=False)
pd.DataFrame(windows).to_csv(OUT/"windows.csv",index=False)
all_fits=pd.concat(fits,ignore_index=True)
used=source.averaged_fits(all_fits)

params=source.source_parameters(all_fits)
events=pd.DataFrame(magnitudes).merge(params,how="left",on="event_id")

print(events[["event_id","ml","ml_stations","sites","clipped","mw","fc","stress_drop","energy"]].to_string(index=False))

def sourcespec_fits(origin, stream, times, work):
    """Run the external SourceSpec command with corrected miniSEED and QuakeML."""
    import re
    import yaml
    import os
    import subprocess
    from obspy.core.event import Event, Origin, Pick

    default = STUDY / ".venv-sourcespec/bin/source_spec"
    cmd = Path(os.environ.get("SOURCESPEC", default)).absolute()
    # Use the console script's own environment in isolated mode.
    cli = [cmd.with_name("python"), "-I", "-B", cmd]
    subprocess.run([*cli, "-S"], cwd=work, check=True)
    config = work / "source_spec.conf"
    options = dict(correct_instrumental_response=False, trace_units="vel",
        vp_tt=6.1, vs_tt=3.5, p_arrival_tolerance=10, s_arrival_tolerance=10,
        vp_source="6.1,", vs_source="3.5,", rho_source="2500,",
        vp_stations=6.1, vs_stations=3.5, rho_stations=2500,
        noise_pre_time=6, signal_pre_time=1, win_length=5, wave_type="S",
        clipping_detection_algorithm="none", bp_freqmin_broadb=.05, bp_freqmax_broadb=19,
        freq1_broadb=.5, freq2_broadb=14, fc_min_max="0.5, 14",
        t_star_min_max="0.001, 0.25", weighting="noise", inv_algorithm="TNC",
        free_surface_amplification=2, rps=.62, geom_spread_model="r_power_n",
        geom_spread_n_exponent=1, plot_save=False, plot_show=False, html_report=False)
    lines = config.read_text().splitlines()
    for key, value in options.items():
        i, = [i for i, line in enumerate(lines) if line.startswith(key + " =")]
        lines[i] = f"{key} = {value}"
    config.write_text("\n".join(lines)+"\n")
    quake = Event(resource_id=collapse, origins=[Origin(time=origin.time, depth=origin.depth,
                  latitude=origin.latitude, longitude=origin.longitude)])
    quake.preferred_origin_id = quake.origins[0].resource_id
    for (net, sta), phases in times.items():
        for phase, time in phases.items():
            quake.picks.append(Pick(time=time, phase_hint=phase, waveform_id=selected[collapse][net, sta, phase].waveform_id))
    obspy.Catalog([quake]).write(str(work/"event.xml"), format="QUAKEML")
    check_event = obspy.read_events(str(work/"event.xml"))[0]
    def pick_times(event):
        return sorted((p.waveform_id.get_seed_string(), p.phase_hint, p.time.ns)
                      for p in event.picks)
    assert pick_times(check_event) == pick_times(quake)
    inv.write(str(work/"stations.xml"), format="STATIONXML")
    stream.write(str(work/"vel.mseed"), format="MSEED", encoding="FLOAT64", reclen=4096)
    copy = obspy.read(str(work/"vel.mseed"))
    records = []
    for tr in stream:
        readback = copy.select(id=tr.id)[0]
        assert readback.stats.sampling_rate == tr.stats.sampling_rate
        np.testing.assert_array_equal(readback.data, tr.data)
        assert abs(readback.stats.starttime-tr.stats.starttime) <= 1e-6
        records.append(dict(seed=tr.id, samples=len(tr), rate=tr.stats.sampling_rate,
                            max_sample_difference=float(abs(tr.data-readback.data).max()),
                            start_difference=readback.stats.starttime-tr.stats.starttime))
    subprocess.run([*cli, "-c", config.name, "-q", "event.xml", "-w", "stations.xml",
                    "-t", "vel.mseed", "-o", "out"], cwd=work, check=True)

    result, = (work/"out").glob("*/*.ssp.yaml")
    log = result.with_suffix(".log").read_text()
    for record in records:
        for ph in "PS":
            record[ph+"_found"] = f"{record['seed']}: found {ph} pick" in log
            assert record[ph+"_found"], (record["seed"], ph)
    pd.DataFrame(records).to_csv(OUT / "sourcespec_input.csv", index=False)
    report = yaml.safe_load(result.read_text())
    versions = dict(re.findall(r"(\w+) version: ([\d.]+)", log))
    assert str(report["run_info"]["SourceSpec_version"]) == "1.8"
    info = report["event_info"]
    assert str(info["event_id"]) == collapse.split("/")[-1]
    assert (info["vp_in_km_s"], info["vs_in_km_s"], info["rho_in_kg_m3"]) == (6.1, 3.5, 2500)
    save("sourcespec_status", dict(versions=versions, settings=options, input_stations=len(times),
        traces=len(records), picks=len(quake.picks), picks_roundtrip=True, exit_code=0, output_stations=len(report["station_parameters"])))

    def number(field):
        # SourceSpec 1.8 can write the NumPy 2 representation as YAML text.
        value = str(field["value"])
        if value.startswith("np.float64(") and value.endswith(")"):
            value = value.removeprefix("np.float64(").removesuffix(")")
        return float(value)

    rows = []
    for seed, station in report["station_parameters"].items():
        net, sta, loc, channel = seed.split(".")
        rows.append(dict(network=net, station=sta, reference_seed=seed,
                         reference_mw=number(station["Mw"]), reference_fc=number(station["fc"]),
                         reference_t_star=number(station["t_star"])))
    return pd.DataFrame(rows)


# Intermediates include local paths. Publish only the validated numerical results.
scratch = STUDY / "tmp"
scratch.mkdir(exist_ok=True)
with TemporaryDirectory(prefix="sourcespec-", dir=scratch) as work:
    ss = sourcespec_fits(*collapse_data, Path(work))
ss.to_csv(OUT / "sourcespec.csv", index=False)

# Independent Brune calculation in SI, using the documented rounded S constant.
k=.3724
moment=10**(1.5*used.mw+9.1)
stress=7/16*moment/(k*3500/used.fc)**3
used["stress_error"]=(used.stress_drop/stress-1).abs()
used["weak"]=used.snr.lt(3)
used["boundary"]=used.status.isin([3,4]) | np.isclose(used.t_star,.001) | np.isclose(used.t_star,.25)
used.to_csv(OUT/"fits.csv",index=False)
events["ml_error"]=events.ml-events.uuss
for label,drop in [("low",1e5),("central",1e6),("high",1e7)]:
    events[label]=k*3500*(16*drop/(7*10**(1.5*events.mw+9.1)))**(1/3)
events["inside"]=events.fc.between(events.low,events.high)
events.to_csv(OUT/"events.csv",index=False)
common=used[(used.event_id==collapse)&(used.status==0)].merge(ss,on=["network","station"],validate="1:1")
common["mw_difference"]=(common.mw-common.reference_mw).abs()
common["t_difference"]=(common.t_star-common.reference_t_star).abs()
common["ratio"]=np.maximum(common.fc/common.reference_fc,common.reference_fc/common.fc)
common.to_csv(OUT/"comparison.csv",index=False)
common[["network", "station", "mw", "reference_mw", "fc", "reference_fc",
        "t_star", "reference_t_star"]].sort_values(["network", "station"]).to_csv(
    FIG / "comparison.csv", index=False)
for metric in ("ml","mw","fc","stress_drop","energy"):
    valid=np.isfinite(events[metric])
    if metric not in ("ml","mw"):
        valid &= events[metric]>0
    check("Events with usable "+metric,"8",valid.sum(),valid.sum()==8,
        "Finite magnitude" if metric in ("ml","mw") else "Finite and positive")
n=int(events[["ml_stations","mw_stations","fc_count","stress_drop_count","energy_stations"]].min().min())
check("Minimum contributing stations","≥2",n,n>=2,"Smallest retained count across the event estimates")
err=events.ml_error.abs().median()
check("Median absolute ML error","≤0.30",err,err<=.30,"Origin-linked UUSS ml")

# Ford et al. (2008) moment-tensor result, quoted in Pechmann et al. (2008), p. 10.
mw = events.loc[events.event_id == collapse, "mw"].item()
mw_error = abs(mw - 4.1)
save("literature", dict(event=collapse, ford_mw=4.1, pechmann_ml=3.9, pechmann_mc=4.5,
    fitted_mw=mw, absolute_difference=mw_error))
check("Literature Mw difference", "≤0.30", mw_error, mw_error <= .30,
      "Collapse moment-tensor Mw from Ford et al. (2008), quoted by Pechmann et al.")
check("Common SourceSpec stations", "≥3", len(common),
      len(common) >= 3, "Matched network and station")
for label, x, limit in [("Mw difference", common.mw_difference, .1),
                        ("t* difference (s)", common.t_difference, .01),
                        ("fc ratio", common.ratio, 1.25)]:
    value = x.median() if len(common) >= 3 else None
    check("Median " + label, f"≤{limit}", value, value <= limit if value is not None else None,
          "Absolute differences or larger divided by smaller")

worst=used.stress_error.max()
check("Relative stress drop error","≤1e-6",worst,worst<=1e-6,"All finite station fits")
check("Corners in scaling range","≥6",events.inside.sum(),events.inside.sum()>=6,"0.1–10 MPa at fitted Mw")
others=events[events.event_id!=collapse].fc.median()
fc=events.loc[events.event_id==collapse,"fc"].item()
check("Collapse corner (Hz)",f"<{others:.6g}",fc,fc<others,"Median of seven other event corners")
for label,col,limit in [("PPV relative error","relative",1e-6),("Peak time error (samples)","sample_error",1)]:
    v=ppv[col].max()
    check(label,f"≤{limit}",v,v<=limit,"SciPy filtering and direct absolute maxima")
ok=ppv[ppv.relative.le(1e-6)&ppv.sample_error.le(1)]
check("Passing trace coverage","≥12",len(ok),len(ok)>=12,"All checked records")
check("Network coverage","2",ok.network.nunique(),ok.network.nunique()==2,"UU and TA")
check("Component coverage","3",ok.component.nunique(),ok.component.nunique()==3,"Z, N and E")


plot = events.sort_values("mw")[["event_id", "mw", "fc", "low", "central", "high"]].copy()
plot["collapse"] = plot.pop("event_id") == collapse
plot.to_csv(FIG / "scaling.csv", index=False)
top = ppv[ppv.event_id == collapse].groupby(["network", "station"]).ppv.max().sort_values()
(1000 * top).rename("mm_per_s").to_csv(FIG / "shaking.csv")

save("acceptance", checks)

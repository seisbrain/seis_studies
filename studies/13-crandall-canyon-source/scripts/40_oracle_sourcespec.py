# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles, stage by stage on seis's own output from the stage before, then end to end.

- Magnitudes and spectra: SourceSpec 1.8 (Satriano), whose method seis's `source` module follows,
  its functions called as seis's oracle tests call them (scripts/sourcespec_oracle.py) on the
  windows seis cut, the spectra and weights seis fitted, and seis's fitted station values.
- Wood-Anderson records and response removal: ObsPy 1.5.2, the reference of seis's tests for them;
  the zero-phase filter: SciPy's `sosfiltfilt`, which pads the ends of a record as seis's does.
- End to end on every event: SourceSpec's own command (scripts/sourcespec_capture.py), on seis's
  corrected velocity as scripts/01_source.py runs it on the collapse, and on the original files.

Run after scripts/01_source.py: seis is rerun as that script runs it and must reproduce the
results it wrote exactly. The settings given to each oracle are in results/oracle_comparison.json.
"""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import obsplus
import obspy
import pandas as pd
import yaml
from obspy.signal.invsim import WOODANDERSON, simulate_seismometer
from scipy.signal import butter, sosfiltfilt
import seis
from seis import source

sys.path.insert(0, str(Path(__file__).parent))
import sourcespec_oracle as sso  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
warnings.simplefilter("ignore")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


settings = json.loads((OUT / "settings.json").read_text())
response, band = settings["response"], settings["band"]
response["pre_filt"] = tuple(response["pre_filt"])

# --- seis, as scripts/01_source.py runs it -----------------------------------------------------
ds = obsplus.load_dataset("crandall_test")
inv = ds.station_client
cat = ds.event_client.get_events()
cat.events.sort(key=lambda e: e.preferred_origin().time)
selected = {}
for e in cat:
    first = {}
    for p in sorted(e.picks, key=lambda p: p.time):
        w = p.waveform_id
        n, s = w.network_code, w.station_code
        active = bool(inv.select(network=n, station=s, time=p.time).get_contents()["stations"])
        key = (n, s, p.phase_hint[0])
        if (p.evaluation_status != "rejected" and p.phase_hint in {"P", "Pb", "Pg", "Pn", "S", "Sb", "Sg", "Sn"}
                and active and key not in first):
            first[key] = p
    selected[str(e.resource_id)] = first
model = seis.LayeredModel(depth_min=[0.], vp=[6100.], vs=[3500.])
FIT = dict(density=2500, free_surface=2, radiation=.62, fc_min=.5, fc_max=14, t_star_min=.001, t_star_max=.25)
all_records = ds.waveform_client.get_waveforms()
runs = {}
for e in cat:
    eid = str(e.resource_id)
    o = e.preferred_origin()
    records = obspy.Stream([tr for tr in all_records if tr.stats.starttime <= o.time <= tr.stats.endtime])
    raw = seis.spool(records)
    clipped = source.clipped_traces(raw)
    unfiltered = raw.remove_response(inv, **response).load()
    vel = unfiltered.pass_filter(time=(band["frequency_min"], band["frequency_max"]), corners=band["corners"]).load()
    first = selected[eid]
    keep = {(n, s) for n, s in set(zip(clipped.network, clipped.station))
            if (n, s, "P") in first and (n, s, "S") in first}
    event = obspy.core.event.Event(resource_id=eid, origins=[obspy.core.event.Origin(
        time=o.time, latitude=o.latitude, longitude=o.longitude, depth=o.depth)])
    event.preferred_origin_id = event.origins[0].resource_id
    event.picks = [p for (n, s, ph), p in first.items() if (n, s) in keep]
    sample_cat = obspy.Catalog([event])
    clean = seis.Spool([vel.select(network=r.network, station=r.station, location=r.location, channel=r.channel)[0]
                        for r in clipped.itertuples() if not r.clipped and (r.network, r.station) in keep])
    wa = source.wood_anderson(clean)
    local = source.local_magnitudes(sample_cat, inv, wa).catalog[0]
    spec = source.spectra(sample_cat, clean, phase="S", window_length=5, pre=1, frequency_min=.5,
                          frequency_max=14, settings={"noise_pre_time": 6})
    fit = source.fit_spectra(sample_cat, inv, model, spec, **FIT)
    # (The oracles work on ObsPy's traces of seis's samples.)
    records, unfiltered, vel, clean_traces, wa = (
        s.sort() for s in (records, *(s.to_obspy() for s in (unfiltered, vel, clean, wa))))
    runs[eid] = dict(origin=o, records=records, unfiltered=unfiltered, vel=vel, clean=clean_traces, wa=wa, keep=keep,
                     spool=clean, catalog=sample_cat, local=local, spec=spec, fit=fit)
all_fits = pd.concat([r["fit"] for r in runs.values()], ignore_index=True)
params = source.source_parameters(all_fits)

# The same seis, the same results as the study's.
study_fits = pd.read_csv(OUT / "fits.csv")
for c in ("mw", "fc", "t_star", "stress_drop", "energy", "status"):
    assert np.array_equal(all_fits[c].to_numpy(), study_fits[c].to_numpy(), equal_nan=True), c
study_events = pd.read_csv(OUT / "events.csv")
for c in ("mw", "fc", "stress_drop", "energy"):
    assert np.array_equal(params[c].to_numpy(), study_events[c].to_numpy(), equal_nan=True), c
amps = pd.DataFrame([dict(event_id=eid, seed=a.waveform_id.get_seed_string(), displacement=a.generic_amplitude)
                     for eid, r in runs.items() for a in r["local"].amplitudes])
assert amps.equals(pd.read_csv(OUT / "wood_anderson.csv")[amps.columns].astype(amps.dtypes))
ml = {eid: next(m for m in r["local"].magnitudes if str(m.method_id).endswith("/ML")).mag for eid, r in runs.items()}
assert [ml[e] for e in study_events.event_id] == study_events.ml.tolist()

# --- Local magnitudes: ObsPy's Wood-Anderson, SourceSpec's formula and average -----------------
cfg = sso.config(
    wave_type="S", weighting="noise", inv_algorithm="TNC", fc_min_max=[.5, 14], t_star_min_max=[.001, .25],
    free_surface_amplification=2.0, rps=.62, geom_spread_model="r_power_n", geom_spread_n_exponent=1.0,
    event=sso.AttributeDict(hypocenter=sso.AttributeDict(vp=6.1, vs=3.5, rho=2500.0)))
wa_rows, amp_rows, station_ml = [], [], []
for eid, r in runs.items():
    oracle_wa = {}
    for tr, ours in zip(r["clean"], r["wa"]):
        theirs = simulate_seismometer(np.array(tr.data, dtype=np.float64), tr.stats.sampling_rate,
                                      paz_simulate=WOODANDERSON, taper=False, zero_mean=False, pitsasim=False)
        oracle_wa[tr.id] = (tr, theirs)
        d = abs(np.asarray(ours.data) - theirs)
        wa_rows.append(dict(event_id=eid, seed=tr.id, samples=len(theirs), identical=int((d == 0).sum()),
                            relative=float(d.max() / abs(theirs).max())))
    distances = r["fit"].set_index(["network", "station"]).distance
    sm = {s.amplitude_id.id: s for s in r["local"].station_magnitudes}
    channel_ml = []
    for a in r["local"].amplitudes:
        tr, theirs = oracle_wa[a.waveform_id.get_seed_string()]
        # seis's window: from 1 s before the pick for 15 s, in seconds from the trace's start.
        rate = tr.stats.sampling_rate
        start = (a.time_window.reference.ns - round(a.time_window.begin * 1e9) - tr.stats.starttime.ns) / 1e9
        i0 = sso.sample(start, rate)
        i1 = sso.sample(start + a.time_window.begin + a.time_window.end, rate)
        i0, i1 = max(i0, 0), min(i1, len(theirs) - 1)  # seis's rule: the window, inside the trace
        peak = float(abs(theirs[i0:i1 + 1]).max())
        at = i0 + int(abs(theirs[i0:i1 + 1]).argmax())
        n, s = a.waveform_id.network_code, a.waveform_id.station_code
        oracle_ml = float(sso.local_magnitude(a.generic_amplitude, distances[n, s]))
        seis_ml = sm[a.resource_id.id].mag
        amp_rows.append(dict(event_id=eid, seed=a.waveform_id.get_seed_string(), amplitude=a.generic_amplitude,
                             oracle_amplitude=peak, relative=abs(a.generic_amplitude - peak) / peak,
                             peak_at_window_edge=at in (i0, i1), ml=seis_ml, oracle_ml=oracle_ml,
                             ml_difference=abs(seis_ml - oracle_ml)))
        channel_ml.append((n, s, seis_ml))
    stations = pd.DataFrame(channel_ml, columns=["network", "station", "ml"]).groupby(
        ["network", "station"], sort=False).ml.mean()
    value, nobs = sso.mean_local_magnitude(stations.to_numpy(), cfg)
    event_ml = next(m for m in r["local"].magnitudes if str(m.method_id).endswith("/ML"))
    station_ml.append(dict(event_id=eid, ml=event_ml.mag, oracle_ml=value, stations=event_ml.station_count,
                           oracle_stations=nobs, difference=abs(event_ml.mag - value)))
wa_rows, amp_rows, station_ml = map(pd.DataFrame, (wa_rows, amp_rows, station_ml))
wa_rows.to_csv(OUT / "oracle_wood_anderson.csv", index=False)
amp_rows.to_csv(OUT / "oracle_amplitudes.csv", index=False)
station_ml.to_csv(OUT / "oracle_ml.csv", index=False)

# --- Spectra, fits, energies and averages: SourceSpec on seis's input of each stage -------------
coords = {(n.code, s.code): (s.latitude, s.longitude, s.elevation) for n in inv for s in n}
events = {eid: (r["origin"].latitude, r["origin"].longitude) for eid, r in runs.items()}
windows, groups, fits, energies, smoothing = [], [], [], [], []
for eid, r in runs.items():
    w, g, objects, check = sso.spectra(r["spec"], r["clean"], frequency_min=.5, frequency_max=14, taper=.05,
                                       smooth_width=.2)
    windows.append(w)
    groups.append(g)
    smoothing.append(check)
    f = sso.fits(r["spec"], r["fit"], cfg, events=events, stations=coords, phase="S")
    en = sso.energies(r["fit"], objects, cfg, phase="S")
    en = pd.concat([en, sso.trapezoid_energy(r["spec"], r["fit"], cfg, phase="S")], axis=1)
    fits.append(f)
    energies.append(en)
windows, groups, fits, energies = (pd.concat(x, ignore_index=True) for x in (windows, groups, fits, energies))
windows.to_csv(OUT / "oracle_windows.csv", index=False)
groups.to_csv(OUT / "oracle_spectra.csv", index=False)
fits["mw_difference"] = (fits.mw - fits.oracle_mw).abs()
fits["fc_relative"] = (fits.fc - fits.oracle_fc).abs() / fits.oracle_fc
fits["t_star_difference"] = (fits.t_star - fits.oracle_t_star).abs()
fits["misfit_ratio"] = fits.misfit_seis / fits.misfit_oracle
fits.to_csv(OUT / "oracle_fits.csv", index=False)
energies["relative"] = (energies.energy - energies.oracle_energy).abs() / energies.oracle_energy
energies["trapezoid_relative"] = (energies.energy - energies.trapezoid_energy).abs() / energies.trapezoid_energy
# The two parts of difference 11: seis's rule over SourceSpec's band, and where seis's integral ends.
energies["whole_band_relative"] = ((energies.trapezoid_energy_whole_band - energies.oracle_energy).abs()
                                   / energies.oracle_energy)
energies["end_relative"] = ((energies.trapezoid_energy - energies.trapezoid_energy_whole_band).abs()
                            / energies.trapezoid_energy_whole_band)
energies.to_csv(OUT / "oracle_energies.csv", index=False)
avg = sso.averages(all_fits, cfg).merge(params, on="event_id")
avg.to_csv(OUT / "oracle_averages.csv", index=False)

# --- SourceSpec end to end on every event, with its intermediates -------------------------------
# Two runs of SourceSpec's own `source_spec` command per event (unchanged; scripts/sourcespec_capture.py
# keeps what it computes on the way), in SourceSpec's own environment:
# - "velocity": as 01_source.py's `sourcespec_fits` runs it on the collapse, on seis's corrected
#   velocity traces (a like-for-like check of the source analysis), which for the collapse must
#   reproduce results/sourcespec.csv;
# - "original": on the original files, the dataset's miniSEED counts and StationXML, with
#   SourceSpec's own response correction, filter (the study's 0.3-16 Hz band) and clipping check.
# Both with the selected picks and the settings of 01_source.py, listed in `OPTIONS`.
COLLAPSE = "smi:local/248839"
DATA = STUDY / "data/obsplus/crandall_test"
command = Path(os.environ.get("SOURCESPEC", STUDY / ".venv-sourcespec/bin/source_spec")).absolute()
cli = [str(command.with_name("python")), "-I", "-B"]
OPTIONS = dict(correct_instrumental_response=False, trace_units="vel",
               vp_tt=6.1, vs_tt=3.5, p_arrival_tolerance=10, s_arrival_tolerance=10,
               vp_source="6.1,", vs_source="3.5,", rho_source="2500,",
               vp_stations=6.1, vs_stations=3.5, rho_stations=2500,
               noise_pre_time=6, signal_pre_time=1, win_length=5, wave_type="S",
               clipping_detection_algorithm="none", bp_freqmin_broadb=.05, bp_freqmax_broadb=19,
               freq1_broadb=.5, freq2_broadb=14, fc_min_max="0.5, 14",
               t_star_min_max="0.001, 0.25", weighting="noise", inv_algorithm="TNC",
               free_surface_amplification=2, rps=.62, geom_spread_model="r_power_n",
               geom_spread_n_exponent=1, plot_save=False, plot_show=False, html_report=False)
ORIGINAL = dict(OPTIONS, correct_instrumental_response=True, trace_units="auto",
                clipping_detection_algorithm="clipping_score", bp_freqmin_broadb=.3, bp_freqmax_broadb=16)
scratch = STUDY / "tmp"
scratch.mkdir(exist_ok=True)


def sourcespec_run(options, traces, stations, eid):
    """SourceSpec's command on `traces` and `stations` (paths) for event `eid`, its configuration
    the sample one of `source_spec -S` with `options`; returns what sourcespec_capture.py kept."""
    r = runs[eid]
    with tempfile.TemporaryDirectory(prefix="sourcespec-", dir=scratch) as work:
        work = Path(work)
        subprocess.run([*cli, str(command), "-S"], cwd=work, check=True, capture_output=True)
        conf = work / "source_spec.conf"
        lines = conf.read_text().splitlines()
        for key, value in options.items():
            i, = [i for i, line in enumerate(lines) if line.startswith(key + " =")]
            lines[i] = f"{key} = {value}"
        conf.write_text("\n".join(lines) + "\n")
        o = r["origin"]
        quake = obspy.core.event.Event(resource_id=eid, origins=[obspy.core.event.Origin(
            time=o.time, depth=o.depth, latitude=o.latitude, longitude=o.longitude)])
        quake.preferred_origin_id = quake.origins[0].resource_id
        for (net, sta) in sorted(r["keep"]):
            for phase in "PS":
                p = selected[eid][net, sta, phase]
                quake.picks.append(obspy.core.event.Pick(time=p.time, phase_hint=phase, waveform_id=p.waveform_id))
        obspy.Catalog([quake]).write(str(work / "event.xml"), format="QUAKEML")
        done = subprocess.run([*cli, str(STUDY / "scripts/sourcespec_capture.py"), str(work / "capture.npz"),
                               "-c", conf.name, "-q", "event.xml", "-w", str(stations), "-t", *map(str, traces),
                               "-o", "out"], cwd=work, capture_output=True, text=True)
        if done.returncode:  # SourceSpec stopped (its last message says why)
            lines = (done.stderr or done.stdout).strip().splitlines()
            return {"failed": np.array([lines[-1] if lines else f"exit {done.returncode}"])}
        out = dict(np.load(work / "capture.npz"))
        # Its event values: the weighted means of its YAML report.
        number = eid.split("/")[-1]
        report = yaml.safe_load((work / "out" / number / f"{number}.ssp.yaml").read_text())
        summary = report["summary_spectral_parameters"]
        for k in ("Mw", "fc", "t_star"):
            value = str(summary[k]["weighted_mean"]["value"])
            out[f"mean|{k}"] = np.array([float(value.removeprefix("np.float64(").removesuffix(")"))])
        out["mean|count"] = np.array([int(summary["Mw"]["weighted_mean"]["nobs"])])
        # Its warnings, which say why a station has no fit, without their wall-clock time stamps.
        out["log"] = np.array([" ".join(line.split()[2:]) for path in sorted((work / "out" / number).glob("*.log"))
                               for line in path.read_text().splitlines() if "WARNING" in line or "ERROR" in line],
                              dtype=str)
        return out


captures = {}
with tempfile.TemporaryDirectory(prefix="inputs-", dir=scratch) as inputs:
    inputs = Path(inputs)
    inv.write(str(inputs / "stations.xml"), format="STATIONXML")
    (inputs / "stations").mkdir()
    for path in (DATA / "stations").glob("*.xml"):
        (inputs / "stations" / path.name).symlink_to(path)
    for eid, r in runs.items():
        number = eid.split("/")[-1]
        r["clean"].write(str(inputs / f"{number}.mseed"), format="MSEED", encoding="FLOAT64",
                                      reclen=4096)
        captures["velocity", eid] = sourcespec_run(OPTIONS, [inputs / f"{number}.mseed"], inputs / "stations.xml", eid)
        files = [one for t in r["clean"] for one in (DATA / "waveforms").glob(
            f"{t.id}__{t.stats.starttime.strftime('%Y%m%dT%H%M%S')}Z__*.mseed")]
        assert len(files) == len(r["clean"])
        captures["original", eid] = sourcespec_run(ORIGINAL, files, inputs / "stations", eid)
# The same SourceSpec, the same fits as the study's (results/sourcespec.csv).
study_ss = pd.read_csv(OUT / "sourcespec.csv")
for row in study_ss.itertuples():
    assert captures["velocity", COLLAPSE][f"fit|{row.reference_seed}"].tolist() == [
        row.reference_mw, row.reference_fc, row.reference_t_star], row.reference_seed
# The isolation of the grid: seis's whole chain as the study ran it, with only its grid moved to
# start at SourceSpec's first frequency (where SourceSpec's log grid from 0.5 Hz starts;
# PORTING.md, difference 2).
# SourceSpec's first frequency depends on the sampling rate (0.597 Hz at 40 Hz, 0.599 Hz at 100 Hz),
# so seis's chain runs once for each.
grid_starts = sorted({float(c[k][0]) for c in captures.values() for k in c if k.startswith("signal|") and k.endswith(
    "|freq_logspaced")})
grid_fit = {}
for eid, r in runs.items():
    for g in grid_starts:
        spec = source.spectra(r["catalog"], r["spool"], phase="S", window_length=5, pre=1, frequency_min=g,
                              frequency_max=14, settings={"noise_pre_time": 6})
        grid_fit[eid, g] = source.fit_spectra(r["catalog"], inv, model, spec, **FIT).set_index(["network", "station"])


def seis_fit(eid, spectra, distance_ratio):
    """seis's fit (as scripts/01_source.py fits) of one instrument's spectra, at a distance of
    `distance_ratio` times seis's own (the moment goes with the amplitude times the distance)."""
    spectra = spectra.update(data=spectra.data * distance_ratio)
    [got] = source.fit_spectra(runs[eid]["catalog"], inv, model, spectra, **FIT).itertuples()
    return got.mw, got.fc, got.t_star, int(got.status)


def as_spectra(eid, key, f, signal, noise, weight):
    """One instrument's S spectra as the patch that `source.spectra` gives and `source.fit_spectra` takes."""
    both = ("spectrum", "frequency")
    net, sta = key.split(".")[:2]
    pick_time = np.datetime64(selected[eid][net, sta, "S"].time.ns, "ns")
    labels = dict(zip(("network", "station", "location", "channel"), key.split(".")), event_id=eid, combined=True,
                  snr=np.nan, pick_time=pick_time)
    return seis.Patch(signal[None, :], {"frequency": f, "noise": (both, noise[None, :]),
                                        "weight": (both, weight[None, :]),
                                        **{k: ("spectrum", np.array([v])) for k, v in labels.items()}},
                      both, {"phase": "S"})


def seis_spectra(eid, key, traces, windows, frequency_min):
    """seis's combined S spectrum of `traces` in given windows (ns: the signal's start and end, the
    noise's end). `source.spectra` places its windows by the picks, so the picks are put where it
    then takes these: with `pre=0` the signal starts at the S pick, and the noise, as long as the
    signal, ends at the P pick."""
    start, end, noise_end = windows
    o = runs[eid]["origin"]
    net, sta = key.split(".")[:2]
    station = obspy.core.event.WaveformStreamID(net, sta)
    event = obspy.core.event.Event(
        resource_id=eid,
        picks=[obspy.core.event.Pick(time=obspy.UTCDateTime(ns=t), phase_hint=p, waveform_id=station)
               for p, t in (("P", noise_end), ("S", start))],
        origins=[obspy.core.event.Origin(time=o.time, latitude=o.latitude, longitude=o.longitude, depth=o.depth)])
    spectra = source.spectra(obspy.Catalog([event]), obspy.Stream(traces), phase="S",
                             window_length=(end - start) / 1e9, pre=0, frequency_min=frequency_min, frequency_max=14,
                             settings={"noise_pre_time": 0})
    found = {k: spectra.get_array(k).astype("datetime64[ns]").astype(np.int64)
             for k in ("signal_start", "signal_end", "noise_end")}
    assert all((abs(v - t) <= 1).all() for v, t in zip(found.values(), windows)), (key, found, windows)
    return spectra.select(combined=spectra.get_array("combined"))


def experiments(run, eid, capture):
    """Per station of a run, the experiments on SourceSpec's own intermediates, from seis's result
    to SourceSpec's one change at a time:
    - grid: seis's chain with its grid starting at SourceSpec's first frequency;
    - windows: seis's spectra of seis's own records in SourceSpec's windows, on that grid;
    - processing: seis's fit of its own spectra and weights of SourceSpec's processed records, in
      SourceSpec's windows, on the grid of the step before (these spectra equal SourceSpec's on the
      frequencies both have: a match leaves SourceSpec's processing as the source of the spectra's
      difference);
    - spectra: seis's fit of SourceSpec's own spectra and weights, with SourceSpec's frequency past
      seis's last and its weight scaled on it (difference 2);
    - fitter: that fit against SourceSpec's (a difference left is the fitters')."""
    r = runs[eid]
    fit = r["fit"].set_index(["network", "station"])
    seis_input = {t.id: t for t in r["clean"]}
    raw = {t.id: t for t in r["records"]}
    rows, clipping = [], []
    seeds = sorted(k[len("trace|"):-len("|data")] for k in capture if k.startswith("trace|") and k.endswith("|data"))
    for net, sta in sorted(r["keep"]):
        key = next((k[len("fit|"):] for k in capture if k.startswith(f"fit|{net}.{sta}.")), None)
        row = dict(run=run, event_id=eid, network=net, station=sta, fitted=key is not None,
                   sourcespec_failed=str(capture["failed"][0]) if "failed" in capture else "",
                   warnings=" | ".join(line for line in capture.get("log", []) if f"{net}.{sta}." in line))
        g = float(capture[f"signal|{key}|freq_logspaced"][0]) if key is not None else None
        for prefix, table in (("seis", fit), ("seis_grid", grid_fit[eid, g] if g is not None else fit.iloc[:0])):
            have = (net, sta) in table.index
            for c in ("mw", "fc", "t_star"):
                row[f"{prefix}_{c}"] = float(table.loc[(net, sta), c]) if have else np.nan
            row[f"{prefix}_status"] = int(table.loc[(net, sta), "status"]) if have else -1
        # The components SourceSpec combined: those it did not set aside (and why it did).
        everything = [s for s in seeds if s.split(".")[:2] == [net, sta]]
        reasons = {s: str(capture[f"trace|{s}|ignore"][0]) or str(capture.get(f"component|{s}|ignore", [""])[0])
                   for s in everything}
        members = [s for s in everything if not reasons[s]]
        row["set_aside"] = "; ".join(f"{s.split('.')[-1]}: {why}" for s, why in reasons.items() if why)

        def seconds(seed, window):
            return (int(capture[f"trace|{seed}|{window}"][0]) - int(capture[f"trace|{seed}|start"][0])) / 1e9

        if run == "original":
            # Both clipping checks on the same samples: seis's on the whole raw record, as the
            # study runs it, and on the raw counts from SourceSpec's noise start to its signal end.
            for seed in everything:
                counts = raw[seed]
                t0, t1 = (obspy.UTCDateTime(ns=int(capture[f"trace|{seed}|{w}"][0])) for w in ("N1", "S2"))
                window = counts.copy().trim(t0, t1)
                whole = source.clipped_traces(obspy.Stream([counts]))
                part = source.clipped_traces(obspy.Stream([window]))
                data = np.asarray(counts.data, dtype=np.float64)
                clipping.append(dict(event_id=eid, seed=seed, sourcespec=reasons[seed],
                                     seis_whole=bool(whole.clipped[0]), seis_whole_flat=int(whole.flat_samples[0]),
                                     seis_window=bool(part.clipped[0]), seis_window_flat=int(part.flat_samples[0]),
                                     largest_count=float(np.abs(data).max()),
                                     window_largest_count=float(np.abs(np.asarray(window.data, float)).max()),
                                     samples=len(data), window_samples=len(window)))
        if key is None:
            rows.append(row)
            continue
        f = capture[f"signal|{key}|freq_logspaced"]
        distance = capture[f"signal|{key}|hypo_dist"][0] * 1e3
        distance_ratio = distance / fit.loc[(net, sta), "distance"]
        scale = capture[f"signal|{key}|coeff"][0] * distance
        signal = capture[f"signal|{key}|data_logspaced"] / scale
        noise = capture[f"noise|{key}|data_logspaced"] / scale
        weight = capture[f"weight|{key}|data_logspaced"]
        got = seis_fit(eid, as_spectra(eid, key, f, signal, noise, weight), distance_ratio)
        objective = sso.ssp_inversion.objective_func(f, sso.ssp_util.moment_to_mag(signal * scale), weight)
        theirs = capture[f"fit|{key}"]
        row.update(sourcespec_mw=theirs[0], sourcespec_fc=theirs[1], sourcespec_t_star=theirs[2],
                   seis_on_sourcespec_mw=got[0], seis_on_sourcespec_fc=got[1], seis_on_sourcespec_t_star=got[2],
                   seis_on_sourcespec_status=got[3],
                   sourcespec_at_mw_limit=bool(np.isclose(theirs[0], capture[f"mw_limits|{key}"], rtol=1e-6,
                                                          atol=0).any()),
                   misfit_sourcespec=float(objective(theirs)),
                   misfit_seis_on_sourcespec=float(objective(list(got[:3]))), sourcespec_grid_start=float(f[0]))
        assert all(seis_input[s].stats.sampling_rate == capture[f"trace|{s}|rate"][0] for s in members)
        n = len(members)
        [windows] = {tuple(int(capture[f"trace|{s}|{w}"][0]) for w in ("S1", "S2", "N2")) for s in members}
        processed = []
        for s in members:
            processed.append(seis_input[s].copy())
            processed[-1].data = capture[f"trace|{s}|data"]
            processed[-1].stats.starttime = obspy.UTCDateTime(ns=int(capture[f"trace|{s}|start"][0]))
        of_processed, of_own = (seis_spectra(eid, key, traces, windows, float(f[0]))
                                for traces in (processed, [seis_input[s] for s in members]))
        spectra = dict(frequency=np.asarray(of_processed.get_array("frequency")), signal=of_processed.data[0],
                       noise=of_processed.get_array("noise")[0], weight=of_processed.get_array("weight")[0])
        q = seis_fit(eid, of_processed, distance_ratio)
        row.update(seis_processed_mw=q[0], seis_processed_fc=q[1], seis_processed_t_star=q[2],
                   seis_processed_status=q[3])
        w = seis_fit(eid, of_own, distance_ratio)
        row.update(seis_windows_mw=w[0], seis_windows_fc=w[1], seis_windows_t_star=w[2], seis_windows_status=w[3])
        m = min(len(f), len(spectra["frequency"]))
        row.update(components=n, grid_frequencies=m, sourcespec_grid_points=len(f),
                   seis_grid_points=len(spectra["frequency"]),
                   grid_relative=float(np.max(np.abs(spectra["frequency"][:m] - f[:m]) / f[:m])))
        for name, value in (("signal", signal), ("noise", noise), ("weight", weight)):
            ours = spectra[name][:m]
            ok = np.isfinite(ours) & np.isfinite(value[:m])
            row[name + "_frequencies"] = int(ok.sum())
            row[name + "_relative"] = float(np.max(np.abs(ours[ok] - value[:m][ok]) / np.abs(value[:m][ok])))
        # SourceSpec scales its weight to a peak of 1 on its own grid, which can reach a frequency
        # past seis's last (PORTING.md, difference 2); on seis's frequencies, scaled as seis scales:
        row["sourcespec_last_frequency"] = float(f[-1])
        row["seis_last_frequency"] = float(spectra["frequency"][-1])
        row["weight_peak_past_seis_grid"] = bool(np.max(weight[m:], initial=0) > np.max(weight[:m]))
        theirs = weight[:m] / np.max(weight[:m])
        theirs[theirs <= 0] = 0.001
        ours = spectra["weight"][:m]
        ok = np.isfinite(ours) & np.isfinite(theirs)
        row["weight_rescaled_relative"] = float(np.max(np.abs(ours[ok] - theirs[ok]) / theirs[ok]))
        # Where that relative difference is largest: the two weights (a weight near the 0.001 floor
        # makes a small absolute difference a large relative one), the absolute difference, and the
        # signal-to-noise ratio there (SourceSpec's weight is log10 of it, scaled).
        k = np.flatnonzero(ok)[np.argmax(np.abs(ours[ok] - theirs[ok]) / theirs[ok])]
        row.update(weight_worst_seis=float(ours[k]), weight_worst_sourcespec=float(theirs[k]),
                   weight_worst_absolute=float(abs(ours[k] - theirs[k])), weight_worst_frequency=float(f[k]),
                   weight_worst_snr=float(signal[k] / noise[k]))
        # How far SourceSpec's processed records are from seis's (relative to seis's peak), and
        # where its signal window starts relative to the S pick.
        row["processing_change"] = max(float(np.max(np.abs(capture[f"trace|{s}|data"] - np.asarray(seis_input[s].data)))
                                             / np.max(np.abs(seis_input[s].data))) for s in members)
        row["signal_window_start_after_pick"] = seconds(members[0], "S1") - (
            selected[eid][net, sta, "S"].time.ns - int(capture[f"trace|{members[0]}|start"][0])) / 1e9
        rows.append(row)
    return rows, clipping


results = [experiments(run, eid, capture) for (run, eid), capture in captures.items()]
e2e = pd.DataFrame([row for rows, _ in results for row in rows])
e2e.to_csv(OUT / "oracle_end_to_end.csv", index=False)
clipping = pd.DataFrame([row for _, rows in results for row in rows])
clipping.to_csv(OUT / "oracle_clipping.csv", index=False)
# SourceSpec's event values (the weighted means it reports) beside seis's averages.
event_rows = []
for (run, eid), capture in captures.items():
    mine = params.set_index("event_id").loc[eid]
    fitted = sorted(k for k in capture if k.startswith("fit|"))
    event_rows.append(dict(run=run, event_id=eid, seis_mw=float(mine.mw), seis_fc=float(mine.fc),
                           seis_stations=int(mine.mw_count), sourcespec_stations=len(fitted),
                           sourcespec_mw_count=int(capture["mean|count"][0]) if "mean|count" in capture else 0,
                           **{f"sourcespec_{k.lower()}": float(capture[f"mean|{k}"][0]) if f"mean|{k}" in capture
                              else np.nan for k in ("Mw", "fc", "t_star")},
                           sourcespec_failed=str(capture["failed"][0]) if "failed" in capture else ""))
events_e2e = pd.DataFrame(event_rows)
events_e2e.to_csv(OUT / "oracle_end_to_end_events.csv", index=False)

# --- Peak velocities: ObsPy's response removal, SciPy's filter, NumPy's maximum, stage by stage ----
def zero_phase(tr):
    """SciPy's zero-phase filter, which pads the ends of a record as seis's does (ObsPy's does not)."""
    sos = butter(band["corners"], [band["frequency_min"], band["frequency_max"]], "band", output="sos",
                 fs=tr.stats.sampling_rate)
    return sosfiltfilt(sos, tr.data)



ppv_rows = []
for eid, r in runs.items():
    theirs_vel = r["records"].copy().remove_response(inv, **response)
    theirs_filtered = [zero_phase(tr) for tr in r["unfiltered"]]
    motion = source.peak_ground_motion(r["vel"]).set_index(["network", "station", "location", "channel"])
    for k, (raw_tr, ours_u, ours_v) in enumerate(zip(r["records"], r["unfiltered"], r["vel"])):
        assert raw_tr.id == ours_u.id == ours_v.id == theirs_vel[k].id
        u, v = np.asarray(ours_u.data), np.asarray(ours_v.data)
        p = motion.loc[tuple(raw_tr.id.split("."))]
        j = int(np.abs(v).argmax())
        ppv_rows.append(dict(
            event_id=eid, seed=raw_tr.id, samples=len(v),
            response=float(np.abs(u - theirs_vel[k].data).max() / np.abs(theirs_vel[k].data).max()),
            response_identical=int((u == theirs_vel[k].data).sum()),
            filter=float(np.abs(v - theirs_filtered[k]).max() / np.abs(theirs_filtered[k]).max()),
            filter_identical=int((v == theirs_filtered[k]).sum()),
            peak_identical=bool(p.peak == abs(v[j]) and p.time.value == ours_v.stats.starttime.ns
                                + round(j * 1e9 / ours_v.stats.sampling_rate))))
ppv_rows = pd.DataFrame(ppv_rows)
ppv_rows.to_csv(OUT / "oracle_peaks.csv", index=False)

# --- Station parameters from seis's fits by SourceSpec's formulas -------------------------------
derived = {}
for col in ("m0", "radius", "stress_drop", "quality_factor"):
    ok = fits[col].notna() & fits["oracle_" + col].notna()
    derived[col] = dict(compared=int(ok.sum()), identical=int((fits[col] == fits["oracle_" + col])[ok].sum()),
                        observed=float(((fits[col] - fits["oracle_" + col]).abs() / fits["oracle_" + col].abs())[ok].max()))

# --- Tolerances, observed values and verdicts ---------------------------------------------------
tol_fit = (fits.mw_difference <= 1e-3) & (fits.fc_relative <= 5e-3) & (fits.t_star_difference <= 5e-4)
seis_better = fits.misfit_seis <= fits.misfit_oracle * (1 + 1e-6)
energy_ok = energies.oracle_energy.notna() & energies.energy.notna()
avg_rows = {}
for name, (column, _, _) in sso.PARAMETERS.items():
    a, b = avg[column], avg["oracle_" + column]
    avg_rows[column] = dict(observed=float(((a - b).abs() / b.abs()).max()), identical=int((a == b).sum()),
                            counts_equal=bool((avg[column + "_count"] == avg["oracle_" + column + "_count"]).all()))
# The scaling screen by SourceSpec's formulas: the event's stress drop from its averaged Mw and
# corner (Brune radius 0.3724 Vs / fc), inside 0.1-10 MPa.
avg["oracle_scaling_stress_drop"] = sso.ssp_util.static_stress_drop(
    sso.ssp_util.mag_to_moment(avg.oracle_mw), sso.ssp_util.source_radius(avg.oracle_fc, 3500.0)) * 1e6
avg.to_csv(OUT / "oracle_averages.csv", index=False)
study_inside = pd.read_csv(OUT / "events.csv").set_index("event_id").inside
oracle_inside = avg.set_index("event_id").oracle_scaling_stress_drop.between(1e5, 1e7)
# End to end: the same screen on the event values of SourceSpec's own command.
events_e2e["scaling_stress_drop"] = sso.ssp_util.static_stress_drop(
    sso.ssp_util.mag_to_moment(events_e2e.sourcespec_mw),
    sso.ssp_util.source_radius(events_e2e.sourcespec_fc, 3500.0)) * 1e6
events_e2e["inside"] = events_e2e.scaling_stress_drop.between(1e5, 1e7)
events_e2e.to_csv(OUT / "oracle_end_to_end_events.csv", index=False)


def step(e, a, b):
    """How far one step of the isolation moves the station values: Mw difference and corner ratio
    (b over a) over the stations, and how many stay within the fit tolerance."""
    mw = (e[f"{b}_mw"] - e[f"{a}_mw"]).abs()
    ratio = e[f"{b}_fc"] / e[f"{a}_fc"]
    within = (mw <= 1e-3) & ((ratio - 1).abs() <= 5e-3) & ((e[f"{b}_t_star"] - e[f"{a}_t_star"]).abs() <= 5e-4)
    worst = e.loc[mw.idxmax()] if mw.notna().any() else None
    return dict(within=int(within.sum()), compared=int(mw.notna().sum()), mw_difference_max=float(mw.max()),
                fc_ratio=[float(ratio.min()), float(ratio.max())],
                worst=None if worst is None else f"{worst.event_id} {worst.network}.{worst.station}")


def end_to_end(run):
    e = e2e[(e2e.run == run) & e2e.fitted]
    within = ((e.seis_on_sourcespec_mw - e.sourcespec_mw).abs() <= 1e-3) & (
        (e.seis_on_sourcespec_fc - e.sourcespec_fc).abs() / e.sourcespec_fc <= 5e-3) & (
        (e.seis_on_sourcespec_t_star - e.sourcespec_t_star).abs() <= 5e-4)
    ev = events_e2e[events_e2e.run == run]
    clip = clipping if run == "original" else clipping.iloc[:0]
    flagged = clip[clip.sourcespec.str.contains("clip", case=False)]
    return dict(stations=int((e2e.run == run).sum()), fitted=len(e), fitter_within=int(within.sum()),
                seis_misfit_not_larger=int((e.misfit_seis_on_sourcespec <= e.misfit_sourcespec * (1 + 1e-6)).sum()),
                fitter_outside=e.loc[~within, ["event_id", "station", "seis_on_sourcespec_mw", "sourcespec_mw",
                                               "seis_on_sourcespec_fc", "sourcespec_fc", "misfit_seis_on_sourcespec",
                                               "misfit_sourcespec"]].to_dict("records"),
                spectra_tolerance=1e-9,
                spectra_observed=float(e[["signal_relative", "noise_relative", "weight_relative"]].max().max()),
                signal_noise_observed=float(e[["signal_relative", "noise_relative"]].max().max()),
                weight_peak_past_seis_grid=int(e.weight_peak_past_seis_grid.sum()),
                weight_rescaled_observed=float(e.weight_rescaled_relative.max()),
                weight_worst=e.loc[e.weight_rescaled_relative.idxmax(),
                                   ["event_id", "station", "weight_rescaled_relative", "weight_worst_seis",
                                    "weight_worst_sourcespec", "weight_worst_absolute", "weight_worst_frequency",
                                    "weight_worst_snr"]].to_dict(),
                sourcespec_last_frequency=sorted({float(x) for x in e.sourcespec_last_frequency}),
                seis_last_frequency=sorted({float(x) for x in e.seis_last_frequency}),
                compared_frequencies=sorted({int(x) for x in e.grid_frequencies}),
                sourcespec_frequencies=sorted({int(x) for x in e.sourcespec_grid_points}),
                grid_observed=float(e.grid_relative.max()), processing_change=float(e.processing_change.max()),
                at_mw_limit=[f"{x.event_id} {x.station}" for x in e[e.sourcespec_at_mw_limit.eq(True)].itertuples()],
                identical_station_values=int(((e.seis_mw == e.sourcespec_mw) & (e.seis_fc == e.sourcespec_fc)).sum()),
                mw_within=int(((e.seis_mw - e.sourcespec_mw).abs() <= 1e-3).sum()),
                mw_difference_max=float((e.seis_mw - e.sourcespec_mw).abs().max()),
                fc_ratio_sourcespec_over_seis=[float((e.sourcespec_fc / e.seis_fc).min()),
                                               float((e.sourcespec_fc / e.seis_fc).max())],
                # One change at a time, from seis's result to SourceSpec's (experiments()).
                isolation=dict(grid=step(e, "seis", "seis_grid"), windows=step(e, "seis_grid", "seis_windows"),
                               processing=step(e, "seis_windows", "seis_processed"),
                               spectra=step(e, "seis_processed", "seis_on_sourcespec"),
                               fitter=step(e, "seis_on_sourcespec", "sourcespec")),
                not_fitted=e2e.loc[(e2e.run == run) & ~e2e.fitted, ["event_id", "station", "set_aside",
                                                                    "sourcespec_failed", "warnings"]
                                   ].fillna("").to_dict("records"),
                clipping=dict(components=len(clip), sourcespec_flagged=len(flagged),
                              seis_whole_flagged=int(clip.seis_whole.sum()),
                              seis_window_flagged=int(clip.seis_window.sum()),
                              flagged=flagged[["event_id", "seed", "sourcespec", "seis_whole_flat", "seis_window_flat",
                                               "largest_count", "window_largest_count"]].to_dict("records")),
                events=ev.drop(columns="run").to_dict("records"),
                event_mw_difference_max=float((ev.sourcespec_mw - ev.seis_mw).abs().max()),
                event_fc_ratio_sourcespec_over_seis=[float((ev.sourcespec_fc / ev.seis_fc).min()),
                                                     float((ev.sourcespec_fc / ev.seis_fc).max())])


summary = dict(
    oracles=dict(spectra="SourceSpec 1.8 (functions called on seis's input of each stage)", records="ObsPy 1.5.2", filter="SciPy (sosfiltfilt)"),
    wood_anderson=dict(tolerance=1e-9, traces=len(wa_rows), observed=float(wa_rows.relative.max()),
                       identical_samples=int(wa_rows.identical.sum()), samples=int(wa_rows.samples.sum())),
    amplitudes=dict(tolerance=1e-9, amplitudes=len(amp_rows), observed=float(amp_rows.relative.max()),
                    identical=int((amp_rows.amplitude == amp_rows.oracle_amplitude).sum())),
    channel_ml=dict(tolerance=1e-12, observed=float(amp_rows.ml_difference.max()),
                    identical=int((amp_rows.ml == amp_rows.oracle_ml).sum()), magnitudes=len(amp_rows)),
    event_ml=dict(tolerance=1e-12, events=len(station_ml), observed=float(station_ml.difference.max()),
                  identical=int((station_ml.ml == station_ml.oracle_ml).sum()),
                  station_counts_equal=bool((station_ml.stations == station_ml.oracle_stations).all())),
    component_spectra=dict(tolerance=1e-9, spectra=len(windows), observed=float(windows.relative.max()),
                           nan_pattern_equal=bool(windows.same_nan.all())),
    combined_spectra=dict(tolerance=1e-9, spectra=len(groups),
                          observed=float(groups[["signal_relative", "noise_relative"]].max().max()),
                          weight_observed=float(groups.weight_relative.max()), snr_observed=float(groups.snr_relative.max()),
                          smoothing_replica=float(max(smoothing))),
    fits=dict(tolerance=dict(mw=1e-3, fc_relative=5e-3, t_star=5e-4, misfit="seis at most 1e-6 above"),
              fits=len(fits), within=int(tol_fit.sum()), seis_misfit_not_larger=int(seis_better.sum()),
              mw_within=int((fits.mw_difference <= 1e-3).sum()), fc_within=int((fits.fc_relative <= 5e-3).sum()),
              t_star_within=int((fits.t_star_difference <= 5e-4).sum()),
              identical=int(((fits.mw_difference == 0) & (fits.fc_relative == 0) & (fits.t_star_difference == 0)).sum()),
              worst=dict(mw=float(fits.mw_difference.max()), fc_relative=float(fits.fc_relative.max()),
                         t_star=float(fits.t_star_difference.max())),
              worst_misfit_ratio=float(fits.misfit_ratio.max()), best_misfit_ratio=float(fits.misfit_ratio.min()),
              outside=fits.loc[~tol_fit, ["event_id", "station", "mw_difference", "fc_relative", "t_star_difference",
                                         "misfit_ratio", "oracle_at_mw_limit"]].to_dict("records"),
              at_mw_limit=int(fits.oracle_at_mw_limit.eq(True).sum())),
    derived=dict(tolerance=1e-12, **derived),
    energy=dict(tolerance=1e-9, energies=int(energy_ok.sum()),
                sourcespec_sum=float(energies.relative[energy_ok].max()),
                sourcespec_sum_median=float(energies.relative[energy_ok].median()),
                trapezoid=float(energies.trapezoid_relative[energies.energy.notna()].max()),
                rule_alone=float(energies.whole_band_relative[energy_ok].max()),
                rule_alone_median=float(energies.whole_band_relative[energy_ok].median()),
                end_alone=float(energies.end_relative[energy_ok].max()),
                ends_below_the_band=int((energies.end_relative[energy_ok] > 1e-9).sum()),
                oracle_only_nan=energies.loc[energies.oracle_energy.isna() & energies.energy.notna(),
                                             ["event_id", "station", "oracle_noise_ratio",
                                              "trapezoid_noise_ratio"]].to_dict("records"),
                both_nan=int((energies.oracle_energy.isna() & energies.energy.isna()).sum())),
    averages=dict(tolerance=1e-12, events=len(avg), parameters=avg_rows),
    scaling=dict(events=len(avg), oracle_inside=int(oracle_inside.sum()), seis_inside=int(study_inside.sum()),
                 same_events=bool((oracle_inside == study_inside.reindex(oracle_inside.index)).all()),
                 end_to_end={run: dict(inside=sorted(g.event_id[g.inside]),
                                       same_events=bool((g.set_index("event_id").inside
                                                         == study_inside.reindex(g.event_id).to_numpy()).all()))
                             for run, g in events_e2e.groupby("run")}),
    peaks=dict(tolerance=dict(response=1e-9, filter=1e-11, peak="equal"), traces=len(ppv_rows),
               response=float(ppv_rows.response.max()), filter=float(ppv_rows["filter"].max()),
               filter_identical_traces=int((ppv_rows.filter_identical == ppv_rows.samples).sum()),
               response_identical_samples=int(ppv_rows.response_identical.sum()),
               samples=int(ppv_rows.samples.sum()), peaks_identical=int(ppv_rows.peak_identical.sum())),
    end_to_end={run: end_to_end(run) for run in ("velocity", "original")},
    end_to_end_grid_starts=grid_starts,
    settings=dict(
        sourcespec_in_process={k: v for k, v in cfg.items() if k in (
            "wave_type", "weighting", "inv_algorithm", "fc_min_max", "t_star_min_max",
            "free_surface_amplification", "rps", "geom_spread_model", "geom_spread_n_exponent", "event")},
        sourcespec_in_process_note="all other settings SourceSpec 1.8's defaults; scipy.integrate.cumtrapz, which "
                                   "SourceSpec 1.8 imports and SciPy 1.14 removed, supplied as "
                                   "cumulative_trapezoid, as seis's oracle tests do",
        sourcespec_velocity_run=OPTIONS, sourcespec_original_run=ORIGINAL,
        scipy=dict(sosfiltfilt=band),
        obspy=dict(remove_response=response,
                   simulate_seismometer=dict(paz_simulate="WOODANDERSON", taper=False, zero_mean=False,
                                             pitsasim=False))),
)


def verdict(entry):
    """identical, agrees within tolerance or not explained, of a stage with one tolerance and one observed value."""
    if entry["observed"] == 0:
        return "identical"
    return "agrees within tolerance" if entry["observed"] <= entry["tolerance"] else UNEXPLAINED


# A stage beyond what the script explains: a rerun on another seis must be looked into.
UNEXPLAINED = "differs: not explained (beyond the tolerance or the documented deviation this script checks)"


summary["verdicts"] = {k: verdict(summary[k]) for k in ("wood_anderson", "amplitudes", "channel_ml", "event_ml",
                                                        "component_spectra", "combined_spectra", "study_stress_drop")
                       if k in summary}
summary["verdicts"].update(
    derived="agrees within tolerance" if all(v["observed"] <= 1e-12 for v in derived.values()) else UNEXPLAINED,
    averages="agrees within tolerance" if all(v["observed"] <= 1e-12 and v["counts_equal"] for v in avg_rows.values())
    else UNEXPLAINED,
    scaling="identical" if summary["scaling"]["same_events"] else UNEXPLAINED,
    peaks="agrees within tolerance" if (summary["peaks"]["response"] <= 1e-9 and summary["peaks"]["filter"] <= 1e-11
                                        and summary["peaks"]["peaks_identical"] == len(ppv_rows)) else UNEXPLAINED,
    fits="differs: documented deviation (difference 7, the optimizer, and 8, its limits of Mw)" if bool(seis_better.all()) else UNEXPLAINED,
    energy="differs: documented deviation (difference 11, the integration rule and the end of the integral)"
    if summary["energy"]["trapezoid"] <= 1e-9 else UNEXPLAINED,
    end_to_end="differs: documented deviation (differences 2, 7 and 8, and 26 on the original files; and an input "
               "difference of these runs, SourceSpec's own processing of the records: on seis's velocity the causal "
               "0.05-19 Hz band-pass that the study's SourceSpec run sets, and from the original files its "
               "response removal and band-pass)")
save("oracle_comparison", summary)

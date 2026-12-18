# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles, stage by stage on seis's own output from the stage before, then end to end.

- Magnitudes and spectra: SourceSpec 1.8 (Satriano), whose method seis's `source` module follows,
  its functions called as seis's oracle tests call them (scripts/sourcespec_oracle.py) on the
  windows seis cut, the spectra and weights seis fitted, and seis's fitted station values.
- Wood-Anderson records and peak velocities: ObsPy 1.5.2, the reference of seis's tests for the
  Wood-Anderson simulation and for response removal and filtering.
- End to end on the collapse: SourceSpec's own command (scripts/sourcespec_capture.py), on seis's
  corrected velocity as scripts/01_source.py runs it and on the original files.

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
from obspy.signal.invsim import WOODANDERSON, simulate_seismometer
import seis
from seis import source
from seis.core import velocity
import seis.waveform as wf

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
model = velocity.layered_model([0.], [6100.], [3500.])
all_records = ds.waveform_client.get_waveforms()
runs = {}
for e in cat:
    eid = str(e.resource_id)
    o = e.preferred_origin()
    records = obspy.Stream([tr for tr in all_records if tr.stats.starttime <= o.time <= tr.stats.endtime])
    raw = wf.from_obspy(records)
    clipped = source.clipped_traces(raw)
    unfiltered = raw.remove_response(inv, **response)
    vel = unfiltered.filter("bandpass", **band)
    first = selected[eid]
    keep = {(n, s) for n, s in {(t.stats.network, t.stats.station) for t in vel}
            if (n, s, "P") in first and (n, s, "S") in first}
    event = obspy.core.event.Event(resource_id=eid, origins=[obspy.core.event.Origin(
        time=o.time, latitude=o.latitude, longitude=o.longitude, depth=o.depth)])
    event.preferred_origin_id = event.origins[0].resource_id
    event.picks = [p for (n, s, ph), p in first.items() if (n, s) in keep]
    sample_cat = obspy.Catalog([event])
    clean = seis.Stream([t for t, bad in zip(vel, clipped.clipped) if not bad
                         and (t.stats.network, t.stats.station) in keep])
    wa = source.wood_anderson(clean)
    local = source.local_magnitudes(sample_cat, inv, wa)[0]
    spec = source.spectra(sample_cat, clean, phase="S", window_length=5, signal_pre_time=1,
                          noise_pre_time=6, freq_min=.5, freq_max=14)
    fit = source.fit_spectra(sample_cat, inv, model, spec, weighting="noise", density=2500,
                             free_surface=2, radiation_s=.62, geometric_spreading="r_power_n",
                             spreading_exponent=1, fc_min=.5, fc_max=14, t_star_min=.001, t_star_max=.25)
    runs[eid] = dict(origin=o, records=records, unfiltered=unfiltered, vel=vel, clean=clean, wa=wa, keep=keep,
                     local=local, spec=spec, fit=fit)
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
    w, g, objects, check = sso.spectra(r["spec"], r["clean"], freq_min=.5, freq_max=14, taper=.05,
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
energies.to_csv(OUT / "oracle_energies.csv", index=False)
avg = sso.averages(all_fits, cfg).merge(params, on="event_id")
avg.to_csv(OUT / "oracle_averages.csv", index=False)

# --- SourceSpec end to end on the collapse, with its intermediates -----------------------------
# Two runs of SourceSpec's own `source_spec` command (unchanged; scripts/sourcespec_capture.py keeps
# what it computes on the way), in SourceSpec's own environment:
# - "velocity": as 01_source.py's `sourcespec_fits` runs it, on seis's corrected velocity traces
#   (a like-for-like check of the source analysis), which must reproduce results/sourcespec.csv;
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
r = runs[COLLAPSE]
keep = sorted(r["keep"])


def sourcespec_run(options, traces, stations):
    """SourceSpec's command on `traces` and `stations` (paths), its configuration the sample one
    of `source_spec -S` with `options`; returns what sourcespec_capture.py kept."""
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
        quake = obspy.core.event.Event(resource_id=COLLAPSE, origins=[obspy.core.event.Origin(
            time=o.time, depth=o.depth, latitude=o.latitude, longitude=o.longitude)])
        quake.preferred_origin_id = quake.origins[0].resource_id
        for (net, sta) in keep:
            for phase in "PS":
                p = selected[COLLAPSE][net, sta, phase]
                quake.picks.append(obspy.core.event.Pick(time=p.time, phase_hint=phase, waveform_id=p.waveform_id))
        obspy.Catalog([quake]).write(str(work / "event.xml"), format="QUAKEML")
        subprocess.run([*cli, str(STUDY / "scripts/sourcespec_capture.py"), str(work / "capture.npz"),
                        "-c", conf.name, "-q", "event.xml", "-w", str(stations), "-t", *map(str, traces),
                        "-o", "out"], cwd=work, check=True, capture_output=True)
        return dict(np.load(work / "capture.npz"))


with tempfile.TemporaryDirectory(prefix="inputs-", dir=scratch) as inputs:
    inputs = Path(inputs)
    inv.write(str(inputs / "stations.xml"), format="STATIONXML")
    wf.to_obspy(r["clean"]).write(str(inputs / "vel.mseed"), format="MSEED", encoding="FLOAT64", reclen=4096)
    captures = dict(velocity=sourcespec_run(OPTIONS, [inputs / "vel.mseed"], inputs / "stations.xml"))
    (inputs / "stations").mkdir()
    for net, sta in keep:
        (inputs / "stations" / f"{net}.{sta}.xml").symlink_to(DATA / "stations" / f"{net}.{sta}.xml")
    files = [one for t in r["clean"] for one in (DATA / "waveforms").glob(
        f"{t.id}__{t.stats.starttime.strftime('%Y%m%dT%H%M%S')}Z__*.mseed")]
    assert len(files) == len(r["clean"])
    captures["original"] = sourcespec_run(ORIGINAL, files, inputs / "stations")
# The same SourceSpec, the same fits as the study's (results/sourcespec.csv).
study_ss = pd.read_csv(OUT / "sourcespec.csv")
for row in study_ss.itertuples():
    assert captures["velocity"][f"fit|{row.reference_seed}"].tolist() == [
        row.reference_mw, row.reference_fc, row.reference_t_star], row.reference_seed
fit = r["fit"].set_index(["network", "station"])
seis_input = {t.id: t for t in r["clean"]}


def experiments(run, capture):
    """Per station of a run, two experiments on SourceSpec's own intermediates.
    1. seis's fit of SourceSpec's spectra and weights: a difference left is the fitters', one that
       goes away is the spectra's.
    2. seis's spectra of SourceSpec's processed traces, in its windows, on its grid (`freq_min` on its
       first frequency, where the grids agree: PORTING.md, difference 2): a match leaves SourceSpec's
       processing and grid as the source of the spectra's difference."""
    rows = []
    seeds = sorted(k[len("trace|"):-len("|data")] for k in capture if k.startswith("trace|") and k.endswith("|data"))
    for net, sta in keep:
        key = next((k[len("fit|"):] for k in capture if k.startswith(f"fit|{net}.{sta}.")), None)
        row = dict(run=run, network=net, station=sta, seis_mw=fit.mw[net, sta], seis_fc=fit.fc[net, sta],
                   seis_t_star=fit.t_star[net, sta], fitted=key is not None)
        if key is None:
            rows.append(row)
            continue
        f = capture[f"signal|{key}|freq_logspaced"]
        distance = capture[f"signal|{key}|hypo_dist"][0] * 1e3
        scale = capture[f"signal|{key}|coeff"][0] * distance
        signal = capture[f"signal|{key}|data_logspaced"] / scale
        noise = capture[f"noise|{key}|data_logspaced"] / scale
        weight = capture[f"weight|{key}|data_logspaced"]
        one = np.ones(1)
        got = source.fit_spectra_arrays(
            f, signal[None, :], noise[None, :], weight[None, :], one * distance, one * fit.travel_time[net, sta],
            one * 2500, one * 3500, one * 3500, one * 2500, one * 3500, one * .62, phase="S", free_surface=2,
            geometric_spreading="r_power_n", spreading_exponent=1, weighting="noise",
            fc_min=.5, fc_max=14, t_star_min=.001, t_star_max=.25)
        objective = sso.ssp_inversion.objective_func(f, sso.ssp_util.moment_to_mag(signal * scale), weight)
        theirs = capture[f"fit|{key}"]
        row.update(sourcespec_mw=theirs[0], sourcespec_fc=theirs[1], sourcespec_t_star=theirs[2],
                   seis_on_sourcespec_mw=got["mw"][0], seis_on_sourcespec_fc=got["fc"][0],
                   seis_on_sourcespec_t_star=got["t_star"][0], seis_on_sourcespec_status=int(got["status"][0]),
                   misfit_sourcespec=float(objective(theirs)),
                   misfit_seis_on_sourcespec=float(objective([got["mw"][0], got["fc"][0], got["t_star"][0]])),
                   sourcespec_grid_start=float(f[0]))
        # The components SourceSpec combined: those it did not set aside (and why it did).
        everything = [s for s in seeds if s.split(".")[:2] == [net, sta]]
        reasons = {s: str(capture[f"trace|{s}|ignore"][0]) or str(capture.get(f"component|{s}|ignore", [""])[0])
                   for s in everything}
        members = [s for s in everything if not reasons[s]]
        row["set_aside"] = "; ".join(f"{s.split('.')[-1]}: {why}" for s, why in reasons.items() if why)

        def seconds(seed, window):
            return (int(capture[f"trace|{seed}|{window}"][0]) - int(capture[f"trace|{seed}|start"][0])) / 1e9

        n = len(members)
        spectra = source.spectra_arrays(
            [capture[f"trace|{s}|data"] for s in members], [capture[f"trace|{s}|rate"][0] for s in members],
            np.arange(n), [seconds(s, "S1") for s in members], [seconds(s, "S2") for s in members],
            [seconds(s, "N1") for s in members], [seconds(s, "N2") for s in members], np.zeros(n, dtype=np.int64),
            taper_halfwidth=.05, smooth_width=.2, freq_min=float(f[0]), freq_max=14)
        combined = int(np.flatnonzero(spectra["row"] == -1)[0])
        m = min(len(f), len(spectra["frequency"]))
        row.update(components=n, grid_frequencies=m,
                   grid_relative=float(np.max(np.abs(spectra["frequency"][:m] - f[:m]) / f[:m])))
        for name, value in (("signal", signal), ("noise", noise), ("weight", weight)):
            ours = spectra[name][combined][:m]
            ok = np.isfinite(ours) & np.isfinite(value[:m])
            row[name + "_frequencies"] = int(ok.sum())
            row[name + "_relative"] = float(np.max(np.abs(ours[ok] - value[:m][ok]) / np.abs(value[:m][ok])))
        # How far SourceSpec's processed records are from seis's (relative to seis's peak), and
        # where its signal window starts relative to the S pick.
        row["processing_change"] = max(float(np.max(np.abs(capture[f"trace|{s}|data"] - np.asarray(seis_input[s].data)))
                                             / np.max(np.abs(seis_input[s].data))) for s in members)
        row["signal_window_start_after_pick"] = seconds(members[0], "S1") - (
            selected[COLLAPSE][net, sta, "S"].time.ns - int(capture[f"trace|{members[0]}|start"][0])) / 1e9
        rows.append(row)
    return rows


e2e = pd.DataFrame([row for run, capture in captures.items() for row in experiments(run, capture)])
e2e.to_csv(OUT / "oracle_end_to_end.csv", index=False)

# --- Peak velocities: ObsPy's response removal and filter, NumPy's maximum, stage by stage -------
ppv_rows = []
for eid, r in runs.items():
    theirs_vel = r["records"].copy().remove_response(inv, **response)
    theirs_filtered = wf.to_obspy(r["unfiltered"]).filter("bandpass", **band)
    motion = source.peak_ground_motion(r["vel"])
    for k, (raw_tr, ours_u, ours_v) in enumerate(zip(r["records"], r["unfiltered"], r["vel"])):
        assert raw_tr.id == ours_u.id == ours_v.id == theirs_vel[k].id == theirs_filtered[k].id
        u, v = np.asarray(ours_u.data), np.asarray(ours_v.data)
        p = motion.iloc[k]
        j = int(np.abs(v).argmax())
        ppv_rows.append(dict(
            event_id=eid, seed=raw_tr.id, samples=len(v),
            response=float(np.abs(u - theirs_vel[k].data).max() / np.abs(theirs_vel[k].data).max()),
            response_identical=int((u == theirs_vel[k].data).sum()),
            filter=float(np.abs(v - theirs_filtered[k].data).max() / np.abs(theirs_filtered[k].data).max()),
            filter_identical=int((v == theirs_filtered[k].data).sum()),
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


def end_to_end(run):
    e = e2e[(e2e.run == run) & e2e.fitted]
    within = ((e.seis_on_sourcespec_mw - e.sourcespec_mw).abs() <= 1e-3) & (
        (e.seis_on_sourcespec_fc - e.sourcespec_fc).abs() / e.sourcespec_fc <= 5e-3) & (
        (e.seis_on_sourcespec_t_star - e.sourcespec_t_star).abs() <= 5e-4)
    return dict(stations=int((e2e.run == run).sum()), fitted=len(e), fitter_within=int(within.sum()),
                seis_misfit_not_larger=int((e.misfit_seis_on_sourcespec <= e.misfit_sourcespec * (1 + 1e-6)).sum()),
                spectra_tolerance=1e-9,
                spectra_observed=float(e[["signal_relative", "noise_relative", "weight_relative"]].max().max()),
                grid_observed=float(e.grid_relative.max()), processing_change=float(e.processing_change.max()),
                mw_difference=dict(zip(e.station, (e.seis_mw - e.sourcespec_mw).abs())),
                fc_ratio=dict(zip(e.station, np.maximum(e.seis_fc / e.sourcespec_fc, e.sourcespec_fc / e.seis_fc))))


summary = dict(
    oracles=dict(spectra="SourceSpec 1.8 (functions called on seis's input of each stage)", records="ObsPy 1.5.2"),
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
              worst_misfit_ratio=float(fits.misfit_ratio.max()), best_misfit_ratio=float(fits.misfit_ratio.min()),
              outside=fits.loc[~tol_fit, ["event_id", "station", "mw_difference", "fc_relative", "t_star_difference",
                                         "misfit_ratio"]].to_dict("records")),
    derived=dict(tolerance=1e-12, **derived),
    energy=dict(tolerance=1e-9, energies=int(energy_ok.sum()),
                sourcespec_sum=float(energies.relative[energy_ok].max()),
                sourcespec_sum_median=float(energies.relative[energy_ok].median()),
                trapezoid=float(energies.trapezoid_relative[energies.energy.notna()].max()),
                oracle_only_nan=energies.loc[energies.oracle_energy.isna() & energies.energy.notna(),
                                             ["event_id", "station", "oracle_noise_ratio",
                                              "trapezoid_noise_ratio"]].to_dict("records"),
                both_nan=int((energies.oracle_energy.isna() & energies.energy.isna()).sum())),
    averages=dict(tolerance=1e-12, events=len(avg), parameters=avg_rows),
    scaling=dict(events=len(avg), oracle_inside=int(oracle_inside.sum()), seis_inside=int(study_inside.sum()),
                 same_events=bool((oracle_inside == study_inside.reindex(oracle_inside.index)).all())),
    peaks=dict(tolerance=dict(response=1e-9, filter=1e-11, peak="equal"), traces=len(ppv_rows),
               response=float(ppv_rows.response.max()), filter=float(ppv_rows["filter"].max()),
               filter_identical_traces=int((ppv_rows.filter_identical == ppv_rows.samples).sum()),
               response_identical_samples=int(ppv_rows.response_identical.sum()),
               samples=int(ppv_rows.samples.sum()), peaks_identical=int(ppv_rows.peak_identical.sum())),
    end_to_end={run: end_to_end(run) for run in captures},
    settings=dict(
        sourcespec_in_process={k: v for k, v in cfg.items() if k in (
            "wave_type", "weighting", "inv_algorithm", "fc_min_max", "t_star_min_max",
            "free_surface_amplification", "rps", "geom_spread_model", "geom_spread_n_exponent", "event")},
        sourcespec_in_process_note="all other settings SourceSpec 1.8's defaults; scipy.integrate.cumtrapz, which "
                                   "SourceSpec 1.8 imports and SciPy 1.14 removed, supplied as "
                                   "cumulative_trapezoid, as seis's oracle tests do",
        sourcespec_velocity_run=OPTIONS, sourcespec_original_run=ORIGINAL,
        obspy=dict(remove_response=response, filter=band,
                   simulate_seismometer=dict(paz_simulate="WOODANDERSON", taper=False, zero_mean=False,
                                             pitsasim=False))),
)
save("oracle_comparison", summary)

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle, SourceSpec 1.8, stage by stage on seis's own output from the stage before, then end
to end.

- Stage by stage: SourceSpec's functions, called as seis's oracle tests call them
  (scripts/sourcespec_oracle.py), on the windows seis cut, the spectra and weights seis fitted
  and seis's fitted station values, for P and for S.
- End to end: SourceSpec's own command (scripts/sourcespec_capture.py), its first pass for S and
  for P, on seis's corrected velocity as scripts/02_sourcespec.py runs it, and on the original files.

Run after the seis scripts: seis is rerun as scripts/01_spectra.py runs it and must reproduce the
results it wrote exactly. The settings given to SourceSpec are in results/oracle_comparison.json.
"""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import yaml
import obspy
from obspy.core.event import Catalog, Event, Origin, Pick, WaveformStreamID
import pandas as pd
import seis
import seis.io as sio
from seis import source

sys.path.insert(0, str(Path(__file__).parent))
import sourcespec_oracle as sso  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/ridgecrest-source"
warnings.simplefilter("ignore")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


settings = json.loads((OUT / "settings.json").read_text())
components = settings["components"]

# --- seis, as scripts/01_spectra.py runs it ----------------------------------------------------
catalog = sio.read_events(DATA / "events.xml")
inv = seis.read_inventory(DATA / "stations.xml")
raw = seis.spool(DATA / "waveforms.mseed")
vel = raw.remove_response(inv, output="VEL", pre_filt=(0.1, 0.2, 35, 45))
model = seis.LayeredModel(depth_min=[0], vp=[6000], vs=[3500])
runs = {}
for phase, selection in components.items():
    subset = seis.Spool(patch for station, letters in selection.items()
                        for patch in vel.select(station=station, channel=f"*[{letters}]"))
    spec = source.spectra(catalog, subset, phase=phase, window_length=5, pre=1, frequency_min=0.5,
                          frequency_max=30, settings={"noise_pre_time": 6})
    fits = source.fit_spectra(catalog, inv, model, spec, density=2700, free_surface=2)
    # (SourceSpec works on ObsPy's traces.)
    runs[phase] = dict(subset=subset, stream=subset.to_obspy(), spec=spec, fits=fits)

# The same seis, the same results as the study's.
study_stations = pd.read_csv(OUT / "stations.csv")
study_averages = pd.read_csv(OUT / "averages.csv")
for phase, r in runs.items():
    used = r["fits"]
    theirs = study_stations[study_stations.phase == phase]
    for c in ("mw", "fc", "t_star", "energy", "status"):
        assert np.array_equal(used[c].to_numpy(), theirs[c].to_numpy(), equal_nan=True), (phase, c)
    params = source.source_parameters(r["fits"])
    mine = study_averages[study_averages.phase == phase]
    for c in ("mw", "fc", "t_star"):
        assert np.array_equal(params[c].to_numpy(), mine[c].to_numpy()), (phase, c)
    r["params"] = params

# --- Spectra, fits, energies and averages: SourceSpec on seis's input of each stage -------------
station_inventory = obspy.read_inventory(str(DATA / "stations.xml"))
coords = {(n.code, s.code): (s.latitude, s.longitude, s.elevation) for n in station_inventory for s in n}
origins = catalog.origins[catalog.origins.preferred]
events = {row.event_id: (row.latitude, row.longitude) for row in origins.itertuples()}
origin = origins.set_index("event_id")
COMMON = dict(weighting="noise", inv_algorithm="TNC", fc_min_max=None, t_star_min_max=[0.001, 0.25],
              free_surface_amplification=2.0, rpp=0.52, rps=0.62, geom_spread_model="r_power_n",
              geom_spread_n_exponent=1.0,
              event=sso.AttributeDict(hypocenter=sso.AttributeDict(vp=6.0, vs=3.5, rho=2700.0)))
cfgs = {phase: sso.config(wave_type=phase, **COMMON) for phase in components}
windows, groups, fits, energies, averages, smoothing = [], [], [], [], [], []
for phase, r in runs.items():
    cfg = cfgs[phase]
    w, g, objects, check = sso.spectra(r["spec"], r["stream"], frequency_min=0.5, frequency_max=30, taper=0.05,
                                       smooth_width=0.2)
    # The experiment of PORTING.md, difference 1: the same, with SourceSpec's FFT of an even window
    # as seis computes it (every sample, frequencies k / (N delta)).
    w1, g1, objects1, _ = sso.spectra(r["spec"], r["stream"], frequency_min=0.5, frequency_max=30, taper=0.05,
                                      smooth_width=0.2, every_sample=True)
    w["relative_every_sample"] = w1.relative
    for name in ("signal", "noise", "weight"):
        g[name + "_relative_every_sample"] = g1[name + "_relative"]
    windows.append(w.assign(phase=phase))
    groups.append(g.assign(phase=phase))
    smoothing.append(check)
    fits.append(sso.fits(r["spec"], r["fits"], cfg, events=events, stations=coords, phase=phase).assign(phase=phase))
    en = sso.energies(r["fits"], objects, cfg, phase=phase)
    # SourceSpec's energy (its sum over linear frequencies) of the every-sample spectra: difference
    # 11 alone, without difference 1.
    en["oracle_energy_every_sample"] = sso.energies(r["fits"], objects1, cfg, phase=phase).oracle_energy
    en = pd.concat([en, sso.trapezoid_energy(r["spec"], r["fits"], cfg, phase=phase)], axis=1)
    energies.append(en.assign(phase=phase))
    averages.append(sso.averages(r["fits"], cfg).merge(r["params"], on="event_id").assign(phase=phase))
windows, groups, fits, energies, averages = (pd.concat(x, ignore_index=True)
                                             for x in (windows, groups, fits, energies, averages))
windows.to_csv(OUT / "oracle_windows.csv", index=False)
groups.to_csv(OUT / "oracle_spectra.csv", index=False)
fits["mw_difference"] = (fits.mw - fits.oracle_mw).abs()
fits["fc_relative"] = (fits.fc - fits.oracle_fc).abs() / fits.oracle_fc
fits["t_star_difference"] = (fits.t_star - fits.oracle_t_star).abs()
fits["misfit_ratio"] = fits.misfit_seis / fits.misfit_oracle
fits.to_csv(OUT / "oracle_fits.csv", index=False)
energies["relative"] = (energies.energy - energies.oracle_energy).abs() / energies.oracle_energy
energies["trapezoid_relative"] = (energies.energy - energies.trapezoid_energy).abs() / energies.trapezoid_energy
energies["relative_every_sample"] = ((energies.energy - energies.oracle_energy_every_sample).abs()
                                     / energies.oracle_energy_every_sample)
# The two parts of difference 11, without difference 1: seis's rule over SourceSpec's band, and where
# seis's integral ends.
energies["whole_band_relative"] = ((energies.trapezoid_energy_whole_band - energies.oracle_energy_every_sample).abs()
                                   / energies.oracle_energy_every_sample)
energies["end_relative"] = ((energies.trapezoid_energy - energies.trapezoid_energy_whole_band).abs()
                            / energies.trapezoid_energy_whole_band)
energies.to_csv(OUT / "oracle_energies.csv", index=False)
# The study's stress drops (k 0.32 for P, 0.21 for S, Vs 3,500 m/s) by SourceSpec's formulas, of
# SourceSpec's averages of seis's station values.
averages["k"] = averages.phase.map(dict(P=0.32, S=0.21))
averages["oracle_study_stress_drop"] = sso.ssp_util.static_stress_drop(
    sso.ssp_util.mag_to_moment(averages.oracle_mw),
    sso.ssp_util.source_radius(averages.oracle_fc, 3500.0, averages.k)) * 1e6
averages.to_csv(OUT / "oracle_averages.csv", index=False)

# --- SourceSpec end to end: its first pass, P and S, with its intermediates ---------------------
# Runs of SourceSpec's own `source_spec` command (unchanged; scripts/sourcespec_capture.py keeps
# what it computes on the way), in SourceSpec's own environment, per event and phase:
# - "velocity": as scripts/02_sourcespec.py runs it, on seis's corrected velocity of the selected
#   records (S: the 12 horizontals, which must reproduce results/station_comparison.csv; P: the
#   selected verticals, wave_type P, with the P constants of scripts/01_spectra.py);
# - "original": on the original files, the SCEDC miniSEED counts of the same records (unchanged,
#   written per event) and StationXML, with SourceSpec's own response correction.
# All with the picks and the configuration of 02_sourcespec.py, in `CONFIGS` (SourceSpec's
# defaults for everything else).
command = Path(os.environ.get("SOURCESPEC", STUDY / ".venv-sourcespec/bin/source_spec")).expanduser().absolute()
cli = [str(command.with_name("python")), "-I", "-B"]
CONFIG = {
    "wave_type": "S", "ignore_vertical": True, "correct_instrumental_response": False, "trace_units": "vel",
    "mis_oriented_channels": "Z, 1, 2",
    "vp_source": settings["vp"] / 1000, "vs_source": settings["vs"] / 1000,
    "vp_stations": settings["vp"] / 1000, "vs_stations": settings["vs"] / 1000,
    "vp_tt": settings["vp"] / 1000, "vs_tt": settings["vs"] / 1000,
    "rho_source": settings["density"], "rho_stations": settings["density"],
    "free_surface_amplification": settings["free_surface"], "rps": settings["radiation"][1],
    "noise_pre_time": settings["noise_pre"], "signal_pre_time": settings["signal_pre"],
    "win_length": settings["window"], "weighting": "noise",
    "t_star_min_max": ", ".join(map(str, settings["t_star_bounds"])), "ks": 0.21,
    "plot_show": False, "plot_save": False, "plot_station_map": False,
}
for instrument in ("shortp", "broadb"):
    CONFIG[f"bp_freqmin_{instrument}"] = settings["pre_filter"][0]
    CONFIG[f"bp_freqmax_{instrument}"] = settings["pre_filter"][-1]
    CONFIG[f"freq1_{instrument}"], CONFIG[f"freq2_{instrument}"] = settings["band"]
# P: SourceSpec's P wave on the same verticals seis fits (it combines whatever components it gets).
CONFIGS = {"S": CONFIG, "P": dict(CONFIG, wave_type="P", ignore_vertical=False, rpp=settings["radiation"][0],
                                  kp=0.32)}
ORIGINALS = {phase: dict(c, correct_instrumental_response=True, trace_units="auto") for phase, c in CONFIGS.items()}


def event_traces(phase, event_id):
    """seis's corrected velocity of the phase's selected components that record the event."""
    t0 = origin.loc[event_id, "time"].value
    return obspy.Stream([tr for tr in runs[phase]["stream"] if tr.stats.starttime.ns <= t0 <= tr.stats.endtime.ns])


originals = obspy.read(str(DATA / "waveforms.mseed"))
scratch = STUDY / "tmp"
scratch.mkdir(exist_ok=True)


def sourcespec_run(config, event_id, traces, selection):
    """SourceSpec's command for one event on `traces` (a miniSEED path), its configuration file the
    lines of `config` (SourceSpec's defaults for the rest); returns what sourcespec_capture.py kept."""
    o = origin.loc[event_id]
    number = event_id.split("=")[-1]
    picks = catalog.picks[(catalog.picks.event_id == event_id) & catalog.picks.station.isin(selection)]
    quake = Event(resource_id=f"smi:local/{number}", origins=[Origin(
        time=obspy.UTCDateTime(ns=o.time.value), latitude=o.latitude, longitude=o.longitude, depth=o.depth)])
    quake.preferred_origin_id = quake.origins[0].resource_id
    for row in picks.itertuples():
        quake.picks.append(Pick(time=obspy.UTCDateTime(ns=row.time.value), phase_hint=row.phase_hint,
                                waveform_id=WaveformStreamID(network_code=row.network, station_code=row.station,
                                                             location_code=row.location, channel_code=row.channel)))
    with tempfile.TemporaryDirectory(prefix="sourcespec-", dir=scratch) as work:
        work = Path(work)
        Catalog(events=[quake]).write(str(work / "event.xml"), format="QUAKEML")
        (work / "source_spec.conf").write_text("".join(f"{k} = {v}\n" for k, v in config.items()))
        subprocess.run([*cli, str(STUDY / "scripts/sourcespec_capture.py"), str(work / "capture.npz"),
                        "-c", "source_spec.conf", "-t", str(traces), "-q", "event.xml",
                        "-w", str(DATA / "stations.xml"), "-o", "output"], cwd=work, check=True, capture_output=True)
        out = dict(np.load(work / "capture.npz"))
        # Its event values: the weighted means of its YAML report, read as scripts/02_sourcespec.py reads them.
        report = yaml.safe_load((work / "output" / number / f"{number}.ssp.yaml").read_text())
        summary = report["summary_spectral_parameters"]
        for k in ("Mw", "fc", "t_star"):
            value = str(summary[k]["weighted_mean"]["value"])
            out[f"mean|{k}"] = np.array([float(value.removeprefix("np.float64(").removesuffix(")"))])
        out["mean|fc_count"] = np.array([int(summary["fc"]["weighted_mean"]["nobs"])])
        # Its warnings, which say why an instrument has no fit, without their wall-clock time stamps.
        out["log"] = np.array([" ".join(line.split()[2:]) for path in sorted((work / "output" / number).glob("*.log"))
                               for line in path.read_text().splitlines() if "WARNING" in line or "ERROR" in line],
                              dtype=str)
        return out


captures = {}
with tempfile.TemporaryDirectory(prefix="inputs-", dir=scratch) as inputs:
    inputs = Path(inputs)
    for phase, selection in components.items():
        for event_id in origin.index:
            traces = event_traces(phase, event_id)
            assert phase != "S" or len(traces) == 12
            number = event_id.split("=")[-1]
            path = inputs / f"{number}.{phase}.mseed"
            traces.write(str(path), format="MSEED", encoding="FLOAT64")
            captures[phase, "velocity", event_id] = sourcespec_run(CONFIGS[phase], event_id, path, selection)
            # The dataset's counts of the same records, unchanged: the file holds both events'
            # records under the same ids, which SourceSpec cannot tell apart.
            mine = obspy.Stream([tr for tr in originals if tr.id in {t.id for t in traces}
                                 and tr.stats.starttime.ns <= origin.loc[event_id, "time"].value <= tr.stats.endtime.ns])
            assert len(mine) == len(traces)
            path = inputs / f"{number}.{phase}.counts.mseed"
            mine.write(str(path), format="MSEED")
            assert all(np.array_equal(a.data, b.data) for a, b in zip(obspy.read(str(path)), mine))
            captures[phase, "original", event_id] = sourcespec_run(ORIGINALS[phase], event_id, path, selection)
# The same SourceSpec, the same fits as the study's (results/station_comparison.csv).
study_ss = pd.read_csv(OUT / "station_comparison.csv")
for row in study_ss.itertuples():
    eid = next(e for e in origin.index if e.endswith(f"={row.event_id}"))
    got = captures["S", "velocity", eid][f"fit|{row.instrument}"]
    assert got.tolist() == [row.mw_sourcespec, row.fc_sourcespec, row.t_star_sourcespec], row.instrument


def seeded(table):
    return table.assign(seed=lambda d: d.network + "." + d.station + "." + d.location + "." + d.channel).set_index(
        ["event_id", "seed"])


fit = {phase: seeded(r["fits"]) for phase, r in runs.items()}
# The isolation of the grid: seis's whole chain as the study ran it, with only its grid moved to
# start at SourceSpec's first frequency, where SourceSpec's log grid from 0.5 Hz starts (PORTING.md,
# difference 2). That frequency depends on the window's length (0.5988 Hz for 5 s windows; the P
# windows end before S and are shorter), so seis's chain runs once for each.
grid_starts = {phase: sorted({float(c[k][0]) for (ph, _, _), c in captures.items() if ph == phase for k in c
                              if k.startswith("signal|") and k.endswith("|freq_logspaced")}) for phase in runs}
grid_fit = {}
for phase, r in runs.items():
    for g in grid_starts[phase]:
        spec = source.spectra(catalog, r["subset"], phase=phase, window_length=5, pre=1, frequency_min=g,
                              frequency_max=30, settings={"noise_pre_time": 6})
        grid_fit[phase, g] = seeded(source.fit_spectra(catalog, inv, model, spec, density=2700, free_surface=2))


def seis_fit(spectra, distance_ratio):
    """seis's fit (as scripts/01_spectra.py fits) of one instrument's spectra, at a distance of
    `distance_ratio` times seis's own (the moment goes with the amplitude times the distance)."""
    spectra = spectra.update(data=spectra.data * distance_ratio)
    [got] = source.fit_spectra(catalog, inv, model, spectra, density=2700, free_surface=2).itertuples()
    return got.mw, got.fc, got.t_star, int(got.status)


def as_spectra(phase, event_id, key, pick_time, f, signal, noise, weight):
    """One instrument's spectra as the patch that `source.spectra` gives and `source.fit_spectra` takes."""
    both = ("spectrum", "frequency")
    labels = dict(zip(("network", "station", "location", "channel"), key.split(".")), event_id=event_id,
                  combined=True, snr=np.nan, pick_time=pick_time)
    return seis.Patch(signal[None, :], {"frequency": f, "noise": (both, noise[None, :]),
                                        "weight": (both, weight[None, :]),
                                        **{k: ("spectrum", np.array([v])) for k, v in labels.items()}},
                      both, {"phase": phase})


def seis_spectra(phase, event_id, key, traces, windows, frequency_min):
    """seis's combined spectrum of `traces` in given windows (ns: the signal's start and end, the
    noise's end). `source.spectra` places its windows by the picks, so the picks are put where it
    then takes these: with `pre=0` the signal starts at the phase's pick, and the noise, as long as
    the signal, ends at the P pick or `noise_pre_time` less the window's length before it."""
    start, end, noise_end = windows
    length = (end - start) / 1e9
    times = {"P": start} if phase == "P" else {"P": noise_end, "S": start}
    before = length + (start - noise_end) / 1e9 if phase == "P" else 0.0
    net, sta = key.split(".")[:2]
    picks = [Pick(time=obspy.UTCDateTime(ns=t), phase_hint=p, waveform_id=WaveformStreamID(net, sta))
             for p, t in times.items()]
    o = origin.loc[event_id]
    quake = Event(resource_id=event_id, picks=picks, origins=[Origin(
        time=obspy.UTCDateTime(ns=o.time.value), latitude=o.latitude, longitude=o.longitude, depth=o.depth)])
    spectra = source.spectra(Catalog(events=[quake]), obspy.Stream(traces), phase=phase, window_length=length, pre=0,
                             frequency_min=frequency_min, frequency_max=30, settings={"noise_pre_time": before})
    found = {k: spectra.get_array(k).astype("datetime64[ns]").astype(np.int64)
             for k in ("signal_start", "signal_end", "noise_end")}
    assert all((abs(v - t) <= 1).all() for v, t in zip(found.values(), windows)), (key, found, windows)
    return spectra.select(combined=spectra.get_array("combined"))


def experiments(phase, run, event_id, capture):
    """Per instrument of a run, the experiments on SourceSpec's own intermediates, from seis's
    result to SourceSpec's one change at a time:
    - grid: seis's chain with its grid starting at SourceSpec's first frequency;
    - windows: seis's spectra of seis's own records in SourceSpec's windows, on that grid;
    - processing: seis's fit of its own spectra and weights of SourceSpec's processed records, in
      SourceSpec's windows, on the grid of the step before (these spectra equal SourceSpec's on the
      frequencies both have: a match leaves SourceSpec's processing as the source of the spectra's
      difference);
    - spectra: seis's fit of SourceSpec's own spectra and weights, with SourceSpec's frequency past
      seis's last, its weight scaled on it, and its FFT of an even window (differences 2 and 1);
    - fitter: that fit against SourceSpec's (a difference left is the fitters')."""
    rows = []
    seis_input = {tr.id: tr for tr in event_traces(phase, event_id)}
    seeds = sorted(k[len("trace|"):-len("|data")] for k in capture if k.startswith("trace|") and k.endswith("|data"))
    instruments = sorted({k.split("|")[1] for k in capture if k.startswith("fit|")})
    for key in instruments:
        net, sta = key.split(".")[:2]
        mine = fit[phase].loc[(event_id, key)]
        moved = grid_fit[phase, float(capture[f"signal|{key}|freq_logspaced"][0])].loc[(event_id, key)]
        row = dict(phase=phase, run=run, event_id=event_id.split("=")[-1], instrument=key,
                   seis_status=int(mine.status), seis_mw=mine.mw, seis_fc=mine.fc, seis_t_star=mine.t_star,
                   seis_grid_mw=moved.mw, seis_grid_fc=moved.fc, seis_grid_t_star=moved.t_star,
                   seis_grid_status=int(moved.status))
        f = capture[f"signal|{key}|freq_logspaced"]
        distance = capture[f"signal|{key}|hypo_dist"][0] * 1e3
        scale = capture[f"signal|{key}|coeff"][0] * distance
        signal = capture[f"signal|{key}|data_logspaced"] / scale
        noise = capture[f"noise|{key}|data_logspaced"] / scale
        weight = capture[f"weight|{key}|data_logspaced"]
        pick_time = origin.loc[event_id, "time"] + pd.Timedelta(mine.travel_time, "s")
        got = seis_fit(as_spectra(phase, event_id, key, pick_time.to_datetime64(), f, signal, noise, weight),
                       distance / mine.distance)
        objective = sso.ssp_inversion.objective_func(f, sso.ssp_util.moment_to_mag(signal * scale), weight)
        theirs = capture[f"fit|{key}"]
        row.update(sourcespec_mw=theirs[0], sourcespec_fc=theirs[1], sourcespec_t_star=theirs[2],
                   seis_on_sourcespec_mw=got[0], seis_on_sourcespec_fc=got[1], seis_on_sourcespec_t_star=got[2],
                   seis_on_sourcespec_status=got[3],
                   sourcespec_at_mw_limit=bool(np.isclose(theirs[0], capture[f"mw_limits|{key}"], rtol=1e-6,
                                                          atol=0).any()),
                   misfit_sourcespec=float(objective(theirs)),
                   misfit_seis_on_sourcespec=float(objective(list(got[:3]))), sourcespec_grid_start=float(f[0]))
        # The components SourceSpec combined: those it did not set aside (and why it did).
        everything = [s for s in seeds if s.split(".")[:2] == [net, sta]]
        reasons = {s: str(capture[f"trace|{s}|ignore"][0]) or str(capture.get(f"component|{s}|ignore", [""])[0])
                   for s in everything}
        members = [s for s in everything if not reasons[s]]
        row["set_aside"] = "; ".join(f"{s.split('.')[-1]}: {why}" for s, why in reasons.items() if why)

        def seconds(seed, window):
            return (int(capture[f"trace|{seed}|{window}"][0]) - int(capture[f"trace|{seed}|start"][0])) / 1e9

        assert all(seis_input[s].stats.sampling_rate == capture[f"trace|{s}|rate"][0] for s in members)
        n = len(members)
        [windows] = {tuple(int(capture[f"trace|{s}|{w}"][0]) for w in (f"{phase}1", f"{phase}2", "N2")) for s in members}
        processed = []
        for s in members:
            processed.append(seis_input[s].copy())
            processed[-1].data = capture[f"trace|{s}|data"]
            processed[-1].stats.starttime = obspy.UTCDateTime(ns=int(capture[f"trace|{s}|start"][0]))
        of_processed, of_own = (seis_spectra(phase, event_id, key, traces, windows, float(f[0]))
                                for traces in (processed, [seis_input[s] for s in members]))
        spectra = dict(frequency=np.asarray(of_processed.get_array("frequency")), signal=of_processed.data[0],
                       noise=of_processed.get_array("noise")[0], weight=of_processed.get_array("weight")[0])
        q = seis_fit(of_processed, distance / mine.distance)
        row.update(seis_processed_mw=q[0], seis_processed_fc=q[1], seis_processed_t_star=q[2],
                   seis_processed_status=q[3])
        # The signal window in samples: seis's rule on SourceSpec's times (the start rounded to a
        # sample, then the length, both halves away from zero, the end sample included).
        row["seis_window_samples"] = " ".join(sorted({str(int(np.floor(
            (seconds(s, f"{phase}2") - seconds(s, f"{phase}1")) * capture[f"trace|{s}|rate"][0] + 0.5)) + 1)
            for s in members}))
        w = seis_fit(of_own, distance / mine.distance)
        row.update(seis_windows_mw=w[0], seis_windows_fc=w[1], seis_windows_t_star=w[2], seis_windows_status=w[3])
        # The length of SourceSpec's signal windows, in samples: an even one has the FFT of
        # PORTING.md, difference 1.
        # (ObsPy's trim keeps the samples nearest the window's ends, rounding halves away from zero.)
        def nearest(s, w):
            return int(np.floor((int(capture[f"trace|{s}|{w}"][0]) - int(capture[f"trace|{s}|start"][0]))
                                * capture[f"trace|{s}|rate"][0] / 1e9 + 0.5))

        lengths = {nearest(s, f"{phase}2") - nearest(s, f"{phase}1") + 1 for s in members}
        # Where SourceSpec's signal window starts and ends, in samples from the record's start: the two
        # rules can give other lengths only where the start falls between samples (or an end on a tie).
        row["sourcespec_window_position"] = " ".join(sorted({
            "{:.3f}-{:.3f}".format(*((int(capture[f"trace|{s}|{w}"][0]) - int(capture[f"trace|{s}|start"][0]))
                                      * capture[f"trace|{s}|rate"][0] / 1e9 for w in (f"{phase}1", f"{phase}2")))
            for s in members}))
        # The sensor's burial depth (m), which seis's distance counts and SourceSpec's does not (difference 27).
        row["burial_depth"] = max(station_inventory.get_coordinates(
            s, obspy.UTCDateTime(ns=int(capture[f"trace|{s}|start"][0])))["local_depth"] for s in members)
        row["even_window"] = any(x % 2 == 0 for x in lengths)
        row["sourcespec_window_samples"] = " ".join(str(x) for x in sorted(lengths))
        m = min(len(f), len(spectra["frequency"]))
        row.update(components=n, grid_frequencies=m, sourcespec_grid_points=len(f),
                   seis_grid_points=len(spectra["frequency"]), sourcespec_last_frequency=float(f[-1]),
                   seis_last_frequency=float(spectra["frequency"][-1]),
                   grid_relative=float(np.max(np.abs(spectra["frequency"][:m] - f[:m]) / f[:m])))
        for name, value in (("signal", signal), ("noise", noise), ("weight", weight)):
            ours = spectra[name][:m]
            ok = np.isfinite(ours) & np.isfinite(value[:m])
            row[name + "_frequencies"] = int(ok.sum())
            row[name + "_relative"] = float(np.max(np.abs(ours[ok] - value[:m][ok]) / np.abs(value[:m][ok])))
            ratio = ours[ok] / value[:m][ok]
            row[name + "_ratio_spread"] = float(ratio.max() / ratio.min() - 1)
        # SourceSpec scales its weight to a peak of 1 on its own grid, which can reach a frequency
        # past seis's last (PORTING.md, difference 2); on seis's frequencies, scaled as seis scales:
        row["weight_peak_past_seis_grid"] = bool(np.max(weight[m:], initial=0) > np.max(weight[:m]))
        theirs = weight[:m] / np.max(weight[:m])
        theirs[theirs <= 0] = 0.001
        ours = spectra["weight"][:m]
        ok = np.isfinite(ours) & np.isfinite(theirs)
        row["weight_rescaled_relative"] = float(np.max(np.abs(ours[ok] - theirs[ok]) / theirs[ok]))
        # How far SourceSpec's processed records are from seis's (relative to seis's peak).
        row["processing_change"] = max(float(np.max(np.abs(capture[f"trace|{s}|data"] - np.asarray(seis_input[s].data)))
                                             / np.max(np.abs(seis_input[s].data))) for s in members)
        rows.append(row)
    return rows


e2e = pd.DataFrame([row for (phase, run, eid), capture in captures.items()
                    for row in experiments(phase, run, eid, capture)])
e2e.to_csv(OUT / "oracle_end_to_end.csv", index=False)
# SourceSpec's event values of every run beside seis's averages; the S velocity run's are the
# study's (results/sourcespec.json).
study_runs = {a["event"]: a["weighted_mean"] for a in json.loads((OUT / "sourcespec.json").read_text())["attempts"]}
event_rows = []
for (phase, run, eid), capture in captures.items():
    number = int(eid.split("=")[-1])
    seis_avg = study_averages[study_averages.phase == phase].set_index("event")
    row = dict(phase=phase, run=run, event=number, seis_mw=float(seis_avg.loc[number, "mw"]),
               seis_fc=float(seis_avg.loc[number, "fc"]),
               **{f"sourcespec_{k.lower()}": float(capture[f"mean|{k}"][0]) for k in ("Mw", "fc", "t_star")},
               sourcespec_fc_count=int(capture["mean|fc_count"][0]))
    if (phase, run) == ("S", "velocity"):
        assert [row["sourcespec_mw"], row["sourcespec_fc"]] == [study_runs[number]["mw"], study_runs[number]["fc"]]
    event_rows.append(row)
events_e2e = pd.DataFrame(event_rows)
events_e2e.to_csv(OUT / "oracle_end_to_end_events.csv", index=False)

# --- Tolerances, observed values and verdicts ---------------------------------------------------
tol_fit = (fits.mw_difference <= 1e-3) & (fits.fc_relative <= 5e-3) & (fits.t_star_difference <= 5e-4)
seis_better = fits.misfit_seis <= fits.misfit_oracle * (1 + 1e-6)
energy_ok = energies.oracle_energy.notna() & energies.energy.notna()
derived = {}
for col in ("m0", "radius", "stress_drop", "quality_factor"):
    ok = fits[col].notna() & fits["oracle_" + col].notna()
    derived[col] = dict(compared=int(ok.sum()), identical=int((fits[col] == fits["oracle_" + col])[ok].sum()),
                        observed=float(((fits[col] - fits["oracle_" + col]).abs() / fits["oracle_" + col].abs())[ok].max()))
avg_rows = {}
for name, (column, _, _) in sso.PARAMETERS.items():
    a, b = averages[column], averages["oracle_" + column]
    avg_rows[column] = dict(observed=float(((a - b).abs() / b.abs()).max()), identical=int((a == b).sum()),
                            counts_equal=bool((averages[column + "_count"] == averages["oracle_" + column + "_count"]).all()))
study_stress = study_averages.set_index(["event", "phase"]).stress_Pa
oracle_stress = averages.assign(event=averages.event_id.str.split("=").str[-1].astype(int)).set_index(
    ["event", "phase"]).oracle_study_stress_drop


def stays(e, a, b):
    """Per instrument: whether one step of the isolation keeps the fit within the fit tolerance."""
    return (((e[f"{b}_mw"] - e[f"{a}_mw"]).abs() <= 1e-3) & ((e[f"{b}_fc"] / e[f"{a}_fc"] - 1).abs() <= 5e-3)
            & ((e[f"{b}_t_star"] - e[f"{a}_t_star"]).abs() <= 5e-4))


def step(e, a, b):
    """How far one step of the isolation moves the station values: Mw difference and corner ratio
    (b over a) over the instruments, and how many stay within the fit tolerance."""
    mw = (e[f"{b}_mw"] - e[f"{a}_mw"]).abs()
    ratio = e[f"{b}_fc"] / e[f"{a}_fc"]
    within = stays(e, a, b)
    return dict(within=int(within.sum()), mw_difference_max=float(mw.max()),
                fc_ratio=[float(ratio.min()), float(ratio.max())])


def not_fitted(phase, run):
    """The instruments seis fitted that SourceSpec's command did not, with SourceSpec's reasons: the
    components it set aside, and its warnings that name the station."""
    rows = []
    for (ph, rn, eid), capture in captures.items():
        if (ph, rn) != (phase, run):
            continue
        fitted = {k.split("|")[1] for k in capture if k.startswith("fit|")}
        seeds = [k.split("|")[1] for k in capture if k.startswith("trace|") and k.endswith("|data")]
        for ev_id, key in fit[phase].index:
            if ev_id != eid or key in fitted:
                continue
            net, sta = key.split(".")[:2]
            rows.append(dict(event_id=eid.split("=")[-1], instrument=key,
                             seis_status=int(fit[phase].loc[(eid, key)].status),
                             set_aside="; ".join(f"{x.split('.')[-1]}: {capture[f'trace|{x}|ignore'][0]}"
                                                 for x in seeds if x.split(".")[:2] == [net, sta]
                                                 and str(capture[f"trace|{x}|ignore"][0])),
                             warnings=" | ".join(line for line in capture["log"] if f"{net}.{sta}." in line)))
    return rows


def verdict_of(e, missing):
    """The end-to-end verdict, citing each seis-source difference where the data show it: 1 where a
    window is even, 27 where the windows-and-distances step leaves tolerance at a buried sensor, 28
    where a window's length differs, 26 where SourceSpec's clipping check set components aside, 8
    where SourceSpec's Mw ended at one of its limits."""
    windows_moved = ~stays(e, "seis_grid", "seis_windows")
    cited = ((["1 (the FFT of an even window)"] if e.even_window.any() else []) + ["2", "7"]
             + (["8 (the limits of Mw)"] if e.sourcespec_at_mw_limit.any() else [])
             + (["27 (the distance to the sensor)"] if (windows_moved & (e.burial_depth > 0)).any() else [])
             + (["28 (the window's samples)"] if (e.seis_window_samples != e.sourcespec_window_samples).any() else [])
             + (["26 (SourceSpec's clipping check)"] if any("clipping" in x["set_aside"] for x in missing) else []))
    new = [n for n in ("27", "28") if any(c.startswith(n + " ") for c in cited)]
    return ("differs: documented deviation (seis-source differences " + ", ".join(cited)
            + (f"; {' and '.join(new)} in seis#54" if new else "")
            + "; and an input difference of these runs, SourceSpec's own processing of the records)")


def end_to_end(phase, run):
    e = e2e[(e2e.phase == phase) & (e2e.run == run)]
    missing = not_fitted(phase, run)
    within = ((e.seis_on_sourcespec_mw - e.sourcespec_mw).abs() <= 1e-3) & (
        (e.seis_on_sourcespec_fc - e.sourcespec_fc).abs() / e.sourcespec_fc <= 5e-3) & (
        (e.seis_on_sourcespec_t_star - e.sourcespec_t_star).abs() <= 5e-4)
    ev = events_e2e[(events_e2e.phase == phase) & (events_e2e.run == run)]
    return dict(instruments=len(e), fitter_within=int(within.sum()),
                seis_misfit_not_larger=int((e.misfit_seis_on_sourcespec <= e.misfit_sourcespec * (1 + 1e-6)).sum()),
                spectra_tolerance=1e-9,
                spectra_observed=float(e[["signal_relative", "noise_relative", "weight_relative"]].max().max()),
                signal_noise_observed=float(e[["signal_relative", "noise_relative"]].max().max()),
                even_windows=int(e.even_window.sum()),
                signal_noise_observed_odd_windows=float(e.loc[~e.even_window, ["signal_relative", "noise_relative"]]
                                                        .max().max()) if (~e.even_window).any() else None,
                weight_rescaled_observed_odd_windows=float(e.weight_rescaled_relative[~e.even_window].max())
                if (~e.even_window).any() else None,
                weight_peak_past_seis_grid=int(e.weight_peak_past_seis_grid.sum()),
                weight_rescaled_observed=float(e.weight_rescaled_relative.max()),
                compared_frequencies=sorted({int(x) for x in e.grid_frequencies}),
                sourcespec_frequencies=sorted({int(x) for x in e.sourcespec_grid_points}),
                sourcespec_last_frequency=sorted({float(x) for x in e.sourcespec_last_frequency}),
                seis_last_frequency=sorted({float(x) for x in e.seis_last_frequency}),
                at_mw_limit=[f"{x.event_id} {x.instrument}" for x in e[e.sourcespec_at_mw_limit].itertuples()],
                identical_station_values=int(((e.seis_mw == e.sourcespec_mw) & (e.seis_fc == e.sourcespec_fc)).sum()),
                mw_within=int(((e.seis_mw - e.sourcespec_mw).abs() <= 1e-3).sum()),
                mw_difference=[float((e.seis_mw - e.sourcespec_mw).abs().min()),
                               float((e.seis_mw - e.sourcespec_mw).abs().median()),
                               float((e.seis_mw - e.sourcespec_mw).abs().max())],
                fc_ratio_seis_over_sourcespec=[float((e.seis_fc / e.sourcespec_fc).min()),
                                               float((e.seis_fc / e.sourcespec_fc).max())],
                fc_ratio_sourcespec_over_seis=[float((e.sourcespec_fc / e.seis_fc).min()),
                                               float((e.sourcespec_fc / e.seis_fc).max())],
                misfit_ratio=[float((e.misfit_seis_on_sourcespec / e.misfit_sourcespec).min()),
                              float((e.misfit_seis_on_sourcespec / e.misfit_sourcespec).max())],
                # One change at a time, from seis's result to SourceSpec's (experiments()).
                isolation=dict(grid=step(e, "seis", "seis_grid"), windows=step(e, "seis_grid", "seis_windows"),
                               processing=step(e, "seis_windows", "seis_processed"),
                               spectra=step(e, "seis_processed", "seis_on_sourcespec"),
                               fitter=step(e, "seis_on_sourcespec", "sourcespec")),
                not_converged=e.loc[(e[["seis_status", "seis_grid_status", "seis_windows_status",
                                        "seis_processed_status", "seis_on_sourcespec_status"]] != 0).any(axis=1),
                                    ["event_id", "instrument", "seis_status", "seis_grid_status",
                                     "seis_windows_status", "seis_processed_status", "seis_on_sourcespec_status",
                                     "seis_on_sourcespec_fc"]].to_dict("records"),
                window_samples_differ=e.loc[e.seis_window_samples != e.sourcespec_window_samples,
                                            ["event_id", "instrument", "seis_window_samples",
                                             "sourcespec_window_samples"]].to_dict("records"),
                seis_instruments=sum(len(x) for x in [[k for (ev_id, k) in fit[phase].index if ev_id == eid]
                                                      for eid in origin.index]),
                not_fitted=missing,
                grid_observed=float(e.grid_relative.max()), processing_change=float(e.processing_change.max()),
                set_aside=e.loc[e.set_aside.fillna("") != "", ["event_id", "instrument", "set_aside"]].to_dict("records"),
                events=ev.drop(columns=["phase", "run"]).to_dict("records"),
                event_fc_ratio_sourcespec_over_seis=[float(x) for x in ev.sourcespec_fc / ev.seis_fc],
                event_mw_difference=[float(x) for x in ev.sourcespec_mw - ev.seis_mw],
                verdict=verdict_of(e, missing))


summary = dict(
    oracle="SourceSpec 1.8 (functions called on seis's input of each stage; its command end to end)",
    component_spectra=dict(tolerance=1e-9, spectra=len(windows), observed=float(windows.relative.max()),
                           odd_windows_observed=float(windows.relative[windows.n_samples % 2 == 1].max()),
                           even_windows=int((windows.n_samples % 2 == 0).sum()),
                           even_windows_beyond=int(((windows.n_samples % 2 == 0) & (windows.relative > 1e-9)).sum()),
                           observed_every_sample=float(windows.relative_every_sample.max()),
                           nan_pattern_equal=bool(windows.same_nan.all())),
    combined_spectra=dict(tolerance=1e-9, spectra=len(groups),
                          observed=float(groups[["signal_relative", "noise_relative"]].max().max()),
                          beyond=int((groups[["signal_relative", "noise_relative", "weight_relative"]].max(axis=1)
                                      > 1e-9).sum()),
                          observed_every_sample=float(groups[["signal_relative_every_sample",
                                                              "noise_relative_every_sample"]].max().max()),
                          weight_observed=float(groups.weight_relative.max()),
                          weight_observed_every_sample=float(groups.weight_relative_every_sample.max()),
                          snr_observed=float(groups.snr_relative.max()),
                          smoothing_replica=float(max(smoothing))),
    fits=dict(tolerance=dict(mw=1e-3, fc_relative=5e-3, t_star=5e-4, misfit="seis at most 1e-6 above"),
              fits=len(fits), within=int(tol_fit.sum()), seis_misfit_not_larger=int(seis_better.sum()),
              mw_within=int((fits.mw_difference <= 1e-3).sum()), fc_within=int((fits.fc_relative <= 5e-3).sum()),
              t_star_within=int((fits.t_star_difference <= 5e-4).sum()),
              identical=int(((fits.mw == fits.oracle_mw) & (fits.fc == fits.oracle_fc)
                             & (fits.t_star == fits.oracle_t_star)).sum()),
              worst=dict(mw=float(fits.mw_difference.max()), fc_relative=float(fits.fc_relative.max()),
                         t_star=float(fits.t_star_difference.max())),
              worst_misfit_ratio=float(fits.misfit_ratio.max()), best_misfit_ratio=float(fits.misfit_ratio.min()),
              outside=fits.loc[~tol_fit, ["phase", "event_id", "station", "status", "mw_difference", "fc_relative",
                                         "t_star_difference", "misfit_ratio",
                                         "oracle_at_mw_limit"]].to_dict("records"),
              at_mw_limit=int(fits.oracle_at_mw_limit.eq(True).sum())),
    derived=dict(tolerance=1e-12, **derived),
    energy=dict(tolerance=1e-9, energies=int(energy_ok.sum()),
                sourcespec_sum=float(energies.relative[energy_ok].max()),
                sourcespec_sum_median=float(energies.relative[energy_ok].median()),
                within_1_percent=int((energies.relative[energy_ok] <= 0.01).sum()),
                sourcespec_sum_every_sample=float(energies.relative_every_sample[energy_ok].max()),
                sourcespec_sum_every_sample_median=float(energies.relative_every_sample[energy_ok].median()),
                within_1_percent_every_sample=int((energies.relative_every_sample[energy_ok] <= 0.01).sum()),
                trapezoid=float(energies.trapezoid_relative[energies.energy.notna()].max()),
                rule_alone=float(energies.whole_band_relative[energy_ok].max()),
                rule_alone_median=float(energies.whole_band_relative[energy_ok].median()),
                end_alone=float(energies.end_relative[energy_ok].max()),
                ends_below_the_band=int((energies.end_relative[energy_ok] > 1e-9).sum()),
                oracle_only_nan=energies.loc[energies.oracle_energy.isna() & energies.energy.notna(),
                                             ["phase", "event_id", "station", "oracle_noise_ratio",
                                              "trapezoid_noise_ratio"]].to_dict("records"),
                both_nan=int((energies.oracle_energy.isna() & energies.energy.isna()).sum())),
    averages=dict(tolerance=1e-12, averages=len(averages), parameters=avg_rows),
    study_stress_drop=dict(tolerance=1e-12, observed=float(
        ((oracle_stress - study_stress.reindex(oracle_stress.index)).abs() / oracle_stress).max())),
    end_to_end={f"{phase} {run}": end_to_end(phase, run) for phase in ("S", "P") for run in ("velocity", "original")},
    end_to_end_grid_starts=grid_starts,
    verdicts=dict(
        component_spectra="differs: documented deviation (the even P windows, seis-source difference 1)",
        combined_spectra="differs: documented deviation (the even P windows, seis-source difference 1)",
        fits="differs: documented deviation (TNC stops at a higher misfit, seis-source difference 7, or at its "
             "limit of Mw, difference 8)",
        derived="agrees within tolerance",
        energy="differs: documented deviation (the integration rule and the end of the integral, seis-source "
               "difference 11, and at the even P windows also SourceSpec's FFT, difference 1)",
        averages="agrees within tolerance",
        study_stress_drop="agrees within tolerance"),
    settings=dict(
        sourcespec_in_process={k: v for k, v in COMMON.items()},
        sourcespec_in_process_note="all other settings SourceSpec 1.8's defaults; scipy.integrate.cumtrapz, which "
                                   "SourceSpec 1.8 imports and SciPy 1.14 removed, supplied as "
                                   "cumulative_trapezoid, as seis's oracle tests do",
        sourcespec_velocity_run=CONFIGS, sourcespec_original_run=ORIGINALS),
)
save("oracle_comparison", summary)

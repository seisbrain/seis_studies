# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle, SourceSpec 1.8, stage by stage on seis's own output from the stage before, then end
to end.

- Stage by stage: SourceSpec's functions, called as seis's oracle tests call them
  (scripts/sourcespec_oracle.py), on the windows seis cut, the spectra and weights seis fitted
  and seis's fitted station values, for P and for S.
- End to end: SourceSpec's own command (scripts/sourcespec_capture.py), its first S pass, on
  seis's corrected velocity as scripts/02_sourcespec.py runs it, and on the original files.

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
from seis.core import velocity
import seis.waveform as wf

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
raw = seis.read(DATA / "waveforms.mseed")
vel = raw.remove_response(inv, output="VEL", pre_filt=(0.1, 0.2, 35, 45))
model = velocity.layered_model([0], [6000], [3500])
runs = {}
for phase, selection in components.items():
    subset = seis.Stream([tr for tr in vel if tr.stats.channel[-1] in selection.get(tr.stats.station, "")])
    spec = source.spectra(catalog, subset, phase=phase, window_length=5, noise_pre_time=6, signal_pre_time=1,
                          freq_min=0.5, freq_max=30)
    fits = source.fit_spectra(catalog, inv, model, spec, density=2700, free_surface=2, n=2, gamma=1)
    runs[phase] = dict(subset=subset, spec=spec, fits=fits)

# The same seis, the same results as the study's.
study_stations = pd.read_csv(OUT / "stations.csv")
study_averages = pd.read_csv(OUT / "averages.csv")
for phase, r in runs.items():
    used = source.averaged_fits(r["fits"])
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
    w, g, objects, check = sso.spectra(r["spec"], r["subset"], freq_min=0.5, freq_max=30, taper=0.05,
                                       smooth_width=0.2)
    # The experiment of PORTING.md, difference 1: the same, with SourceSpec's FFT of an even window
    # as seis computes it (every sample, frequencies k / (N delta)).
    w1, g1, _, _ = sso.spectra(r["spec"], r["subset"], freq_min=0.5, freq_max=30, taper=0.05,
                               smooth_width=0.2, every_sample=True)
    w["relative_every_sample"] = w1.relative
    for name in ("signal", "noise", "weight"):
        g[name + "_relative_every_sample"] = g1[name + "_relative"]
    windows.append(w.assign(phase=phase))
    groups.append(g.assign(phase=phase))
    smoothing.append(check)
    fits.append(sso.fits(r["spec"], r["fits"], cfg, events=events, stations=coords, phase=phase).assign(phase=phase))
    en = sso.energies(r["fits"], objects, cfg, phase=phase)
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
energies.to_csv(OUT / "oracle_energies.csv", index=False)
# The study's stress drops (k 0.32 for P, 0.21 for S, Vs 3,500 m/s) by SourceSpec's formulas, of
# SourceSpec's averages of seis's station values.
averages["k"] = averages.phase.map(dict(P=0.32, S=0.21))
averages["oracle_study_stress_drop"] = sso.ssp_util.static_stress_drop(
    sso.ssp_util.mag_to_moment(averages.oracle_mw),
    sso.ssp_util.source_radius(averages.oracle_fc, 3500.0, averages.k)) * 1e6
averages.to_csv(OUT / "oracle_averages.csv", index=False)

# --- SourceSpec end to end: its first S pass, with its intermediates ---------------------------
# Two runs of SourceSpec's own `source_spec` command (unchanged; scripts/sourcespec_capture.py keeps
# what it computes on the way), in SourceSpec's own environment, per event:
# - "velocity": as scripts/02_sourcespec.py runs it, on seis's corrected velocity of the 12
#   selected horizontals, which must reproduce results/station_comparison.csv;
# - "original": on the original files, the SCEDC miniSEED counts of the 12 selected records
#   (unchanged, written per event) and StationXML, with SourceSpec's own response correction.
# Both with the picks and the configuration of 02_sourcespec.py, in `CONFIG` (SourceSpec's defaults
# for everything else).
command = Path(os.environ.get("SOURCESPEC", STUDY / ".venv-sourcespec/bin/source_spec")).expanduser().absolute()
cli = [str(command.with_name("python")), "-I", "-B"]
selection = components["S"]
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
S = runs["S"]


def event_traces(event_id):
    """seis's corrected velocity of the selected S components that record the event."""
    t0 = origin.loc[event_id, "time"].value
    return seis.Stream([tr for tr in S["subset"] if tr.stats.starttime.ns <= t0 <= tr.stats.endtime.ns])


ORIGINAL = dict(CONFIG, correct_instrumental_response=True, trace_units="auto")
originals = obspy.read(str(DATA / "waveforms.mseed"))
scratch = STUDY / "tmp"
scratch.mkdir(exist_ok=True)


def sourcespec_run(config, event_id, traces):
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
        return out


captures = {}
with tempfile.TemporaryDirectory(prefix="inputs-", dir=scratch) as inputs:
    inputs = Path(inputs)
    for event_id in origin.index:
        traces = event_traces(event_id)
        assert len(traces) == 12
        path = inputs / f"{event_id.split('=')[-1]}.mseed"
        wf.to_obspy(traces).write(str(path), format="MSEED", encoding="FLOAT64")
        captures["velocity", event_id] = sourcespec_run(CONFIG, event_id, path)
        # The dataset's counts of the same 12 records, unchanged: the file holds both events' records
        # under the same ids, which SourceSpec cannot tell apart.
        mine = obspy.Stream([tr for tr in originals if tr.id in {t.id for t in traces}
                             and tr.stats.starttime.ns <= origin.loc[event_id, "time"].value <= tr.stats.endtime.ns])
        assert len(mine) == 12
        path = inputs / f"{event_id.split('=')[-1]}.counts.mseed"
        mine.write(str(path), format="MSEED")
        assert all(np.array_equal(a.data, b.data) for a, b in zip(obspy.read(str(path)), mine))
        captures["original", event_id] = sourcespec_run(ORIGINAL, event_id, path)
# The same SourceSpec, the same fits as the study's (results/station_comparison.csv).
study_ss = pd.read_csv(OUT / "station_comparison.csv")
for row in study_ss.itertuples():
    eid = next(e for e in origin.index if e.endswith(f"={row.event_id}"))
    got = captures["velocity", eid][f"fit|{row.instrument}"]
    assert got.tolist() == [row.mw_sourcespec, row.fc_sourcespec, row.t_star_sourcespec], row.instrument
fit = S["fits"].assign(seed=lambda d: d.network + "." + d.station + "." + d.location + "." + d.channel)
fit = fit.set_index(["event_id", "seed"])


def experiments(run, event_id, capture):
    """Per instrument of a run, two experiments on SourceSpec's own intermediates.
    1. seis's fit of SourceSpec's spectra and weights: a difference left is the fitters', one that
       goes away is the spectra's.
    2. seis's spectra of SourceSpec's processed traces, in its windows, on its grid (`freq_min` on its
       first frequency, where the grids agree: PORTING.md, difference 2): a match leaves SourceSpec's
       processing and grid as the source of the spectra's difference."""
    rows = []
    seis_input = {tr.id: tr for tr in event_traces(event_id)}
    seeds = sorted(k[len("trace|"):-len("|data")] for k in capture if k.startswith("trace|") and k.endswith("|data"))
    instruments = sorted({k.split("|")[1] for k in capture if k.startswith("fit|")})
    for key in instruments:
        net, sta = key.split(".")[:2]
        mine = fit.loc[(event_id, key)]
        row = dict(run=run, event_id=event_id.split("=")[-1], instrument=key, seis_status=int(mine.status),
                   seis_mw=mine.mw, seis_fc=mine.fc, seis_t_star=mine.t_star)
        f = capture[f"signal|{key}|freq_logspaced"]
        distance = capture[f"signal|{key}|hypo_dist"][0] * 1e3
        scale = capture[f"signal|{key}|coeff"][0] * distance
        signal = capture[f"signal|{key}|data_logspaced"] / scale
        noise = capture[f"noise|{key}|data_logspaced"] / scale
        weight = capture[f"weight|{key}|data_logspaced"]
        one = np.ones(1)
        got = source.fit_spectra_arrays(
            f, signal[None, :], noise[None, :], weight[None, :], one * distance, one * mine.travel_time,
            one * 2700, one * 3500, one * 3500, one * 2700, one * 3500, one * 0.62, phase="S", free_surface=2,
            geometric_spreading="r_power_n", spreading_exponent=1, weighting="noise", n=2, gamma=1)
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
            taper_halfwidth=0.05, smooth_width=0.2, freq_min=float(f[0]), freq_max=30)
        combined = int(np.flatnonzero(spectra["row"] == -1)[0])
        m = min(len(f), len(spectra["frequency"]))
        row.update(components=n, grid_frequencies=m, sourcespec_grid_points=len(f),
                   seis_grid_points=len(spectra["frequency"]),
                   grid_relative=float(np.max(np.abs(spectra["frequency"][:m] - f[:m]) / f[:m])))
        for name, value in (("signal", signal), ("noise", noise), ("weight", weight)):
            ours = spectra[name][combined][:m]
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
        ours = spectra["weight"][combined][:m]
        ok = np.isfinite(ours) & np.isfinite(theirs)
        row["weight_rescaled_relative"] = float(np.max(np.abs(ours[ok] - theirs[ok]) / theirs[ok]))
        # How far SourceSpec's processed records are from seis's (relative to seis's peak).
        row["processing_change"] = max(float(np.max(np.abs(capture[f"trace|{s}|data"] - np.asarray(seis_input[s].data)))
                                             / np.max(np.abs(seis_input[s].data))) for s in members)
        rows.append(row)
    return rows


e2e = pd.DataFrame([row for (run, eid), capture in captures.items() for row in experiments(run, eid, capture)])
e2e.to_csv(OUT / "oracle_end_to_end.csv", index=False)
# SourceSpec's event values of both runs beside seis's S averages; the velocity run's are the study's
# (results/sourcespec.json).
study_runs = {a["event"]: a["weighted_mean"] for a in json.loads((OUT / "sourcespec.json").read_text())["attempts"]}
seis_s = study_averages.query('phase == "S"').set_index("event")
event_rows = []
for (run, eid), capture in captures.items():
    number = int(eid.split("=")[-1])
    row = dict(run=run, event=number, seis_mw=float(seis_s.loc[number, "mw"]), seis_fc=float(seis_s.loc[number, "fc"]),
               **{f"sourcespec_{k.lower()}": float(capture[f"mean|{k}"][0]) for k in ("Mw", "fc", "t_star")},
               sourcespec_fc_count=int(capture["mean|fc_count"][0]))
    if run == "velocity":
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


def end_to_end(run):
    e = e2e[e2e.run == run]
    within = ((e.seis_on_sourcespec_mw - e.sourcespec_mw).abs() <= 1e-3) & (
        (e.seis_on_sourcespec_fc - e.sourcespec_fc).abs() / e.sourcespec_fc <= 5e-3) & (
        (e.seis_on_sourcespec_t_star - e.sourcespec_t_star).abs() <= 5e-4)
    return dict(instruments=len(e), fitter_within=int(within.sum()),
                seis_misfit_not_larger=int((e.misfit_seis_on_sourcespec <= e.misfit_sourcespec * (1 + 1e-6)).sum()),
                spectra_tolerance=1e-9,
                spectra_observed=float(e[["signal_relative", "noise_relative", "weight_relative"]].max().max()),
                signal_noise_observed=float(e[["signal_relative", "noise_relative"]].max().max()),
                weight_peak_past_seis_grid=int(e.weight_peak_past_seis_grid.sum()),
                weight_rescaled_observed=float(e.weight_rescaled_relative.max()),
                mw_difference=[float((e.seis_mw - e.sourcespec_mw).abs().min()),
                               float((e.seis_mw - e.sourcespec_mw).abs().median()),
                               float((e.seis_mw - e.sourcespec_mw).abs().max())],
                fc_ratio=[float((e.seis_fc / e.sourcespec_fc).min()), float((e.seis_fc / e.sourcespec_fc).max())],
                misfit_ratio=[float((e.misfit_seis_on_sourcespec / e.misfit_sourcespec).min()),
                              float((e.misfit_seis_on_sourcespec / e.misfit_sourcespec).max())],
                grid_observed=float(e.grid_relative.max()), processing_change=float(e.processing_change.max()),
                set_aside=e.loc[e.set_aside.fillna("") != "", ["event_id", "instrument", "set_aside"]].to_dict("records"),
                events=events_e2e[events_e2e.run == run].drop(columns="run").to_dict("records"))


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
              worst_misfit_ratio=float(fits.misfit_ratio.max()), best_misfit_ratio=float(fits.misfit_ratio.min()),
              outside=fits.loc[~tol_fit, ["phase", "event_id", "station", "status", "mw_difference", "fc_relative",
                                         "t_star_difference", "misfit_ratio"]].to_dict("records")),
    derived=dict(tolerance=1e-12, **derived),
    energy=dict(tolerance=1e-9, energies=int(energy_ok.sum()),
                sourcespec_sum=float(energies.relative[energy_ok].max()),
                sourcespec_sum_median=float(energies.relative[energy_ok].median()),
                within_1_percent=int((energies.relative[energy_ok] <= 0.01).sum()),
                trapezoid=float(energies.trapezoid_relative[energies.energy.notna()].max()),
                oracle_only_nan=energies.loc[energies.oracle_energy.isna() & energies.energy.notna(),
                                             ["phase", "event_id", "station", "oracle_noise_ratio",
                                              "trapezoid_noise_ratio"]].to_dict("records"),
                both_nan=int((energies.oracle_energy.isna() & energies.energy.isna()).sum())),
    averages=dict(tolerance=1e-12, averages=len(averages), parameters=avg_rows),
    study_stress_drop=dict(tolerance=1e-12, observed=float(
        ((oracle_stress - study_stress.reindex(oracle_stress.index)).abs() / oracle_stress).max())),
    end_to_end={run: end_to_end(run) for run in ("velocity", "original")},
    settings=dict(
        sourcespec_in_process={k: v for k, v in COMMON.items()},
        sourcespec_in_process_note="all other settings SourceSpec 1.8's defaults; scipy.integrate.cumtrapz, which "
                                   "SourceSpec 1.8 imports and SciPy 1.14 removed, supplied as "
                                   "cumulative_trapezoid, as seis's oracle tests do",
        sourcespec_velocity_run=CONFIG, sourcespec_original_run=ORIGINAL),
)
save("oracle_comparison", summary)

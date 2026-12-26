# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the magnitudes and source parameters, stage by stage on seis's own output from the
stage before, batch by batch as scripts/14_source.py runs seis.

- Response removal and Wood-Anderson records: ObsPy, the reference of seis's tests for both, on the
  samples seis was given.
- Magnitudes, spectra, fits, energies and averages: SourceSpec 1.8 (Satriano), whose method seis's
  `source` module follows, its functions called as seis's oracle tests call them
  (scripts/sourcespec_oracle.py, study 02's helper) on the windows seis cut, the spectra and weights
  seis fitted, and seis's fitted station values.
- The geometry: the hypocentral distances recomputed with ObsPy's geodesic and the receivers'
  elevations from the StationXML (elevation less burial depth, seis's receiver position).
- The page's numbers: SourceSpec's own fits of seis's spectra, averaged by SourceSpec.

The settings are seis's defaults; the matching SourceSpec settings are in results/oracle_sourcespec.json.
seis must reproduce results/source_summary.json. A spectrum beyond its tolerance is computed again with
seis's FFT of every sample, which must then agree: an even window (difference 1). A fit that only one of them accepts counts as explained only when seis's
misfit is not larger. A spectrum of an odd window beyond its tolerance is tested for rounding (scripts/spectrum_rounding.py):
it counts as rounding only when the difference between the two programs has another size and sign on each of 20
records changed in their last place, without a constant part (a mean within two standard errors of zero). The clipping screen (68 of 63,667 traces, all of one channel) is seis's own and is not compared.

Writes results/oracle_source_fits.csv, oracle_source_events.csv and oracle_sourcespec.json.
"""

import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np
import obspy
import pandas as pd
import sourcespec_oracle as sso
from common import OUT, ROOT, assert_defaults, batches, comcat_id, hk_model, inventory, load_tables, tapered, without_clipped
from obspy.geodetics import gps2dist_azimuth
from obspy.signal.invsim import WOODANDERSON, simulate_seismometer
from seis import source
from seis.core import to_catalog
from spectrum_rounding import rounding

T0 = time.time()
PARTS = int(os.environ.get("PARTS", 2))  # the batches run in this many processes side by side (three need more than 8 GB of memory)
PART = int(sys.argv[1]) if len(sys.argv) > 1 else None  # the process of one part, which writes to argv[2]
warnings.simplefilter("ignore")
RESPONSE = dict(output="VEL", pre_filt=(0.2, 0.4, 40.0, 45.0), water_level=60)
D = source.SETTINGS  # the other numbers here are the defaults of the functions of seis.source
PRE = 1.0  # s before the S pick, where local_magnitudes starts
N_IQR = 1.5
assert_defaults(source.local_magnitudes, pre=PRE, n_iqr=N_IQR)
assert_defaults(source.source_parameters, n_iqr=N_IQR)
assert_defaults(source.spectra, frequency_min=0.5, frequency_max=30.0)
assert_defaults(source.fit_spectra, t_star_min=0.001, t_star_max=0.25, free_surface=2.0)
FULL_SCALE = 7.9e6  # counts, as scripts/14_source.py
SPECTRA = dict(frequency_min=0.5, frequency_max=30.0, taper=D["taper_halfwidth"],
               smooth_width=D["spectral_smooth_width_decades"])
RELATIVE = ("signal_relative", "noise_relative", "weight_relative", "snr_relative")
inv, model = inventory(), hk_model()
TOPS, VP, VS = (model.to_frame()[k].to_numpy() for k in ("depth_min", "vp", "vs"))
obspy_inv = obspy.read_inventory(str(ROOT / "data/stations_1deg.xml"))
cat = load_tables("tables_grow")
o = cat.origins[cat.origins.preferred].set_index("event_id")


def strict(x):
    """NaN as null, numpy scalars as Python ones, for JSON."""
    if isinstance(x, dict):
        return {str(k): strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    return x


def event_place(ev):
    return tuple(float(o.loc[ev, c]) for c in ("latitude", "longitude", "depth"))


PLACES = {}


def receiver(ev, network, station, location, instrument):
    """Latitude, longitude and receiver elevation (elevation less burial depth, m) of the instrument's
    channels in the StationXML at the origin time; all its channels must agree."""
    key = (ev, network, station, location, instrument)
    if key not in PLACES:
        t = obspy.UTCDateTime(o.loc[ev, "time"].value / 1e9)
        found = obspy_inv.select(network=network, station=station, location=location, channel=instrument + "?", time=t)
        places = {(c.latitude, c.longitude, c.elevation - c.depth) for n in found for s in n for c in s}
        assert len(places) == 1, (key, places)
        PLACES[key] = places.pop()
    return PLACES[key]


def hypocentral(ev, lat, lon, elevation):
    la, lo, depth = event_place(ev)
    return float(np.hypot(gps2dist_azimuth(la, lo, lat, lon)[0], depth + elevation))


CFG = sso.layered(sso.config(
    wave_type="S", weighting=D["weighting"], inv_algorithm="TNC", fc_min_max=None,
    t_star_min_max=[0.001, 0.25], free_surface_amplification=2.0, rps=0.62, rpp=0.52,
    geom_spread_model=D["geom_spread_model"], geom_spread_n_exponent=D["geom_spread_n_exponent"],
    geom_spread_cutoff_distance=D["geom_spread_cutoff_distance"] / 1e3,
    Mw_0_variability=1.0, nIQR=N_IQR, spectral_smooth_width_decades=D["spectral_smooth_width_decades"]),
    TOPS, VP, VS, np.full(len(VP), 2500.0))
CFG_ML = sso.config(nIQR=N_IQR)

seis_mags, seis_fits = [], []
records = {k: dict(traces=0, samples=0, identical_samples=0, observed=0.0) for k in ("response", "wood_anderson")}
amplitudes, station_ml, windows, groups, smoothing = [], [], [], [], []
fit_rows, energy_rows, geometry, medium, own = [], [], [], [], {}
rounded = []
raw_traces = flagged = 0


def compare(name, ours, theirs):
    r, d = records[name], np.abs(np.asarray(ours, float) - theirs)
    r["traces"] += 1
    r["samples"] += len(d)
    r["identical_samples"] += int((d == 0).sum())
    r["observed"] = max(r["observed"], float(d.max() / np.abs(theirs).max()) if np.abs(theirs).max() else float(d.max()))


if PART is None:
    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(tmp) / f"{k}.pkl" for k in range(PARTS)]
        jobs = [subprocess.Popen([sys.executable, "-I", "-u", __file__, str(k), str(f)]) for k, f in enumerate(files)]
        if any([job.wait() for job in jobs]):
            raise SystemExit("a part failed")
        parts = [pickle.loads(f.read_bytes()) for f in files]
    for part in parts:  # in the order of the batches
        raw_traces, flagged = raw_traces + part["raw_traces"], flagged + part["flagged"]
        for name, into in (("mags", seis_mags), ("fits", seis_fits), ("amplitudes", amplitudes), ("station_ml", station_ml),
                           ("windows", windows), ("groups", groups), ("smoothing", smoothing), ("fit_rows", fit_rows),
                           ("energy_rows", energy_rows), ("geometry", geometry), ("medium", medium), ("rounded", rounded)):
            into += part[name]
        own |= {ev: [sso.station_parameters(p) for p in ps] for ev, ps in part["own"].items()}
        for k, v in part["records"].items():
            records[k] = {n: max(records[k][n], v[n]) if n == "observed" else records[k][n] + v[n] for n in v}
N_BATCHES = math.ceil(len(pd.read_csv(ROOT / "data/waveform_requests/events.csv")) / 32)

for number, (ids, raw) in enumerate(batches() if PART is not None else ()):
    if number * PARTS // N_BATCHES != PART:
        continue
    # --- seis, as scripts/14_source.py runs it
    n_raw = int(raw.get_channels().n_records.sum())
    raw_traces += n_raw
    flags = source.clipped_traces(raw, full_scale=FULL_SCALE)
    flagged += int(flags.clipped.sum())
    pre = tapered(without_clipped(raw, flags).detrend("time")).load()
    vel = pre.remove_response(inv, **RESPONSE).load()
    sub = cat.select(ids)
    wa = source.wood_anderson(vel)
    out = source.local_magnitudes(sub, inv, wa).catalog
    seis_mags.append(out.magnitudes)
    spec = source.spectra(sub, vel)
    fits = source.fit_spectra(sub, inv, model, spec)
    seis_fits.append(fits)

    # --- Response removal and Wood-Anderson records: ObsPy (on traces of seis's samples)
    vel_traces, wa_traces = vel.to_obspy(), wa.to_obspy()
    theirs = pre.to_obspy().sort().remove_response(obspy_inv, **RESPONSE)
    for ours, them in zip(vel_traces.copy().sort(), theirs, strict=True):
        assert ours.id == them.id and ours.stats.starttime.ns == them.stats.starttime.ns
        compare("response", ours.data, np.asarray(them.data, float))
    del theirs
    by_id = {(t.id, t.stats.starttime.ns): t for t in vel_traces}
    oracle_wa = {}
    for ours in wa_traces:
        tr = by_id[ours.id, ours.stats.starttime.ns]
        them = simulate_seismometer(np.array(tr.data, dtype=np.float64), tr.stats.sampling_rate,
                                    paz_simulate=WOODANDERSON, taper=False, zero_mean=False, pitsasim=False)
        oracle_wa.setdefault(ours.id, []).append((ours, them))
        compare("wood_anderson", ours.data, them)

    # --- Local magnitudes: SourceSpec's formula and average
    kept = out.magnitudes[out.magnitudes.method_id.astype(str).str.contains("seis", na=False)
                          & (out.magnitudes.magnitude_type == "ML")].set_index("event_id")
    for event in source.local_magnitudes(to_catalog(sub), inv, wa).catalog:
        ev = str(event.resource_id)
        mine = [m for m in event.magnitudes if str(m.method_id).endswith("/ML") and "seis" in str(m.method_id)]
        if not mine:
            assert ev not in kept.index, ev
            continue
        assert mine[0].mag == kept.magnitude[ev], ev
        sm = {s.amplitude_id.id: s for s in event.station_magnitudes if s.amplitude_id}
        channel_ml = []
        for a in event.amplitudes:
            if a.type != "AML" or "seis" not in str(a.method_id):  # seis's, not the catalog's
                continue
            w = a.waveform_id
            t0 = a.time_window.reference.ns - round(a.time_window.begin * 1e9)
            t1 = a.time_window.reference.ns + round(a.time_window.end * 1e9)
            # seis.source's rule: of the records that hold the pick, the one that holds the most of the window
            # (which starts PRE before it)
            pick_ns = t0 + round(PRE * 1e9)
            holding = [x for x in oracle_wa[w.get_seed_string()]
                    if x[0].stats.starttime.ns <= pick_ns <= x[0].stats.endtime.ns]
            ours, them = max(holding, key=lambda x: sso.held(x[0], t0, t1))
            rate, begin = ours.stats.sampling_rate, ours.stats.starttime.ns
            i0 = max(sso.sample((t0 - begin) / 1e9, rate), 0)
            i1 = min(sso.sample((t1 - begin) / 1e9, rate), len(them) - 1)
            peak = float(abs(them[i0:i1 + 1]).max())
            distance = hypocentral(ev, *receiver(ev, w.network_code, w.station_code, w.location_code or "", w.channel_code[:2]))
            oracle, mine_ml = float(sso.local_magnitude(a.generic_amplitude, distance)), sm[a.resource_id.id].mag
            amplitudes.append(dict(relative=abs(a.generic_amplitude - peak) / peak, records=len(holding), ml_difference=abs(mine_ml - oracle)))
            channel_ml.append((w.network_code, w.station_code, mine_ml))
        per = pd.DataFrame(channel_ml, columns=["network", "station", "ml"]).groupby(["network", "station"], sort=False).ml.mean()
        value, nobs = sso.mean_local_magnitude(per.to_numpy(), CFG_ML)
        station_ml.append(dict(event_id=ev, ml=mine[0].mag, oracle_ml=value, stations=mine[0].station_count, oracle_stations=nobs))

    # --- Spectra, fits and energies: SourceSpec on seis's input of each stage
    w1, g1, objects, check = sso.spectra(spec, vel_traces, **SPECTRA)
    w2, g2, objects_seis_fft, _ = sso.spectra(spec, vel_traces, **SPECTRA, every_sample=True)
    assert len(w1) == len(w2) and len(g1) == len(g2)
    windows.append(w1.assign(relative_seis_fft=w2.relative.to_numpy()))
    groups.append(g1.assign(**{f"{c}_seis_fft": g2[c].to_numpy() for c in RELATIVE}))
    smoothing.append(check)
    for r in w1[(w1.relative > 1e-9) & (w1.n_samples % 2 == 1)].itertuples():
        k = np.flatnonzero((spec.get_array("event_id") == r.event_id) & (spec.get_array("station") == r.station)
                           & (spec.get_array("location") == r.location) & (spec.get_array("channel") == r.channel)
                           & ~spec.get_array("combined"))[0]
        a = sso.arrays(spec)
        record = sso._trace(vel_traces, {c: getattr(r, c) for c in ("network", "station", "location", "channel")}, a.pick_time[k],
                            [getattr(a, f"{part}_{end}")[k] for part in ("signal", "noise") for end in ("start", "end")])
        rounded.append(dict(event=comcat_id(r.event_id), station=r.station, channel=r.channel, kind=r.kind,
                            **rounding(source, sub.select([r.event_id]), record, r, SPECTRA)))
    events = {ev: event_place(ev) for ev in fits.event_id.unique()}
    receivers = {(r.event_id, r.network, r.station, r.location, r.channel[:2]): receiver(
        r.event_id, r.network, r.station, r.location, r.channel[:2]) for r in fits.itertuples()}
    for r in fits.itertuples():
        theirs = hypocentral(r.event_id, *receivers[r.event_id, r.network, r.station, r.location, r.channel[:2]])
        geometry.append((r.distance, theirs))
    for ev, (lat, lon, depth) in events.items():
        hypo = sso.event_config(CFG, lat, lon, depth).event.hypocenter
        medium.append((depth, hypo.vp * 1e3, float(model.at(depth=depth)["vp"]), hypo.vs * 1e3, float(model.at(depth=depth)["vs"])))
    mine = {}
    f = sso.fits(spec, fits, CFG, events=events, receivers=receivers, phase="S", keep=mine)
    own |= mine
    fit_rows.append(f)
    en = sso.energies(fits, objects, CFG, phase="S", events=events, receivers=receivers)
    # the same on SourceSpec's spectra from seis's FFT, which are seis's: the integration rule alone
    en["oracle_energy_seis_fft"] = sso.energies(fits, objects_seis_fft, CFG, phase="S", events=events,
                                                receivers=receivers).oracle_energy
    energy_rows.append(pd.concat([en, sso.trapezoid_energy(spec, fits, CFG, phase="S", events=events, receivers=receivers)], axis=1))
    print(f"batch {number}: {len(ids)} events, {n_raw} traces, {len(fits)} fits, {time.time() - T0:.0f} s", flush=True)
    del raw, pre, vel, wa, vel_traces, wa_traces, oracle_wa, by_id, spec, objects, objects_seis_fft
if PART is not None:
    Path(sys.argv[2]).write_bytes(pickle.dumps(dict(
        raw_traces=raw_traces, flagged=flagged, mags=seis_mags, fits=seis_fits, amplitudes=amplitudes, station_ml=station_ml,
        windows=windows, groups=groups, smoothing=smoothing, fit_rows=fit_rows, energy_rows=energy_rows, geometry=geometry,
        medium=medium, records=records, rounded=rounded,
        # SourceSpec's objects as dicts: pickle cannot read them back
        own={ev: [{k: dict(v) if isinstance(v, dict) else v for k, v in p.items()} for p in ps] for ev, ps in own.items()})))
    raise SystemExit(0)

# --- The same seis, the same results as the study's ------------------------------------------------------
mags, fits = pd.concat(seis_mags, ignore_index=True), pd.concat(seis_fits, ignore_index=True)
params = source.source_parameters(fits)
pd.testing.assert_frame_equal(fits, pd.read_pickle(OUT / "source_fits.pkl"))
pd.testing.assert_frame_equal(params, pd.read_pickle(OUT / "source_params.pkl"))
committed = json.loads((OUT / "source_summary.json").read_text())
assert (raw_traces, flagged) == (committed["raw_traces"], committed["flagged"])
averages = sso.averages(fits, CFG).merge(params, on="event_id")

windows, groups = pd.concat(windows, ignore_index=True), pd.concat(groups, ignore_index=True)
fit_rows, energy_rows = pd.concat(fit_rows, ignore_index=True), pd.concat(energy_rows, ignore_index=True)
amplitudes, station_ml = pd.DataFrame(amplitudes), pd.DataFrame(station_ml)
station_ml["difference"] = (station_ml.ml - station_ml.oracle_ml).abs()
geometry = pd.DataFrame(geometry, columns=["distance", "oracle_distance"])
geometry_off = ((geometry.distance - geometry.oracle_distance).abs() / geometry.oracle_distance)
medium = pd.DataFrame(medium, columns=["depth", "vp", "seis_vp", "vs", "seis_vs"])
same_medium = bool(np.allclose(medium.vp, medium.seis_vp, rtol=1e-12, atol=0) and np.allclose(medium.vs, medium.seis_vs, rtol=1e-12, atol=0))
fit_rows["mw_difference"] = (fit_rows.mw - fit_rows.oracle_mw).abs()
fit_rows["fc_relative"] = (fit_rows.fc - fit_rows.oracle_fc).abs() / fit_rows.oracle_fc
fit_rows["t_star_difference"] = (fit_rows.t_star - fit_rows.oracle_t_star).abs()
# a fit that SourceSpec refuses has the misfit of the optimum it refused
fit_rows["misfit_ratio"] = fit_rows.misfit_seis / fit_rows.misfit_oracle.fillna(fit_rows.misfit_refused)
fit_rows.assign(event_id=fit_rows.event_id.map(comcat_id))[[
    "event_id", "station", "status", "oracle_status", "mw_difference", "fc_relative", "t_star_difference", "misfit_ratio"]].to_csv(
    OUT / "oracle_source_fits.csv", index=False, float_format="%.9g")

# --- Tolerances, as study 02's ---------------------------------------------------------------------------
fitted = fit_rows[fit_rows.status == 0]
both = fitted[fitted.oracle_status == "fitted"]
tol_fit = (both.mw_difference <= 1e-3) & (both.fc_relative <= 5e-3) & (both.t_star_difference <= 5e-4)
seis_better = both.misfit_seis <= both.misfit_oracle * (1 + 1e-6)
only_oracle = fit_rows[(fit_rows.status != 0) & (fit_rows.oracle_status == "fitted")]
only_oracle_seis_better = only_oracle.misfit_seis <= only_oracle.misfit_oracle * (1 + 1e-6)
stopped = fitted[fitted.oracle_status == "no weight above 0.5"]  # SourceSpec's IndexError: nothing to compare
# SourceSpec gives up before its fit where it finds no frequency range for its first Mw and t*: there is no misfit
# of its own to compare, so these are a class of their own, "not compared", and no part of the verdict on the fits
not_started = fitted[fitted.oracle_status.str.startswith("unable to find a frequency range")]
refused = fitted[~fitted.oracle_status.isin(["fitted", "no weight above 0.5"]) & ~fitted.index.isin(not_started.index)]
assert refused.misfit_refused.notna().all() and not_started.misfit_refused.isna().all()
refused_seis_better = refused.misfit_seis <= refused.misfit_refused * (1 + 1e-6)
derived = {}
for col in ("m0", "radius", "stress_drop", "quality_factor"):
    ok = fit_rows[col].notna() & fit_rows["oracle_" + col].notna()
    derived[col] = dict(compared=int(ok.sum()), observed=float(((fit_rows[col] - fit_rows["oracle_" + col]).abs()
                                                                / fit_rows["oracle_" + col].abs())[ok].max()))
energy_off = ((energy_rows.energy - energy_rows.oracle_energy).abs() / energy_rows.oracle_energy)
trapezoid_off = ((energy_rows.energy - energy_rows.trapezoid_energy).abs() / energy_rows.trapezoid_energy)
# An error interval of the stress drop that nearly reaches 0 has a lower end that is a difference of nearly equal
# numbers: what one unit in its last place changes of an event's average is that average's tolerance, if above 1e-12
one_unit = np.maximum.reduce([
    (source.source_parameters(fits.assign(
        stress_drop_lower_uncertainty=np.nextafter(fits.stress_drop_lower_uncertainty, end))).stress_drop
     - params.stress_drop).abs() / params.stress_drop for end in (-np.inf, np.inf)])
one_unit = averages.event_id.map(pd.Series(one_unit, params.event_id.to_numpy()))
avg = {}
for column, _, _ in sso.PARAMETERS.values():
    a, b = averages[column], averages["oracle_" + column]
    ok = a.notna() & b.notna()
    r = ((a - b).abs() / b.abs())[ok]
    limit = np.maximum(one_unit, 1e-12) if column == "stress_drop" else 1e-12
    avg[column] = dict(observed=float(r.max()), compared=int(ok.sum()), above_1e_12=int((r > 1e-12).sum()),
                       above_the_tolerance=int((r > limit).sum()),
                       largest_at=comcat_id(averages.event_id[r.idxmax()]),
                       same_nan=bool((a.isna() == b.isna()).all()),
                       counts_equal=bool((averages[column + "_count"] == averages["oracle_" + column + "_count"]).all()))
off = windows[windows.relative > 1e-9]
odd = off.n_samples % 2 == 1


def group_key(table):
    """The combined spectrum each row belongs to: event, station and instrument."""
    return list(zip(table.event_id, table.network, table.station, table.location, table.channel.str[:2]))


def spread(g):
    """The relative differences of some spectra: the largest, its window and frequency, and the range
    and median of each spectrum's median over its frequencies."""
    if not len(g):
        return None
    top = g.loc[g.relative.idxmax()]
    return dict(largest=float(top.relative), largest_at=dict(event=comcat_id(top.event_id), **{k: top[k] for k in (
        "station", "channel", "kind", "n_samples", "relative_frequency")}),
        median_over_frequencies=[float(x) for x in g.relative_median.quantile([0, 0.5, 1])])


groups["beyond"] = (groups[list(RELATIVE)] > 1e-9).any(axis=1)
members = set(group_key(off[~odd]))
g = groups[groups.beyond & np.array([k in members for k in group_key(groups)])]
combined_even = dict(spectra=len(g), **{f"largest_{c}": float(g[c].max()) if len(g) else None for c in (
    "signal_relative", "noise_relative", "weight_absolute", "snr_relative")})
energy_rows["relative"] = energy_off
top = energy_rows.loc[energy_rows.relative.idxmax()]
rule_alone = (energy_rows.energy - energy_rows.oracle_energy_seis_fft).abs() / energy_rows.oracle_energy_seis_fft
spectra_alone = (energy_rows.oracle_energy - energy_rows.oracle_energy_seis_fft).abs() / energy_rows.oracle_energy_seis_fft
no_signal = groups[groups.smoothed_snr_at_most_1]
no_signal = no_signal.merge(fits[["event_id", "network", "station", "location", "channel", "status"]], how="left",
                            on=["event_id", "network", "station", "location", "channel"])


def where(rows, columns):
    return [dict(event=comcat_id(r.event_id), **{c: getattr(r, c) for c in columns}) for r in rows.itertuples()]


# every fit where seis's misfit is above SourceSpec's by more than 1e-6
larger = fit_rows[(fit_rows.misfit_ratio > 1 + 1e-6) & ((fit_rows.status == 0) | (fit_rows.oracle_status == "fitted"))]
summary = dict(
    oracles=dict(records="ObsPy " + obspy.__version__, spectra=f"SourceSpec {sso.VERSION} (functions called on seis's input of each stage)"),
    **{k: dict(tolerance=1e-9, **v) for k, v in records.items()},
    geometry=dict(tolerance=1e-9, fits=len(geometry), observed=float(geometry_off.max())),
    medium=dict(same=same_medium, hypocentres=len(medium)),
    amplitudes=dict(tolerance=1e-9, amplitudes=len(amplitudes), observed=float(amplitudes.relative.max()),
                    picks_on_several_records=int((amplitudes.records > 1).sum())),
    channel_ml=dict(tolerance=1e-9, magnitudes=len(amplitudes), observed=float(amplitudes.ml_difference.max())),
    event_ml=dict(tolerance=1e-9, events=len(station_ml), observed=float(station_ml.difference.max()),
                  identical=int((station_ml.difference == 0).sum()),
                  station_counts_equal=bool((station_ml.stations == station_ml.oracle_stations).all())),
    component_spectra=dict(
        even_windows_relative=spread(off[~odd]),
        padded_windows=int((windows.samples_outside > 0).sum()), most_samples_outside=int(windows.samples_outside.max()),
        beyond=where(off, ["station", "channel", "kind", "n_samples", "relative", "relative_frequency"]) if len(off) <= 20 else None,
        tolerance=1e-9, spectra=len(windows), observed=float(windows.relative.max()), nan_pattern_equal=bool(windows.same_nan.all()),
        beyond_tolerance=len(off), even_windows=int((~odd).sum()),
        odd_windows=int(odd.sum()), rounding=rounded,
        unexplained_windows=int(odd.sum()) - sum(x["shown"] for x in rounded), observed_seis_fft=float(windows.relative_seis_fft.max())),
    combined_spectra=dict(
        within=int((~groups.beyond).sum()), beyond_with_even_windows=combined_even,
        smoothed_snr_at_most_1_at_every_frequency=dict(
            spectra=len(no_signal), beyond=int(no_signal.beyond.sum()),
            fit_statuses={str(k): int(n) for k, n in no_signal.status.value_counts().items()}),
        observed_in_the_others=float(groups.loc[~groups.smoothed_snr_at_most_1, list(RELATIVE)].max().max()),
        weight_absolute_observed=float(groups.weight_absolute.max()),
        tolerance=1e-9, spectra=len(groups), observed=float(groups[list(RELATIVE)].max().max()),
        observed_seis_fft=float(groups[[c + "_seis_fft" for c in RELATIVE]].max().max()), smoothing_replica=float(max(smoothing))),
    fits=dict(
        tolerance=dict(mw=1e-3, fc_relative=5e-3, t_star=5e-4, misfit="seis's at most a relative 1e-6 above"), station_fits=len(fit_rows),
        seis_misfit_larger=where(larger, ["station", "status", "oracle_status", "misfit_ratio", "mw_difference",
                                          "fc_relative", "t_star_difference"]),
        seis_fitted=len(fitted), both_fitted=len(both), within=int(tol_fit.sum()), seis_misfit_not_larger=int(seis_better.sum()),
        neither=int((~tol_fit & ~seis_better).sum()), worst=dict(mw=float(both.mw_difference.max()), fc_relative=float(both.fc_relative.max()),
                                                                 t_star=float(both.t_star_difference.max())),
        median=dict(mw=float(both.mw_difference.median()), fc_relative=float(both.fc_relative.median())),
        largest_misfit_ratio=float(both.misfit_ratio.max()), smallest_misfit_ratio=float(both.misfit_ratio.min()),
        statuses=pd.crosstab(fit_rows.status.astype(str), fit_rows.oracle_status.str.slice(0, 40)).to_dict(),
        seis_fitted_sourcespec_index_error=len(stopped),
        seis_fitted_sourcespec_refused=dict(n=len(refused), seis_misfit_not_larger=int(refused_seis_better.sum())),
        seis_fitted_sourcespec_not_started=dict(n=len(not_started), at=where(not_started, ["station", "oracle_status"])),
        sourcespec_fitted_seis_refused=dict(n=len(only_oracle), seis_misfit_not_larger=int(only_oracle_seis_better.sum()))),
    derived=dict(tolerance=1e-12, **derived),
    energy=dict(tolerance=1e-9, energies=int(energy_off.notna().sum()), sourcespec_sum=float(energy_off.max()),
                sourcespec_sum_median=float(energy_off.median()),
                largest_at=dict(event=comcat_id(top.event_id), **{k: top[k] for k in (
                    "station", "channel", "energy", "oracle_energy", "oracle_noise_ratio")}),
                rule_alone=float(rule_alone.max()), rule_alone_median=float(rule_alone.median()),
                spectra_alone=dict(changed=int((spectra_alone > 1e-9).sum()), largest=float(spectra_alone.max())),
                only_seis=int((energy_rows.energy.notna() & energy_rows.oracle_energy.isna()).sum()),
                only_sourcespec=int((energy_rows.energy.isna() & energy_rows.oracle_energy.notna()).sum()),
                neither=int((energy_rows.energy.isna() & energy_rows.oracle_energy.isna()).sum()), trapezoid=float(trapezoid_off.max()),
                trapezoid_nan_pattern_equal=bool((energy_rows.energy.isna() == energy_rows.trapezoid_energy.isna()).all())),
    averages=dict(tolerance="1e-12, or for the stress drop what one unit in the last place of a fit's lower end changes",
                  events=len(averages), parameters=avg))

# --- The page's numbers: seis's, and SourceSpec's own fits of seis's spectra averaged by SourceSpec -----------
scsn = cat.magnitudes.set_index("event_id")
scsn = scsn[scsn.magnitude_type.isin(["Ml", "ML", "Mw"])]
scsn = scsn.magnitude[~scsn.index.duplicated()]


def mw_numbers(p):
    """scripts/14_source.py's numbers of the events with three station values or more."""
    q = p[p.mw_count >= 3].join(scsn.rename("scsn"), how="left").dropna(subset=["mw", "scsn"])
    slope, intercept = np.polyfit(q.scsn, q.mw, 1)
    sd, big = q.stress_drop / 1e6, q[q.scsn >= 2.0]
    return dict(n_events=len(q), mw_minus_scsn_median=float((q.mw - q.scsn).median()), slope_mw_vs_ml=float(slope),
                intercept=float(intercept), stress_drop_MPa_median=float(sd.median()),
                stress_drop_MPa_iqr=[float(sd.quantile(v)) for v in (0.25, 0.75)], fc_Hz_median=float(q.fc.median()),
                **{"M>=2": dict(n=len(big), mw_minus_scsn_median=float((big.mw - big.scsn).median()),
                                stress_drop_MPa_median=float(big.stress_drop.median() / 1e6))},
                ci41492064={k: float(v) for e in q.index if comcat_id(e) == "ci41492064" for k, v in (
                    ("mw", q.mw[e]), ("fc", q.fc[e]), ("stress_drop_MPa", sd[e]))})


def ml_numbers(values):
    d = (values - scsn.reindex(values.index)).dropna()
    return dict(n=len(d), median_diff=float(d.median()), mad=float((d - d.median()).abs().median()), std=float(d.std()))


ml = station_ml.set_index("event_id")
used = {(r.event_id, f"{r.network}.{r.station}.{r.location}.{r.channel}") for r in fits[fits.status == 0].itertuples()}
same = {ev: [p for p in ps if (ev, p.station_id) in used] for ev, ps in own.items()}
tables = {"seis": params.set_index("event_id"),
          "SourceSpec, the spectra both fit": sso.own_averages({k: v for k, v in same.items() if v}, CFG).set_index("event_id"),
          "SourceSpec, every spectrum it fits": sso.own_averages(own, CFG).set_index("event_id")}
page = dict(ml=dict(seis=ml_numbers(ml.ml), SourceSpec=ml_numbers(ml.oracle_ml)), mw={k: mw_numbers(v) for k, v in tables.items()})
assert page["ml"]["seis"]["n"] == committed["ml"]["n"] and np.isclose(page["ml"]["seis"]["median_diff"], committed["ml"]["median_diff"], rtol=0, atol=1e-12)
for k in ("n_events", "mw_minus_scsn_median", "stress_drop_MPa_median", "fc_Hz_median"):
    assert np.isclose(page["mw"]["seis"][k], committed["mw"][k], rtol=1e-12), k
columns = ["mw", "fc", "t_star", "stress_drop", "n_stations"]
events = pd.concat([t[columns].assign(run=k) for k, t in tables.items()]).join(ml[["ml", "oracle_ml"]], how="outer").reset_index(names="event_id")
events.assign(event_id=events.event_id.map(comcat_id)).to_csv(OUT / "oracle_source_events.csv", index=False, float_format="%.17g")
summary["page"] = page


ROUNDING = "differs: rounding, shown by the difference on inputs changed in their last place"


# --- Verdicts, as study 02's ------------------------------------------------------------------------------------
def verdict(entry):
    if entry["observed"] == 0:
        return "identical"
    return "agrees within tolerance" if entry["observed"] <= entry["tolerance"] else "differs: not explained"


v = {k: verdict(summary[k]) for k in ("response", "wood_anderson", "geometry", "amplitudes", "channel_ml", "event_ml",
                                      "component_spectra", "combined_spectra")}
c = summary["component_spectra"]
for k in ("component_spectra", "combined_spectra"):
    if v[k] == "differs: not explained" and c["unexplained_windows"] == 0 and max(
            c["observed_seis_fft"], summary["combined_spectra"]["observed_seis_fft"]) <= 1e-9:
        v[k] = "differs: documented deviation"
# the spectra below the noise at every frequency, which the programs weight by different rules (difference 32)
c = summary["combined_spectra"]
if v["combined_spectra"] == "differs: not explained" and c["observed_in_the_others"] <= 1e-9:
    v["combined_spectra"] = "differs: documented deviation"
# every spectrum beyond the tolerance either agrees with seis's FFT or is shown to be rounding
c = summary["component_spectra"]
if v["component_spectra"] == "differs: not explained" and rounded and c["unexplained_windows"] == 0 and not c["even_windows"]:
    v["component_spectra"] = ROUNDING
v["medium"] = "identical" if same_medium else "differs: not explained"
v["derived"] = "agrees within tolerance" if all(x["observed"] <= 1e-12 for x in derived.values()) else "differs: not explained"
v["averages"] = "agrees within tolerance" if all(
    x["above_the_tolerance"] == 0 and x["counts_equal"] and x["same_nan"] for x in avg.values()) else "differs: not explained"
same_status = bool(((fit_rows.status == 0) == (fit_rows.oracle_status == "fitted")).all())
v["fits"] = "agrees within tolerance" if tol_fit.all() and same_status else "differs: documented deviation" if (
    tol_fit | seis_better).all() and only_oracle_seis_better.all() and refused_seis_better.all() and not len(
    stopped) else "differs: not explained"
e = summary["energy"]
v["energy"] = "agrees within tolerance" if e["sourcespec_sum"] <= 1e-9 and not (e["only_seis"] or e["only_sourcespec"]) else \
    "differs: documented deviation" if summary["energy"]["trapezoid"] <= 1e-9 and summary["energy"][
    "trapezoid_nan_pattern_equal"] else "differs: not explained"
order = ["identical", "agrees within tolerance", ROUNDING, "differs: documented deviation", "differs: not explained"]
v["sourcespec"] = max(v.values(), key=order.index)
if len(not_started):
    v["fits_that_sourcespec_did_not_start"] = f"not compared: SourceSpec stops before its fit in {len(not_started)} of seis's fits"
summary["verdicts"] = v
summary["settings"] = dict(
    sourcespec={k: CFG.get(k) for k in ("weighting", "inv_algorithm", "fc_min_max", "t_star_min_max", "free_surface_amplification",
                                        "rps", "geom_spread_model", "geom_spread_n_exponent", "Mw_0_variability", "nIQR", "ks",
                                        "layer_top_depths", "vp_source", "vs_source", "rho_source")},
    note="all other settings SourceSpec 1.8's defaults; scipy.integrate.cumtrapz, which SourceSpec 1.8 imports and SciPy 1.14 "
         "removed, supplied as cumulative_trapezoid, as seis's oracle tests do", remove_response=RESPONSE, clipping_screen="not compared")
(OUT / "oracle_sourcespec.json").write_text(json.dumps(strict(summary), indent=1, ensure_ascii=False, allow_nan=False) + "\n")
print(json.dumps(strict({k: x for k, x in summary.items() if k != "settings"}), indent=1), f"\n{time.time() - T0:.0f} s")

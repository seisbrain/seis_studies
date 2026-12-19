# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of section 6, stage by stage on seis's own output from the stage before.

- Response removal and Wood-Anderson records: ObsPy 1.5.2, the reference of seis's tests for
  both, on the samples seis was given.
- Magnitudes, spectra, fits, energies and averages: SourceSpec 1.8 (Satriano), whose method seis's
  `source` module follows, its functions called as seis's oracle tests call them
  (scripts/sourcespec_oracle.py, study 13's helper extended for the layered UUSS model: SourceSpec's
  own medium lookup at the hypocentre and the receiver) on the windows seis cut, the spectra and
  weights seis fitted, and seis's fitted station values, for the five fits of scripts/13_source.py.
- The geometry: the hypocentral distances recomputed with ObsPy's geodesic and the receivers'
  elevations from the StationXML (elevation less burial depth, seis's receiver position).
- The page's numbers: SourceSpec's own fits of seis's spectra, averaged by SourceSpec.

The study's SourceSpec-style settings are seis's defaults (seis.source.DEFAULTS at bbe14a0); the
matching SourceSpec settings are in results/oracle_sourcespec.json. seis is rerun as
scripts/13_source.py runs it and must reproduce results/ml_seis.csv and results/source.pkl
exactly. The collapses of scripts/16_source_collapses.py are compared the same way (their P
spectra to 450 km and both spreadings, the page's collapse values, and their local magnitudes).
Their clipping screen, seis's own flat-top count (difference 26), is set beside SourceSpec's default
screen (its clipping score above 10 %) and its clipping_peaks, on the same raw records.
A spectrum beyond its tolerance is rerun on seis's FFT of every sample at seis's frequencies, which
must then agree: an even window (difference 1) or a window whose band ends on a tie between two
frequencies, which seis and numpy break differently (not in PORTING.md: the verdict "seis defect").
A fit SourceSpec refuses, or seis does, counts as explained only when seis's misfit is not larger.

Writes results/oracle_source_*.csv and results/oracle_sourcespec.json.
"""

import json
import pickle
import sys
import time
import types
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts dir (python -I)
import numpy as np
import obspy
import pandas as pd
import seis
import seis.waveform as wf
import sourcespec_oracle as sso
import xarray as xr
from common import DATA, DETAIL_START, OUT, load_tables, load_wf_inventory, p_picks_with_phase, read_event_stream, uuss_model
from obspy.geodetics import gps2dist_azimuth
from obspy.signal.invsim import WOODANDERSON, simulate_seismometer
from sourcespec import clipping_detection
from seis import core, source
from seis.core import geo, to_obspy
from seis.core.velocity import velocity_at

T0 = time.time()
warnings.simplefilter("ignore")


class Numpy:
    """numpy for SourceSpec's clipping_detection: its clipping_peaks gives np.sum a generator, which
    numpy passed on to the built-in sum and now refuses (numpy 2.5)."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def sum(values, *args, **kwargs):
        return sum(values) if isinstance(values, types.GeneratorType) else np.sum(values, *args, **kwargs)


clipping_detection.np = Numpy()
RESPONSE = dict(output="VEL", pre_filt=(0.2, 0.4, 35.0, 45.0), water_level=60)
D = source.DEFAULTS
SPECTRA = dict(freq_min=D["freq_min"], freq_max=D["freq_max"], taper=D["taper_halfwidth"], smooth_width=D["smooth_width"])
TOPS = np.array([0.0, 1400.0, 15500.0, 25400.0, 42000.0]) - 1990.0  # common.uuss_model(datum=1990)
VP = np.array([3400.0, 5900.0, 6400.0, 7500.0, 7900.0])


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


# --- seis, as scripts/13_source.py runs it -------------------------------------------------------
tables, cid = load_tables()
inv = load_wf_inventory()
obspy_inv = obspy.read_inventory(str(DATA / "stations" / "waveforms" / "stations_waveforms.xml"))
sta = core.station_table(inv).drop_duplicates(["network", "station"]).set_index(["network", "station"])
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
cat = hyp["catalogs"]["fixed_terms"]
model = uuss_model(datum=1990.0)
assert np.array_equal(model.depth.values, TOPS) and np.array_equal(model.vp.values, VP)
pn = pd.read_pickle(OUT / "phasenet_picks.pkl")
MAXD = 150000.0
E2000 = next(e for e, c in cid.items() if c == "uu50194715")
picks = p_picks_with_phase(cat)
have_s = set(map(tuple, picks[picks.phase_hint == "S"][["event_id", "network", "station"]].values))
add = pn[(pn.phase == "S") & (pn.strength >= 0.5)]
add = add[[(e, n, s) not in have_s for e, n, s in add[["event_id", "network", "station"]].values]]
add = add.assign(resource_id=[f"smi:local/phasenet/{i}" for i in range(len(add))], phase_hint="S",
                 channel=add.location.map(lambda _: ""), evaluation_mode="automatic")
picks = pd.concat([picks, add[[c for c in add.columns if c in picks.columns]]], ignore_index=True)
d = cat.as_dict()
d["picks"] = picks
cat_s = core.EventTables(**d)
o = cat_s.origins[cat_s.origins.preferred].set_index("event_id")
ids = [e for e in o.index if (o.loc[e, "time"] >= DETAIL_START) or e == E2000]

runs, ml_rows, spec_s, spec_p = {}, [], [], []
for ev in ids:
    st = read_event_stream(cid[ev])
    if st is None:
        continue
    r0 = o.loc[ev]
    keep = []
    for tr in st:
        k = (tr.stats.network, tr.stats.station)
        if k in sta.index:
            dist, _, _ = geo.gps2dist_azimuth(r0.latitude, r0.longitude, sta.loc[k].latitude, sta.loc[k].longitude)
            if dist <= MAXD:
                keep.append(tr)
    if not keep:
        continue
    st = wf.Stream(keep).select(channel="[HBE]H?").merge(fill_value=0)
    flags = source.clipped_traces(st)
    st = wf.Stream([tr for tr, bad in zip(st, flags.clipped) if not bad])
    if not len(st):
        continue
    pre = st.detrend("demean").taper(0.05)
    vel = pre.remove_response(inv, **RESPONSE)
    one = cat_s.select([ev])
    wa = source.wood_anderson(vel)
    out = source.local_magnitudes(one, inv, wa)
    s_ev, p_ev = source.spectra(one, vel, phase="S"), source.spectra(one, vel, phase="P")
    spec_s.append(s_ev)
    spec_p.append(p_ev)
    m = out.magnitudes
    m = m[m.method_id.astype(str).str.contains("seis")]
    if len(m):
        ml_rows.append({"event_id": ev, "ml_seis": float(m.mag.iloc[0]), "n_sta": int(m.station_count.iloc[0])})
    runs[ev] = dict(pre=pre, vel=vel, wa=wa, one=one, local=out, S=s_ev, P=p_ev,
                    ml=float(m.mag.iloc[0]) if len(m) else np.nan)
S = xr.concat(spec_s, dim="spectrum")
P = xr.concat(spec_p, dim="spectrum")
FITS = {"S_brune": ("S", {}), "S_madariaga": ("S", dict(radius_constant=0.21)),
        "S_tstar0.02": ("S", dict(t_star_min=0.02, t_star_max=0.02)), "P_kaneko": ("P", {}),
        "P_madariaga": ("P", dict(radius_constant=0.32))}
fits = {k: source.fit_spectra(cat_s, inv, model, S if ph == "S" else P, **kw) for k, (ph, kw) in FITS.items()}
params = {k: source.source_parameters(v).set_index("event_id") for k, v in fits.items()}

# The same seis, the same results as the study's
study = pickle.load(open(OUT / "source.pkl", "rb"))
xr.testing.assert_identical(S, study["spectra_S"])
xr.testing.assert_identical(P, study["spectra_P"])
for k in FITS:
    pd.testing.assert_frame_equal(fits[k], study["fits"][k])
    pd.testing.assert_frame_equal(params[k], study["params"][k])
study_ml = pd.read_csv(OUT / "ml_seis.csv", index_col="event_id")
ml = pd.DataFrame(ml_rows).set_index("event_id")
assert list(ml.index) == list(study_ml.index)
assert np.array_equal(ml.ml_seis.to_numpy(), study_ml.ml_seis.to_numpy()), "results/ml_seis.csv"
print(f"seis as run: {len(runs)} events, {time.time() - T0:.0f} s", flush=True)

# --- Response removal and Wood-Anderson records: ObsPy -------------------------------------------
def wood_anderson_oracle(ev, vel, wa):
    """ObsPy's Wood-Anderson records of seis's velocities beside seis's, by channel, and their
    largest differences."""
    by_id, oracle, rows_ = {(t.id, t.stats.starttime.ns): t for t in vel}, {}, []
    for ours in wa:
        tr = by_id[ours.id, ours.stats.starttime.ns]
        them = simulate_seismometer(np.array(tr.data, dtype=np.float64), tr.stats.sampling_rate,
                                    paz_simulate=WOODANDERSON, taper=False, zero_mean=False, pitsasim=False)
        oracle[ours.id] = (ours, them)
        dd = np.abs(np.asarray(ours.data, float) - them)
        rows_.append(dict(event_id=ev, seed=ours.id, samples=len(them), identical=int((dd == 0).sum()),
                          relative=float(dd.max() / np.abs(them).max())))
    return oracle, rows_


response_rows, wa_rows = [], []
for ev, r in runs.items():
    theirs = wf.to_obspy(r["pre"]).remove_response(obspy_inv, **RESPONSE)
    for ours, them in zip(r["vel"], theirs, strict=True):
        assert ours.id == them.id and ours.stats.starttime.ns == them.stats.starttime.ns
        u = np.asarray(ours.data, float)
        response_rows.append(dict(event_id=ev, seed=ours.id, samples=len(u), identical=int((u == them.data).sum()),
                                  relative=float(np.abs(u - them.data).max() / np.abs(them.data).max())))
    r["oracle_wa"], more = wood_anderson_oracle(ev, r["vel"], r["wa"])
    wa_rows += more
response_rows, wa_rows = pd.DataFrame(response_rows), pd.DataFrame(wa_rows)
response_rows.to_csv(OUT / "oracle_source_response.csv", index=False)
wa_rows.to_csv(OUT / "oracle_source_wood_anderson.csv", index=False)
print(f"response and Wood-Anderson: {time.time() - T0:.0f} s", flush=True)


# --- Geometry: receivers and hypocentral distances, independently ---------------------------------
def receiver(ev, network, station, location, instrument, inventory=None):
    """Latitude, longitude and receiver elevation (elevation less burial depth, m) of the
    instrument's channels in the StationXML at the origin time; all its channels must agree."""
    t = obspy.UTCDateTime(o.loc[ev, "time"].value / 1e9)
    chans = [c for c in (inventory or obspy_inv).select(network=network, station=station, location=location,
                                                      channel=instrument + "?", time=t)[0][0]]
    places = {(c.latitude, c.longitude, c.elevation - c.depth) for c in chans}
    assert len(places) == 1, (ev, network, station, location, instrument, places)
    return places.pop()


events = {ev: (float(o.loc[ev, "latitude"]), float(o.loc[ev, "longitude"]), float(o.loc[ev, "depth"])) for ev in runs}
receivers = {}
for f in (fits["S_brune"], fits["P_kaneko"]):
    for r in f.itertuples():
        key = (r.event_id, r.network, r.station, r.location, r.channel[:2])
        if key not in receivers:
            receivers[key] = receiver(*key)


def hypocentral(ev, lat, lon, elevation, hypocentres=None):
    at = (hypocentres or events)[ev]
    return float(np.hypot(gps2dist_azimuth(at[0], at[1], lat, lon)[0], at[2] + elevation))


geometry = []
for name in ("S_brune", "P_kaneko"):
    for r in fits[name].itertuples():
        lat, lon, el = receivers[r.event_id, r.network, r.station, r.location, r.channel[:2]]
        theirs = hypocentral(r.event_id, lat, lon, el)
        geometry.append(dict(phase=name[0], event_id=r.event_id, network=r.network, station=r.station,
                             channel=r.channel, distance=r.distance, oracle_distance=theirs,
                             relative=abs(r.distance - theirs) / theirs))
geometry = pd.DataFrame(geometry)
# The medium: SourceSpec's lookup in its layered configuration against seis's velocity_at (the
# velocity of the layer whose top is the deepest at or above the depth; above the model, the
# first layer's): at every hypocentre and receiver of the fits
base = sso.layered(sso.config(), TOPS, VP, VP / 1.74, np.full(len(VP), 2500.0))
medium = []
for ev, (lat, lon, depth) in events.items():
    c = sso.event_config(base, lat, lon, depth)
    medium.append(dict(point="source", event_id=ev, depth=depth,
                       vp=c.event.hypocenter.vp * 1e3, seis_vp=float(velocity_at(model, depth, "P")),
                       vs=c.event.hypocenter.vs * 1e3, seis_vs=float(velocity_at(model, depth, "S")),
                       rho=c.event.hypocenter.rho))
for (ev, n, s_, loc, inst), (lat, lon, el) in receivers.items():
    mp = sso.ssp_util.MediumProperties(lon, lat, -el / 1e3, base)
    medium.append(dict(point="receiver", event_id=ev, station=f"{n}.{s_}.{loc}.{inst}", depth=-el,
                       vp=mp.get("vp", "stations") * 1e3, seis_vp=float(velocity_at(model, -el, "P")),
                       vs=mp.get("vs", "stations") * 1e3, seis_vs=float(velocity_at(model, -el, "S")),
                       rho=mp.get("rho", "stations")))
medium = pd.DataFrame(medium)
medium["nearest_interface_m"] = [float(np.min(np.abs(TOPS - z))) for z in medium.depth]
medium.to_csv(OUT / "oracle_source_medium.csv", index=False)
same_medium = bool(np.allclose(medium.vp, medium.seis_vp, rtol=1e-12, atol=0)
                   and np.allclose(medium.vs, medium.seis_vs, rtol=1e-12, atol=0) and (medium.rho == 2500).all())

# --- Local magnitudes: SourceSpec's formula and average ------------------------------------------
cfg_ml = sso.config(nIQR=D["n_iqr"])


def local_ml_oracle(ev, one, inventory, wa, oracle_wa, ml_, hypocentres=None, obspy_inventory=None):
    """SourceSpec's local magnitude of an event from the oracle's Wood-Anderson records, beside
    seis's (``ml_``): the amplitudes' rows and the event's, None where seis has no ML."""
    obj = source.local_magnitudes(to_obspy(one), inventory, wa)[0]
    event_ml = [m for m in obj.magnitudes if str(m.method_id).endswith("/ML")]
    assert len(event_ml) == 1 and event_ml[0].mag == ml_ or not event_ml and np.isnan(ml_), ev
    if not event_ml:
        return [], None
    sm = {s_.amplitude_id.id: s_ for s_ in obj.station_magnitudes}
    rows_, channel_ml = [], []
    for a in obj.amplitudes:
        if a.type != "AML" or "seis" not in str(a.method_id):  # seis's, not the catalog's
            continue
        ours, theirs = oracle_wa[a.waveform_id.get_seed_string()]
        rate = ours.stats.sampling_rate
        start = (a.time_window.reference.ns - round(a.time_window.begin * 1e9) - ours.stats.starttime.ns) / 1e9
        i0 = sso.sample(start, rate)
        i1 = sso.sample(start + a.time_window.begin + a.time_window.end, rate)
        i0, i1 = max(i0, 0), min(i1, len(theirs) - 1)  # seis's rule: the window, inside the trace
        peak = float(abs(theirs[i0:i1 + 1]).max())
        w = a.waveform_id
        el = receiver(ev, w.network_code, w.station_code, w.location_code, w.channel_code[:2], obspy_inventory)
        distance = hypocentral(ev, *el, hypocentres)
        oracle = float(sso.local_magnitude(a.generic_amplitude, distance))
        seis_ml = sm[a.resource_id.id].mag
        rows_.append(dict(event_id=ev, seed=w.get_seed_string(), amplitude=a.generic_amplitude, oracle_amplitude=peak,
                          relative=abs(a.generic_amplitude - peak) / peak, distance=distance, ml=seis_ml,
                          oracle_ml=oracle, ml_difference=abs(seis_ml - oracle)))
        channel_ml.append((w.network_code, w.station_code, seis_ml))
    per = pd.DataFrame(channel_ml, columns=["network", "station", "ml"]).groupby(["network", "station"], sort=False).ml.mean()
    value, nobs = sso.mean_local_magnitude(per.to_numpy(), cfg_ml)
    return rows_, dict(event_id=ev, ml=event_ml[0].mag, oracle_ml=value, stations=event_ml[0].station_count,
                       oracle_stations=nobs, difference=abs(event_ml[0].mag - value))


amp_rows, station_ml = [], []
for ev, r in runs.items():
    more, event_row = local_ml_oracle(ev, r["one"], inv, r["wa"], r["oracle_wa"], r["ml"])
    amp_rows += more
    station_ml += [event_row] if event_row else []
amp_rows, station_ml = pd.DataFrame(amp_rows), pd.DataFrame(station_ml)
amp_rows.to_csv(OUT / "oracle_source_amplitudes.csv", index=False)
station_ml.to_csv(OUT / "oracle_source_ml.csv", index=False)
print(f"local magnitudes: {time.time() - T0:.0f} s", flush=True)

# --- Spectra, fits, energies and averages: SourceSpec on seis's input of each stage ---------------
windows, groups, objects, objects_seis_fft, smoothing = [], [], {}, {}, []
RELATIVE = ("signal_relative", "noise_relative", "weight_relative", "snr_relative")


def seis_fft(table, experiment, columns):
    """The experiment's columns beside the table's (the same rows; none for a phase without spectra)."""
    assert len(table) == len(experiment)
    return {c + "_seis_fft": experiment[c].to_numpy() if len(experiment) else np.nan for c in columns}
for ev, r in runs.items():
    for ph in ("S", "P"):
        w, g, obj, check = sso.spectra(r[ph], r["vel"], **SPECTRA)
        # the same with seis's FFT of every sample on seis's frequencies (differences 1 and the tie)
        w2, g2, obj2, _ = sso.spectra(r[ph], r["vel"], **SPECTRA, every_sample=True, seis_frequencies=True)
        windows.append(w.assign(phase=ph, **seis_fft(w, w2, ("relative",))))
        groups.append(g.assign(phase=ph, **seis_fft(g, g2, RELATIVE)))
        objects[ph] = {**objects.get(ph, {}), **obj}
        objects_seis_fft[ph] = {**objects_seis_fft.get(ph, {}), **obj2}
        smoothing.append(check)
print(f"spectra: {time.time() - T0:.0f} s", flush=True)
geometry_rows = []


def run_config(name, spread=None):
    """SourceSpec's configuration of a fit: its defaults, then seis's settings of that fit
    (seis.source.DEFAULTS, and the run's own; ``spread``: another spreading), and the layered UUSS
    medium."""
    ph, kw = FITS[name]
    t_star = [kw.get("t_star_min", D["t_star_min"]), kw.get("t_star_max", D["t_star_max"])]
    k = kw.get("radius_constant")
    c = sso.config(wave_type=ph, weighting=D["weighting"], inv_algorithm="TNC", fc_min_max=None,
                   t_star_min_max=t_star, free_surface_amplification=D["free_surface"], rps=D["radiation_s"],
                   rpp=D["radiation_p"], geom_spread_model=spread or D["geometric_spreading"],
                   geom_spread_n_exponent=D["spreading_exponent"],
                   geom_spread_cutoff_distance=D["spreading_cutoff"] / 1e3, Mw_0_variability=D["mw_variability"],
                   nIQR=D["n_iqr"], spectral_smooth_width_decades=D["smooth_width"],
                   **({("kp" if ph == "P" else "ks"): k} if k else {}))
    return sso.layered(c, TOPS, VP, VP / 1.74, np.full(len(VP), 2500.0))


fit_rows, energy_rows, average_rows, own = [], [], [], {}
for name, (ph, _) in FITS.items():
    cfg = run_config(name)
    kept = {}
    f = sso.fits(S if ph == "S" else P, fits[name], cfg, events=events, receivers=receivers, phase=ph, keep=kept)
    own[name] = kept
    fit_rows.append(f.assign(run=name))
    en = sso.energies(fits[name], objects[ph], cfg, phase=ph, events=events, receivers=receivers)
    # the same on SourceSpec's spectra from seis's FFT, which are seis's: the integration rule alone
    en["oracle_energy_seis_fft"] = sso.energies(fits[name], objects_seis_fft[ph], cfg, phase=ph, events=events,
                                                receivers=receivers).oracle_energy
    en = pd.concat([en, sso.trapezoid_energy(S if ph == "S" else P, fits[name], cfg, phase=ph, events=events,
                                             receivers=receivers)], axis=1)
    energy_rows.append(en.assign(run=name))
    average_rows.append(sso.averages(fits[name], cfg).merge(params[name].reset_index(), on="event_id").assign(run=name))
    print(f"{name}: {time.time() - T0:.0f} s", flush=True)

# The collapses, as scripts/16_source_collapses.py runs them: P spectra of every channel within
# 450 km (10 s windows, 0.1-8 Hz), r^-1 and Boatwright spreading (seis's 50 km cutoff)
COLLAPSES = ("uu50109970", "uu50194715")
coll_inv = seis.read_inventory(str(DATA / "stations" / "collapses" / "stations_collapses.xml"))
coll_obspy = obspy.read_inventory(str(DATA / "stations" / "collapses" / "stations_collapses.xml"))
coll_sta = core.station_table(coll_inv).drop_duplicates(["network", "station"]).set_index(["network", "station"])
ccat = hyp["catalogs"]["fixed_terms"]
cd = ccat.as_dict()
cd["picks"] = p_picks_with_phase(ccat)
ccat = core.EventTables(**cd)
co = ccat.origins[ccat.origins.preferred].set_index("event_id")
collapse_committed = json.loads((OUT / "source_collapses.json").read_text())
collapse_page, clip_rows, collapse_ml = {}, [], {}
for c in COLLAPSES:
    ev = next(e for e, x in cid.items() if x == c)
    one = ccat.select([ev])
    r0 = co.loc[ev]
    near = {k for k in coll_sta.index if geo.gps2dist_azimuth(r0.latitude, r0.longitude, coll_sta.loc[k].latitude,
                                                              coll_sta.loc[k].longitude)[0] <= 450000.0}
    raw = wf.Stream([tr for tr in read_event_stream(c) if (tr.stats.network, tr.stats.station) in near]).select(
        channel="[HBES]H?").merge(fill_value=0)
    flags = source.clipped_traces(raw)
    for tr, bad in zip(raw, flags.clipped):
        plain = obspy.Trace(np.array(tr.data, dtype=np.float64))  # SourceSpec detrends a copy
        score = float(clipping_detection.compute_clipping_score(plain))
        clip_rows.append(dict(collapse=c, trace=tr.id, seis_clipped=bool(bad), sourcespec_score=score,
                              sourcespec_clipped=score > 10.0, clipping_peaks=bool(clipping_detection.clipping_peaks(plain)[0])))
    clean = wf.Stream([tr for tr, bad in zip(raw.detrend("demean").taper(0.05), flags.clipped) if not bad])
    vel = clean.remove_response(coll_inv, output="VEL", pre_filt=(0.05, 0.1, 8.0, 9.5), water_level=60)
    sp = source.spectra(one, vel, phase="P", window_length=10.0, freq_min=0.1, freq_max=8.0)
    cspec = dict(freq_min=0.1, freq_max=8.0, taper=D["taper_halfwidth"], smooth_width=D["smooth_width"])
    w, g, _, check = sso.spectra(sp, vel, **cspec)
    w2, g2, _, _ = sso.spectra(sp, vel, **cspec, every_sample=True, seis_frequencies=True)
    windows.append(w.assign(phase="P, collapse", **seis_fft(w, w2, ("relative",))))
    groups.append(g.assign(phase="P, collapse", **seis_fft(g, g2, RELATIVE)))
    smoothing.append(check)
    cev = {ev: (float(r0.latitude), float(r0.longitude), float(r0.depth))}
    cwa = source.wood_anderson(vel)
    cwa_oracle, records = wood_anderson_oracle(ev, vel, cwa)
    more, event_row = local_ml_oracle(ev, one, coll_inv, cwa, cwa_oracle, collapse_committed[c]["ml_seis"], cev, coll_obspy)
    assert event_row["stations"] == collapse_committed[c]["ml_seis_stations"], c
    collapse_ml[c] = dict(**{k: v for k, v in event_row.items() if k != "event_id"}, amplitudes=len(more),
                          largest_amplitude_difference=max(x["relative"] for x in more),
                          largest_record_difference=max(x["relative"] for x in records))
    for spread in ("r_power_n", "boatwright"):
        f = source.fit_spectra(one, coll_inv, model, sp, geometric_spreading=spread)
        p = source.source_parameters(f).set_index("event_id")
        want = collapse_committed[c][f"P_{spread}_all"]
        assert all(float(p.loc[ev, k]) == want[k] for k in ("mw", "fc", "stress_drop", "n_stations")), (c, spread)
        crec = {(ev, r.network, r.station, r.location, r.channel[:2]):
                receiver(ev, r.network, r.station, r.location, r.channel[:2], coll_obspy) for r in f.itertuples()}
        for r in f.itertuples():
            lat, lon, el = crec[ev, r.network, r.station, r.location, r.channel[:2]]
            epi = gps2dist_azimuth(cev[ev][0], cev[ev][1], lat, lon)[0]
            theirs = float(np.hypot(epi, cev[ev][2] + el))
            geometry_rows.append(dict(phase="P, collapse", event_id=ev, network=r.network, station=r.station,
                                      channel=r.channel, distance=r.distance, oracle_distance=theirs,
                                      relative=abs(r.distance - theirs) / theirs))
        name = f"collapse P {spread}"
        cfg = run_config("P_kaneko", spread)
        kept = {}
        fit_rows.append(sso.fits(sp, f, cfg, events=cev, receivers=crec, phase="P", keep=kept).assign(run=name))
        average_rows.append(sso.averages(f, cfg).merge(p.reset_index(), on="event_id").assign(run=name))
        used = {f"{r.network}.{r.station}.{r.location}.{r.channel}" for r in f[f.status == 0].itertuples()}
        theirs = sso.own_averages({ev: [x for x in kept.get(ev, []) if x.station_id in used]}, cfg).set_index(
            "event_id")
        collapse_page[f"{c} {spread}"] = {
            "seis": {k: float(p.loc[ev, k]) for k in ("mw", "fc", "stress_drop", "n_stations")},
            "SourceSpec, the spectra seis averaged": {k: float(theirs.reindex([ev]).loc[ev, k]) if k in theirs
                                                      else np.nan for k in ("mw", "fc", "stress_drop", "n_stations")}}
print(f"collapses: {time.time() - T0:.0f} s", flush=True)
clip = pd.DataFrame(clip_rows)
clip.to_csv(OUT / "oracle_source_clipping.csv", index=False)
for c in COLLAPSES:
    x = clip[clip.collapse == c]
    eh = x[x.trace.str.split(".").str[3].str.startswith("EH")]
    assert dict(zip(eh.trace, eh.seis_clipped)) == collapse_committed[c]["eh_flags"], c
geometry = pd.concat([geometry, pd.DataFrame(geometry_rows)], ignore_index=True)
geometry.to_csv(OUT / "oracle_source_geometry.csv", index=False)
windows, groups = pd.concat(windows, ignore_index=True), pd.concat(groups, ignore_index=True)
windows.to_csv(OUT / "oracle_source_windows.csv", index=False)
groups.to_csv(OUT / "oracle_source_spectra.csv", index=False)
fit_rows = pd.concat(fit_rows, ignore_index=True)
fit_rows["mw_difference"] = (fit_rows.mw - fit_rows.oracle_mw).abs()
fit_rows["fc_relative"] = (fit_rows.fc - fit_rows.oracle_fc).abs() / fit_rows.oracle_fc
fit_rows["t_star_difference"] = (fit_rows.t_star - fit_rows.oracle_t_star).abs()
fit_rows["misfit_ratio"] = fit_rows.misfit_seis / fit_rows.misfit_oracle
fit_rows.to_csv(OUT / "oracle_source_fits.csv", index=False)
energy_rows = pd.concat(energy_rows, ignore_index=True)
energy_rows["relative"] = (energy_rows.energy - energy_rows.oracle_energy).abs() / energy_rows.oracle_energy
energy_rows["seis_fft_relative"] = (
    energy_rows.energy - energy_rows.oracle_energy_seis_fft).abs() / energy_rows.oracle_energy_seis_fft
# how far the spectra alone move SourceSpec's energy
energy_rows["spectra_effect"] = (
    energy_rows.oracle_energy - energy_rows.oracle_energy_seis_fft).abs() / energy_rows.oracle_energy_seis_fft
energy_rows["trapezoid_relative"] = (energy_rows.energy - energy_rows.trapezoid_energy).abs() / energy_rows.trapezoid_energy
energy_rows.to_csv(OUT / "oracle_source_energies.csv", index=False)
average_rows = pd.concat(average_rows, ignore_index=True)
average_rows.to_csv(OUT / "oracle_source_averages.csv", index=False)

# --- Tolerances, observed values and verdicts ------------------------------------------------------
fitted = fit_rows[fit_rows.status == 0]
both = fitted[fitted.oracle_status == "fitted"]
tol_fit = (both.mw_difference <= 1e-3) & (both.fc_relative <= 5e-3) & (both.t_star_difference <= 5e-4)
seis_better = both.misfit_seis <= both.misfit_oracle * (1 + 1e-6)
# SourceSpec fitted, seis did not (fc at a bound): seis's fit at the bound is the better one when its
# misfit is not larger, and SourceSpec's TNC stopped inside (difference 7)
only_oracle = fit_rows[(fit_rows.status != 0) & (fit_rows.oracle_status == "fitted")]
only_oracle_seis_better = only_oracle.misfit_seis <= only_oracle.misfit_oracle * (1 + 1e-6)
refused = fitted[fitted.oracle_status != "fitted"]
# SourceSpec refused its own optimum at an fc bound where seis fitted: seis's fit is the better one
# when its misfit is not larger than that of SourceSpec's optimum (difference 7)
refused_seis_better = refused.misfit_seis <= refused.misfit_refused * (1 + 1e-6)
derived = {}
for col in ("m0", "radius", "stress_drop", "quality_factor"):
    ok = fit_rows[col].notna() & fit_rows["oracle_" + col].notna()
    derived[col] = dict(compared=int(ok.sum()), identical=int((fit_rows[col] == fit_rows["oracle_" + col])[ok].sum()),
                        observed=float(((fit_rows[col] - fit_rows["oracle_" + col]).abs()
                                        / fit_rows["oracle_" + col].abs())[ok].max()))
energy_ok = energy_rows.oracle_energy.notna() & energy_rows.energy.notna()
avg = {}
for name, (column, _, _) in sso.PARAMETERS.items():
    a, b = average_rows[column], average_rows["oracle_" + column]
    ok = a.notna() & b.notna()
    avg[column] = dict(observed=float(((a - b).abs() / b.abs())[ok].max()), identical=int((a == b)[ok].sum()),
                       compared=int(ok.sum()), same_nan=bool((a.isna() == b.isna()).all()),
                       counts_equal=bool((average_rows[column + "_count"] == average_rows["oracle_" + column + "_count"]
                                          ).all()))
# Fits seis keeps with a status but SourceSpec refuses, and the reverse (the post-fit checks of
# both: an fc within 10% of its lower bound or at its upper bound)
status = pd.crosstab(fit_rows.status.astype(str), fit_rows.oracle_status.str.slice(0, 40))
# Every component spectrum beyond 1e-9: an even window (difference 1), or a window whose band
# SourceSpec and seis cut differently (`band_differs`, not in PORTING.md); with seis's FFT of every
# sample on seis's frequencies both must agree within 1e-9.
off = windows[windows.relative > 1e-9]
tie = off.band_differs.astype(bool).to_numpy()  # object after concatenating phases without spectra
odd = (off.n_samples % 2 == 1).to_numpy()
spectra_explained = dict(
    beyond_tolerance=len(off), even_windows=int((off.n_samples % 2 == 0).sum()),
    band_tie_windows=int((odd & tie).sum()), unexplained_windows=int((odd & ~tie).sum()),
    band_tie_window_lengths=sorted({int(n) for n in off.n_samples[odd & tie]}),
    band_tie_stations=sorted({f"{x.network}.{x.station} {x.phase}" for x in off[odd & tie].itertuples()}),
    observed_seis_fft=float(windows.relative_seis_fft.max()),
    # the relative differences of both kinds: the largest (and its window and frequency), and the
    # median over each window's frequencies (its range over the windows)
    **{f"{kind}_relative": dict(
        largest=float(g.relative.max()),
        largest_at={k: g.loc[g.relative.idxmax(), k] for k in ("event_id", "station", "channel", "phase", "kind", "n_samples",
                                                               "relative_frequency")},
        median_over_frequencies=[float(g.relative_median.min()), float(g.relative_median.median()),
                                 float(g.relative_median.max())])
       for kind, g in (("even_windows", off[off.n_samples % 2 == 0]), ("band_tie_windows", off[odd & tie])) if len(g)},
    note="with seis's FFT of every sample on seis's frequencies k/(N dt) in place of SourceSpec's (numpy's rfftfreq, "
         "k*(1/(N dt))): an even window drops its last sample in SourceSpec (difference 1); and where freq_max or "
         "freq_min lies exactly halfway between two frequencies of a window, the last bit of the frequencies decides "
         "which neighbour Spectrum.slice(nearest_sample=True) keeps, which changes the last two frequencies, so "
         "SourceSpec's smoothing step and window (_smooth_spectrum) and every smoothed value")
spectra_tie = spectra_explained["band_tie_windows"] > 0


def group_key(table):
    """The combined spectrum each row belongs to: event, station, instrument and phase."""
    return list(zip(table.event_id, table.network, table.station, table.location, table.channel.str[:2], table.phase))


groups["beyond"] = (groups[list(RELATIVE)] > 1e-9).any(axis=1)
members = {"band tie": set(group_key(off[odd & tie])), "even window": set(group_key(off[~odd]))}
assert not members["band tie"] & members["even window"]
combined_by_cause = {}
for cause, keys in members.items():
    g = groups[groups.beyond & np.array([k in keys for k in group_key(groups)])]
    combined_by_cause[cause] = dict(spectra=len(g), **{f"largest_{c}": float(g[c].max()) for c in (
        "signal_relative", "noise_relative", "weight_absolute", "snr_relative")})
assert sum(x["spectra"] for x in combined_by_cause.values()) == int(groups.beyond.sum())
spectra_ok = spectra_explained["unexplained_windows"] == 0 and spectra_explained["observed_seis_fft"] <= 1e-9
summary = dict(
    oracles=dict(records="ObsPy " + obspy.__version__,
                 spectra=f"SourceSpec {sso.VERSION} (functions called on seis's input of each stage)"),
    response=dict(tolerance=1e-9, traces=len(response_rows), observed=float(response_rows.relative.max()),
                  identical_samples=int(response_rows.identical.sum()), samples=int(response_rows.samples.sum())),
    wood_anderson=dict(tolerance=1e-9, traces=len(wa_rows), observed=float(wa_rows.relative.max()),
                       identical_samples=int(wa_rows.identical.sum()), samples=int(wa_rows.samples.sum())),
    geometry=dict(tolerance=1e-9, fits=len(geometry), observed=float(geometry.relative.max()),
                  identical=int((geometry.distance == geometry.oracle_distance).sum())),
    medium=dict(same=same_medium, points=len(medium), hypocentres_in_layer=medium[medium.point == "source"].vp.value_counts()
                .to_dict(), receivers_in_layer=medium[medium.point == "receiver"].vp.value_counts().to_dict(),
                nearest_interface_m=float(medium.nearest_interface_m.min()),
                rule="both take the layer whose top is the deepest at or above the depth, and the first layer above "
                     "the model (SourceSpec ssp_util.MediumProperties.get_from_config_param_source, depths in km; seis "
                     "seis.core.velocity.velocity_at, in m)"),
    amplitudes=dict(tolerance=1e-9, amplitudes=len(amp_rows), observed=float(amp_rows.relative.max()),
                    identical=int((amp_rows.amplitude == amp_rows.oracle_amplitude).sum())),
    channel_ml=dict(tolerance=1e-9, magnitudes=len(amp_rows), observed=float(amp_rows.ml_difference.max()),
                    identical=int((amp_rows.ml == amp_rows.oracle_ml).sum()),
                    note="ObsPy's distances (the geometry above), not seis's"),
    event_ml=dict(tolerance=1e-9, events=len(station_ml), observed=float(station_ml.difference.max()),
                  identical=int((station_ml.ml == station_ml.oracle_ml).sum()),
                  station_counts_equal=bool((station_ml.stations == station_ml.oracle_stations).all())),
    collapse_ml=dict(tolerance=1e-9, observed=max(x["difference"] for x in collapse_ml.values()), **collapse_ml),
    component_spectra=dict(tolerance=1e-9, spectra=len(windows), observed=float(windows.relative.max()),
                           nan_pattern_equal=bool(windows.same_nan.all()), **spectra_explained),
    combined_spectra=dict(tolerance=1e-9, spectra=len(groups),
                          observed=float(groups[list(RELATIVE)].max().max()),
                          signal_and_noise_observed=float(groups[["signal_relative", "noise_relative"]].max().max()),
                          weight_absolute_observed=float(groups.weight_absolute.max()),
                          snr_observed=float(groups.snr_relative.max()),
                          within=int((~groups.beyond).sum()), beyond_by_cause=combined_by_cause,
                          observed_seis_fft=float(groups[[c + "_seis_fft" for c in RELATIVE]].max().max()),
                          smoothing_replica=float(max(smoothing))),
    fits=dict(tolerance=dict(mw=1e-3, fc_relative=5e-3, t_star=5e-4, misfit="seis at most 1e-6 above"),
              station_fits=len(fit_rows), seis_fitted=len(fitted), both_fitted=len(both), within=int(tol_fit.sum()),
              seis_misfit_not_larger=int(seis_better.sum()), mw_within=int((both.mw_difference <= 1e-3).sum()),
              fc_within=int((both.fc_relative <= 5e-3).sum()), t_star_within=int((both.t_star_difference <= 5e-4).sum()),
              identical=int(((both.mw_difference == 0) & (both.fc_relative == 0) & (both.t_star_difference == 0)).sum()),
              worst=dict(mw=float(both.mw_difference.max()), fc_relative=float(both.fc_relative.max()),
                         t_star=float(both.t_star_difference.max())),
              worst_misfit_ratio=float(both.misfit_ratio.max()), best_misfit_ratio=float(both.misfit_ratio.min()),
              by_run={k: dict(both_fitted=int(len(g)), within=int(tol_fit[g.index].sum()),
                              seis_misfit_not_larger=int(seis_better[g.index].sum()),
                              worst_mw=float(g.mw_difference.max()), worst_fc_relative=float(g.fc_relative.max()),
                              worst_t_star=float(g.t_star_difference.max()),
                              median_mw=float(g.mw_difference.median()))
                      for k, g in both.groupby("run")},
              statuses=status.to_dict(),
              seis_fitted_sourcespec_refused=refused.assign(misfit_ratio=refused.misfit_seis / refused.misfit_refused)[
                  ["run", "event_id", "station", "channel", "oracle_status", "fc", "refused_fc",
                   "misfit_ratio"]].to_dict("records"),
              seis_fitted_sourcespec_refused_seis_misfit_not_larger=int(refused_seis_better.sum()),
              sourcespec_fitted_seis_status={int(k): int(n) for k, n in only_oracle.groupby("status").size().items()},
              sourcespec_fitted_seis_misfit_not_larger=int(only_oracle_seis_better.sum()),
              sourcespec_fitted_seis_status_misfit_ratio=[float(only_oracle.misfit_ratio.min()),
                                                          float(only_oracle.misfit_ratio.max())] if len(only_oracle)
              else None,
              outside=both.loc[~tol_fit & ~seis_better, ["run", "event_id", "station", "mw_difference", "fc_relative",
                                                         "t_star_difference", "misfit_ratio"]].to_dict("records")),
    derived=dict(tolerance=1e-12, **derived),
    energy=dict(tolerance=1e-9, energies=int(energy_ok.sum()),
                sourcespec_sum=float(energy_rows.relative[energy_ok].max()),
                sourcespec_sum_median=float(energy_rows.relative[energy_ok].median()),
                # on SourceSpec's spectra from seis's FFT: the integration rule alone
                rule_alone=float(energy_rows.seis_fft_relative.max()),
                rule_alone_median=float(energy_rows.seis_fft_relative.median()),
                # what the differences of the spectra alone do to SourceSpec's energies
                spectra_alone=dict(changed=int((energy_rows.spectra_effect > 1e-9).sum()),
                                   largest=float(energy_rows.spectra_effect.max()),
                                   nan_in_one=int((energy_rows.oracle_energy.isna()
                                                   != energy_rows.oracle_energy_seis_fft.isna()).sum())),
                largest_at={k: energy_rows.loc[energy_rows.relative.idxmax(), k] for k in (
                    "run", "event_id", "station", "channel", "energy", "oracle_energy", "oracle_noise_ratio")},
                trapezoid=float(energy_rows.trapezoid_relative[energy_rows.energy.notna()].max()),
                oracle_only_nan=int((energy_rows.oracle_energy.isna() & energy_rows.energy.notna()).sum()),
                seis_only_nan=int((energy_rows.oracle_energy.notna() & energy_rows.energy.isna()).sum()),
                # of those, the ones SourceSpec's formula integrated by seis's rule leaves NaN too
                seis_only_nan_trapezoid_nan=int((energy_rows.oracle_energy.notna() & energy_rows.energy.isna()
                                                 & energy_rows.trapezoid_energy.isna()).sum()),
                # seis's NaN energies are the trapezoid's NaN energies, and the other way round
                trapezoid_nan_pattern_equal=bool((energy_rows.energy.isna()
                                                  == energy_rows.trapezoid_energy.isna()).all()),
                both_nan=int((energy_rows.oracle_energy.isna() & energy_rows.energy.isna()).sum())),
    averages=dict(tolerance=1e-12, events=int(average_rows.event_id.nunique()), parameters=avg),
)


# --- The page's numbers: seis's, and SourceSpec's own fits of seis's spectra averaged by SourceSpec --
def numbers(p, ml_values):
    """scripts/13_source.py's and 18_report_checks.py's numbers of one fit's event table."""
    q = p.join(ml_values.rename("ml"), how="left")
    dd = (p.mw - study_ml.uu_ml.reindex(p.index)).dropna()
    return dict(n=int(len(p)), n_stations_median=float(p.n_stations.median()), mw_median=float(p.mw.median()),
                mw_minus_ml_median=float((q.mw - q.ml).median()), mw_minus_uu_ml_median=float(dd.median()),
                mw_minus_uu_ml_std=float(dd.std()), fc_median_hz=float(p.fc.median()),
                fc_p25_75=np.percentile(p.fc, [25, 75]).tolist(),
                stress_drop_mpa_median=float(p.stress_drop.median() / 1e6),
                stress_drop_mpa_p25_75=(np.percentile(p.stress_drop, [25, 75]) / 1e6).tolist(),
                radius_m_median=float(p.radius.median()), t_star_median=float(p.t_star.median()))


oracle_ml = station_ml.set_index("event_id").oracle_ml
page, own_tables = {}, []
committed = json.loads((OUT / "source_summary.json").read_text())
for name in FITS:
    seis_side = numbers(params[name], ml.ml_seis)
    for k in ("n", "n_stations_median"):
        assert seis_side[k] == committed[name][k], (name, k)
    assert round(seis_side["fc_median_hz"], 2) == committed[name]["fc_median_hz"], name
    # SourceSpec's fits of the spectra seis averaged (its status 0), and of every spectrum it fits
    used = {(r.event_id, f"{r.network}.{r.station}.{r.location}.{r.channel}")
            for r in fits[name][fits[name].status == 0].itertuples()}
    same = {ev: [p_ for p_ in ps if (ev, p_.station_id) in used] for ev, ps in own[name].items()}
    same = {ev: ps for ev, ps in same.items() if ps}
    a = sso.own_averages(same, run_config(name)).set_index("event_id")
    b = sso.own_averages(own[name], run_config(name)).set_index("event_id")
    own_tables += [a.assign(run=name, fits="the spectra seis averaged"), b.assign(run=name, fits="every spectrum")]
    page[name] = {"seis": seis_side, "SourceSpec, the spectra seis averaged": numbers(a, oracle_ml),
                  "SourceSpec, every spectrum it fits": numbers(b, oracle_ml)}
pd.concat(own_tables).to_csv(OUT / "oracle_source_sourcespec_events.csv")
page["ml"] = {side: dict(n=int(len(x)), median_diff=float(x.median()), std_diff=float(x.std()))
              for side, x in (("seis", (ml.ml_seis - study_ml.uu_ml).dropna()),
                              ("SourceSpec", (oracle_ml - study_ml.uu_ml.reindex(oracle_ml.index)).dropna()))}
page["collapses"] = collapse_page
summary["page"] = page
summary["clipping"] = {
    "note": "the collapses' raw records within 450 km, as scripts/16_source_collapses.py screens them: seis's "
            "source.clipped_traces (a flat-top count, difference 26) against SourceSpec 1.8's default screen "
            "(compute_clipping_score above clipping_score_threshold 10) and its clipping_peaks (sensitivity 3, "
            "percentile 10), on the whole record (SourceSpec screens the noise window's start to the signal's end)",
    **{c: {"records": int(len(x)), "EH records": int(x.trace.str.split(".").str[3].str.startswith("EH").sum()),
           **{f"flagged by {k}": int(x[col].sum()) for k, col in (("seis", "seis_clipped"),
                                                                  ("SourceSpec's score", "sourcespec_clipped"),
                                                                  ("SourceSpec's clipping_peaks", "clipping_peaks"))},
           "flagged by both seis and SourceSpec's score": int((x.seis_clipped & x.sourcespec_clipped).sum())}
       for c, x in clip.groupby("collapse")}}


def verdict(entry):
    """identical, agrees within tolerance or not explained, of a stage with one tolerance and one
    observed value."""
    if entry["observed"] == 0:
        return "identical"
    return "agrees within tolerance" if entry["observed"] <= entry["tolerance"] else "differs: not explained"


v = {k: verdict(summary[k]) for k in ("response", "wood_anderson", "geometry", "amplitudes", "channel_ml", "event_ml", "collapse_ml",
                                      "component_spectra", "combined_spectra")}
for k in ("component_spectra", "combined_spectra"):
    # (the combined spectra's one observed value covers signal, noise, weight and SNR)
    if v[k] == "differs: not explained" and spectra_ok and summary["combined_spectra"]["observed_seis_fft"] <= 1e-9:
        v[k] = "differs: seis defect" if spectra_tie else "differs: documented deviation"
v["medium"] = "identical" if same_medium else "differs: not explained"
# seis's screen is another method (difference 26), so different flags are documented
v["clipping"] = "identical" if bool((clip.seis_clipped == clip.sourcespec_clipped).all()) else \
    "differs: documented deviation"
v["derived"] = "agrees within tolerance" if all(x["observed"] <= 1e-12 for x in derived.values()) else \
    "differs: not explained"
v["averages"] = "agrees within tolerance" if all(
    x["observed"] <= 1e-12 and x["counts_equal"] and x["same_nan"] for x in avg.values()) else "differs: not explained"
same_status = bool(((fit_rows.status == 0) == (fit_rows.oracle_status == "fitted")).all())
v["fits"] = ("agrees within tolerance" if bool(tol_fit.all()) and same_status else
             "differs: documented deviation" if bool((tol_fit | seis_better).all()) and bool(only_oracle_seis_better.all())
             and bool(refused_seis_better.all()) else "differs: not explained")
v["energy"] = "agrees within tolerance" if summary["energy"]["sourcespec_sum"] <= 1e-9 and not (
    summary["energy"]["oracle_only_nan"] or summary["energy"]["seis_only_nan"]) else \
    "differs: documented deviation" if summary["energy"]["trapezoid"] <= 1e-9 and summary["energy"][
    "trapezoid_nan_pattern_equal"] else "differs: not explained"
order = ["identical", "agrees within tolerance", "agrees within random variation", "differs: documented deviation",
         "differs: seis defect", "differs: not explained"]
v["sourcespec"] = max(v.values(), key=order.index)
summary["verdicts"] = v
summary["deviations"] = {
    "source": "seis-source PORTING.md, 'Deliberate differences from SourceSpec' (seis main; the numbering of bbe14a0's "
              "differences 1-26 is unchanged)",
    "fits": "difference 7 (seis's grid search and Levenberg-Marquardt, SourceSpec's TNC); with the fixed t*, 25",
    "energy": "difference 11 (seis's trapezoid on its log grid, SourceSpec's sum over linear frequencies)",
    "statuses": "difference 13 (seis keeps failed fits with a status, SourceSpec drops them)",
    "geometry": "difference 27 (the receiver's burial depth)",
    "clipping": "difference 26 (a flat-top count, not SourceSpec's kernel density)",
    "wood_anderson": "difference 16 (no taper, mean removal or PITSA detrend)",
    "spectra": "difference 1 (an even window); the tie of freq_max between two frequencies of a window is not in "
               "PORTING.md (see component_spectra.note)"}
summary["settings"] = dict(
    sourcespec_in_process={k: run_config("S_brune").get(k) for k in (
        "weighting", "inv_algorithm", "fc_min_max", "t_star_min_max", "free_surface_amplification", "rps", "rpp",
        "geom_spread_model", "geom_spread_n_exponent", "Mw_0_variability", "nIQR", "kp", "ks", "layer_top_depths",
        "vp_source", "vs_source", "rho_source")},
    per_fit={k: dict(wave_type=FITS[k][0], **FITS[k][1]) for k in FITS},
    note="all other settings SourceSpec 1.8's defaults; scipy.integrate.cumtrapz, which SourceSpec 1.8 imports and "
         "SciPy 1.14 removed, supplied as cumulative_trapezoid, as seis's oracle tests do; np.sum of a generator in "
         "its clipping_peaks, which NumPy 2.5 refuses, as the built-in sum NumPy used before",
    obspy=dict(remove_response=RESPONSE, simulate_seismometer=dict(paz_simulate="WOODANDERSON", taper=False,
                                                                   zero_mean=False, pitsasim=False)))
(OUT / "oracle_sourcespec.json").write_text(json.dumps(strict(summary), indent=1, ensure_ascii=False,
                                                       allow_nan=False) + "\n")
print(json.dumps(strict({k: summary[k] for k in summary if k not in ("page", "settings")}), indent=1)[:6000])
print(json.dumps(strict(page), indent=1))

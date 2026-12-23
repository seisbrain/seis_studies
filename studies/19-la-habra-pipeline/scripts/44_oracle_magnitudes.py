# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the magnitudes, stage by stage on seis's own input of each stage
(scripts/02_catalog.py):

- Response removal: ObsPy 1.5.2's remove_response with the study's settings, on the same records
  (seis's own copies of them: the HH traces it kept, the HN traces of the mainshock) and the
  StationXML read by ObsPy.
- Wood-Anderson records: ObsPy's simulate_seismometer of seis's velocity (without its taper, mean
  removal and PITSA detrend: seis-source PORTING.md, difference 16).
- Local magnitudes: the peaks of ObsPy's records in seis's windows, SourceSpec 1.8's ML formula
  (Hutton and Boore, seis's default) at seis's hypocentral distances, and SourceSpec's average with
  its outlier test, of seis's station magnitudes (scripts/sourcespec_oracle.py).
- Moment magnitude: SourceSpec 1.8's spectra (taper, FFT, integration, smoothing, the combined H
  spectrum and its noise weights) of seis's windows, its TNC fit of seis's spectra and weights in
  the study's layered medium (SourceSpec's own coefficient of a layered model: velocities at the
  source depth and at the station), and its average of seis's station values; then its average of
  its own station fits, through the fit stage. The spectra are compared on the log grid seis samples
  every spectrum on, which starts at the band's edge and not at each spectrum's first frequency
  (seis-source PORTING.md, difference 2); on SourceSpec's own grid the same smoothing is checked to be
  SourceSpec's.

Writes results/oracle_magnitudes.json and per item oracle_response.csv, oracle_wood_anderson.csv,
oracle_ml.csv, oracle_event_ml.csv, oracle_spectra.csv, oracle_fits.csv.
"""

from pathlib import Path
import json
import sys
import warnings

import numpy as np
import obspy
import pandas as pd
from obspy.signal.invsim import WOODANDERSON, simulate_seismometer
import seis
from seis import core, source
from seis.core import tables as T
from seis.core import velocity
from seis.source import _catalog as C
import seis.associate.octo as octo
import seis.locate.hypoinverse as hypo

sys.path.insert(0, str(Path(__file__).parent))
import sourcespec_oracle as sso  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/lahabra-pipeline"
warnings.simplefilter("ignore")
RESPONSE = dict(output="VEL", pre_filt=(0.1, 0.2, 25, 35))


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


# --- seis, as scripts/02_catalog.py ran it ------------------------------------------------------
inv = seis.read_inventory(DATA / "stations.xml")
z, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = velocity.layered_model(z, vp, vp / 1.73)
picks = pd.read_csv(OUT / "picks.csv", keep_default_na=False, dtype={"location": str}, parse_dates=["time"],
                    usecols=["resource_id", "network", "station", "location", "channel", "phase_hint", "time"])
events = octo.associate(picks, inv, model, depth_range=(0.0, 25000.0), min_picks=8, min_p_picks=4, min_s_picks=2,
                        min_p_and_s_picks=2)
located = hypo.locate(events, inv, model, trial_depth=6000.0)
st = seis.spool(DATA / "waveforms.mseed")


def velocity_records(raw, inventory, hh=False):
    good, clipped, flat = [], 0, 0
    for patch in raw:
        flat_tops = source.clipped_traces(patch).clipped.to_numpy()
        bad = flat_tops | (hh and np.abs(patch.data).max(axis=1) >= 8e6)
        clipped, flat = clipped + int(bad.sum()), flat + int(flat_tops.sum())
        if not bad.all():
            good.append(patch.select(channel=~bad))
    good = seis.Spool(good)
    return good, good.remove_response(inventory, **RESPONSE).load(), clipped, flat


def traces(spool):
    """ObsPy's traces of a spool, for the oracles."""
    return spool.to_obspy().sort()


runs, rows = [], []
for e in core.to_catalog(located):
    t = e.preferred_origin().time
    # The samples nearest to the ends, as ObsPy's `slice` takes them (100 Hz records).
    good, vel, bad, flat = velocity_records(
        st.select(time=tuple(np.datetime64((t + s).ns, "ns") for s in (-15.005, 45.005))), inv, hh=True)
    wa = source.wood_anderson(vel)
    ml = source.local_magnitudes(e, inv, wa)
    m = next((m for m in ml.magnitudes if m.magnitude_type == "ML"), None)
    rows.append(dict(event_id=str(e.resource_id), clipped=bad, flat=flat, ml=m.mag if m else None,
                     stations=m.station_count if m else 0))
    runs.append(dict(event=e, good=traces(good), vel=traces(vel), wa=traces(wa), ml=ml))
assert pd.DataFrame(rows).to_csv(index=False) == (OUT / "ml.csv").read_text()
hn = seis.spool(DATA / "waveforms_hn_mainshock.mseed")
hn_inv = seis.read_inventory(DATA / "stations_hn.xml")
record = hn.get_channels().iloc[0]
subset = located.origins.query("preferred").set_index("event_id")
inside = [r for r in rows if record.starttime < subset.loc[r["event_id"], "time"] < record.endtime
          and r["ml"] is not None]
main = located.select([max(inside, key=lambda r: r["ml"])["event_id"]])
hn_good, hn_vel, _, _ = velocity_records(hn, hn_inv)
spec = source.spectra(main, hn_vel, window_length=12.0, freqmin=0.3, freqmax=20.0)
fits = source.fit_spectra(main, hn_inv, model, spec)
assert fits.to_csv(index=False) == (OUT / "fits.csv").read_text()
params = source.source_parameters(fits)
assert params.to_csv(index=False) == (OUT / "mw.csv").read_text()
hn_good, hn_vel = traces(hn_good), traces(hn_vel)
del st


# --- Response removal: ObsPy on the same records ------------------------------------------------
def compare_traces(ours, theirs, **labels):
    out = []
    for a, b in zip(ours, theirs, strict=True):
        assert a.id == b.id and a.stats.starttime == b.stats.starttime and len(a) == len(b)
        x, y = np.asarray(a.data, dtype=float), np.asarray(b.data, dtype=float)
        d = np.abs(x - y)
        out.append(dict(labels, id=a.id, samples=len(x), identical=int((d == 0).sum()),
                        relative=float(d.max() / np.abs(y).max())))
    return out


obspy_inv = obspy.read_inventory(str(DATA / "stations.xml"))
obspy_hn_inv = obspy.read_inventory(str(DATA / "stations_hn.xml"))
response_rows, wa_rows = [], []
for r in runs:
    eid = str(r["event"].resource_id)
    theirs = r["good"].copy().remove_response(inventory=obspy_inv, **RESPONSE)
    response_rows += compare_traces(r["vel"], theirs, event_id=eid, channels="HH")
    oracle_wa = obspy.Stream()
    for tr in r["vel"]:
        data = simulate_seismometer(np.array(tr.data, dtype=np.float64), tr.stats.sampling_rate,
                                    paz_simulate=WOODANDERSON, taper=False, zero_mean=False, pitsasim=False)
        oracle_wa += obspy.Trace(data, header=dict(network=tr.stats.network, station=tr.stats.station,
                                                   location=tr.stats.location, channel=tr.stats.channel,
                                                   starttime=tr.stats.starttime,
                                                   sampling_rate=tr.stats.sampling_rate))
    wa_rows += compare_traces(r["wa"], oracle_wa, event_id=eid)
    r["oracle_wa"] = oracle_wa
theirs_hn = hn_good.copy().remove_response(inventory=obspy_hn_inv, **RESPONSE)
response_rows += compare_traces(hn_vel, theirs_hn, event_id=str(main.events.event_id.iloc[0]), channels="HN")
response_rows, wa_rows = pd.DataFrame(response_rows), pd.DataFrame(wa_rows)
response_rows.to_csv(OUT / "oracle_response.csv", index=False)
wa_rows.to_csv(OUT / "oracle_wood_anderson.csv", index=False)


# --- Local magnitudes: ObsPy's peaks in seis's windows, SourceSpec's formula and average --------
cfg_ml = sso.config()
ml_rows, event_rows = [], []
for r in runs:
    eid = str(r["event"].resource_id)
    out = r["ml"]
    if not out.amplitudes:
        continue
    sm = {x.amplitude_id.id: x for x in out.station_magnitudes}
    ids = [a.waveform_id for a in out.amplitudes]
    rows_ = pd.DataFrame(dict(event_id=eid, network=[w.network_code for w in ids], station=[w.station_code for w in ids],
                              location=[w.location_code for w in ids], channel=[w.channel_code for w in ids]))
    geo = C.geometry(rows_, C.origins(T.to_tables(r["event"])), inv)  # seis's hypocentral distances
    assert geo.keep.all()
    channel_ml = []
    for a, distance in zip(out.amplitudes, geo.distance, strict=True):
        w = a.waveform_id
        reference = a.time_window.reference.ns
        tr = next(t for t in r["oracle_wa"] if t.id == w.get_seed_string()
                  and t.stats.starttime.ns <= reference <= t.stats.endtime.ns)
        rate = tr.stats.sampling_rate
        # seis's window: from 1 s before the pick for 15 s, in seconds from the trace's start.
        start = (reference - round(a.time_window.begin * 1e9) - tr.stats.starttime.ns) / 1e9
        i0 = sso.sample(start, rate)
        i1 = sso.sample(start + a.time_window.begin + a.time_window.end, rate)
        i0, i1 = max(i0, 0), min(i1, len(tr) - 1)  # seis's rule: the window, inside the trace
        peak = float(np.abs(tr.data[i0:i1 + 1]).max())
        seis_ml = sm[a.resource_id.id].mag
        oracle_ml = float(sso.local_magnitude(a.generic_amplitude, distance))
        ml_rows.append(dict(event_id=eid, seed=w.get_seed_string(), distance=distance,
                            amplitude=a.generic_amplitude, oracle_amplitude=peak,
                            relative=abs(a.generic_amplitude - peak) / peak, ml=seis_ml, oracle_ml=oracle_ml,
                            ml_difference=abs(seis_ml - oracle_ml)))
        channel_ml.append((w.network_code, w.station_code, seis_ml))
    stations = pd.DataFrame(channel_ml, columns=["network", "station", "ml"]).groupby(
        ["network", "station"], sort=False).ml.mean()
    value, nobs = sso.mean_local_magnitude(stations.to_numpy(), cfg_ml)
    m = next(m for m in out.magnitudes if m.magnitude_type == "ML")
    event_rows.append(dict(event_id=eid, ml=m.mag, oracle_ml=value, stations=m.station_count,
                           oracle_stations=nobs, difference=abs(m.mag - value)))
ml_rows, event_rows = pd.DataFrame(ml_rows), pd.DataFrame(event_rows)
ml_rows.to_csv(OUT / "oracle_ml.csv", index=False)
event_rows.to_csv(OUT / "oracle_event_ml.csv", index=False)


# --- Moment magnitude of the mainshock: SourceSpec on seis's spectra, in the layered medium -----
eid = str(main.events.event_id.iloc[0])
origin = main.origins.query("preferred").iloc[0]
cfg = sso.config(
    wave_type="S", weighting="noise", inv_algorithm="TNC", fc_min_max=None, t_star_min_max=[0.001, 0.25],
    free_surface_amplification=2.0, rpp=0.52, rps=0.62, geom_spread_model="r_power_n",
    geom_spread_n_exponent=1.0,
    # the study's model as SourceSpec's layered medium: layer tops (km), velocities (km/s), and seis's
    # default density, 2500 kg/m3, everywhere
    layer_top_depths=list(z / 1000), vp_source=list(vp / 1000), vs_source=list(vp / 1.73 / 1000),
    rho_source=[2500.0] * len(z))
medium = sso.ssp_util.MediumProperties(origin.longitude, origin.latitude, origin.depth / 1000, cfg)
cfg.event = sso.AttributeDict(hypocenter=sso.AttributeDict(
    vp=medium.get("vp", "source"), vs=medium.get("vs", "source"), rho=medium.get("rho", "source")))
hn_obspy = obspy.read_inventory(str(DATA / "stations_hn.xml"))
# in SourceSpec's units: MediumProperties takes the station's depth, minus its elevation, in km
coords = {(n.code, s.code): (s.latitude, s.longitude, s.elevation / 1000) for n in hn_obspy for s in n}


def coefficient(stats):
    """SourceSpec's own coefficient (ssp_build_spectra._displacement_to_moment) of a spectrum's stats."""
    return sso.ssp_build_spectra._displacement_to_moment(stats, cfg)


w, g, objects, smoothing = sso.spectra(spec, hn_vel, freqmin=0.3, freqmax=20.0, taper=0.05, smooth_width=0.2)
w.to_csv(OUT / "oracle_windows.csv", index=False)
first = [s.freq[0] for key, pair in objects.items() if key[-1] == "H" for s in pair]  # SourceSpec's first frequencies
g.to_csv(OUT / "oracle_spectra.csv", index=False)
oracle_fits = sso.fits(spec, fits, cfg, events={eid: (origin.latitude, origin.longitude)}, stations=coords,
                       phase="S", coefficient=coefficient)
oracle_fits["mw_difference"] = (oracle_fits.mw - oracle_fits.oracle_mw).abs()
oracle_fits["fc_relative"] = (oracle_fits.fc - oracle_fits.oracle_fc).abs() / oracle_fits.oracle_fc
oracle_fits["t_star_difference"] = (oracle_fits.t_star - oracle_fits.oracle_t_star).abs()
oracle_fits["misfit_ratio"] = oracle_fits.misfit_seis / oracle_fits.misfit_oracle
oracle_fits.to_csv(OUT / "oracle_fits.csv", index=False)
averages = sso.averages(fits, cfg).merge(params, on="event_id")
averages.to_csv(OUT / "oracle_averages.csv", index=False)
# every averaged quantity: the value and how many stations SourceSpec's outlier test keeps
average_rows = {c: dict(seis=float(averages[c].iloc[0]), sourcespec=float(averages[f"oracle_{c}"].iloc[0]),
                        seis_count=int(averages[f"{c}_count"].iloc[0]),
                        sourcespec_count=int(averages[f"oracle_{c}_count"].iloc[0]))
                for c, _, _ in sso.PARAMETERS.values()}
for x in average_rows.values():
    x["relative"] = abs(x["seis"] - x["sourcespec"]) / abs(x["sourcespec"])
assert len(averages) == 1
# Through the fits: SourceSpec's own station Mw and their uncertainties (its TNC fits above, one row
# per row of seis's fits) in its average of the fits seis keeps, where seis's stand above.
keys = ["event_id", "network", "station", "location", "channel"]
assert len(oracle_fits) == len(fits) and (oracle_fits[keys].to_numpy() == fits[keys].to_numpy()).all()
kept = (fits.status == 0).to_numpy()
assert (oracle_fits.oracle_status[kept] == "fitted").all()
own_mw = fits.assign(mw=np.where(kept, oracle_fits.oracle_mw, fits.mw))  # with seis's uncertainties, the weights
own = own_mw.assign(mw_lower=np.where(kept, oracle_fits.oracle_mw_error, fits.mw_lower),
                    mw_upper=np.where(kept, oracle_fits.oracle_mw_error, fits.mw_upper))
own_average, own_mw_average = sso.averages(own, cfg), sso.averages(own_mw, cfg)

summary = dict(
    response=dict(traces=len(response_rows), samples=int(response_rows.samples.sum()),
                  identical=int(response_rows.identical.sum()), observed=float(response_rows.relative.max()),
                  tolerance=1e-9),
    wood_anderson=dict(traces=len(wa_rows), samples=int(wa_rows.samples.sum()),
                       identical=int(wa_rows.identical.sum()), observed=float(wa_rows.relative.max()),
                       tolerance=1e-9),
    peaks=dict(compared=len(ml_rows), identical=int((ml_rows.relative == 0).sum()),
               observed=float(ml_rows.relative.max()), tolerance=1e-9),
    channel_ml=dict(compared=len(ml_rows), identical=int((ml_rows.ml_difference == 0).sum()),
                    observed=float(ml_rows.ml_difference.max()), tolerance=1e-12),
    event_ml=dict(compared=len(event_rows), identical=int((event_rows.difference == 0).sum()),
                  same_station_counts=int((event_rows.stations == event_rows.oracle_stations).sum()),
                  observed=float(event_rows.difference.max()), tolerance=1e-12),
    spectra=dict(windows=len(w), observed=float(w.relative.max()), tolerance=1e-9,
                 combined=len(g), combined_observed=float(g[[c for c in g.columns if c.endswith("_relative")]].max().max()),
                 same_frequencies=bool(w.same_nan.all() and
                                       g[[c for c in g.columns if c.endswith("_same_nan")]].all().all()),
                 fewest_frequencies=int(min(w.frequencies.min(),
                                            g[[c for c in g.columns if c.endswith("_frequencies")]].min().min())),
                 smoothing_on_sourcespecs_own_grid=smoothing,
                 grid=dict(seis_first=float(spec.get_array("frequency")[0]),
                           sourcespec_first=[float(x) for x in (min(first), max(first))])),
    fits=dict(compared=len(oracle_fits), fitted_by_seis=int((fits.status == 0).sum()),
              fitted_by_sourcespec=int((oracle_fits.oracle_status == "fitted").sum()), mw=float(oracle_fits.mw_difference.max()),
              fc=float(oracle_fits.fc_relative.max()), t_star=float(oracle_fits.t_star_difference.max()),
              within_all=int(((oracle_fits.mw_difference <= 1e-3) & (oracle_fits.fc_relative <= 5e-3)
                              & (oracle_fits.t_star_difference <= 5e-4)).sum()),
              misfit_ratio_max=float(oracle_fits.misfit_ratio.max()),
              tolerance=dict(mw=1e-3, fc=5e-3, t_star=5e-4)),
    medium=dict(source_depth_m=float(origin.depth), vs_source=cfg.event.hypocenter.vs, vp_source=cfg.event.hypocenter.vp,
                rho=cfg.event.hypocenter.rho),
    averages=dict(average_rows, tolerance=1e-9),
    # the event's Mw: seis's, and SourceSpec's average of seis's station values (the averaging stage)
    mw=dict(seis=float(params.mw.iloc[0]), sourcespec_averaging=float(averages.oracle_mw.iloc[0]),
            difference=float(abs(params.mw.iloc[0] - averages.oracle_mw.iloc[0])), tolerance=1e-9,
            # SourceSpec's fits and average of seis's spectra: through the fit stage
            sourcespec_fits=float(own_average.oracle_mw.iloc[0]),
            # of which, its station Mw alone, averaged with seis's uncertainties (the weights)
            sourcespec_fits_with_seis_uncertainties=float(own_mw_average.oracle_mw.iloc[0]),
            sourcespec_fits_tolerance=1e-3,
            sourcespec_fits_count=int(own_average.oracle_mw_count.iloc[0]),
            sourcespec_fits_difference=float(abs(params.mw.iloc[0] - own_average.oracle_mw.iloc[0]))),
)
# The verdicts. ML: every stage within its tolerance. Mw: the spectra compared at the same frequencies and
# within theirs, the smoothing SourceSpec's, every average and its number of stations the same, and every
# station fitted by both programs; a fit outside its tolerance where seis's misfit is the same or lower is
# SourceSpec's optimizer (seis-source PORTING.md, difference 7), and so is the Mw through those fits.
ml_stages = [summary[k] for k in ("response", "wood_anderson", "peaks", "channel_ml", "event_ml")]
summary["ml_verdict"] = ("agrees within tolerance" if all(x["observed"] <= x["tolerance"] for x in ml_stages)
                         and summary["event_ml"]["same_station_counts"] == summary["event_ml"]["compared"]
                         else "differs: not explained")
x, f = summary["spectra"], summary["fits"]
spectra_ok = (x["observed"] <= x["tolerance"] and x["combined_observed"] <= x["tolerance"] and x["same_frequencies"]
              and x["fewest_frequencies"] > 0 and x["smoothing_on_sourcespecs_own_grid"] <= 1e-12
              and len(w) > 0 and len(g) == len(fits))
averages_ok = all(v["relative"] <= 1e-9 and v["seis_count"] == v["sourcespec_count"] for v in average_rows.values())
fitted = f["fitted_by_seis"] == f["fitted_by_sourcespec"] == f["compared"] and bool(
    np.isfinite(oracle_fits[["mw_difference", "fc_relative", "t_star_difference", "misfit_ratio"]]).all().all())
fits_ok = f["within_all"] == f["compared"] and (
    summary["mw"]["sourcespec_fits_difference"] <= summary["mw"]["sourcespec_fits_tolerance"])
summary["mw_verdict"] = (
    "differs: not explained" if not (spectra_ok and averages_ok and fitted) else "agrees within tolerance" if fits_ok else
    "differs: documented deviation (seis-source PORTING.md difference 7: in every fit outside the tolerance "
    "SourceSpec's TNC stops at a higher misfit than seis's)" if summary["fits"]["misfit_ratio_max"] <= 1.0 else
    "differs: not explained")
save("oracle_magnitudes", summary)
print(json.dumps({k: v for k, v in summary.items() if k != "averages"}, indent=1, default=str))
print(averages.T)

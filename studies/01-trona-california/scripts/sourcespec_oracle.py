# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""SourceSpec 1.8's functions on seis's own inputs, stage by stage, as seis's oracle tests run them.

seis's spectral method follows SourceSpec 1.8 (Satriano; CeCILL-2.1), and seis's differential tests
(`tests/oracle_tests/test_source.py` in seis) call SourceSpec's functions, in process, on the same
windows. This module does the same on a study's records:

- `spectra`: SourceSpec's taper, FFT, frequency integration, band cut and log smoothing of every
  window seis cut, its combined "H" spectrum and its noise weighting, on the frequencies of seis's
  common grid;
- `fits`: SourceSpec's `_spec_inversion` (TNC, its starting values and bounds) on seis's spectra
  and weights, and SourceSpec's radius, stress drop and quality factor of seis's fitted values
  (r^-n spreading, or Boatwright's applied to the smoothed spectrum as seis applies it);
- `energies`: SourceSpec's `radiated_energy_and_apparent_stress` with seis's fitted t* and corner;
- `averages`: SourceSpec's `compute_summary_statistics` of seis's station values.

This copy is study 02's (scripts/sourcespec_oracle.py there; `_trace` takes one of several records that
hold a pick, and a window that leaves its record is padded with zeros), itself study 13's, extended for a layered model: each
fit row gets SourceSpec's own medium (`layered`, `row_medium`): the hypocentre's by
`ssp_read_traces._hypo_vel` from the layer tops and velocities in the configuration, the
displacement-to-moment coefficient by `ssp_build_spectra._displacement_to_moment` at the receiver
(the station's medium from the same layers), and the energy with that station medium, as SourceSpec
sets it (`stats.rho_station`, `stats.v_station`). `fits` also keeps SourceSpec's own station
parameters (`_spec_inversion`'s output), for SourceSpec's averages of its own fits, and the
optimum it refuses at an fc bound (with its misfit). `spectra` can also run SourceSpec's chain on
seis's FFT of every sample at seis's own frequencies (`seis_frequencies`), the experiment that
isolates difference 1 and a tie of the band's ends (`band_differs`).

SciPy 1.14 removed `scipy.integrate.cumtrapz`, which `ssp_build_spectra` imports; it is supplied
under that name for the import only, as seis's tests do (the functions used never call it).
"""

from __future__ import annotations

from contextlib import nullcontext
import logging
import math
from unittest import mock

import numpy as np
import pandas as pd
import scipy.integrate
from obspy import Trace
from scipy.interpolate import interp1d

with mock.patch.object(scipy.integrate, "cumtrapz", scipy.integrate.cumulative_trapezoid, create=True):
    import sourcespec
    from sourcespec import (ssp_build_spectra, ssp_data_types, ssp_inversion, ssp_local_magnitude,
                            ssp_radiated_energy, ssp_read_traces, ssp_setup, ssp_summary_statistics,
                            ssp_util)
    from sourcespec.configobj import ConfigObj
    from sourcespec.configobj.validate import Validator
    from sourcespec import spectrum as spectrum_module
    from sourcespec.spectrum import AttributeDict, Spectrum, SpectrumStream

logging.getLogger("ssp_inversion").setLevel(logging.ERROR)
logging.getLogger("ssp_data_types").setLevel(logging.ERROR)
VERSION = sourcespec.__version__
NS = np.timedelta64(1, "ns")


def config(**overrides) -> AttributeDict:
    """SourceSpec's configuration: the defaults of its configspec, then `overrides`."""
    obj = ConfigObj(configspec=ssp_setup._parse_configspec(), default_encoding="utf8")
    assert obj.validate(Validator()) is True
    c = AttributeDict({k: None if v == "None" else v for k, v in obj.dict().items()})
    c.Er_freq_range = [None if v in (None, "None") else float(v) for v in c.Er_freq_range]
    c.update(overrides)
    return c


def layered(cfg, tops_m, vp, vs, rho):
    """`cfg` with a layered medium as SourceSpec's configuration gives one: `layer_top_depths` (km)
    and `vp_source`, `vs_source`, `rho_source` per layer (km/s, kg/m3), no station values (so
    SourceSpec takes the station's from the same layers at the station's depth)."""
    c = AttributeDict(cfg)
    c.update(layer_top_depths=[float(t) / 1e3 for t in tops_m], vp_source=[float(v) / 1e3 for v in vp],
             vs_source=[float(v) / 1e3 for v in vs], rho_source=[float(r) for r in rho],
             vp_stations=None, vs_stations=None, rho_stations=None, NLL_model_dir=None)
    return c


def event_config(cfg, latitude, longitude, depth_m):
    """`cfg` with the event: its hypocentre and the medium there, by SourceSpec's `_hypo_vel`."""
    hypo = AttributeDict(latitude=AttributeDict(value_in_deg=latitude),
                         longitude=AttributeDict(value_in_deg=longitude),
                         depth=AttributeDict(value_in_km=depth_m / 1e3))
    ssp_read_traces._hypo_vel(hypo, cfg)
    c = AttributeDict(cfg)
    c.event = AttributeDict(hypocenter=hypo, magnitude=AttributeDict(value=None))
    return c


def row_medium(cfg, r, events, receivers, phase):
    """SourceSpec's medium of fit row `r`: the event's configuration (`event_config`), the
    displacement-to-moment coefficient of `_displacement_to_moment` at the receiver
    (`receivers[event, network, station, location, instrument]`: latitude, longitude and receiver
    elevation in m at the origin time) and the station's density and velocity it sets."""
    c = event_config(cfg, *events[r.event_id])
    lat, lon, elevation = receivers[r.event_id, r.network, r.station, r.location, r.channel[:2]]
    stats = AttributeDict(network=r.network, station=r.station, location=r.location, channel=r.channel,
                          coords=AttributeDict(latitude=lat, longitude=lon, elevation=elevation / 1e3),
                          radiation_pattern=cfg[f"rp{phase.lower()}"])
    assert c.wave_type == phase, "the configuration's wave type is the phase fitted"
    coeff = ssp_build_spectra._displacement_to_moment(stats, c)
    return c, coeff, stats.rho_station, stats.v_station


def smooth_on(freq, data, width, grid):
    """SourceSpec's `_smooth_spectrum` (ssp_build_spectra.py) as written, with the log grid of its
    last step given: seis samples every spectrum on one grid from `freq_min` (PORTING.md,
    difference 2), SourceSpec on a grid from the spectrum's first frequency. Returns the smoothed
    values on `freq` and on `grid`; `check_smoothing` shows that with SourceSpec's own grid they are
    SourceSpec's, to the bit."""
    _log_freq = np.log10(freq)
    log_df = _log_freq[-1] - _log_freq[-2]
    freq_logspaced = 10**(np.arange(_log_freq[0], _log_freq[-1] + log_df, log_df))
    f = interp1d(freq, data, fill_value="extrapolate")
    data_logspaced = f(freq_logspaced)
    data_logspaced[data_logspaced <= 0] = np.min(data)
    npts = max(1, int(round(width / log_df)))
    data_logspaced = ssp_util.smooth(data_logspaced, window_len=npts)
    f = interp1d(freq_logspaced, data_logspaced, fill_value="extrapolate")
    linear = f(freq)
    linear[linear <= 0] = np.min(data)
    on_grid = f(np.asarray(grid, dtype=float))
    on_grid[on_grid <= 0] = np.min(linear)
    return linear, on_grid


def _every_sample_fft(signal, delta):
    """`spectrum.signal_fft` as seis computes it (PORTING.md, difference 1): the FFT of every
    sample, frequencies k / (N delta), and an even window's Nyquist frequency left out. SourceSpec
    drops an even window's last sample but keeps the frequencies of N samples."""
    fft = np.fft.rfft(signal) * delta
    freq = np.fft.rfftfreq(len(signal), d=delta)
    if len(signal) % 2 == 0:
        fft, freq = fft[:-1], freq[:-1]
    return fft, freq


def _seis_frequency_fft(signal, delta):
    """`_every_sample_fft` with seis's own frequencies, `k / (N Δt)` (seis-source spectrum.rs,
    `amplitude`), where numpy's `rfftfreq` computes `k · (1 / (N Δt))`: the two differ in the last
    bit, which decides `Spectrum.slice(nearest_sample=True)` when `freq_min` or `freq_max` lies
    exactly halfway between two frequencies of the window (`band_differs`)."""
    fft, _ = _every_sample_fft(signal, delta)
    return fft, np.arange(len(fft)) / (len(signal) * delta)


def _band(freq, fmin, fmax):
    keep = (freq >= fmin) & (freq <= fmax)
    keep[np.abs(freq - fmin).argmin()] = True
    keep[np.abs(freq - fmax).argmin()] = True
    return keep


def band_differs(n, rate, fmin, fmax):
    """Whether SourceSpec's band (`Spectrum.slice` with its nearest frequencies to both ends, on
    numpy's frequencies) and seis's (the same rule on its frequencies `k / (N Δt)`) of a window of
    `n` samples keep different frequencies: a tie at `fmin` or `fmax` broken either way."""
    delta = 1 / rate
    m = n // 2 + 1 - (1 if n % 2 == 0 else 0)  # seis drops an even window's Nyquist frequency
    theirs = np.fft.rfftfreq(n, d=delta)[:m]
    ours = np.arange(m) / (n * delta)
    return bool((_band(theirs, fmin, fmax) != _band(ours, fmin, fmax)).any())


def window_spectrum(x, rate, first, n, fmin, fmax, taper, nint=1, every_sample=False, seis_frequencies=False):
    """SourceSpec's spectrum of `n` samples of `x` from `first` (seis's window), before smoothing:
    its cosine taper, `Spectrum` (FFT), `slice` and frequency integration, as seis's test does.
    With `every_sample`, the experiment of difference 1: its FFT as seis's (`_every_sample_fft`);
    with `seis_frequencies` too, on seis's frequencies (`_seis_frequency_fft`)."""
    sig = np.zeros(n)  # zeros where the window leaves its record, as seis cuts it (PORTING.md, difference 3)
    a, b = max(first, 0), min(first + n, len(x))
    sig[a - first:b - first] = x[a:b]
    ssp_util.cosine_taper(sig, width=taper)
    fft = _seis_frequency_fft if seis_frequencies else _every_sample_fft
    assert every_sample or not seis_frequencies, "seis's frequencies are those of every sample"
    with mock.patch.object(spectrum_module, "signal_fft", fft) if every_sample else nullcontext():
        spec = Spectrum(obspy_trace=Trace(sig, header={"delta": 1 / rate}))
    spec = spec.slice(fmin, fmax)
    for _ in range(nint):
        spec.data /= 2 * np.pi * spec.freq
    return spec


def check_smoothing(spec, width):
    """`smooth_on` on SourceSpec's own grid against SourceSpec's `_smooth_spectrum`: the largest
    absolute difference relative to SourceSpec's value (0 when the replica is exact)."""
    own = spec.copy()
    ssp_build_spectra._smooth_spectrum(own, width)
    linear, grid = smooth_on(spec.freq, spec.data, width, own.freq_logspaced)
    return max(float(np.max(abs(linear - own.data) / own.data)),
               float(np.max(abs(grid - own.data_logspaced) / own.data_logspaced)))


def _seconds(t, start):
    """Seconds from `start`, as seis computes them: nanoseconds divided by 1e9."""
    return int((np.datetime64(t, "ns") - start) / NS) / 1e9


def sample(seconds, rate):
    """seis's sample of a time (Rust's `f64::round`: halves away from zero, where Python's `round`
    takes the even neighbour), so that a window on a half sample has seis's first sample."""
    x = seconds * rate
    r = math.floor(x)
    return int(r + 1 if x - r >= 0.5 else r) if x >= 0 else -sample(-seconds, rate)


def spectra(spec, stream, *, freq_min, freq_max, taper, smooth_width, nint=1, every_sample=False,
            seis_frequencies=False):
    """SourceSpec's spectra and weights of every window of seis's `spec` dataset, cut from the
    traces of `stream` (the stream seis's `spectra` was given). Returns per-spectrum and per-group
    tables: SourceSpec's values on seis's grid beside seis's, and the SourceSpec `Spectrum` objects
    of each group (linear frequencies, for the energy)."""
    grid = spec.frequency.values
    rows, groups, objects, checks = [], [], {}, []
    combined = spec.combined.values
    for k in np.flatnonzero(~combined):
        sel = {c: str(spec[c].values[k]) for c in ("network", "station", "location", "channel")}
        tr = _trace(stream, sel, spec.pick_time.values[k])
        start = np.datetime64(tr.stats.starttime.ns, "ns")
        rate = tr.stats.sampling_rate
        n = int(spec.n_samples.values[k])
        first = sample(_seconds(spec.signal_start.values[k], start), rate)
        noise_first = sample(_seconds(spec.noise_start.values[k], start), rate)
        for a, b in (("signal_start", "signal_end"), ("noise_start", "noise_end")):  # seis's n samples
            assert round(((spec[b].values[k] - spec[a].values[k]) / NS) * 1e-9 * rate) + 1 == n
        x = np.asarray(tr.data, dtype=np.float64)
        out = {}
        for name, at in (("signal", first), ("noise", noise_first)):
            s = window_spectrum(x, rate, at, n, freq_min, freq_max, taper, nint, every_sample, seis_frequencies)
            checks.append(check_smoothing(s, smooth_width))
            linear, on_grid = smooth_on(s.freq, s.data, smooth_width, grid)
            df = s.freq[1] - s.freq[0]
            on_grid[(grid < s.freq[0] - df) | (grid > s.freq[-1] + df)] = np.nan  # seis's band edge
            out[name] = (s, linear, on_grid)
        key = (str(spec.event_id.values[k]), sel["network"], sel["station"], sel["location"], sel["channel"][:2])
        objects.setdefault(key, []).append(out)
        for name in ("signal", "noise"):
            ours, theirs = spec[name].values[k], out[name][2]
            at = first if name == "signal" else noise_first
            rows.append(dict(event_id=key[0], **sel, kind=name, n_samples=n, sampling_rate=rate,
                             samples_outside=max(-at, 0) + max(at + n - len(x), 0),
                             band_differs=band_differs(n, rate, freq_min, freq_max),
                             **_compare(ours, theirs, grid=grid)))
    # The combined spectra ("H") and their weights.
    for k in np.flatnonzero(combined):
        key = (str(spec.event_id.values[k]), str(spec.network.values[k]), str(spec.station.values[k]),
               str(spec.location.values[k]), str(spec.channel.values[k])[:2])
        members = objects[key]
        h = {}
        for name in ("signal", "noise"):
            st = SpectrumStream()
            for m in members:
                s, linear, on_grid = m[name]
                c = s.copy()
                c.data = linear
                c.freq_logspaced = grid
                c.data_logspaced = on_grid
                c.stats.channel = key[4] + "X"
                st.append(c)
            h[name] = ssp_build_spectra._compute_h(st, key[4])
        weight = ssp_build_spectra._build_weight_from_noise(
            AttributeDict(spectral_smooth_width_decades=smooth_width), h["signal"], h["noise"])
        valid = np.isfinite(h["signal"].data_logspaced)
        w = np.full(len(grid), np.nan)
        w[valid] = interp1d(weight.freq, weight.data, fill_value="extrapolate")(grid[valid])
        w[valid] /= np.max(w[valid])
        w[valid & (w <= 0)] = 0.001
        snr = float(np.mean(h["signal"].data / h["noise"].data))
        groups.append(dict(event_id=key[0], network=key[1], station=key[2], location=key[3],
                           channel=str(spec.channel.values[k]), snr=float(spec.snr.values[k]), oracle_snr=snr,
                           snr_relative=abs(float(spec.snr.values[k]) - snr) / snr,
                           # seis's weights where the smoothed log10 of signal over noise is nowhere above 0
                           smoothed_snr_at_most_1=bool((spec.weight.values[k][np.isfinite(spec.weight.values[k])] == 0.001).all()),
                           **_compare(spec.signal.values[k], h["signal"].data_logspaced, "signal_"),
                           **_compare(spec.noise.values[k], h["noise"].data_logspaced, "noise_"),
                           **_compare(spec.weight.values[k], w, "weight_", absolute=1e-12)))
        objects[key + ("H",)] = (h["signal"], h["noise"])
    return pd.DataFrame(rows), pd.DataFrame(groups), objects, max(checks, default=0.0)


def _trace(stream, sel, pick):
    t = int(np.datetime64(pick, "ns").astype(np.int64))
    hits = [tr for tr in stream.select(**sel) if tr.stats.starttime.ns <= t <= tr.stats.endtime.ns]
    assert hits, sel
    return hits[0]  # seis.source's rule (_catalog.covering): the first record, in stream order, that holds the pick


def _compare(ours, theirs, prefix="", absolute=0.0, grid=None):
    """How far `ours` is from `theirs`: the largest relative difference (of weights, with `absolute`
    the scale below which it is an absolute one over 1e-3) and, for weights, the largest absolute
    one; with a `grid`, the median over its frequencies and the frequency of the largest."""
    ours, theirs = np.asarray(ours, float), np.asarray(theirs, float)
    both = np.isfinite(ours) & np.isfinite(theirs)
    diff = np.abs(ours[both] - theirs[both])
    rel = diff / np.maximum(np.abs(theirs[both]), absolute / 1e-9 if absolute else 0)
    out = {prefix + "frequencies": int(both.sum()),
           prefix + "same_nan": bool((np.isfinite(ours) == np.isfinite(theirs)).all()),
           prefix + "identical": int((diff == 0).sum()),
           prefix + "relative": float(rel.max()) if both.any() else np.nan}
    if absolute:
        out[prefix + "absolute"] = float(diff.max()) if both.any() else np.nan
    if grid is not None:
        out[prefix + "relative_median"] = float(np.median(rel)) if both.any() else np.nan
        out[prefix + "relative_frequency"] = float(grid[both][np.argmax(rel)]) if both.any() else np.nan
    return out


_curve_fit = ssp_inversion._curve_fit


def fits(spec, table, cfg, *, events, receivers, phase, keep=None):
    """SourceSpec's `_spec_inversion` on seis's combined spectra and weights (its fit stage's input),
    with the moment coefficient and spreading SourceSpec computes from its medium (`row_medium`)
    and seis's distance; and SourceSpec's derived parameters of seis's own fitted values. With a
    dict `keep`, SourceSpec's station parameters of each fit go in it, by event."""
    grid = spec.frequency.values
    k_coeff = cfg.kp if phase == "P" else cfg.ks
    rows = []
    for r in table.itertuples():
        c, coeff, _, _ = row_medium(cfg, r, events, receivers, phase)
        k = int(np.flatnonzero(spec.combined.values & (spec.event_id.values == r.event_id)
                               & (spec.network.values == r.network) & (spec.station.values == r.station)
                               & (spec.location.values == r.location) & (spec.channel.values == r.channel))[0])
        valid = np.isfinite(spec.signal.values[k]) & np.isfinite(spec.weight.values[k])
        stats = AttributeDict(network=r.network, station=r.station, location=r.location, channel=r.channel,
                              instrtype="vel", hypo_dist=r.distance / 1e3, epi_dist=np.nan,
                              coords=AttributeDict(zip(("latitude", "longitude", "elevation"),
                                                       receivers[r.event_id, r.network, r.station, r.location,
                                                                 r.channel[:2]])),
                              travel_times={phase: r.travel_time}, radiation_pattern=cfg[f"rp{phase.lower()}"])
        if cfg.geom_spread_model == "boatwright":  # on seis's smoothed spectrum, as seis applies it
            geom = ssp_util.geom_spread_boatwright(r.distance / 1e3, cfg.geom_spread_cutoff_distance, grid[valid])
        else:
            geom = ssp_util.geom_spread_r_power_n(r.distance / 1e3, cfg.geom_spread_n_exponent)
        sp = Spectrum()
        sp.stats.update(stats)
        sp.stats.event = c.event
        sp.freq_logspaced = grid[valid]
        sp.data_logspaced = spec.signal.values[k][valid] * geom * coeff
        sp.data_mag_logspaced = ssp_util.moment_to_mag(sp.data_logspaced)
        weight = Spectrum()
        weight.freq_logspaced = grid[valid]
        weight.data_logspaced = spec.weight.values[k][valid]
        row = dict(event_id=r.event_id, network=r.network, station=r.station, channel=r.channel,
                   status=r.status, mw=r.mw, fc=r.fc, t_star=r.t_star, frequencies=int(valid.sum()),
                   coefficient=coeff, source_vs=c.event.hypocenter.vs * 1e3, refused_mw=np.nan, refused_fc=np.nan,
                   refused_t_star=np.nan, misfit_refused=np.nan)
        objective = ssp_inversion.objective_func(sp.freq_logspaced, sp.data_mag_logspaced,
                                                 weight.data_logspaced)
        finite = np.isfinite([r.mw, r.fc, r.t_star]).all()  # a fit at a bound keeps its values
        row["misfit_seis"] = float(objective([r.mw, r.fc, r.t_star])) if finite else np.nan
        optimum = []

        def curve_fit(*args, **kwargs):
            out = _curve_fit(*args, **kwargs)
            optimum.append(out[0])
            return out

        try:
            with mock.patch.object(ssp_inversion, "_curve_fit", curve_fit):
                par = ssp_inversion._spec_inversion(c, sp, weight)
        except (RuntimeError, ValueError) as e:
            row.update(oracle_status=" ".join(str(e).split(": ")[1:]))
            if optimum:  # refused after the fit (an fc at a bound): its optimum and misfit
                mw_, fc_, ts_ = optimum[0]
                row.update(refused_mw=mw_, refused_fc=fc_, refused_t_star=ts_,
                           misfit_refused=float(objective([mw_, fc_, ts_])))
        except IndexError:  # _freq_ranges_for_Mw0_and_tstar0 takes the first frequency that weighs more than 0.5
            assert not (weight.data_logspaced > 0.5).any()
            row.update(oracle_status="no weight above 0.5")
        else:
            if keep is not None:
                keep.setdefault(r.event_id, []).append(par)
            row.update(oracle_status="fitted", oracle_mw=par.Mw.value, oracle_fc=par.fc.value,
                       oracle_t_star=par.t_star.value, oracle_mw_error=par.Mw.uncertainty,
                       misfit_oracle=float(objective([par.Mw.value, par.fc.value, par.t_star.value])))
        if r.status == 0:
            # SourceSpec's derived parameters of seis's fitted values (the same input as seis's).
            beta = c.event.hypocenter.vs * 1e3
            m0 = ssp_util.mag_to_moment(r.mw)
            radius = ssp_util.source_radius(r.fc, beta, k_coeff)
            row.update(m0=r.m0, oracle_m0=m0, radius=r.radius, oracle_radius=radius,
                       stress_drop=r.stress_drop, oracle_stress_drop=ssp_util.static_stress_drop(m0, radius) * 1e6,
                       quality_factor=r.quality_factor,
                       oracle_quality_factor=ssp_util.quality_factor(r.travel_time, r.t_star))
        rows.append(row)
    return pd.DataFrame(rows)


def energies(table, objects, cfg, *, phase, events, receivers):
    """SourceSpec's `radiated_energy_and_apparent_stress` of SourceSpec's combined spectra of seis's
    windows (in moment units, its linear frequencies), with seis's fitted t* and corner: the
    sum over linear frequencies (seis integrates on its log grid: PORTING.md, difference 11).
    Also the same integrand integrated by the trapezoid on seis's grid of seis's combined
    spectrum, as seis's test does, which isolates that difference."""
    rows = []
    for r in table[table.status == 0].itertuples():
        key = (r.event_id, r.network, r.station, r.location, r.channel[:2], "H")
        signal, noise = (s.copy() for s in objects[key])
        c, coeff, rho, v = row_medium(cfg, r, events, receivers, phase)
        assert cfg.geom_spread_model == "r_power_n", "energies with r^-n spreading only"
        geom = ssp_util.geom_spread_r_power_n(r.distance / 1e3, cfg.geom_spread_n_exponent)
        st, nst = SpectrumStream(), SpectrumStream()
        for s, out in ((signal, st), (noise, nst)):
            s.stats.network, s.stats.station, s.stats.location = r.network, r.station, r.location
            s.stats.channel = r.channel
            s.data = s.data * geom * coeff
            s.stats.coeff = coeff
            s.stats.rho_station, s.stats.v_station = rho, v
            s.stats.radiation_pattern = cfg[f"rp{phase.lower()}"]
            s.stats.instrtype = "vel"
            out.append(s)
        synth = signal.copy()
        synth.stats.channel = r.channel[:2] + "S"
        synth.stats.par = {}
        st.append(synth)
        output = ssp_data_types.SourceSpecOutput()
        par = ssp_data_types.StationParameters(station_id=signal.id)
        par.t_star = ssp_data_types.SpectralParameter("t_star", value=r.t_star)
        par.fc = ssp_data_types.SpectralParameter("fc", value=r.fc)
        par.Mo = ssp_data_types.SpectralParameter("Mo", value=r.m0)
        par.Mo.lower_uncertainty, par.Mo.upper_uncertainty = r.m0_lower, r.m0_upper
        output.station_parameters[signal.id] = par
        ssp_radiated_energy.radiated_energy_and_apparent_stress(c, st, nst, output)
        energy = par.Er.value if par.Er is not None else np.nan
        noise_ratio = (ssp_radiated_energy._spectral_integral(noise, r.t_star)
                       / ssp_radiated_energy._spectral_integral(signal, r.t_star))
        rows.append(dict(event_id=r.event_id, network=r.network, station=r.station, channel=r.channel,
                         energy=r.energy, energy_status=r.energy_status, oracle_energy=energy,
                         oracle_noise_ratio=noise_ratio))
    return pd.DataFrame(rows)


def trapezoid_energy(spec, table, cfg, *, phase, events, receivers):
    """SourceSpec's energy formula (coefficient, P/S ratio, noise subtraction, finite-bandwidth
    correction) with its integrand integrated by the trapezoid on seis's grid of seis's combined
    spectra, as `test_energy_matches_sourcespec` in seis does: what seis computes by design.
    Returns the energies and the ratios of the noise integral to the signal integral."""
    er = ssp_radiated_energy
    grid = spec.frequency.values
    out = []
    for r in table[table.status == 0].itertuples():
        (k,) = np.flatnonzero(spec.combined.values & (spec.event_id.values == r.event_id)
                              & (spec.station.values == r.station) & (spec.network.values == r.network)
                              & (spec.location.values == r.location) & (spec.channel.values == r.channel))
        u, un, w = spec.signal.values[k], spec.noise.values[k], spec.weight.values[k]
        # seis's band: the fitted frequencies (signal and weight finite and positive) with a noise
        band = np.isfinite(u) & (u > 0) & np.isfinite(w) & (w > 0) & np.isfinite(un)
        f = grid[band]

        def integral(x):
            data = 2 * np.pi * f * (r.distance * x[band]) * np.exp(np.pi * r.t_star * f)
            return np.trapezoid(data**2, f)

        _, _, rho, v = row_medium(cfg, r, events, receivers, phase)
        rp = cfg[f"rp{phase.lower()}"]
        coeff = er._radiated_energy_coefficient(rho, v * 1e3, cfg.free_surface_amplification, rp, rp)
        coeff *= (1 + 15.6) if phase == "P" else (1 + 1 / 15.6)
        energy = coeff * (integral(u) - integral(un)) / er._finite_bandwidth_correction(None, r.fc, f[-1])
        out.append((energy if energy > 0 else np.nan, integral(un) / integral(u)))
    return pd.DataFrame(out, columns=["trapezoid_energy", "trapezoid_noise_ratio"])


PARAMETERS = {  # SourceSpec's name: (seis's column, logarithmic average, seis's value per SourceSpec's)
    "Mw": ("mw", False, 1.0), "Mo": ("m0", True, 1.0), "fc": ("fc", True, 1.0), "t_star": ("t_star", False, 1.0),
    "radius": ("radius", True, 1.0), "ssd": ("stress_drop", True, 1e6), "Qo": ("quality_factor", False, 1.0),
    "Er": ("energy", True, 1.0), "sigma_a": ("apparent_stress", True, 1e6)}


def averages(table, cfg):
    """SourceSpec's `compute_summary_statistics` (outliers beyond `nIQR`, weighted means) of seis's
    station values and their uncertainties, per event: seis's averaging stage, on seis's input.

    A parameter fixed in the fit (equal bounds) has an interval of zero in seis (PORTING.md,
    difference 25); SourceSpec's weighted mean cannot take intervals that are all zero (its
    `_weights` takes the smallest positive width), so an event's parameter whose intervals are all
    zero is given to it without intervals, which it averages unweighted."""
    rows = []
    for event, group in table[table.status == 0].groupby("event_id", sort=False):
        output = ssp_data_types.SourceSpecOutput()
        fixed = {column for column, _, _ in PARAMETERS.values() if column + "_lower" in group
                 and ((group[column + "_lower"] == 0) & (group[column + "_upper"] == 0)).all()}
        for r in group.itertuples():
            par = ssp_data_types.StationParameters(station_id=f"{r.network}.{r.station}.{r.location}.{r.channel}")
            for name, (column, _, scale) in PARAMETERS.items():
                value = getattr(r, column) / scale
                lower = getattr(r, column + "_lower", np.nan) / scale  # seis's energy has none
                upper = getattr(r, column + "_upper", np.nan) / scale
                if column in ("energy", "apparent_stress") and r.energy_status != 0:
                    value = lower = upper = np.nan
                if column in fixed:
                    lower = upper = np.nan
                par[name] = ssp_data_types.SpectralParameter(name, value=value, lower_uncertainty=lower,
                                                             upper_uncertainty=upper)
            output.station_parameters[par.station_id] = par
        ssp_summary_statistics.compute_summary_statistics(cfg, output)
        row = dict(event_id=event)
        for name, (column, _, scale) in PARAMETERS.items():
            summary = output.summary_spectral_parameters[name]
            row["oracle_" + column] = summary.weighted_mean.value * scale
            row["oracle_" + column + "_count"] = summary.weighted_mean.nobs
        rows.append(row)
    return pd.DataFrame(rows)


def local_magnitude(amplitude_m, distance_m, a=1.11, b=0.00189, c=3.0):
    """SourceSpec's `_compute_local_magnitude` (its Richter formula, amplitude in mm and distance
    in km), with Hutton and Boore's coefficients, seis's default."""
    return ssp_local_magnitude._compute_local_magnitude(AttributeDict(a=a, b=b, c=c),
                                                        np.asarray(amplitude_m) * 1e3, np.asarray(distance_m) / 1e3)


def mean_local_magnitude(values, cfg):
    """SourceSpec's summary statistics of station local magnitudes (no uncertainties, so the mean
    after its IQR outlier test)."""
    output = ssp_data_types.SourceSpecOutput()
    for i, v in enumerate(values):
        par = ssp_data_types.StationParameters(station_id=str(i))
        par.Ml = ssp_data_types.SpectralParameter("Ml", value=float(v))
        output.station_parameters[str(i)] = par
    summary = ssp_summary_statistics._param_summary_statistics(cfg, output, "Ml", "local magnitude", "{:.2f}")
    return summary.mean.value, summary.mean.nobs


def station_parameters(plain):
    """SourceSpec's station parameters from their items as plain dicts."""
    par = ssp_data_types.StationParameters(plain["station_id"])
    for name, value in plain.items():
        if isinstance(value, dict):
            spectral = ssp_data_types.SpectralParameter(value["param_id"])
            spectral.update(value)
            value = spectral
        par[name] = value
    return par


def own_averages(kept, cfg):
    """SourceSpec's `compute_summary_statistics` of its own station parameters (`fits`'s `keep`), per
    event: the event values SourceSpec gives for its fits of seis's spectra (no energies)."""
    rows = []
    for event, pars in kept.items():
        if not pars:
            continue
        output = ssp_data_types.SourceSpecOutput()
        for par in pars:
            for name in ("Er", "sigma_a"):  # the energy stage's, not run here
                if par[name] is None:
                    par[name] = ssp_data_types.SpectralParameter(name, value=np.nan)
            output.station_parameters[par.station_id] = par
        ssp_summary_statistics.compute_summary_statistics(cfg, output)
        # distinct stations, as seis counts them (PORTING.md, difference 21); SourceSpec counts fits
        row = dict(event_id=event, n_stations=len({par.station_id.rsplit(".", 2)[0] for par in pars}),
                   n_fits=len(pars))
        for name in ("Mw", "Mo", "fc", "t_star", "radius", "ssd", "Qo"):
            column, _, scale = PARAMETERS[name]
            summary = output.summary_spectral_parameters[name]
            row[column] = summary.weighted_mean.value * scale
            row[column + "_count"] = summary.weighted_mean.nobs
        rows.append(row)
    return pd.DataFrame(rows)

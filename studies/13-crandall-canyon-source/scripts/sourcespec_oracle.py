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
  and weights, and SourceSpec's radius, stress drop and quality factor of seis's fitted values;
- `energies`: SourceSpec's `radiated_energy_and_apparent_stress` with seis's fitted t* and corner;
- `averages`: SourceSpec's `compute_summary_statistics` of seis's station values.

SciPy 1.14 removed `scipy.integrate.cumtrapz`, which `ssp_build_spectra` imports; it is supplied
under that name for the import only, as seis's tests do (the functions used never call it).
"""

from __future__ import annotations

from contextlib import nullcontext
import logging
import math
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import scipy.integrate
from obspy import Trace
from scipy.interpolate import interp1d

with mock.patch.object(scipy.integrate, "cumtrapz", scipy.integrate.cumulative_trapezoid, create=True):
    import sourcespec
    from sourcespec import (ssp_build_spectra, ssp_data_types, ssp_inversion, ssp_local_magnitude,
                            ssp_radiated_energy, ssp_setup, ssp_summary_statistics, ssp_util)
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


def smooth_on(freq, data, width, grid):
    """SourceSpec's `_smooth_spectrum` (ssp_build_spectra.py) as written, with the log grid of its
    last step given: seis samples every spectrum on one grid from `frequency_min` (PORTING.md,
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


def window_spectrum(x, rate, first, n, fmin, fmax, taper, nint=1, every_sample=False):
    """SourceSpec's spectrum of `n` samples of `x` from `first` (seis's window), before smoothing:
    its cosine taper, `Spectrum` (FFT), `slice` and frequency integration, as seis's test does.
    With `every_sample`, the experiment of difference 1: its FFT as seis's (`_every_sample_fft`)."""
    sig = np.array(x[first:first + n], dtype=np.float64)
    assert first >= 0 and len(sig) == n, "a window outside its trace"
    ssp_util.cosine_taper(sig, width=taper)
    with mock.patch.object(spectrum_module, "signal_fft", _every_sample_fft) if every_sample else nullcontext():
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


def arrays(spec):
    """The arrays of seis's patch of spectra by name: its samples (`signal`) and its coordinates."""
    names = ("frequency", "noise", "weight", "event_id", "network", "station", "location", "channel", "combined",
             "snr", "n_samples", "pick_time", "signal_start", "signal_end", "noise_start", "noise_end")
    return SimpleNamespace(signal=spec.data, **{name: np.asarray(spec.get_array(name)) for name in names})


def spectra(spec, stream, *, frequency_min, frequency_max, taper, smooth_width, nint=1, every_sample=False):
    """SourceSpec's spectra and weights of every window of seis's `spec` patch, cut from the
    traces of `stream` (the stream seis's `spectra` was given). Returns per-spectrum and per-group
    tables: SourceSpec's values on seis's grid beside seis's, and the SourceSpec `Spectrum` objects
    of each group (linear frequencies, for the energy)."""
    spec = arrays(spec)
    grid = spec.frequency
    rows, groups, objects, checks = [], [], {}, []
    combined = spec.combined
    for k in np.flatnonzero(~combined):
        sel = {c: str(getattr(spec, c)[k]) for c in ("network", "station", "location", "channel")}
        tr = _trace(stream, sel, spec.pick_time[k])
        start = np.datetime64(tr.stats.starttime.ns, "ns")
        rate = tr.stats.sampling_rate
        n = int(spec.n_samples[k])
        first = sample(_seconds(spec.signal_start[k], start), rate)
        noise_first = sample(_seconds(spec.noise_start[k], start), rate)
        for a, b in (("signal_start", "signal_end"), ("noise_start", "noise_end")):  # seis's n samples
            assert round(((getattr(spec, b)[k] - getattr(spec, a)[k]) / NS) * 1e-9 * rate) + 1 == n
        x = np.asarray(tr.data, dtype=np.float64)
        out = {}
        for name, at in (("signal", first), ("noise", noise_first)):
            s = window_spectrum(x, rate, at, n, frequency_min, frequency_max, taper, nint, every_sample)
            checks.append(check_smoothing(s, smooth_width))
            linear, on_grid = smooth_on(s.freq, s.data, smooth_width, grid)
            df = s.freq[1] - s.freq[0]
            on_grid[(grid < s.freq[0] - df) | (grid > s.freq[-1] + df)] = np.nan  # seis's band edge
            out[name] = (s, linear, on_grid)
        key = (str(spec.event_id[k]), sel["network"], sel["station"], sel["location"], sel["channel"][:2])
        objects.setdefault(key, []).append(out)
        for name in ("signal", "noise"):
            ours, theirs = getattr(spec, name)[k], out[name][2]
            rows.append(dict(event_id=key[0], **sel, kind=name, n_samples=n,
                             **_compare(ours, theirs)))
    # The combined spectra ("H") and their weights.
    for k in np.flatnonzero(combined):
        key = (str(spec.event_id[k]), str(spec.network[k]), str(spec.station[k]),
               str(spec.location[k]), str(spec.channel[k])[:2])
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
                           channel=str(spec.channel[k]), snr=float(spec.snr[k]), oracle_snr=snr,
                           snr_relative=abs(float(spec.snr[k]) - snr) / snr,
                           **_compare(spec.signal[k], h["signal"].data_logspaced, "signal_"),
                           **_compare(spec.noise[k], h["noise"].data_logspaced, "noise_"),
                           **_compare(spec.weight[k], w, "weight_", absolute=1e-12)))
        objects[key + ("H",)] = (h["signal"], h["noise"])
    return pd.DataFrame(rows), pd.DataFrame(groups), objects, max(checks)


def _trace(stream, sel, pick):
    t = int(np.datetime64(pick, "ns").astype(np.int64))
    hits = [tr for tr in stream.select(**sel) if tr.stats.starttime.ns <= t <= tr.stats.endtime.ns]
    assert len(hits) == 1, (sel, len(hits))
    return hits[0]


def _compare(ours, theirs, prefix="", absolute=0.0):
    ours, theirs = np.asarray(ours, float), np.asarray(theirs, float)
    both = np.isfinite(ours) & np.isfinite(theirs)
    diff = np.abs(ours[both] - theirs[both])
    rel = diff / np.maximum(np.abs(theirs[both]), absolute / 1e-9 if absolute else 0)
    return {prefix + "frequencies": int(both.sum()),
            prefix + "same_nan": bool((np.isfinite(ours) == np.isfinite(theirs)).all()),
            prefix + "identical": int((diff == 0).sum()),
            prefix + "relative": float(rel.max()) if both.any() else np.nan}


def fits(spec, table, cfg, *, events, stations, phase):
    """SourceSpec's `_spec_inversion` on seis's combined spectra and weights (its fit stage's input),
    with the moment coefficient and spreading SourceSpec computes from the same medium and
    distance; and SourceSpec's derived parameters of seis's own fitted values.

    `oracle_at_mw_limit` says whether SourceSpec's Mw ended at one of its limits, 10 % beyond the
    values of the low frequencies, which seis does not have (PORTING.md, difference 8)."""
    spec = arrays(spec)
    grid = spec.frequency
    k_coeff = cfg.kp if phase == "P" else cfg.ks
    rows = []
    for r in table.itertuples():
        k = int(np.flatnonzero(spec.combined & (spec.event_id == r.event_id)
                               & (spec.network == r.network) & (spec.station == r.station)
                               & (spec.location == r.location) & (spec.channel == r.channel))[0])
        valid = np.isfinite(spec.signal[k]) & np.isfinite(spec.weight[k])
        stats = AttributeDict(network=r.network, station=r.station, location=r.location, channel=r.channel,
                              instrtype="vel", hypo_dist=r.distance / 1e3, epi_dist=np.nan,
                              coords=AttributeDict(zip(("latitude", "longitude", "elevation"),
                                                       stations[r.network, r.station])),
                              travel_times={phase: r.travel_time}, radiation_pattern=cfg[f"rp{phase.lower()}"])
        coeff = _moment_coefficient(cfg, phase)
        geom = ssp_util.geom_spread_r_power_n(r.distance / 1e3, cfg.geom_spread_n_exponent)
        sp = Spectrum()
        sp.stats.update(stats)
        sp.stats.event = AttributeDict(
            hypocenter=AttributeDict(latitude=AttributeDict(value_in_deg=events[r.event_id][0]),
                                     longitude=AttributeDict(value_in_deg=events[r.event_id][1])),
            magnitude=AttributeDict(value=None))
        sp.freq_logspaced = grid[valid]
        sp.data_logspaced = spec.signal[k][valid] * geom * coeff
        sp.data_mag_logspaced = ssp_util.moment_to_mag(sp.data_logspaced)
        weight = Spectrum()
        weight.freq_logspaced = grid[valid]
        weight.data_logspaced = spec.weight[k][valid]
        row = dict(event_id=r.event_id, network=r.network, station=r.station, channel=r.channel,
                   status=r.status, mw=r.mw, fc=r.fc, t_star=r.t_star, frequencies=int(valid.sum()))
        objective = ssp_inversion.objective_func(sp.freq_logspaced, sp.data_mag_logspaced,
                                                 weight.data_logspaced)
        finite = np.isfinite([r.mw, r.fc, r.t_star]).all()  # a fit at a bound keeps its values
        row["misfit_seis"] = float(objective([r.mw, r.fc, r.t_star])) if finite else np.nan
        try:
            with mock.patch.object(ssp_inversion, "_curve_fit", wraps=ssp_inversion._curve_fit) as curve_fit:
                par = ssp_inversion._spec_inversion(cfg, sp, weight)
        except (RuntimeError, ValueError) as e:
            row.update(oracle_status=" ".join(str(e).split(": ")[1:]))
        else:
            row.update(oracle_status="fitted", oracle_mw=par.Mw.value, oracle_fc=par.fc.value,
                       oracle_t_star=par.t_star.value, oracle_mw_error=par.Mw.uncertainty,
                       misfit_oracle=float(objective([par.Mw.value, par.fc.value, par.t_star.value])))
            limits = curve_fit.call_args.args[5]
            row["oracle_at_mw_limit"] = bool(np.isclose(par.Mw.value, [limits.Mw_min, limits.Mw_max],
                                                        rtol=1e-6, atol=0).any())
        if r.status == 0:
            # SourceSpec's derived parameters of seis's fitted values (the same input as seis's).
            beta = cfg.event.hypocenter.vs * 1e3
            m0 = ssp_util.mag_to_moment(r.mw)
            radius = ssp_util.source_radius(r.fc, beta, k_coeff)
            row.update(m0=r.m0, oracle_m0=m0, radius=r.radius, oracle_radius=radius,
                       stress_drop=r.stress_drop, oracle_stress_drop=ssp_util.static_stress_drop(m0, radius) * 1e6,
                       quality_factor=r.quality_factor,
                       oracle_quality_factor=ssp_util.quality_factor(r.travel_time, r.t_star))
        rows.append(row)
    return pd.DataFrame(rows)


def _moment_coefficient(cfg, phase):
    """SourceSpec's `_displacement_to_moment` for a uniform medium: 4π ρ v³ / (F R)."""
    v = cfg.event.hypocenter[f"v{phase.lower()}"] * 1e3
    rho = cfg.event.hypocenter.rho
    return 4 * math.pi * v**(5 / 2) * v**(1 / 2) * rho / (cfg.free_surface_amplification
                                                          * cfg[f"rp{phase.lower()}"])


def energies(table, objects, cfg, *, phase):
    """SourceSpec's `radiated_energy_and_apparent_stress` of SourceSpec's combined spectra of seis's
    windows (in moment units, its linear frequencies), with seis's fitted t* and corner: the
    sum over linear frequencies (seis integrates on its log grid: PORTING.md, difference 11).
    Also the same integrand integrated by the trapezoid on seis's grid of seis's combined
    spectrum, as seis's test does, which isolates that difference."""
    rows = []
    v = cfg.event.hypocenter[f"v{phase.lower()}"]
    rho = cfg.event.hypocenter.rho
    for r in table[table.status == 0].itertuples():
        key = (r.event_id, r.network, r.station, r.location, r.channel[:2], "H")
        signal, noise = (s.copy() for s in objects[key])
        coeff = _moment_coefficient(cfg, phase)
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
        par.Mo.lower_uncertainty, par.Mo.upper_uncertainty = r.m0_lower_uncertainty, r.m0_upper_uncertainty
        output.station_parameters[signal.id] = par
        ssp_radiated_energy.radiated_energy_and_apparent_stress(cfg, st, nst, output)
        energy = par.Er.value if par.Er is not None else np.nan
        noise_ratio = (ssp_radiated_energy._spectral_integral(noise, r.t_star)
                       / ssp_radiated_energy._spectral_integral(signal, r.t_star))
        rows.append(dict(event_id=r.event_id, network=r.network, station=r.station, channel=r.channel,
                         energy=r.energy, energy_status=r.energy_status, oracle_energy=energy,
                         oracle_noise_ratio=noise_ratio))
    return pd.DataFrame(rows)


def trapezoid_energy(spec, table, cfg, *, phase):
    """SourceSpec's energy formula (coefficient, P/S ratio, noise subtraction, finite-bandwidth
    correction) with its integrand integrated by the trapezoid on seis's grid of seis's combined
    spectra, as `test_energy_matches_sourcespec` in seis does: what seis computes by design.
    Returns the energies and the ratios of the noise integral to the signal integral, up to the last
    frequency with a weight, where seis's integral ends, and the energies of the whole band, where
    SourceSpec's does: the two parts of PORTING.md's difference 11."""
    er = ssp_radiated_energy
    spec = arrays(spec)
    grid = spec.frequency
    out = []
    for r in table[table.status == 0].itertuples():
        k = int(np.flatnonzero(spec.combined & (spec.event_id == r.event_id)
                               & (spec.station == r.station) & (spec.network == r.network)
                               & (spec.channel == r.channel))[0])
        u, un = spec.signal[k], spec.noise[k]
        whole = np.isfinite(u) & np.isfinite(un)
        ends = whole.copy()
        ends[np.flatnonzero(spec.weight[k] > 0.2).max() + 1:] = False  # seis's integral ends here

        def integral(x, band):
            f = grid[band]
            data = 2 * np.pi * f * (r.distance * x[band]) * np.exp(np.pi * r.t_star * f)
            return np.trapezoid(data**2, f)

        v = cfg.event.hypocenter[f"v{phase.lower()}"] * 1e3
        rp = cfg[f"rp{phase.lower()}"]
        coeff = er._radiated_energy_coefficient(cfg.event.hypocenter.rho, v, cfg.free_surface_amplification, rp, rp)
        coeff *= (1 + 15.6) if phase == "P" else (1 + 1 / 15.6)
        energy, energy_whole = (coeff * (integral(u, band) - integral(un, band))
                                / er._finite_bandwidth_correction(None, r.fc, grid[band][-1])
                                for band in (ends, whole))
        out.append((energy if energy > 0 else np.nan, integral(un, ends) / integral(u, ends),
                    energy_whole if energy_whole > 0 else np.nan))
    return pd.DataFrame(out, columns=["trapezoid_energy", "trapezoid_noise_ratio", "trapezoid_energy_whole_band"])


PARAMETERS = {  # SourceSpec's name: (seis's column, logarithmic average, seis's value per SourceSpec's)
    "Mw": ("mw", False, 1.0), "Mo": ("m0", True, 1.0), "fc": ("fc", True, 1.0), "t_star": ("t_star", False, 1.0),
    "radius": ("radius", True, 1.0), "ssd": ("stress_drop", True, 1e6), "Qo": ("quality_factor", False, 1.0),
    "Er": ("energy", True, 1.0), "sigma_a": ("apparent_stress", True, 1e6)}


def averages(table, cfg):
    """SourceSpec's `compute_summary_statistics` (outliers beyond `nIQR`, weighted means) of seis's
    station values and their uncertainties, per event: seis's averaging stage, on seis's input."""
    rows = []
    for event, group in table[table.status == 0].groupby("event_id", sort=False):
        output = ssp_data_types.SourceSpecOutput()
        for r in group.itertuples():
            par = ssp_data_types.StationParameters(station_id=f"{r.network}.{r.station}.{r.location}.{r.channel}")
            for name, (column, _, scale) in PARAMETERS.items():
                value = getattr(r, column) / scale
                lower = getattr(r, column + "_lower_uncertainty", np.nan) / scale  # seis's energy has none
                upper = getattr(r, column + "_upper_uncertainty", np.nan) / scale
                if column in ("energy", "apparent_stress") and r.energy_status != 0:
                    value = lower = upper = np.nan
                if np.isinf(upper):  # seis averages no Q whose t* interval reaches 0
                    value = lower = upper = np.nan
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

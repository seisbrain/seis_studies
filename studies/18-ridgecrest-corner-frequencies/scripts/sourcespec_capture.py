# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Run SourceSpec 1.8's `source_spec` command and keep what it computes on the way.

    python -I sourcespec_capture.py <capture.npz> <source_spec arguments...>

Runs SourceSpec's own `main()` unchanged, in SourceSpec's own environment, with the arguments
given, and records the traces and windows (P, S and noise) that its `process_traces` returns, the combined ("H") signal
and noise spectra and the weights that its `build_spectra` returns, the station fits of its
`spectral_inversion` and the limits of Mw they were given, which the command does not write. Nothing
in the run is changed: the functions are called as they are and their results passed on.
"""

import sys

import numpy as np
from sourcespec import source_spec, ssp_build_spectra, ssp_inversion, ssp_process_traces

out, sys.argv = sys.argv[1], ["source_spec", *sys.argv[2:]]
kept = {}
process, build = ssp_process_traces.process_traces, ssp_build_spectra.build_spectra
invert, curve_fit = ssp_inversion.spectral_inversion, ssp_inversion._curve_fit


def process_traces(config, st):
    out = process(config, st)
    for tr in out:
        key = f"trace|{tr.id}"
        kept[key + "|data"] = tr.data
        kept[key + "|rate"] = np.array([tr.stats.sampling_rate])
        kept[key + "|start"] = np.array([tr.stats.starttime.ns])
        for window in ("P1", "P2", "S1", "S2", "N1", "N2"):
            kept[f"{key}|{window}"] = np.array([tr.stats.arrivals[window][1].ns])
        kept[key + "|ignore"] = np.array([str(tr.stats.get("ignore_reason", "")) if tr.stats.get("ignore") else ""])
    return out


def build_spectra(config, st):
    spec_st, specnoise_st, weight_st = build(config, st)
    for name, stream in (("signal", spec_st), ("noise", specnoise_st), ("weight", weight_st)):
        for s in stream:
            if s.id[-1] != "H":
                if name == "signal":
                    kept[f"component|{s.id}|ignore"] = np.array(
                        [str(s.stats.get("ignore_reason", "")) if s.stats.get("ignore") else ""])
                continue
            key = f"{name}|{s.id}"
            kept[key + "|freq"] = s.freq
            kept[key + "|data"] = s.data
            kept[key + "|freq_logspaced"] = s.freq_logspaced
            kept[key + "|data_logspaced"] = s.data_logspaced
            if name == "signal":
                kept[key + "|coeff"] = np.array([s.stats.coeff])
                kept[key + "|hypo_dist"] = np.array([s.stats.hypo_dist])
    return spec_st, specnoise_st, weight_st


def spectral_inversion(config, spec_st, weight_st):
    output = invert(config, spec_st, weight_st)
    for seed, par in output.station_parameters.items():
        kept[f"fit|{seed}"] = np.array([par.Mw.value, par.fc.value, par.t_star.value])
    return output


def fit_with_limits(config, spec, weight, yerr, initial_values, bounds):
    kept[f"mw_limits|{spec.id}"] = np.array([bounds.Mw_min, bounds.Mw_max])
    return curve_fit(config, spec, weight, yerr, initial_values, bounds)


ssp_process_traces.process_traces = process_traces
ssp_build_spectra.build_spectra = build_spectra
ssp_inversion.spectral_inversion = spectral_inversion
ssp_inversion._curve_fit = fit_with_limits
try:
    source_spec.main()
except SystemExit as e:
    if e.code:
        raise
np.savez(out, **kept)

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles on the first draw, with noise and sites.

- ML end to end by ObsPy and numpy (reference.py): Wood-Anderson records, peaks, Hutton and
  Boore's curve, channels below the least ratio left out, stations averaged without outliers.
- SourceSpec 1.8 stage by stage (sourcespec_oracle.py): its spectra of the same windows, its fits
  of seis's spectra, and its averages of seis's fits.

Stops if seis's fits here are not those of the study. Writes results/oracle_ml.csv,
oracle_spectra.csv, oracle_fits.csv, oracle_averages.csv and oracle_summary.csv (what was compared,
the tolerance and how much is within it).
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import recording  # noqa: E402
import reference  # noqa: E402
import sourcespec_oracle as sso  # noqa: E402
from seis import source  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
warnings.simplefilter("ignore")
events = recording.EVENTS
records = recording.recorded(recording.ground(), *recording.draw(1))

# --- ML --------------------------------------------------------------------------------------------
channels = reference.channel_ml(records)
rows = []
for min_snr in (2.0, 0.0):
    for event, g in channels[channels.snr >= min_snr].groupby("event"):
        x = g.groupby("station").ml.mean()
        low, high = x.quantile([0.25, 0.75])
        inside = x[x.between(low - 1.5 * (high - low), high + 1.5 * (high - low))]
        rows.append((min_snr, event, inside.mean(), len(x)))
theirs = pd.DataFrame(rows, columns=["min_snr", "event", "oracle_ml", "oracle_kept"])
ours = pd.read_parquet(RESULTS / "ml.parquet").query("cause == 'both' and draw == 1")
ml = ours[["min_snr", "event", "ml", "kept"]].merge(theirs, on=["min_snr", "event"], how="left")
ml.to_csv(RESULTS / "oracle_ml.csv", index=False)
print("ML: largest difference", (ml.ml - ml.oracle_ml).abs().max(), "same stations:", (ml.kept == ml.oracle_kept.fillna(0)).all())

# --- Spectra, fits and averages ----------------------------------------------------------------------
table = case.station_table()
places = {("XX", s.station): (s.latitude, s.longitude, s.elevation) for s in table.itertuples()}
vs = case.LAYERS["vs"]
spectra, fits, averages, ours_fits = [], [], [], []
for depth, group in events.groupby("depth"):
    given, stream = recording.catalog(group), recording.stream(records, group)
    spec = source.spectra(given, stream, freqmax=case.FREQMAX)
    fitted = source.fit_spectra(given, table, case.velocity_model(), spec)
    ours_fits.append(fitted)
    layer = case.layer_at(depth)
    cfg = sso.config(wave_type="S", weighting="noise", inv_algorithm="TNC", fc_min_max=None, t_star_min_max=[0.001, 0.25],
                     Mw_0_variability=10.0,  # its bound of 10 % on Mw opened, as seis has none
                     free_surface_amplification=2.0, rpp=0.52, rps=0.62, geom_spread_model="r_power_n", geom_spread_n_exponent=1.0,
                     event=sso.AttributeDict(station_vs=vs[0] / 1e3, hypocenter=sso.AttributeDict(
                         vp=case.LAYERS["vp"][layer] / 1e3, vs=vs[layer] / 1e3, rho=2500.0)))
    _, combined, _, _ = sso.spectra(spec, stream, freqmin=source.DEFAULTS["freqmin"], freqmax=case.FREQMAX, taper=0.05, smooth_width=0.2)
    spectra.append(combined)
    fits.append(sso.fits(spec, fitted, cfg, events={"smi:local/" + e: case.MIDDLE for e in group.event}, stations=places, phase="S"))
    averages.append(sso.averages(fitted, cfg).merge(source.source_parameters(fitted), on="event_id"))
spectra, fits, averages, ours_fits = (pd.concat(x, ignore_index=True) for x in (spectra, fits, averages, ours_fits))
study = pd.read_parquet(RESULTS / "stations.parquet").query("cause == 'both' and draw == 1 and way == 'default'")
for c in ("mw", "fc", "t_star", "stress_drop"):
    np.testing.assert_array_equal(ours_fits[c], study[c], err_msg="these are not the fits of the study")
fits["mw_difference"] = (fits.mw - fits.oracle_mw).abs()
fits["fc_relative"] = (fits.fc / fits.oracle_fc - 1).abs()
spectra.to_csv(RESULTS / "oracle_spectra.csv", index=False)
fits.to_csv(RESULTS / "oracle_fits.csv", index=False)
averages[["event_id"] + [c for q in ("mw", "fc", "t_star", "stress_drop") for c in (q, "oracle_" + q)]].to_csv(
    RESULTS / "oracle_averages.csv", index=False)

# --- Summary -------------------------------------------------------------------------------------------
both = fits[fits.mw.notna() & fits.oracle_mw.notna()]
apart = both[(both.mw_difference > 0.02) | (both.fc_relative > 0.05)]
rows = [("ML of an event", len(ml), "1e-9", ((ml.ml - ml.oracle_ml).abs() <= 1e-9).sum()),
        ("spectrum of a station, relative", len(spectra), "1e-9", (spectra.signal_relative <= 1e-9).sum()),
        ("fit of a station", len(both), "Mw 0.02 and fc 5 %", len(both) - len(apart)),
        ("fits further apart: seis has the smaller misfit", len(apart), "", (apart.misfit_seis < apart.misfit_oracle).sum())]
rows += [(f"average {q} of an event, relative", len(averages), "1e-9", ((averages[q] / averages["oracle_" + q] - 1).abs() <= 1e-9).sum())
         for q in ("mw", "fc", "stress_drop")]
summary = pd.DataFrame(rows, columns=["what", "compared", "tolerance", "within"])
summary.to_csv(RESULTS / "oracle_summary.csv", index=False)
print(summary.to_string())
print("fits that SourceSpec did not make:", fits.oracle_status[fits.oracle_mw.isna()].str.slice(0, 30).value_counts().to_dict(), "of", len(fits))

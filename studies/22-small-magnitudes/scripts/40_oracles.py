# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles on the first draw, with noise and sites.

- ML end to end by ObsPy and numpy (reference.py): Wood-Anderson records, peaks, Hutton and
  Boore's curve, channels below the least ratio left out, stations averaged without outliers.
- SourceSpec 1.8 stage by stage (sourcespec_oracle.py): its spectra of the same windows, its fits
  of seis's spectra, and its averages of seis's fits.

Writes results/oracle_ml.csv, oracle_spectra.csv, oracle_fits.csv and oracle_averages.csv.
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
spectra, fits, averages = [], [], []
for depth, group in events.groupby("depth"):
    given, stream = recording.catalog(group), recording.stream(records, group)
    spec = source.spectra(given, stream, freqmax=case.FREQMAX)
    fitted = source.fit_spectra(given, table, case.velocity_model(), spec)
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
spectra, fits, averages = (pd.concat(x, ignore_index=True) for x in (spectra, fits, averages))
fits["mw_difference"] = (fits.mw - fits.oracle_mw).abs()
fits["fc_relative"] = (fits.fc / fits.oracle_fc - 1).abs()
spectra.to_csv(RESULTS / "oracle_spectra.csv", index=False)
fits.to_csv(RESULTS / "oracle_fits.csv", index=False)
averages[["event_id"] + [c for q in ("mw", "fc", "t_star", "stress_drop") for c in (q, "oracle_" + q)]].to_csv(
    RESULTS / "oracle_averages.csv", index=False)
print("spectra, largest relative difference:", spectra.signal_relative.max())
print("fits that SourceSpec did not make:", fits.oracle_status[fits.oracle_mw.isna()].str.slice(0, 30).value_counts().to_dict(), "of", len(fits))
print(fits[["mw_difference", "fc_relative"]].describe(percentiles=[0.5, 0.9, 0.99]))
for q in ("mw", "fc", "stress_drop"):
    print("average", q, np.nanmax(np.abs(averages[q] / averages["oracle_" + q] - 1)))

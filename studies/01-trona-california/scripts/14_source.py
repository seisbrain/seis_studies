# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Magnitudes and source parameters (seis.source): ML from Wood-Anderson amplitudes, and
S-wave spectral Mw, corner frequency and Brune stress drop, against the SCSN ML/Mw."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))  # scripts dir (python -I)
import glob, json, time, warnings
import numpy as np, pandas as pd
import seis
import seis.source as asrc
from seis import core
from common import *

inv = inventory(); model = hk_model()
t0 = time.time()
files = sorted(glob.glob(str(ROOT / "data/waveforms/events/*.mseed")))
st = seis.Stream()
for f in files:
    try:
        st += seis.read(f)
    except Exception as e:
        print("skip", f, type(e).__name__)
st = st.split()
print(f"read {len(st)} traces in {time.time()-t0:.1f} s")
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    vel = st.detrend("linear").taper(0.05, max_length=1.0).remove_response(inv, output="VEL", pre_filt=(0.2, 0.4, 40.0, 45.0), water_level=60)
for x in w: print(type(x.message).__name__, str(x.message)[:300])
print(f"response removed in {time.time()-t0:.1f} s")
ev = set(pd.read_csv(ROOT / "data/waveform_requests/events.csv").event_id)
grow_name = sys.argv[1] if len(sys.argv) > 1 else "tables_hypo"
cat = load_tables(grow_name)
sub = core.EventTables(**{n: getattr(cat, n)[getattr(cat, n).event_id.isin(ev)] if "event_id" in getattr(cat, n) else getattr(cat, n) for n in NAMES})
# ML
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    wa = asrc.wood_anderson(vel)
    mlcat = asrc.local_magnitudes(sub, inv, wa)
for x in w: print(type(x.message).__name__, str(x.message)[:300])
print(f"ML in {time.time()-t0:.1f} s")
mags = mlcat.magnitudes
ours = mags[mags.method_id.str.endswith("/ML", na=False) | (mags.magnitude_type == "ML")]
print(mags.magnitude_type.value_counts())
# Spectra and fits
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    spec = asrc.spectra(sub, vel)
    fits = asrc.fit_spectra(sub, inv, model, spec)
    params = asrc.source_parameters(fits)
for x in w: print(type(x.message).__name__, str(x.message)[:300])
print(f"spectra+fits in {time.time()-t0:.1f} s; {len(fits)} fits, status {fits.status.value_counts().to_dict()}")
fits.to_pickle(OUT / "source_fits.pkl"); params.to_pickle(OUT / "source_params.pkl"); mags.to_pickle(OUT / "source_magnitudes.pkl")

# ---- comparisons with the SCSN magnitudes
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
scsn = cat.magnitudes.set_index("event_id")
scsn = scsn[scsn.magnitude_type.isin(["Ml", "ML", "Mw"])]
scsn_ml = scsn.mag[~scsn.index.duplicated()]
ml = mags[mags.method_id.astype(str).str.contains("seis", na=False) & (mags.magnitude_type == "ML")].set_index("event_id")
mlj = pd.DataFrame({"ml": ml.mag, "ml_unc": ml.mag_errors_uncertainty if "mag_errors_uncertainty" in ml else ml.get("uncertainty"), "n": ml.station_count, "scsn": scsn_ml}).dropna(subset=["ml", "scsn"])
d = mlj.ml - mlj.scsn
good = params[(params.mw_count >= 3)].set_index("event_id") if "mw_count" in params else params.set_index("event_id")
mw = pd.DataFrame({"mw": good.mw, "fc": good.fc, "sd": good.stress_drop, "n": good.mw_count if "mw_count" in good else np.nan, "scsn": scsn_ml}).dropna(subset=["mw", "scsn"])
fit = np.polyfit(mw.scsn, mw.mw, 1)
m0 = 10 ** (1.5 * mw.mw + 9.1)
res = {"ml": {"n": len(mlj), "median_diff": float(d.median()), "mad": float((d - d.median()).abs().median()),
              "mean_diff": float(d.mean()), "std": float(d.std()), "stations_median": float(mlj.n.median())},
       "mw": {"n_events": len(mw), "mw_minus_scsn_median": float((mw.mw - mw.scsn).median()),
              "slope_mw_vs_ml": float(fit[0]), "intercept": float(fit[1]),
              "stress_drop_MPa_median": float(mw.sd.median() / 1e6), "stress_drop_MPa_iqr": [float(mw.sd.quantile(0.25) / 1e6), float(mw.sd.quantile(0.75) / 1e6)],
              "fc_Hz_median": float(mw.fc.median())},
       "fits_status": fits.status.value_counts().to_dict()}
big = mw[mw.scsn >= 2.0]
res["mw"]["M>=2"] = {"n": len(big), "mw_minus_scsn_median": float((big.mw - big.scsn).median()), "stress_drop_MPa_median": float(big.sd.median() / 1e6)}
for eid in mw.index:
    if comcat_id(eid) == "ci41492064":
        res["mw"]["ci41492064 (Mw 3.59 TMTS)"] = {"mw": float(mw.mw[eid]), "fc": float(mw.fc[eid]), "stress_drop_MPa": float(mw.sd[eid] / 1e6)}
print(json.dumps(res, indent=1)); json.dump(res, open(OUT / "source_summary.json", "w"), indent=1)
fig, ax = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
ax[0].scatter(mlj.scsn, mlj.ml, s=4, alpha=0.5); ax[0].plot([0, 4], [0, 4], "k--", lw=0.8)
ax[0].set(xlabel="SCSN ML", ylabel="seis ML (Hutton & Boore 1987)", title=f"ML: median diff {d.median():+.2f}, n={len(mlj)}")
ax[1].scatter(mw.scsn, mw.mw, s=4, alpha=0.5); x = np.linspace(0.8, 3.8, 10); ax[1].plot(x, x, "k--", lw=0.8); ax[1].plot(x, np.polyval(fit, x), "C3", lw=1)
ax[1].set(xlabel="SCSN ML (Mw for 2 events)", ylabel="seis spectral Mw (S, Brune)", title=f"Mw = {fit[0]:.2f} ML + {fit[1]:.2f}")
sc = ax[2].scatter(m0, mw.fc, s=4, c=np.log10(mw.sd), cmap="viridis")
for s_mpa in (0.1, 1, 10, 100):
    M = np.logspace(10, 15, 10); r = (7 * M / (16 * s_mpa * 1e6)) ** (1 / 3); ax[2].loglog(M, 0.3724 * 3640 / r, "k:", lw=0.7)
    ax[2].annotate(f"{s_mpa} MPa", (M[-1], 0.3724 * 3640 / r[-1]), fontsize=7)
ax[2].set(xscale="log", yscale="log", xlabel="M0 (N·m)", ylabel="fc (Hz)", title="Corner frequency vs moment (Brune, k=0.3724, β=3640 m/s)")
fig.colorbar(sc, ax=ax[2], label="log10 stress drop (Pa)")
fig.savefig(FIG / "magnitudes_source.png", dpi=150)

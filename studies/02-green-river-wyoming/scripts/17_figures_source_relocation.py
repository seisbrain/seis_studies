# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Figures: magnitudes and source parameters; relative relocation and the SVWY waveform family."""

import pickle
import sys
import warnings

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))  # scripts dir (python -I)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seis.source as asrc
import seis.waveform as wf
from common import FIG, MINES, OUT, km_xy, load_tables, p_picks_with_phase, permit_polygons, read_event_stream

warnings.simplefilter("ignore")
tables, cid = load_tables()
src = pickle.load(open(OUT / "source.pkl", "rb"))
ml = src["ml"]
P = src["params"]
fits = src["fits"]

# ---- source figure
fig, ax = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
a = ax[0, 0]
j = ml.dropna(subset=["ml_seis", "uu_ml"])
a.errorbar(j.uu_ml, j.ml_seis, yerr=j.ml_seis_unc, fmt="o", ms=4, color="C0", lw=0.6, label=f"seis ML (Hutton & Boore), n={len(j)}")
s = P["S_brune"].join(ml[["uu_ml"]])
a.scatter(s.uu_ml, s.mw, s=14, c="C3", label=f"seis spectral Mw, S, n={s.uu_ml.notna().sum()}")
s = P["P_kaneko"].join(ml[["uu_ml"]])
a.scatter(s.uu_ml, s.mw, s=14, c="C2", marker="^", label=f"seis spectral Mw, P, n={s.uu_ml.notna().sum()}")
x = np.linspace(2.0, 4.2, 2)
a.plot(x, x, "k--", lw=0.8)
a.set(xlabel="UUSS ML (ComCat)", ylabel="seis magnitude", title="Magnitudes since 2018-08", xlim=(2.2, 4.0), ylim=(1.6, 4.0))
a.legend(fontsize=7)
a = ax[0, 1]
beta = 3400.0 / 1.74  # S velocity at the source (UUSS top layer)
for k, c, lab in (("S_brune", "C3", "S, Brune k=0.3724"), ("P_kaneko", "C2", "P, Kaneko & Shearer k=0.38")):
    p = P[k]
    a.scatter(p.m0, p.fc, s=14, c=c, label=lab)
m0 = np.logspace(11.5, 15, 10)
for ds in (0.01e6, 0.1e6, 1e6, 10e6):
    r = (7 / 16 * m0 / ds) ** (1 / 3)
    a.plot(m0, 0.3724 * beta / r, color="0.6", lw=0.7)
    a.text(m0[-1], 0.3724 * beta / r[-1], f"{ds / 1e6:g} MPa", fontsize=7, color="0.4")
a.set(xscale="log", yscale="log", xlabel="M0 (N m)", ylabel="corner frequency (Hz)", title="Corner frequencies (lines: Brune S, beta 1954 m/s)")
a.legend(fontsize=7)
a = ax[1, 0]
q = P["S_brune"][["fc", "t_star"]].join(P["S_tstar0.02"][["fc"]], rsuffix="_fixed")
sc = a.scatter(q.fc, q.fc_fixed, c=q.t_star, s=16, cmap="viridis")
a.plot([0.3, 20], [0.3, 20], "k--", lw=0.8)
a.set(xscale="log", yscale="log", xlabel="fc, t* free (Hz)", ylabel="fc, t* fixed at 0.02 s (Hz)", title="fc - t* trade-off (S, per event)")
plt.colorbar(sc, ax=a, label="free t* (s)")
a = ax[1, 1]
S = src["spectra_S"]
f = fits["S_brune"]
ok = f[(f.status == 0) & (f.station == "SVWY")].sort_values("snr", ascending=False)
if len(ok):
    r = ok.iloc[0]
    k = np.where((S.event_id.values == r.event_id) & (S.station.values == "SVWY") & S.combined.values)[0][0]
    fr = S.frequency.values
    a.loglog(fr, S.signal.values[k], "k", label="signal (S, SVWY, combined)")
    a.loglog(fr, S.noise.values[k], color="0.6", label="noise")
    # model in magnitude units -> scale to the data plateau at the lowest frequencies for display
    mod = asrc.source_spectrum(fr, r.mw, r.fc, r.t_star)
    m0f = 10 ** (1.5 * (mod + 6.07))
    good = np.isfinite(S.signal.values[k])
    scale = np.nanmedian(S.signal.values[k][good][:5]) / np.nanmedian(m0f[good][:5])
    a.loglog(fr, m0f * scale, "C3", label=f"Brune fit: Mw {r.mw:.2f}, fc {r.fc:.1f} Hz, t* {r.t_star:.3f} s")
    a.axvline(r.fc, color="C3", ls=":")
    a.set(xlabel="frequency (Hz)", ylabel="displacement amplitude (m s)", title=f"{cid[r.event_id]} at SVWY ({r.distance / 1000:.0f} km)")
    a.legend(fontsize=7)
fig.savefig(FIG / "source_parameters.png", dpi=150)

# ---- relocation figure
rel = pickle.load(open(OUT / "relocation.pkl", "rb"))
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
H = hyp["results"]["fixed_terms"]
fig = plt.figure(figsize=(14, 9), layout="constrained")
gs = fig.add_gridspec(2, 3)
box = dict(lat=(41.535, 41.585), lon=(-109.91, -109.84))
for i, (name, lab) in enumerate((("start", "seis Hypoinverse (station terms, depth fixed 480 m)"), ("hypodd", "seis HypoDD (cc + catalog)"), ("growclust", "seis GrowClust (cc + catalog)"))):
    a = fig.add_subplot(gs[0, i])
    oo = H if name == "start" else rel["results"][name]
    oo = oo[oo.index.isin(rel["ids"])] if name == "start" else oo
    for permit, pname, comp, rings in permit_polygons():
        for rr in rings:
            a.plot(rr[:, 0], rr[:, 1], color="0.6", lw=0.8)
    scm = a.scatter(oo.longitude, oo.latitude, s=12, c=(oo.depth + 1990) / 1000, cmap="viridis_r", vmin=-0.5, vmax=1.5)
    a.locator_params(axis="x", nbins=4)
    if i == 2:
        plt.colorbar(scm, ax=a, label="depth below the surface (km)", shrink=0.8)
    a.set(xlim=box["lon"], ylim=box["lat"], title=lab, xlabel="longitude")
    a.set_aspect(1 / np.cos(np.radians(41.56)))
    a.title.set_fontsize(9)
a = fig.add_subplot(gs[1, 0])
for name, c in (("hypodd", "C0"), ("growclust", "C1")):
    oo = rel["results"][name]
    oo = oo[oo.latitude.between(*box["lat"]) & oo.longitude.between(*box["lon"])]
    x, y = km_xy(oo.latitude, oo.longitude)
    a.scatter(x, (oo.depth + 1990) / 1000, s=12, c=c, label=f"{name} ({len(oo)})")
a.axhline(0.48, color="k", ls="--", lw=0.8)
a.axhline(0, color="g", lw=0.8)
a.invert_yaxis()
a.set(xlabel="east (km from 41.60 N, 109.80 W)", ylabel="depth below the surface (km)", title="Little America cluster: E-W section")
a.legend(fontsize=7)
# SVWY family
fam = rel["family"]
win = rel["windows"]
big = pd.Series(fam.cluster.values).value_counts().index[0]
a = fig.add_subplot(gs[1, 1:])
members = [i for i in range(len(win)) if fam.cluster.values[i] == big]
for n, i in enumerate(members):
    w_ = win[i]
    d = w_.data / np.abs(w_.data).max()
    ref = pd.Timestamp(fam.reference_time.values[i])
    t = (pd.Timestamp(w_.stats.starttime.datetime) - ref).total_seconds() + np.arange(len(d)) / w_.stats.sampling_rate
    a.plot(t, d * 0.6 + n, "k", lw=0.5)
a.set(xlabel="time from the aligned P (s)", ylabel="event (in time order)", title=f"SVWY HHZ, 2-15 Hz: largest waveform family ({len(members)} of {len(win)} events, average linkage, cc >= 0.7)")
fig.savefig(FIG / "relocation.png", dpi=150)
print("ok", len(members), len(win))

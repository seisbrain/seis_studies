# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Figures: magnitudes and source parameters; relative relocation and the SVWY waveform family."""

import pickle
import sys
import warnings

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)

import numpy as np
import pandas as pd
from seis import source
from common import plot_data, OUT, km_xy, load_tables, permit_polygons

warnings.simplefilter("ignore")
tables, cid = load_tables()
src = pickle.load(open(OUT / "source.pkl", "rb"))
ml = src["ml"]
P = src["params"]
fits = src["fits"]

# ---- source figure

j = ml.dropna(subset=["ml_seis", "uu_ml"])
q = P["S_brune"][["fc", "t_star"]].join(P["S_tstar0.02"][["fc"]], rsuffix="_fixed")
example = {}
S = src["spectra_S"]
f = fits["S_brune"]
ok = f[(f.status == 0) & (f.station == "SVWY")].sort_values("snr", ascending=False)
if len(ok):
    r = ok.iloc[0]
    k = np.where(
        (S.event_id.values == r.event_id)
        & (S.station.values == "SVWY")
        & S.combined.values
    )[0][0]
    fr = S.frequency.values
    mod = source.source_spectrum(fr, r.mw, r.fc, r.t_star)
    m0f = 10 ** (1.5 * (mod + 6.07))
    good = np.isfinite(S.signal.values[k])
    scale = np.nanmedian(S.signal.values[k][good][:5]) / np.nanmedian(m0f[good][:5])

    example = dict(
        f=fr,
        signal=S.signal.values[k],
        noise=S.noise.values[k],
        model=m0f * scale,
        event=cid[r.event_id],
        distance=r.distance,
        mw=r.mw,
        fc=r.fc,
        tstar=r.t_star,
    )
plot_data(
    "source_parameters",
    ml=j[["uu_ml", "ml_seis", "ml_seis_unc"]].values,
    spectra=[
        P[k].join(ml[["uu_ml"]])[["uu_ml", "mw", "m0", "fc"]].values
        for k in ("S_brune", "P_kaneko")
    ],
    trade=q.values,
    example=example,
)
rel = pickle.load(open(OUT / "relocation.pkl", "rb"))
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
H = hyp["results"]["fixed_terms"]

box = dict(lat=(41.535, 41.585), lon=(-109.91, -109.84))
maps = {}
for name, oo in {"start": H[H.index.isin(rel["ids"])], **rel["results"]}.items():
    sub = oo[oo.latitude.between(*box["lat"]) & oo.longitude.between(*box["lon"])]
    x, _ = km_xy(sub.latitude, sub.longitude)
    maps[name] = [sub.longitude, sub.latitude, (sub.depth + 1990) / 1000, x]
traces = []
fam = rel["family"]
win = rel["windows"]
big = pd.Series(fam.cluster.values).value_counts().index[0]
members = [i for i in range(len(win)) if fam.cluster.values[i] == big]
for n, i in enumerate(members):
    w_ = win[i]
    d = w_.data / np.abs(w_.data).max()
    ref = pd.Timestamp(fam.reference_time.values[i])
    t = (pd.Timestamp(w_.stats.starttime.datetime) - ref).total_seconds() + np.arange(
        len(d)
    ) / w_.stats.sampling_rate

    traces.append([t, d * 0.6 + n])
plot_data(
    "relocation",
    maps=maps,
    box=box,
    traces=traces,
    total=len(win),
    rings=[r for _, _, _, rings in permit_polygons() for r in rings],
)

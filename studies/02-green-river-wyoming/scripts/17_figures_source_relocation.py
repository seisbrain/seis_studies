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
f = fits["S_brune"]
ok = f[(f.status == 0) & (f.station == "SVWY")].sort_values("snr", ascending=False)
if len(ok):
    r = ok.iloc[0]
    (S,) = [s for s in src["spectra_S"] if r.event_id in s.get_array("event_id").to_pylist()]
    S = S.select(combined=S.get_array("combined")).select(station="SVWY")
    signal, noise = S.data[0], S.get_array("noise")[0]
    fr = S.get_array("frequency")
    mod = source.source_spectrum(fr, r.mw, r.fc, r.t_star)
    m0f = 10 ** (1.5 * (mod + 6.07))
    good = np.isfinite(signal)
    scale = np.nanmedian(signal[good][:5]) / np.nanmedian(m0f[good][:5])

    example = dict(
        f=fr,
        signal=signal,
        noise=noise,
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
big = fam.traces.cluster.value_counts().index[0]
members = [i for i in range(len(win)) if fam.traces.cluster[i] == big]
for n, i in enumerate(members):
    w_ = win[i]
    d = w_.data[0] / np.abs(w_.data[0]).max()
    t = (w_.get_array("time") - fam.traces.reference_time[i].to_datetime64()) / np.timedelta64(1, "s")

    traces.append([t, d * 0.6 + n])
plot_data(
    "relocation",
    maps=maps,
    box=box,
    traces=traces,
    total=len(win),
    rings=[r for _, _, _, rings in permit_polygons() for r in rings],
)

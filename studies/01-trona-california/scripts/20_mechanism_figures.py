# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Focal mechanism figures: Kagan angles against SCSN, beachball map, P/T axis azimuths."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json
import numpy as np, pandas as pd
from common import OUT, geology, kagan_angle, load_tables, plot_data, xy

a = pd.read_pickle(OUT / "hash_scsn.pkl")
aj = pd.read_pickle(OUT / "hash_scsn_vs_scsn.pkl")
b = pd.read_pickle(OUT / "hash_wf.pkl")
bj = pd.read_pickle(OUT / "hash_wf_vs_scsn.pkl")
# HASH from waveform polarities vs HASH from SCSN polarities (same events)
ab = a.merge(b, on="event_id", suffixes=("_s", "_w"))
ab["kagan"] = [
    kagan_angle(
        (r.strike_1_s, r.dip_1_s, r.rake_1_s), (r.strike_1_w, r.dip_1_w, r.rake_1_w)
    )
    for r in ab.itertuples()
]
res = {
    "wf_vs_scsnpol": {
        "n": len(ab),
        "kagan_median": float(ab.kagan.median()),
        "kagan_median_AB_both": float(
            ab[
                ab.quality_s.isin(["A", "B"]) & ab.quality_w.isin(["A", "B"])
            ].kagan.median()
        )
        if len(ab)
        else None,
    }
}

plot_data(
    "mechanism_kagan",
    series=[
        [j.kagan, j.quality if "quality" in j else j.quality_w] for j in (aj, bj, ab)
    ],
)
# beachball map of A-C mechanisms (SCSN polarities, relocated hypocentres)
g = load_tables("tables_grow").origins.query("preferred").set_index("event_id")
good = a[a.quality.isin(["A", "B", "C"])].join(
    g[["latitude", "longitude", "depth"]], on="event_id"
)

x, y = xy(good.latitude, good.longitude)


def style(rake):
    r = (rake + 180) % 360 - 180
    return (
        "reverse"
        if 30 <= r <= 150
        else ("normal" if -150 <= r <= -30 else "strike-slip")
    )


sty = good.rake_1.map(style)
plot_data(
    "mechanism_map",
    points=list(zip(x, y, good.strike_1, good.dip_1, good.rake_1, sty)),
    **geology(True),
)
plot_data("mechanism_axes", azimuths=[good.p_azimuth, good.t_azimuth])
res["A-C"] = {
    "n": len(good),
    "styles": sty.value_counts().to_dict(),
    "p_az_circ_mean": float(
        np.degrees(np.angle(np.mean(np.exp(2j * np.radians(good.p_azimuth))))) / 2 % 180
    ),
    "t_az_circ_mean": float(
        np.degrees(np.angle(np.mean(np.exp(2j * np.radians(good.t_azimuth))))) / 2 % 180
    ),
    "p_plunge_median": float(good.p_plunge.median()),
    "t_plunge_median": float(good.t_plunge.median()),
}
json.dump(res, open(OUT / "mechanism_figs.json", "w"), indent=1)
print(json.dumps(res, indent=1))

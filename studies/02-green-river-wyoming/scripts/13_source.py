# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Local magnitudes (Wood-Anderson, seis.source) and spectral source parameters (S and P) since 2018-08 and for the
2000 collapse; checks against the UUSS ML/Md and the UUSS moment tensor of 2000-01-30."""

import json
import pickle
import sys
import warnings

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)
import numpy as np
import pandas as pd
from seis import source
import seis.waveform as wf
from common import (
    DETAIL_START,
    OUT,
    load_tables,
    load_wf_inventory,
    p_picks_with_phase,
    read_event_stream,
    uuss_model,
)
from seis import core
from seis.core import geo

tables, cid = load_tables()
inv = load_wf_inventory()
sta = (
    core.station_table(inv)
    .drop_duplicates(["network", "station"])
    .set_index(["network", "station"])
)
hyp = pickle.load(open(OUT / "hypo.pkl", "rb"))
cat = hyp["catalogs"]["fixed_terms"]
model = uuss_model(datum=1990.0)
pn = pd.read_pickle(OUT / "phasenet_picks.pkl")
MAXD = 150000.0
E2000 = next(e for e, c in cid.items() if c == "uu50194715")

# picks with phase hints (UUSS picks carry them in their arrivals), plus PhaseNet S picks where UUSS has none
picks = p_picks_with_phase(cat)
have_s = set(
    map(
        tuple, picks[picks.phase_hint == "S"][["event_id", "network", "station"]].values
    )
)
add = pn[(pn.phase == "S") & (pn.strength >= 0.5)]
add = add[
    [
        (e, n, s) not in have_s
        for e, n, s in add[["event_id", "network", "station"]].values
    ]
]
add = add.assign(
    resource_id=[f"smi:local/phasenet/{i}" for i in range(len(add))],
    phase_hint="S",
    channel=add.location.map(lambda _: ""),
    evaluation_mode="automatic",
)
picks = pd.concat(
    [picks, add[[c for c in add.columns if c in picks.columns]]], ignore_index=True
)
d = cat.as_dict()
d["picks"] = picks
cat_s = core.EventTables(**d)
o = cat_s.origins[cat_s.origins.preferred].set_index("event_id")
ids = [e for e in o.index if (o.loc[e, "time"] >= DETAIL_START) or e == E2000]

ml_rows, spec_s, spec_p, caught = [], [], [], []
for ev in ids:
    st = read_event_stream(cid[ev])
    if st is None:
        continue
    r0 = o.loc[ev]
    keep = []
    for tr in st:
        k = (tr.stats.network, tr.stats.station)
        if k in sta.index:
            dist, _, _ = geo.gps2dist_azimuth(
                r0.latitude, r0.longitude, sta.loc[k].latitude, sta.loc[k].longitude
            )
            if dist <= MAXD:
                keep.append(tr)
    if not keep:
        continue
    st = wf.Stream(keep).select(channel="[HBE]H?").merge(fill_value=0)
    flags = source.clipped_traces(st)
    st = wf.Stream([tr for tr, bad in zip(st, flags.clipped) if not bad])
    if not len(st):
        continue
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        st = st.detrend("demean").taper(0.05)
        vel = st.remove_response(
            inv, output="VEL", pre_filt=(0.2, 0.4, 35.0, 45.0), water_level=60
        )
        one = cat_s.select([ev])
        wa = source.wood_anderson(vel)
        out = source.local_magnitudes(one, inv, wa)
        spec_s.append(source.spectra(one, vel, phase="S"))
        spec_p.append(source.spectra(one, vel, phase="P"))
    caught += [(x.category.__name__, str(x.message)[:160]) for x in w]
    m = out.magnitudes
    m = m[m.method_id.astype(str).str.contains("seis")]
    if len(m):
        ml_rows.append(
            {
                "event_id": ev,
                "ml_seis": float(m.mag.iloc[0]),
                "ml_seis_unc": float(m.mag_errors_uncertainty.iloc[0])
                if "mag_errors_uncertainty" in m
                else np.nan,
                "n_sta": int(m.station_count.iloc[0]),
            }
        )
ml = pd.DataFrame(ml_rows).set_index("event_id")
um = tables.magnitudes
for t in ("Ml", "Md", "Mw"):
    x = um[um.magnitude_type == t].drop_duplicates("event_id").set_index("event_id").mag
    ml[f"uu_{t.lower()}"] = x.reindex(ml.index)
ml["comcat_id"] = ml.index.map(cid)
ml.to_csv(OUT / "ml_seis.csv")

import xarray as xr

S = xr.concat(spec_s, dim="spectrum") if spec_s else None
P = xr.concat(spec_p, dim="spectrum") if spec_p else None
fits = {}
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    fits["S_brune"] = source.fit_spectra(cat_s, inv, model, S)
    fits["S_madariaga"] = source.fit_spectra(cat_s, inv, model, S, radius_constant=0.21)
    fits["S_tstar0.02"] = source.fit_spectra(
        cat_s, inv, model, S, t_star_min=0.02, t_star_max=0.02
    )
    fits["P_kaneko"] = source.fit_spectra(cat_s, inv, model, P)
    fits["P_madariaga"] = source.fit_spectra(cat_s, inv, model, P, radius_constant=0.32)
caught += [(x.category.__name__, str(x.message)[:160]) for x in w]
params = {k: source.source_parameters(v).set_index("event_id") for k, v in fits.items()}
pickle.dump(
    {"ml": ml, "spectra_S": S, "spectra_P": P, "fits": fits, "params": params},
    open(OUT / "source.pkl", "wb"),
)

summ = {"events_ml": int(ml.ml_seis.notna().sum())}
j = ml.dropna(subset=["ml_seis", "uu_ml"])
summ["ml_vs_uu_ml"] = {
    "n": len(j),
    "median_diff": round(float((j.ml_seis - j.uu_ml).median()), 2),
    "std_diff": round(float((j.ml_seis - j.uu_ml).std()), 2),
}
j = ml.dropna(subset=["ml_seis", "uu_md"])
summ["ml_vs_uu_md"] = {
    "n": len(j),
    "median_diff": round(float((j.ml_seis - j.uu_md).median()), 2),
}
for k, p in params.items():
    q = p.join(ml[["ml_seis", "uu_ml"]], how="left")
    summ[k] = {
        "n": int(len(p)),
        "n_stations_median": float(p.n_stations.median()),
        "mw_median": round(float(p.mw.median()), 2),
        "mw_minus_ml_median": round(float((q.mw - q.ml_seis).median()), 2),
        "fc_median_hz": round(float(p.fc.median()), 2),
        "fc_p25_75": np.percentile(p.fc, [25, 75]).round(2).tolist(),
        "stress_drop_mpa_median": round(float(p.stress_drop.median() / 1e6), 3),
        "stress_drop_mpa_p25_75": (np.percentile(p.stress_drop, [25, 75]) / 1e6)
        .round(3)
        .tolist(),
        "radius_m_median": round(float(p.radius.median()), 0),
        "t_star_median": round(float(p.t_star.median()), 4),
    }
    if E2000 in p.index:
        summ[k]["event_2000"] = {
            c: float(p.loc[E2000, c])
            for c in ("mw", "fc", "stress_drop", "radius", "n_stations")
        }
summ["status_counts_S_brune"] = (
    fits["S_brune"].status.value_counts().to_dict()
    if "status" in fits["S_brune"]
    else None
)
summ["warnings"] = sorted({c for c, _ in caught})
summ["warning_examples"] = sorted(set(caught))[:12]
(OUT / "source_summary.json").write_text(json.dumps(summ, indent=1, default=str))
print(json.dumps(summ, indent=1, default=str))

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Hypoinverse (seis) on the UUSS picks: elevation delays, iterated station terms, free and fixed depth,
and a misfit-vs-fixed-depth scan."""

import json
import pickle
import sys
import warnings

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parent)
)  # scripts dir (python -I)
import numpy as np
import pandas as pd
import seis.locate.hypoinverse as hypo
from common import DETAIL_START, OUT, km_xy, load_inventory, load_tables, uuss_model
from seis import core

tables, cid = load_tables()
inv = load_inventory()
model = uuss_model()  # each event's stations stand at their mean elevation (its depth datum, ~1990 m), where the model is cut
MINE = 480.0  # trona level: ~450-490 m below the surface (Board et al. 2007), as depth below the datum
DATUM = 1990.0
# Elevation corrections as UUSS makes them (3.4 km/s P, 1.95 km/s S, head-wave incidence sin i = 3.4/5.9),
# relative to the datum, as station delays (seis puts every station on the datum).
stab = core.channel_table(inv)
multi = stab.groupby("station").network.nunique()
multi = set(
    multi[multi > 1].index
)  # Keep the original exclusion of the shared O20A code for comparability.
st1 = stab.drop_duplicates("station").set_index("station").elevation
cos_i = np.sqrt(1 - (3.4 / 5.9) ** 2)
ELEV = {
    (s, ph): (z - DATUM) * cos_i / v
    for s, z in st1.items()
    if s not in multi
    for ph, v in (("P", 3400.0), ("S", 1954.0))
}
# Sparse regional network: the default (full weight to 50 km, none past 150 km) keeps only the four
# local stations; UUSS uses stations to ~200 km, so weight fully to 250 km.
BASE = dict(full_weight_distance=250000.0, start_from="station")
TRIALS = (MINE, 2000.0, 5000.0)  # where the free depths start
caught = []


def run(delays, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = hypo.locate(
            tables,
            inv,
            model,
            delays=[(s, p, d) for (s, p), d in delays.items()],
            **BASE,
            **kw,
        ).catalog
    for x in w:
        caught.append((x.category.__name__, str(x.message)[:300]))
    tab = hypo.origin_table(out)
    tab = tab[tab.preferred & tab.method_id.str.contains("hypoinverse")].set_index(
        "event_id"
    )
    return out, tab


def free(delays):
    """Free depths: each event located from every trial depth, and its solution with the smallest RMS."""
    runs = [run(delays, trial_depth=z) for z in TRIALS]
    rms = pd.DataFrame({k: tab.standard_error for k, (_, tab) in enumerate(runs)})
    # an event that no start locates keeps its catalog origin, from the first run
    best = rms.reindex(tables.events.event_id).fillna(np.inf).idxmin(axis=1)
    ids = {k: best.index[best == k] for k in range(len(TRIALS))}
    catalog = core.concat_tables([out.select(ids[k]) for k, (out, _) in enumerate(runs)])
    return catalog, pd.concat([tab[tab.index.isin(ids[k])] for k, (_, tab) in enumerate(runs)])


def residuals(catalog):
    tb = core.to_tables(catalog)
    pref = tb.origins.loc[
        tb.origins.preferred & tb.origins.method_id.str.contains("hypoinverse"),
        ["resource_id", "time"],
    ]
    arr = tb.arrivals.merge(pref.rename(columns={"resource_id": "origin_id"}))
    arr = arr[arr.time >= DETAIL_START]
    picks = tb.picks[["resource_id", "network", "station"]].rename(
        columns={"resource_id": "pick_id"}
    )
    return arr.merge(picks)


def station_terms(weight_zero=True):
    """Iterated station terms on the detail-window events, depth held at the trona level; without the
    readings that Hypoinverse gives no weight if `weight_zero` is False."""
    delays = dict(ELEV)
    history = []
    for it in range(4):
        cat, tab = run(delays, trial_depth=MINE, fix_depth=True)
        r = residuals(cat)
        if not weight_zero:
            r = r[r.time_weight > 0]
        g = r.groupby(["station", "phase"]).time_residual.agg(["median", "size"])
        g = g[g["size"] >= 5]
        history.append(
            {
                "iteration": it,
                "rms_median": float(
                    tab[tab.time >= DETAIL_START].standard_error.median()
                ),
                "abs_station_median_max": float(g["median"].abs().max()),
            }
        )
        for (s, ph), row in g.iterrows():
            if s not in multi:
                delays[(s, ph)] = delays.get((s, ph), 0.0) + row["median"]
    return delays, history, r


TERMS, history, last = station_terms()
print("station-term iterations:", history)

results = {}
catalogs = {}
for name, dl in (("elev", ELEV), ("terms", TERMS)):
    catalogs[f"free_{name}"], results[f"free_{name}"] = free(dl)
    catalogs[f"fixed_{name}"], results[f"fixed_{name}"] = run(
        dl, trial_depth=MINE, fix_depth=True
    )
    print(
        f"{name}: free {len(results[f'free_{name}'])}, fixed {len(results[f'fixed_{name}'])}"
    )
scan = {}
ZS = (
    0.0,
    100.0,
    250.0,
    480.0,
    750.0,
    1000.0,
    1500.0,
    2000.0,
    3000.0,
    4000.0,
    6000.0,
    8000.0,
    12000.0,
)
for name, dl in (("elev", ELEV), ("terms", TERMS)):
    scan[name] = {
        z: run(dl, trial_depth=z, fix_depth=True)[1][
            [
                "standard_error",
                "used_phase_count",
                "latitude",
                "longitude",
                "depth",
                "depth_datum",
                "time",
            ]
        ]
        for z in ZS
    }
pickle.dump(
    {
        "results": results,
        "catalogs": catalogs,
        "scan": scan,
        "terms": TERMS,
        "elev": ELEV,
        "history": history,
        "warnings": caught,
    },
    open(OUT / "hypo.pkl", "wb"),
)

uu = tables.origins[tables.origins.preferred].set_index("event_id")
summ = {"station_term_history": history}
for name, t in results.items():
    j = t.join(
        uu[["latitude", "longitude", "depth", "time", "standard_error"]],
        rsuffix="_uu",
        how="inner",
    )
    j = j[j.time_uu >= DETAIL_START]
    x, y = km_xy(j.latitude, j.longitude)
    xu, yu = km_xy(j.latitude_uu, j.longitude_uu)
    h = np.hypot(x - xu, y - yu)
    summ[name] = {
        "n": len(j),
        "epicentre_shift_km_p5_50_95": np.percentile(h, [5, 50, 95]).round(2).tolist(),
        "east_north_shift_km_median": [
            round(float(np.median(x - xu)), 2),
            round(float(np.median(y - yu)), 2),
        ],
        "depth_m_bsl_p5_50_95": np.percentile(j.depth, [5, 50, 95]).round(0).tolist(),
        "uu_depth_m_p5_50_95": np.percentile(j.depth_uu, [5, 50, 95]).round(0).tolist(),
        "model_depth_m_p5_50_95": np.percentile(j.model_depth, [5, 50, 95])
        .round(0)
        .tolist(),
        "rms_s_median": round(float(j.standard_error.median()), 3),
        "uu_rms_s_median": round(float(j.standard_error_uu.median()), 3),
        "remarks": j.remark.value_counts().to_dict(),
        "quality": j.quality.value_counts().to_dict(),
        "erh_m_median": round(float(j.horizontal_uncertainty.median()), 0),
        "erz_m_median": round(float(j.depth_uncertainty.median()), 0),
        "frac_at_surface_lt50m": round(float((j.model_depth < 50).mean()), 3),
    }
for name in ("elev", "terms"):
    rms = pd.DataFrame({z: s.standard_error for z, s in scan[name].items()})
    tt = scan[name][MINE].time
    rms = rms[rms.index.isin(tt[tt >= DETAIL_START].index)].dropna()
    rel = rms.sub(rms.min(axis=1), axis=0)
    summ[f"scan_{name}"] = {
        "n_events": len(rms),
        "best_depth_counts": rms.idxmin(axis=1).value_counts().sort_index().to_dict(),
        "median_rms_by_depth": rms.median().round(4).to_dict(),
        "median_rms_above_min_by_depth": rel.median().round(4).to_dict(),
    }
summ["warnings"] = sorted(set(caught))

# How much the readings that Hypoinverse gives no weight change the terms, and with them the epicentres
without, _, _ = station_terms(weight_zero=False)
change = pd.Series(
    {k: abs(without[k] - d) for k, d in TERMS.items() if d != ELEV.get(k, 0.0)}
)
a = results["free_terms"]
a = a[a.time >= DETAIL_START]
b = free(without)[1]
b, ref = b.loc[a.index], uu.loc[a.index]
(xa, ya), (xb, yb), (xu, yu) = (km_xy(t.latitude, t.longitude) for t in (a, b, ref))
moved = np.hypot(xa - xb, ya - yb)
summ["terms_without_weight_zero"] = {
    "readings": len(last),
    "of_weight_zero": int((last.time_weight == 0).sum()),
    "terms": len(change),
    "change_s_median": {
        ph: round(float(change[[k for k in change.index if k[1] == ph]].median()), 3)
        for ph in "PS"
    },
    "largest_changes_s": {
        " ".join(k): round(float(v), 2) for k, v in change.nlargest(6).items()
    },
    "events": len(a),
    "epicentres_moved_km_median": round(float(np.median(moved)), 3),
    "epicentres_moved_km_largest": round(float(moved.max()), 2),
    "moved_more_than_own_erh": int((1000 * moved > a.horizontal_uncertainty).sum()),
    "erh_km_median": round(float(a.horizontal_uncertainty.median()) / 1000, 2),
    "to_uuss_km_median": {
        "with": round(float(np.median(np.hypot(xa - xu, ya - yu))), 2),
        "without": round(float(np.median(np.hypot(xb - xu, yb - yu))), 2),
    },
}


def strict(x):
    """NaN and infinity as null, so the file is strict JSON."""
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: strict(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [strict(v) for v in x]
    return x


(OUT / "hypo_summary.json").write_text(
    json.dumps(strict(summ), indent=1, default=str, allow_nan=False)
)
print(
    json.dumps(
        {k: v for k, v in summ.items() if k != "warnings"}, indent=1, default=str
    )
)

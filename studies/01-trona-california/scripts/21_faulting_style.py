# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Faulting style and mean P and T axes of the HASH and SCSN mechanisms, and
how many SCSN-mechanism events HASH's default gaps would reject.

Added after the run, to back numbers of the report's section 5 with a
committed script. It reads the mechanism tables of 10_scsn_mechanisms.py and
11_hash.py and writes results/faulting_style.json.

Style follows Frohlich (1992), from the plunges of the P, T and null (B) axes:
strike-slip if B plunges at least 60 degrees, normal if P plunges at least
60 degrees, reverse if T plunges at least 50 degrees, and oblique otherwise.
HASH returns the axes. For SCSN only, derive them from nodal plane 1.
"""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json
import numpy as np, pandas as pd
import seis.source.hash as hash
from common import OUT, comcat_id, hk_model, inventory, load_tables, pt_axes


def frohlich(p_pl, t_pl):
    """Frohlich (1992) class from the P and T plunges (degrees)."""
    b_pl = np.degrees(
        np.arcsin(
            np.sqrt(
                np.clip(
                    1 - np.sin(np.radians(p_pl)) ** 2 - np.sin(np.radians(t_pl)) ** 2,
                    0,
                    1,
                )
            )
        )
    )
    if b_pl >= 60:
        return "strike-slip"
    if p_pl >= 60:
        return "normal"
    if t_pl >= 50:
        return "reverse"
    return "oblique"


def axial_mean(az):
    """Mean azimuth of axes (180-degree periodic), degrees from north."""
    return float(np.degrees(np.angle(np.mean(np.exp(2j * np.radians(az))))) / 2 % 180)


def summary(axes):
    styles = pd.Series([frohlich(p, t) for p, t in axes[:, [1, 3]]]).value_counts()
    return {
        "n": len(axes),
        "styles": {
            k: int(styles.get(k, 0))
            for k in ("strike-slip", "normal", "reverse", "oblique")
        },
        "p_azimuth_mean": axial_mean(axes[:, 0]),
        "t_azimuth_mean": axial_mean(axes[:, 2]),
        "p_plunge_median": float(np.median(axes[:, 1])),
        "t_plunge_median": float(np.median(axes[:, 3])),
    }


res = {
    "method": "Frohlich (1992) plunge classes from nodal plane 1; axial mean azimuths"
}
for label, name in (
    ("hash_growclust_A-C", "hash_scsn"),
    ("hash_hypoinverse_A-C", "hash_scsn_hypo"),
):
    h = pd.read_pickle(OUT / f"{name}.pkl")
    h = h[h.quality.isin(["A", "B", "C"])]
    res[label] = summary(
        h[["p_azimuth", "p_plunge", "t_azimuth", "t_plunge"]].to_numpy()
    )
h = pd.read_pickle(OUT / "hash_scsn.pkl")
h = h[h.quality == "D"]
res["hash_growclust_D"] = summary(
    h[["p_azimuth", "p_plunge", "t_azimuth", "t_plunge"]].to_numpy()
)
scsn = pd.read_csv(OUT / "scsn_mechanisms.csv")
fm = scsn[
    (scsn.kind == "focal-mechanism") & (scsn.source == "ci")
]  # the SCSN HASH products, not the moment tensor
res["scsn_focal_mechanisms"] = summary(
    np.array([pt_axes(*r) for r in zip(fm.strike, fm.dip, fm.rake)])
)

# HASH's default gaps (90 deg azimuthal, 60 deg takeoff) against the events SCSN
# gives a focal mechanism for: 11_hash.py ran with 120/90 deg.
fm_ids = set(scsn[scsn.kind == "focal-mechanism"].comcat_id)
h = pd.read_pickle(OUT / "hash_scsn.pkl")
h = h[h.event_id.map(comcat_id).isin(fm_ids)]
with_defaults = hash.focal_mechanisms(load_tables("tables_grow"), inventory(), hk_model()).catalog
over = ~h.event_id.isin(with_defaults.focal_mechanisms.event_id)
res["default_gaps"] = {
    "scsn_fm_events": len(fm_ids),
    "with_relaxed_gaps": len(h),
    "over_default_gaps": int(over.sum()),
    "rejected_with_defaults": len(fm_ids) - int((~over).sum()),
}
json.dump(res, open(OUT / "faulting_style.json", "w"), indent=1)
print(json.dumps(res, indent=1))

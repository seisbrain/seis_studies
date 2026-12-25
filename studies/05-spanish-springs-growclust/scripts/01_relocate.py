# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Recover Spanish Springs cluster membership and compare internal geometry."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

import seis.io as sio
import seis.locate.growclust as grow

STUDY = Path(__file__).resolve().parents[1]
out = STUDY / "results"
fig = STUDY / "fig"
checks = []


def save(name, value):
    (out / name).write_text(
        json.dumps(value, indent=2, default=float, allow_nan=False) + "\n"
    )


def check(criterion, limit, observed, passed, reason):
    checks.append(
        dict(
            criterion=criterion,
            limit=limit,
            observed=observed,
            verdict="met" if passed else "missed",
            reason=reason,
        )
    )


def offsets(a, b):
    """East, north and depth differences on a common local tangent plane, in m."""
    scale = 111190
    return np.column_stack(
        [
            (a.longitude - b.longitude) * scale * np.cos(np.radians(b.latitude.mean())),
            (a.latitude - b.latitude) * scale,
            a.depth - b.depth,
        ]
    )


base = STUDY / "data/growclust/GrowClust/EXAMPLE"
files = base / "IN"
events = grow.io.read_evlist_inputs(files / "evlist.txt", fmt=1)
stations = grow.io.read_stlist_inputs(files / "stlist.txt", fmt=1)
dt = grow.io.read_xcordat_inputs(files / "xcordata.txt", tdif_fmt=12)
model = sio.read_velocity_model(
    files / "vzmodel.txt", "growclust.vzmodel", vp_vs_ratio=1.732
)
relocated = grow.relocate(
    events,
    stations,
    model,
    differential_times=dt,
    min_good_cc=0.6,
    max_rms=0.2,
    min_obs=0,
    n_bootstrap=0,
    settings=dict(
        rpsavgmin=0,
        delmax=80000,
        rayparam_min=0,
        tt_dep1=26000,
        tt_ddep=1000,
        tt_del1=200000,
        tt_ddel=2000,
    ),
).catalog
# Every event at its preferred origin; one that was not relocated keeps the catalog's, without a cluster.
a = relocated.origins.query("preferred").set_index("event_id")
b = grow.io.read_catalog(base / "OUT/out.growclust_cat").set_index("event_id")
assert a.index.is_unique and b.index.is_unique
log = (base / "OUT/out.growclust_log").read_text().split("Run Summary")[-1]
counts = {
    line.split(":")[0].strip(): int(line.split(":")[-1])
    for line in log.splitlines()
    if "Number of" in line
}


def clusters(table):
    return sorted(
        [set(group.index) for _, group in table.groupby("cluster") if len(group) >= 2],
        key=len,
        reverse=True,
    )


ca, cb = clusters(a), clusters(b)
ra, rb = set.union(*ca), set.union(*cb)
assert (
    len(b) == counts["Number of catalog events"]
    and len(rb) == counts["Number of relocated events"]
)
common = sorted(ca[0] & cb[0])
delta = offsets(a.loc[common], b.loc[common])
shift = delta.mean(axis=0)
x, y, z = (delta - shift).T
errors = pd.DataFrame(dict(horizontal=np.hypot(x, y), vertical=abs(z)), index=common)
errors.to_csv(fig / "errors.csv", index=False)
cols = ["cluster", "cluster_size", "latitude", "longitude", "depth"]
a[cols].join(b[cols].add_prefix("reference_"), how="outer").join(errors).to_csv(
    out / "membership.csv"
)
save(
    "summary.json",
    dict(
        log=counts,
        reference_sizes=list(map(len, cb)),
        sizes=list(map(len, ca)),
        exact_sets=sum(c in cb for c in ca),
        common_main=len(common),
        common_relocated=len(ra & rb),
        relocated=len(ra),
        centroid_east_north_down_m=shift.tolist(),
        horizontal_shift_m=np.linalg.norm(shift[:2]),
        p90_m=errors.quantile(0.9).to_dict(),
        vertical_beyond_m={
            str(m): int((errors.vertical > m).sum()) for m in (100, 300, 1000)
        },
        vertical_largest=dict(
            event_id=int(errors.vertical.idxmax()), m=errors.vertical.max()
        ),
        input_times=len(dt),
        guide_all_p90_m=[16, 33],
        guide_relocated_p90_m=[20, 94],
        settings=dict(
            vpvs=1.732,
            datum=0,
            sign=12,
            fmt=1,
            min_good_cc=0.6,
            distance_m=80000,
            rms=0.2,
            bootstrap=0,
            depth_grid_m=[0, 26000, 1000],
            range_grid_m=[0, 200000, 2000],
        ),
    ),
)
check(
    "IDs retained",
    "1616",
    len(a.index.intersection(b.index)),
    set(a.index) == set(b.index) and len(a) == 1616,
    "Unique IDs joined to the original",
)
for name, denom in [
    ("Precision", len(ra)),
    ("Recall", len(rb)),
    ("Main cluster IoU", len(ca[0] | cb[0])),
]:
    n = len(common) if "IoU" in name else len(ra & rb)
    check(name, "≥95%", n / denom, n / denom >= 0.95, f"{n}/{denom} IDs")
for name, m in [("horizontal", 50), ("vertical", 100)]:
    ok = errors[name] <= m
    check(
        f"Relative {name} ≤ {m} m",
        "≥90%",
        ok.mean(),
        ok.mean() >= 0.9,
        f"{ok.sum()}/{len(ok)} common main-cluster IDs",
    )
save("acceptance.json", checks)

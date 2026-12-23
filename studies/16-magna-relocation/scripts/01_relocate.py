# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Cross-correlate the Magna sequence and compare two relative relocations."""

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import numpy as np
import pandas as pd

from collections import defaultdict
from time import perf_counter
from scipy.spatial.distance import pdist

import seis
from seis import locate
import seis.io as sio
import seis.waveform as wf
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
from seis.core import velocity
from records import for_correlation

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


data = STUDY / "data/magna-relocation"
catalog = sio.read_events(data / "events.xml")
inv = seis.read_inventory(data / "stations.xml")
st = seis.spool(data / "waveforms.mseed")
vp = np.array([3400, 5900, 6400, 7500, 7900])
model = velocity.layered_model(
    np.array([0, 1400, 15500, 25400, 42000]) - 1500, vp, vp / 1.74
)
ct = locate.catalog_differential_times(catalog)
info = dict(
    settings=dict(
        frequency=[1.5, 15],
        order=4,
        window=[-0.25, 1.0],
        lag=0.3,
        threshold=0.7,
        layer_tops_m=model.depth.tolist(),
        vp=vp.tolist(),
        vpvs=1.74,
        scale=111.19,
        center=[40.75, -112.08],
        datum_m=1500,
    ),
    traces=int(st.get_channels().n_records.sum()),
    hints=int(catalog.picks.phase_hint.ne("").sum()),
    arrivals=catalog.arrivals.phase.value_counts().to_dict(),
    catalog_rows=len(ct),
)
filtered = st.demean("time").pass_filter(time=(1.5, 15), corners=4).load()
del st
window = dict(pre=0.25, post=1.0)
lag = 0.3
threshold = 0.7
# Inspect each channel independently so station and component never mix.
clusters = []
for phase, components in [("P", "Z"), ("S", "NE")]:
    subset = filtered.select(channel=f"*[{components}]")
    cuts = wf.trim_to(subset, catalog, phase=phase, **window)
    groups = defaultdict(list)
    # In time order: the correlation of two equally long windows depends on which comes first.
    for cut in sorted(cuts, key=lambda cut: cut.get_array("time")[0]):
        groups[cut.get_array("seed_id")[0].as_py()].append(cut)
    for channel, traces in sorted(groups.items()):
        if len(traces) < 2:
            continue
        result = wf.cluster(seis.Spool(traces), max_lag=lag, min_cc=threshold)
        sizes = result.traces.cluster.value_counts()
        clusters.append(
            dict(
                phase=phase,
                channel=channel,
                windows=len(traces),
                groups=(sizes > 1).sum(),
                largest=sizes.max(),
            )
        )
pd.DataFrame(clusters).to_csv(out / "similarity.csv", index=False)

start = perf_counter()
measured = wf.correlation_differential_times(catalog, for_correlation(filtered), **window, max_lag=lag)
cc = measured[measured.cc >= threshold]
pair = ["event_id_1", "event_id_2"]
info.update(
    measured=len(measured),
    passed=len(cc),
    pairs=len(cc.drop_duplicates(pair)),
    phase_counts=cc.phase.value_counts().to_dict(),
    correlation_s=perf_counter() - start,
)
ph = hdd.ph2dt_differential_times(catalog, inv)
info["ph2dt_rows"] = len(ph)
save("waveforms.json", info)
# Use the measured cc values alone to set GrowClust merge order.
start = perf_counter()
gc = grow.relocate(
    catalog,
    inv,
    model,
    differential_times=pd.concat([ct, cc], ignore_index=True),
    fill_cc=0.0,
    min_cc=threshold,
    vp_vs_ratio=1.74,
)
mid = perf_counter()
dd = hdd.relocate(
    catalog,
    inv,
    model,
    differential_times=pd.concat([ph, cc], ignore_index=True),
    solver="lsqr",
)
end = perf_counter()

pang = pd.read_csv(data / "pang2020/magna.txt", sep=r"\s+", skiprows=12).set_index(
    "eid"
)


def origins(table):
    o = table.origins.query("preferred").copy()
    o.index = o.event_id.str.split("/").str[-1].astype(int)
    return o


def position(lon, lat, depth):
    return np.column_stack(
        [
            (lon + 112.08) * 111.19 * np.cos(np.radians(40.75)),
            (lat - 40.75) * 111.19,
            depth,
        ]
    )


ids = origins(catalog).index
ref = pang.loc[ids]
truth = position(ref.lon, ref.lat, ref.dep)


def metrics(x, reference):
    dx = x - x.mean(axis=0)
    dy = reference - reference.mean(axis=0)
    slope = np.linalg.lstsq(dx[:, :2], dx[:, 2], rcond=None)[0]
    return dict(
        n=len(x),
        median_km=np.median(np.linalg.norm(dx - dy, axis=1)),
        correlation=np.corrcoef(pdist(x), pdist(reference))[0, 1],
        depth_iqr_km=np.ptp(np.percentile(x[:, 2], [25, 75])),
        dip=np.degrees(np.arctan(np.linalg.norm(slope))),
        direction=np.degrees(np.arctan2(*slope)) % 360,
    )


scores = {"Pang": metrics(truth, truth)}
locations = pd.DataFrame(index=ids)
plot = []
for name, table, elapsed in [
    ("UUSS", catalog, 0),
    ("GrowClust", gc, mid - start),
    ("HypoDD", dd, end - mid),
]:
    o = origins(table).loc[ids]
    x = position(o.longitude, o.latitude, o.depth / 1000)
    used = (
        o.method_id.str.lower().str.endswith(name.lower())
        if name != "UUSS"
        else pd.Series(True, index=ids)
    )

    mask = used.to_numpy()
    scores[name] = dict(
        **metrics(x[mask], truth[mask]),
        clusters=o.cluster[used].nunique(),
        seconds=elapsed,
        full_catalog=metrics(x, truth),
        matched_pang=metrics(truth[mask], truth[mask]),
    )
    locations = locations.join(
        o[["longitude", "latitude", "depth", "cluster", "cluster_size"]]
        .assign(used=used)
        .add_prefix(name + "_")
    )
    plot.append(
        pd.DataFrame(x[mask], columns=["east", "north", "depth"]).assign(catalog=name)
    )
locations.join(ref[["lon", "lat", "dep"]]).to_csv(out / "catalogs.csv")
plot.append(
    pd.DataFrame(truth, columns=["east", "north", "depth"]).assign(catalog="Pang")
)
points = pd.concat(plot)
for name, x, y in [
    ("map", "east", "north"),
    ("east", "east", "depth"),
    ("north", "north", "depth"),
]:
    points[["catalog", x, y]].to_csv(fig / f"{name}.csv", index=False)
save("summary.json", scores)
limits = [
    ("n", "≥100", lambda v: v >= 100),
    ("median_km", "≤0.6 km", lambda v: v <= 0.6),
    ("correlation", "≥0.90", lambda v: v >= 0.90),
    ("depth_iqr_km", "≤1.1 km", lambda v: v <= 1.1),
    ("dip", "15–30°", lambda v: 15 <= v <= 30),
    ("direction", "177–243°", lambda v: 177 <= v <= 243),
]
# Require the same solution throughout, including in the case of split successes.
methods = ["GrowClust", "HypoDD"]
winner = max(
    methods,
    key=lambda name: sum(bool(test(scores[name][key])) for key, _, test in limits),
)
for key, limit, test in limits:
    v = scores[winner][key]
    check(
        key,
        limit,
        v,
        test(v),
        f"{winner} on relocated IDs. Other result {scores[next(n for n in methods if n != winner)][key]}",
    )
save("acceptance.json", checks)

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Regenerate ph2dt rows, then independently solve the two supplied DD systems."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import seis.locate.hypodd as hdd

sys.path.insert(0, str(Path(__file__).parent))
from phase_catalog import catalog_of  # noqa: E402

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


def regenerate(path):
    options = hdd.io.read_ph2dt_inp(path / "ph2dt.inp")
    st = hdd.io.read_stations(path / options.pop("station_file"))
    st = st.rename(columns={"code": "station"}).assign(network="")
    phase_file = path / options.pop("phase_file")
    events, p = hdd.io.read_phase(phase_file, stations=st)
    expected = hdd.io.read_dt_ct(path / "dt.ct", events=events, stations=st)

    generated = hdd.ph2dt_differential_times(catalog_of(events, p), st, **options)
    generated = generated.assign(
        id_1=generated.event_id_1.astype(int),
        id_2=generated.event_id_2.astype(int),
        new_weight=generated.weight,
    )[["id_1", "id_2", "station", "phase", "dt", "new_weight"]]
    keys = ["id_1", "id_2", "station", "phase"]
    headers = [
        tuple(map(int, line.split()[1:3]))
        for line in (path / "dt.ct").read_text().splitlines()
        if line.startswith("#")
    ]
    pairs = set(zip(generated.id_1, generated.id_2))
    hits = len(set(headers) & pairs)
    for table in (expected, generated):
        table["occurrence"] = table.groupby(keys).cumcount()
    common = expected.merge(generated, on=keys + ["occurrence"], validate="1:1")
    error = (common.dt - (common.travel_time_1 - common.travel_time_2)).abs()
    good = (error <= 0.002).sum()
    return dict(
        options=options,
        missing_pairs=sorted(set(headers) - pairs),
        extra_pairs=sorted(pairs - set(headers)),
        dropped_picks=sum(
            bool(line.strip()) and not line.startswith("#")
            for line in phase_file.read_text().splitlines()
        )
        - len(p),
        headers=len(headers),
        generated_pairs=len(pairs),
        matched_pairs=hits,
        reference_rows=len(expected),
        generated_rows=len(generated),
        matched_rows=len(common),
        within_limit=good,
        max_error_s=error.max(),
        max_weight_difference=(common.weight - common.new_weight).abs().max(),
    )


scores = {}
plot = []
for i, name in enumerate(["Hayward", "Calaveras"], 1):
    path = STUDY / "data/hypodd" / f"example{i}"
    s = scores[name] = regenerate(path)
    kwargs = hdd.io.read_inputs(path / "hypoDD.inp")
    relocated = hdd.relocate(**kwargs).catalog
    ref = hdd.io.read_reloc(path / "hypoDD.reloc").set_index("id")
    # An event that was not relocated keeps its origin, which has no cluster.
    a = relocated.origins.query("preferred and cluster == 1").set_index("event_id")
    a.index = a.index.astype(int)
    ids = ref.index.intersection(a.index)
    delta = offsets(a.loc[ids], ref.loc[ids])
    shift = delta.mean(axis=0)
    error = np.linalg.norm(delta - shift, axis=1)
    cols = ["latitude", "longitude", "depth"]
    ref[cols].add_prefix("reference_").join(a[cols]).join(
        pd.Series(error, index=ids, name="relative_m")
    ).to_csv(out / f"{name}.csv")
    plot.extend(dict(sequence=name, error_m=v) for v in error)
    s.update(
        solver=kwargs["solver"],
        # None: no limit (JSON has no infinity)
        stages=[[v if np.isfinite(v) else None for v in stage] for stage in kwargs["schedule"].to_numpy(float).tolist()],
        layers=len(kwargs["velocity_model"].to_frame()),
        reference=len(ref),
        matched=len(ids),
        shift_m=shift.tolist(),
        centroid_m=np.linalg.norm(shift),
        relative_m=np.median(error),
    )
save("summary.json", scores)
for key, total, hit in [
    ("Pair recall", "headers", "matched_pairs"),
    ("Times within 2 ms", "matched_rows", "within_limit"),
]:
    for name, s in scores.items():
        frac = s[hit] / s[total]
        check(
            name + " " + key,
            "≥99%",
            frac,
            frac >= 0.99,
            f"{s[hit]}/{s[total]} ordered matches",
        )
for name, n, limit in [("Hayward", 16, 1), ("Calaveras", 308, 0.95)]:
    hit = scores[name]["matched"]
    check(
        name + " events", f"≥{limit:.0%} of {n}", hit, hit / n >= limit, "Cluster 1 IDs"
    )
for metric, limits in [("centroid_m", [300, 300]), ("relative_m", [50, 150])]:
    for (name, s), limit in zip(scores.items(), limits):
        check(
            name + " " + metric,
            f"≤{limit} m",
            s[metric],
            s[metric] <= limit,
            "3D shift" if metric == "centroid_m" else "Median centered 3D error",
        )
save("acceptance.json", checks)
pd.DataFrame(plot).to_csv(fig / "residuals.csv", index=False)

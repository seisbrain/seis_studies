# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Regenerate ph2dt rows, then independently solve the two supplied DD systems."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from tempfile import TemporaryDirectory
import seis.locate.hypodd as hdd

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
    events, p = hdd.io.read_phase(path / options.pop("phase_file"), stations=st)
    expected = hdd.io.read_dt_ct(path / "dt.ct", events=events, stations=st)

    def arrays(table, names):
        return {key: table[key].to_numpy() for key in names.split()}

    ev = arrays(events, "id time latitude longitude depth")
    sta = arrays(st, "latitude longitude elevation")
    picks = dict(
        event=pd.Index(events.id).get_indexer(p.event_id),
        station=pd.Index(st.code).get_indexer(p.station),
        phase=p.phase.map({"P": 0, "S": 1}).to_numpy(),
        **arrays(p, "time weight"),
    )
    rows = hdd.ph2dt_differential_times_arrays(ev, sta, picks, **options)["dt"]
    generated = pd.DataFrame(
        dict(
            id_1=ev["id"][rows["event_1"]],
            id_2=ev["id"][rows["event_2"]],
            station=st.code.to_numpy()[rows["station"]],
            phase=np.where(rows["phase"] == 0, "P", "S"),
            dt=rows["travel_time_1"] - rows["travel_time_2"],
            new_weight=rows["weight"],
        )
    )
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
            for line in (path / hdd.io.read_ph2dt_inp(path / "ph2dt.inp")["phase_file"])
            .read_text()
            .splitlines()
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


def read_control(path):
    control = path / "hypoDD.inp"
    try:
        return hdd.io.read_inputs(control), False
    except ValueError as exc:
        if "CID" not in str(exc):
            raise
    # In these two files the last active field is the cluster selector.
    lines = control.read_text().splitlines()
    last = max(i for i, s in enumerate(lines) if s.strip() and not s.startswith("*"))
    assert lines[last].strip() == "1"
    lines[last] = "0"
    with TemporaryDirectory() as work:
        for name in ("event.sel", "station.sel", "dt.ct", "dt.cc"):
            (Path(work) / name).symlink_to((path / name).resolve())
        copy = Path(work) / control.name
        copy.write_text("\n".join(lines) + "\n")
        return hdd.io.read_inputs(copy), True


scores = {}
plot = []
for i, name in enumerate(["Hayward", "Calaveras"], 1):
    path = STUDY / "data/hypodd" / f"example{i}"
    s = scores[name] = regenerate(path)
    kwargs, changed = read_control(path)
    table = hdd.relocate_tables(**kwargs)
    ref = hdd.io.read_reloc(path / "hypoDD.reloc").set_index("id")
    a = table[(table.status == 0) & (table.cluster == 1)].set_index("event_id")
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
        stages=[[v if np.isfinite(v) else None for v in stage] for stage in kwargs["iterations"].tolist()],
        cid_changed=changed,
        layers=len(kwargs["velocity_model"].depth),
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

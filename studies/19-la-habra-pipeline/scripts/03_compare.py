# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Match once by time, then follow the same event identities through every test."""

from pathlib import Path
import json
import numpy as np
from obspy.geodetics import gps2dist_azimuth
import pandas as pd
from scipy.optimize import linear_sum_assignment
import seis.io as sio
from seis import source

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/lahabra-pipeline"
MAIN = 15481673


def match(left, right, tolerance):
    dt = (
        right.time.to_numpy("datetime64[ns]")[None, :]
        - left.time.to_numpy("datetime64[ns]")[:, None]
    ) / np.timedelta64(1, "s")
    cost = np.abs(dt)
    cost[cost > tolerance] = 1.0e6
    i, j = linear_sum_assignment(cost)
    return [
        (left.index[a], right.index[b], dt[a, b])
        for a, b in zip(i, j)
        if cost[a, b] <= tolerance
    ]


ref = sio.read_events(DATA / "scsn_events.xml")
auto = pd.read_csv(OUT / "picks.csv", parse_dates=["time"])
scsn_picks = ref.picks[ref.picks.station.isin(auto.station) & (ref.picks.network == "CI")]
rows = []
for (sta, phase), g in scsn_picks.groupby(["station", "phase_hint"]):
    possible = auto[(auto.station == sta) & (auto.phase_hint == phase)]
    for i, j, d in match(g, possible, 0.5):
        rows.append(
            dict(
                station=sta,
                phase=phase,
                scsn=scsn_picks.at[i, "time"],
                scsn_mode=scsn_picks.at[i, "evaluation_mode"],
                automatic=auto.at[j, "time"],
                automatic_row=j,
                difference=d,
            )
        )
pairs = pd.DataFrame(rows)
pairs.drop(columns="automatic_row").to_csv(OUT / "paired_picks.csv", index=False)
stats = {}
for phase, g in pairs.groupby("phase"):
    n = int((scsn_picks.phase_hint == phase).sum())
    # The automatic picks without a partner that are within 0.5 s of a network pick that has one.
    alone = auto[(auto.phase_hint == phase) & ~auto.index.isin(g.automatic_row)]
    near = sum(bool(((g.scsn[g.station == a.station] - a.time).abs() <= pd.Timedelta("0.5s")).any())
               for a in alone.itertuples())
    stats[phase] = dict(
        unpaired=len(alone),
        unpaired_near_a_paired_one=near,
        total=n,
        matched=len(g),
        automatic=int((auto.phase_hint == phase).sum()),
        recall=len(g) / n,
        median_abs=g.difference.abs().median(),
    )

# Who made the network's picks: people ("manual") or a program ("automatic").
stats["scsn_picks"] = {
    f"{phase}, {mode}": dict(total=len(g), matched=int(((pairs.phase == phase) & (pairs.scsn_mode == mode)).sum()))
    for (phase, mode), g in scsn_picks.groupby(["phase_hint", "evaluation_mode"])}

xyz = ["latitude", "longitude", "depth"]
o = ref.origins.query("preferred")[["event_id", "time", *xyz]].merge(
    ref.magnitudes.query("preferred")[["event_id", "magnitude", "magnitude_type"]]
)
o["id"] = o.pop("event_id").str.split("=").str[-1].astype(int)
# What the fetch brought, and the event left out: a duplicate of the mainshock without picks.
fetched = json.loads((DATA / "fetch_log.json").read_text())
DUPLICATE = 37183173
twin, main_row = (o[o.id == i].iloc[0] for i in (DUPLICATE, MAIN))
twin_origin = ref.origins[ref.origins.event_id.str.endswith(f"={DUPLICATE}")].iloc[0]
twin_picks = int(ref.picks.event_id.str.endswith(f"={DUPLICATE}").sum())
assert twin_picks == 0 and fetched["events"] == len(ref.events) and fetched["picks"] == len(ref.picks)
relocated_lines = (DATA / "relocated_lahabra.gc").read_text().splitlines()
relocated_days = [tuple(map(int, line.split()[:3])) for line in relocated_lines]
(OUT / "inputs.json").write_text(json.dumps(dict(
    window=fetched["window"], box=fetched["box"], scsn_events=len(ref.events), scsn_picks=len(ref.picks),
    stations=len(fetched["stations"]), traces=fetched["traces"],
    relocated_catalog=dict(rows=len(relocated_lines), selected="the box, 28 March to 1 April 2014",
                           first_day="-".join(f"{x:02d}" for x in min(relocated_days)),
                           last_day="-".join(f"{x:02d}" for x in max(relocated_days))),
    left_out=dict(event=DUPLICATE, picks=twin_picks, magnitude=float(twin.magnitude), magnitude_type=twin.magnitude_type,
                  time=str(twin.time), evaluation_mode=twin_origin.evaluation_mode,
                  evaluation_status=twin_origin.evaluation_status,
                  seconds_from_mainshock=float((twin.time - main_row.time).total_seconds()),
                  km_from_mainshock=gps2dist_azimuth(twin.latitude, twin.longitude, main_row.latitude,
                                                     main_row.longitude)[0] / 1000)), indent=2) + "\n")
o = o[o.id != DUPLICATE].set_index("id")
octo = pd.read_csv(OUT / "octo.csv", parse_dates=["time"]).set_index("event_id")
links = pd.DataFrame(
    match(o, octo, 3), columns=["id", "event_id", "octo_dt"]
).set_index("id")
cat = o.join(links)
for name in ("hypo", "grow"):
    t = pd.read_csv(OUT / f"{name}.csv").set_index("event_id")
    cat = cat.join(t[xyz + ["method_id"]].add_prefix(name + "_"), on="event_id")
for name in ("hash", "ml"):
    cat = cat.join(
        pd.read_csv(OUT / f"{name}.csv").set_index("event_id"), on="event_id"
    )
for line in (DATA / "relocated_lahabra.gc").read_text().splitlines():
    p = line.split()
    if int(p[6]) in cat.index:
        cat.loc[int(p[6]), ["rel_latitude", "rel_longitude", "rel_depth", "kind"]] = [
            float(p[7]),
            float(p[8]),
            1000 * float(p[9]),
            next(k for k in ("3d", "gc", "1d") if k in p),
        ]
for line in next(DATA.glob("*.scedc")).read_text().splitlines():
    p = line.split()
    if len(p) < 17 or not p[6].isdigit() or int(p[6]) not in cat.index:
        continue
    idx = int(p[6])
    plane = list(map(float, p[11:14]))
    cat.loc[idx, ["strike", "dip", "rake", "grade"]] = [*plane, p[-1]]
    sdr = cat.loc[idx, ["strike_1", "dip_1", "rake_1"]]
    if sdr.notna().all():
        cat.loc[idx, "angle"] = source.kagan_angle(*sdr, *plane)

for prefix in ("", "rel_"):
    cat[prefix + "distance"] = [
        gps2dist_azimuth(
            r.hypo_latitude,
            r.hypo_longitude,
            r[prefix + "latitude"],
            r[prefix + "longitude"],
        )[0]
        / 1000
        if pd.notna(r.event_id)
        else np.nan
        for _, r in cat.iterrows()
    ]
    cat[prefix + "dz"] = (cat.hypo_depth - cat[prefix + "depth"]) / 1000

gc = cat[(cat.kind == "gc") & cat.event_id.notna()]


def centered(prefix):
    coords = gc[[prefix + k for k in xyz]].to_numpy(dtype=float) * [
        110.92,
        92.45,
        0.001,
    ]
    return coords - coords.mean(axis=0)


for label in ("hypo", "grow"):
    cat.loc[gc.index, label + "_3d"] = np.linalg.norm(
        centered(label + "_") - centered("rel_"), axis=1
    )
cat["ml_diff"] = (cat.ml - cat.magnitude).where(
    (cat.magnitude_type == "Ml") & (cat.stations >= 2)
)
mw = pd.read_csv(OUT / "mw.csv").iloc[0]
assert mw.event_id == cat.at[MAIN, "event_id"]
cat.to_csv(OUT / "comparison.csv")
bc = cat[(cat.index != MAIN) & cat.grade.isin(["B", "C"])].angle.dropna()
d = cat[cat.grade == "D"].angle.dropna()
big = cat[cat.magnitude >= 2]
n = int(big.event_id.count())
before, after = cat.hypo_3d.median(), cat.grow_3d.median()
stats.update(
    total=len(cat),
    found=len(links),
    extra=len(octo) - len(links),
    big=len(big),
    big_found=n,
    gc=len(gc),
    relocated=int(gc.grow_method_id.str.endswith("growclust").sum()),
    rel_horizontal=cat.rel_distance.median(),
    rel_depth=cat.rel_dz.abs().median(),
    bc=len(bc),
    d=len(d),
    d_median=d.median(),
    ml=int(cat.ml_diff.count()),
    ml_bias=cat.ml_diff.median(),
    mw=mw.mw,
    before=before,
    after=after,
    scales=[110.92, 92.45],
    main=MAIN,
    duplicate=DUPLICATE,
)
# Picks per Octo event, for the events that match SCSN and the extra ones.
assigned = pd.read_csv(OUT / "assignments.csv")
picks = assigned.groupby("event_id").size()
picks = picks.reindex(octo.index).fillna(0)
matched = picks.index.isin(set(cat.event_id.dropna()))
stats.update(picks_matched_median=float(picks[matched].median()),
             picks_extra_median=float(picks[~matched].median()))
# The extra events with an Octo epicentre in SCSN's box; the matched events' largest distance (they are
# matched by time alone); the relocation's gain event by event; and the events in which fewer than two
# stations have both phases.
box, extra = fetched["box"], octo[~matched]
apart = cat.dropna(subset=["event_id"]).apply(lambda r: gps2dist_azimuth(
    r.latitude, r.longitude, octo.latitude[r.event_id], octo.longitude[r.event_id])[0] / 1000, axis=1)
both = assigned.groupby(["event_id", "station"]).phase_hint.nunique().eq(2).groupby("event_id").sum()
gain = cat.hypo_3d - cat.grow_3d
stats.update(
    extra_in_box=int((extra.latitude.between(box["minlatitude"], box["maxlatitude"])
                      & extra.longitude.between(box["minlongitude"], box["maxlongitude"])).sum()),
    farthest_match=dict(event=int(apart.idxmax()), octo_km=float(apart.max()), octo_seconds=float(cat.octo_dt[apart.idxmax()]),
                        hypo_km=float(cat.distance[apart.idxmax()])),
    farther_than_10_km=int((apart > 10).sum()),
    median_gain=float(gain.median()), closer=int((gain > 0).sum()),
    fewer_than_two_stations_with_both_phases={
        e: dict(time=str(octo.time[e]), stations=int(both[e]), matched=bool(e in set(cat.event_id)))
        for e in both.index[both < 2]})
(OUT / "metrics.json").write_text(json.dumps(stats, indent=2))
scores = []


def score(name, limit, x, passed, reason):
    scores.append(
        dict(
            criterion=name,
            limit=limit,
            observed=x if pd.notna(x) else None,
            verdict=("met" if passed else "missed") if pd.notna(x) else "not run",
            reason=reason,
        )
    )


p = stats["P"]
score("P recall", "≥0.80", p["recall"], p["recall"] >= 0.8, "One-to-one within 0.5 s")
score(
    "P median absolute error",
    "≤0.10 s",
    p["median_abs"],
    p["median_abs"] <= 0.1,
    "Matched P picks",
)
score("M ≥ 2", "≥18/20", n, n >= 18, "Octo within 3 s")
for key, limit in [("distance", 2.4), ("dz", 6.1)]:
    value = cat[key].abs().median()
    score(
        "Hypoinverse " + key,
        f"≤{limit} km",
        value,
        value <= limit,
        "Median absolute difference from SCSN",
    )
score(
    "Relative improvement",
    "decrease",
    after - before,
    after < before,
    "Change in median 3D error (km)",
)
score(
    "GrowClust",
    "≤1.2 km",
    after,
    after <= 1.2,
    "Matched gc subset including unchanged locations",
)
for name, x, reason in [
    ("Mainshock", cat.at[MAIN, "angle"], "130/55/165"),
    ("Other B/C", bc.median(), f"{len(bc)} solutions"),
]:
    score(name, "≤45°", x, x <= 45, reason)
for label, x, reason in [
    ("ML", cat.ml_diff.abs().median(), "Median absolute error, ≥2 stations"),
    ("Mw", abs(mw.mw - 5.09), "Absolute error from 5.09"),
]:
    score(label, "≤0.30", x, x <= 0.3, reason)
(OUT / "acceptance.json").write_text(json.dumps(scores, indent=2))
cat[["hypo_3d", "grow_3d"]].dropna().to_csv(STUDY / "fig/relative.csv", index=False)
cat.loc[cat.ml_diff.notna(), ["magnitude", "ml"]].to_csv(
    STUDY / "fig/magnitudes.csv", index=False
)

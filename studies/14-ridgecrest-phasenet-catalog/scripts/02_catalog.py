# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Evaluate the frozen picks, associate, locate and match by UTC time."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from time import perf_counter

from obspy.geodetics import gps2dist_azimuth
import seis
import seis.io as sio
import seis.associate.octo as octo
import seis.locate.hypoinverse as hypo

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


data = STUDY / "data/ridgecrest-ml"
base = pd.Timestamp("2019-07-08")
meta = json.loads((out / "waveforms.json").read_text())
bands = meta["bands"]
picks = pd.read_csv(out / "picks.csv", keep_default_na=False, parse_dates=["time"])
inv = seis.read_inventory(data / "stations.xml")
scsn = []
network = []  # its picks: a few by analysts (manual), most automatic
for event in seis.core.to_catalog(sio.read_events(data / "scsn_catalog.xml")):
    o = event.preferred_origin()
    if gps2dist_azimuth(o.latitude, o.longitude, 35.705, -117.504)[0] > 50000:
        continue
    scsn.append(
        dict(
            time=pd.Timestamp(o.time.ns),
            latitude=o.latitude,
            longitude=o.longitude,
            depth=o.depth,
            magnitude=event.preferred_magnitude().mag,
        )
    )
    for p in event.picks:
        w = p.waveform_id
        if w.network_code == "CI" and w.station_code in bands:
            network.append(
                dict(
                    time=pd.Timestamp(p.time.ns),
                    station=w.station_code,
                    phase_hint=p.phase_hint,
                    manual=p.evaluation_mode == "manual",
                )
            )
osf = pd.read_csv(data / "osf/picks_gamma_window.csv", sep="\t")
osf = osf[
    osf.id.isin([f"CI.{s}..{b}" for s, b in bands.items()])
    & (osf.prob >= meta["threshold"])
]
osf = osf.assign(
    station=osf.id.str.split(".").str[1],
    phase_hint=osf.type.str.upper(),
    time=pd.to_datetime(osf.timestamp, format="ISO8601"),
)


def match(ref, test, window, keys):
    """Greedily take the smallest available absolute time difference."""
    a = ref.reset_index(drop=True)
    b = test.reset_index(drop=True)
    candidates = (
        a[keys + ["time"]]
        .reset_index()
        .merge(
            b[keys + ["time"]].reset_index(),
            on=keys or None,
            how="inner" if keys else "cross",
            suffixes=("_a", "_b"),
        )
    )
    dt = (candidates.time_b - candidates.time_a).dt.total_seconds()
    choices = (
        candidates.assign(diff=dt.abs())
        .query("diff<=@window")
        .sort_values("diff", kind="stable")
    )
    pairs = {}
    taken = set()
    for r in choices.itertuples():
        if r.index_a not in pairs and r.index_b not in taken:
            pairs[r.index_a] = r.index_b
            taken.add(r.index_b)
    joint = a.join(pd.Series(pairs, name="other")).join(
        b.add_prefix("new_"), on="other"
    )
    joint["dt"] = (joint.new_time - joint.time).dt.total_seconds()
    return joint


def match_near(ref, test, window, max_km):
    """Greedy one-to-one match on time, keeping only pairs within max_km of each other.

    Not part of the story's protocol: a check that the time-only matches of a busy
    hour are the same earthquakes."""
    a = ref.reset_index(drop=True)
    b = test.reset_index(drop=True)
    c = a[["time", "latitude", "longitude"]].reset_index().merge(
        b[["time", "latitude", "longitude"]].reset_index(), how="cross", suffixes=("_a", "_b")
    )
    c["diff"] = (c.time_b - c.time_a).dt.total_seconds().abs()
    c = c[c["diff"] <= window]
    c["km"] = [
        gps2dist_azimuth(r.latitude_a, r.longitude_a, r.latitude_b, r.longitude_b)[0] / 1000
        for r in c.itertuples()
    ]
    pairs, taken = {}, set()
    for r in c[c.km <= max_km].sort_values("diff", kind="stable").itertuples():
        if r.index_a not in pairs and r.index_b not in taken:
            pairs[r.index_a] = r.index_b
            taken.add(r.index_b)
    return len(pairs)


def manual_counts(result, phase):
    """How many of the reference picks are an analyst's, and how many of those are matched."""
    if "manual" not in result:  # the published PhaseNet picks
        return {}
    chosen = result[result.manual & (result.phase_hint.eq(phase) | (phase == "both"))]
    return dict(manual=len(chosen), manual_matched=int(chosen.dt.notna().sum()))


stats = []
for name, ref in [("SCSN", pd.DataFrame(network)), ("OSF", osf)]:
    result = match(ref, picks, 0.5, ["station", "phase_hint"])
    for phase in ["P", "S", "both"]:
        errors = result.dt if phase == "both" else result.dt[result.phase_hint == phase]
        med = errors.abs().median()
        frac = errors.notna().mean()
        stats.append(
            dict(
                reference=name,
                phase=phase,
                total=len(errors),
                matched=errors.count(),
                fraction=frac,
                median_s=med,
                **manual_counts(result, phase),
            )
        )
        if (name, phase) in [("SCSN", "P"), ("OSF", "both")]:
            limit = 0.1 if name == "SCSN" else 0.02
            check(
                name + " pick recall",
                "≥80%",
                frac,
                frac >= 0.8,
                f"{errors.count()}/{len(errors)} ({phase}) within 0.5 s",
            )
            check(
                name + " median |Δt|",
                f"≤{limit} s",
                med,
                med <= limit,
                "Matched picks only",
            )
pd.DataFrame(stats).astype(dict(manual="Int64", manual_matched="Int64")).to_csv(out / "pick_scores.csv", index=False)

start = perf_counter()
events = octo.associate(
    picks,
    inv,
    velocity_p=6000.0,
    velocity_s=6000.0 / 1.73,
    depth_max=30000,
    min_picks=8,
    min_p_picks=4,
    min_s_picks=2,
).catalog
assoc = perf_counter()
depth, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = seis.LayeredModel(depth_min=depth, vp=vp, vs=vp / 1.73)
located = hypo.locate(events, inv, model).catalog
stop = perf_counter()


def hour(table):
    return table[(table.time >= base) & (table.time < base + pd.Timedelta(hours=1))]


def covered(window):
    """Fraction of the hour within ±window seconds of a seis origin."""
    t = np.sort((catalog.time - base).dt.total_seconds().to_numpy())
    total = end = 0.0
    for lo, hi in zip(np.clip(t - window, 0, 3600), np.clip(t + window, 0, 3600)):
        total += max(hi - max(lo, end), 0.0)
        end = max(end, hi)
    return total / 3600


origins = located.origins.query("preferred")
catalog = hour(origins)[
    ["time", "longitude", "latitude", "depth", "method_id"]
].sort_values("time")
catalog.to_csv(out / "catalog.csv", index=False)
gamma = pd.read_csv(
    data / "osf/catalog_gamma.csv", sep="\t", parse_dates=["time"]
).rename(columns={"depth(m)": "depth"})
refs = {"SCSN": pd.DataFrame(scsn), "GaMMA": hour(gamma)}
summary = dict(
    association_s=assoc - start,
    location_s=stop - assoc,
    associations=len(events.events),
    preferred=origins.method_id.value_counts().to_dict(),
    hour_methods=catalog.method_id.value_counts().to_dict(),
    osf_stations=pd.read_csv(data / "osf/stations.csv", sep="\t")
    .station.str.split(".")
    .str[1]
    .nunique(),
    stations=len(bands),
    missing_station=", ".join(
        m[1] for m in json.loads((data / "fetch_log.json").read_text())["missing"]
    ),
    paper_stations=23,
    settings=dict(
        start=str(base),
        seconds=3600,
        buffer_s=300,
        early_s=360,
        radius_km=50,
        center=[35.705, -117.504],
        zlim=[0, 30000],
        vp=6000,
        vp_vs=1.73,
        layer_steps_m=int(depth[1] - depth[0]),
        minima=[8, 4, 2],
    ),
    paper_six_minutes=24,
    local=len(catalog),
)
six = base + pd.Timedelta(minutes=6)
times = []
for name, ref in {**refs, "seis": catalog}.items():
    times.extend(
        dict(catalog=name, minute=t) for t in (ref.time - base).dt.total_seconds() / 60
    )
    if name == "seis":
        summary["six_minutes"] = int((catalog.time < six).sum())
        continue
    pairs = match(
        ref[["time", "latitude", "longitude", "depth", "magnitude"]], catalog, 5, []
    )
    pairs["horizontal_km"] = [
        gps2dist_azimuth(r.latitude, r.longitude, r.new_latitude, r.new_longitude)[0]
        / 1000
        if pd.notna(r.dt)
        else np.nan
        for r in pairs.itertuples()
    ]
    pairs["depth_km"] = (pairs.new_depth - pairs.depth) / 1000
    pairs.to_csv(out / f"{name}_matches.csv", index=False)
    n = pairs.dt.count()
    summary[name] = dict(
        matched=n,
        total=len(ref),
        extra=len(catalog) - n,
        six=int((ref.time < six).sum()),
        median=pairs[["horizontal_km", "depth_km", "dt"]].abs().median().to_dict(),
    )
    limit = 0.85 if name == "SCSN" else 0.61
    check(
        name + " event recall",
        f"≥{limit}",
        n / len(ref),
        n / len(ref) >= limit,
        f"{n}/{len(ref)} within 5 s",
    )
    # Beside the story's time-only score: how many matches a random origin time would
    # get by chance (under a homogeneous Poisson rate, and as the fraction of the hour
    # the seis origins actually cover), and the recall when a match must also be within
    # 2 s and 10 km.
    near = match_near(ref, catalog, 2, 10)
    summary[name].update(
        chance_5s=1 - np.exp(-len(catalog) * 10 / 3600),
        chance_2s=1 - np.exp(-len(catalog) * 4 / 3600),
        covered_5s=covered(5),
        covered_2s=covered(2),
        farther_than_10km=int((pairs.horizontal_km > 10).sum()),
        near_matched=near,
        near_recall=near / len(ref),
        near_verdict="met" if near / len(ref) >= limit else "missed",
    )
    if name == "SCSN":
        early = pairs[pairs.time < six].dt.count()
for key, limit, unit in [
    ("horizontal_km", 2.6, "km"),
    ("depth_km", 6.35, "km"),
    ("dt", 0.68, "s"),
]:
    value = summary["SCSN"]["median"][key]
    check(
        "Median absolute " + key,
        f"≤{limit} {unit}",
        value,
        value <= limit,
        "SCSN matches",
    )
check("Early SCSN detections", "2", early, early == 2, "Reference origin before 00:06")
pd.DataFrame(times).to_csv(fig / "activity.csv", index=False)
# The catalog's own spread, for the report: events within the SCSN radius, events placed
# above sea level, and the quartiles of the SCSN offsets.
lat0, lon0 = summary["settings"]["center"]
summary["within_radius"] = int(sum(
    gps2dist_azimuth(lat0, lon0, r.latitude, r.longitude)[0] <= 50000
    for r in catalog.itertuples()
))
summary["GaMMA"]["within_radius"] = int(sum(
    gps2dist_azimuth(lat0, lon0, r.latitude, r.longitude)[0] <= 50000
    for r in refs["GaMMA"].itertuples()
))
summary["above_sea_level"] = int((catalog.depth < 0).sum())
scsn = pd.read_csv(out / "SCSN_matches.csv")
summary["SCSN"]["quartiles"] = {
    k: scsn[k].abs().quantile([0.25, 0.5, 0.75]).tolist()
    for k in ("horizontal_km", "depth_km", "dt")
}
save("summary.json", summary)
save("acceptance.json", checks)

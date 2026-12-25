# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Take the network's first motions off, measure them anew with each pick's own uncertainty and with
seis's default (0.01 s, or one sample if that is longer), and compare HASH on both."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

import seis
from seis import core, pick, source
import seis.io as sio
import seis.source.hash as hash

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


data = STUDY / "data/borrego-polarity"
t = sio.read_events(data / "events.xml")
inv = seis.read_inventory(data / "stations.xml")
spool = seis.spool(data / "waveforms.mseed")
channels = [c for net in inv.to_obspy() for sta in net for c in sta]
# Sign-only correction is the identity here. Stop if future epochs change that.
assert all(
    c.dip == -90 and c.response.instrument_sensitivity.value > 0 for c in channels
)
p = t.picks.query("phase_hint=='P'").copy()
truth = p.polarity.copy()
p = p.drop(columns="polarity")
default = pick.polarity(spool, p)  # 0.01 s, or one sample if that is longer
own = pick.polarity(spool, p, pick_uncertainty="own")  # each pick's own
keys = ["network", "station", "location", "channel"]
audit = default[keys + ["time"]].copy()
audit["event"] = p.event_id.str.split("=").str[-1]
audit["catalog"] = truth
audit["evaluation_mode"] = p.evaluation_mode
audit["id"] = audit[keys].agg(".".join, axis=1)
inventory_ids = set(core.channel_table(inv)[keys].agg(".".join, axis=1))
audit["metadata"] = audit.id.isin(inventory_ids)
audit["waveform"] = audit.id.isin(spool.get_channels().seed_id)
audit[~audit.metadata].to_csv(out / "missing.csv", index=False)
known = truth.isin(["positive", "negative"])
stats = dict(
    channel_epochs=len(channels),
    reversals=0,
    missing=int((~audit.metadata).sum()),
    missing_ids=audit[~audit.metadata].id.unique().tolist(),
    picks=len(p),
    catalog=truth.value_counts().to_dict(),
    own_uncertainty_median=p.uncertainty.median(),
)
suffix_own = " (own uncertainties)"
scenarios = []
for name, suffix, table in [
    ("default", "", default),
    ("own_uncertainty", suffix_own, own),
]:
    assert table.resource_id.equals(p.resource_id)
    columns = ["polarity", "p_up", "p_down"]
    file = "polarity" if name == "default" else f"polarity_{name}"
    audit.assign(**table[columns]).to_csv(out / f"{file}.csv", index=False)
    decided = table.polarity.isin(["positive", "negative"])
    stats["polarity_" + name] = dict(
        measured=table.p_up.count(),
        decided=decided.sum(),
        added=(decided & ~known).sum(),
        joint=(decided & known).sum(),
        agree=(decided & known & table.polarity.eq(truth)).sum(),
    )
    scenarios.append((name.replace("_", " "), suffix, table.polarity, decided))
# Decided picks by the uncertainty that the network gives them.
by_uncertainty = dict(picks=p.uncertainty.notna(), catalog=known)
by_uncertainty |= {name.replace(" ", "_"): ok for name, _, _, ok in scenarios}
pd.DataFrame(by_uncertainty).groupby(p.uncertainty).sum().to_csv(
    out / "by_uncertainty.csv"
)
# The network's picks are of its analysts ("manual") and of its automatic picker.
by_mode = dict(picks=p.evaluation_mode.notna(), catalog=known)
for name, _, labels, valid in scenarios:
    name = name.replace(" ", "_")
    by_mode |= {f"{name}_joint": known & valid}
    by_mode |= {f"{name}_agree": known & valid & labels.eq(truth)}
pd.DataFrame(by_mode).groupby(p.evaluation_mode).sum().to_csv(out / "by_mode.csv")
agreement = []
for channel in ["HHZ", "EHZ", "HNZ", "all", "BHZ"]:
    for scenario, suffix, labels, valid in scenarios:
        mask = (
            pd.Series(True, index=p.index)
            if channel == "all"
            else p.channel.eq(channel)
        )
        subset = known & valid & mask
        n = subset.sum()
        agree = (truth[subset] == labels[subset]).sum()
        agreement.append(
            dict(
                channel=channel,
                scenario=scenario,
                joint=n,
                agree=agree,
                rate=agree / n if n else None,
                decided=(mask & valid).sum(),
                added=(mask & valid & ~known).sum(),
            )
        )
        if channel == "BHZ":
            continue
        criterion = channel + " agreement" + suffix
        if not n:
            checks.append(
                dict(
                    criterion=criterion,
                    limit="≥90%",
                    observed=None,
                    verdict="not run",
                    reason="No jointly decided picks",
                )
            )
        else:
            check(
                criterion,
                "≥90%",
                agree / n,
                agree / n >= 0.9,
                f"{agree}/{n} both decided",
            )
pd.DataFrame(agreement).to_csv(out / "agreement.csv", index=False)
pd.DataFrame(agreement).query("channel=='all'")[
    ["scenario", "decided", "added", "joint"]
].to_csv(fig / "coverage.csv", index=False)
depth, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = seis.LayeredModel(depth_min=depth, vp=vp, vs=vp / 1.73)
ref = pd.read_csv(
    data / "selected_mechanisms.txt",
    sep=r"\s+",
    header=None,
    usecols=[6, 11, 12, 13, 14, 15, 16, 17, 18, 20],
)
ref.columns = [
    "id",
    "strike",
    "dip",
    "rake",
    "fault_unc",
    "aux_unc",
    "count",
    "misfit",
    "ratios",
    "quality",
]
ref = ref.set_index("id")
options = dict(
    bad_fraction=0.05,
    max_station_distance=120000,
    max_takeoff_gap=90,
    max_azimuthal_gap=360,
    n_trials=30,
    settings=dict(dang=5, cangle=45, prob_max=0.1),
)
angles = pd.DataFrame(index=ref.index)
for name, suffix, labels in [
    ("control", "", truth),
    ("automatic", "", default.polarity),
    ("automatic", suffix_own, own.polarity),
    ("restricted", "", default.polarity.where(known, "undecidable")),
    ("restricted", suffix_own, own.polarity.where(known, "undecidable")),
]:
    key = name + "_own_uncertainty" if suffix else name
    picks = t.picks.copy()
    picks.loc[p.index, "polarity"] = labels
    cat = hash.focal_mechanisms(t.replace(picks=picks), inv, model, **options).catalog
    fm = cat.focal_mechanisms.query("preferred").copy()
    fm.index = fm.event_id.str.split("=").str[-1].astype(int)
    joint = ref.join(
        fm[
            [
                "strike_1",
                "dip_1",
                "rake_1",
                "quality",
                "misfit",
                "station_polarity_count",
            ]
        ],
        suffixes=("", "_seis"),
    )
    joint["rotation"] = [
        source.kagan_angle(r.strike, r.dip, r.rake, r.strike_1, r.dip_1, r.rake_1)
        if pd.notna(r.strike_1)
        else np.nan
        for r in joint.itertuples()
    ]
    joint.to_csv(out / f"{key}.csv")
    angles[key] = joint.rotation
    stats[key] = dict(
        median=joint.rotation.median(),
        within=(joint.rotation <= 35).sum(),
        solutions=joint.rotation.count(),
        polarities=joint.station_polarity_count.sum(),
    )
    check(
        name + " solutions" + suffix,
        "37",
        joint.rotation.count(),
        joint.rotation.count() == 37,
        "Preferred mechanisms joined by event ID",
    )
for name, med, count in [("control", 25, 30), ("automatic", 35, 25)]:
    variants = [("", stats[name])]
    if name == "automatic":
        variants.append((suffix_own, stats["automatic_own_uncertainty"]))
    for suffix, s in variants:
        check(
            name + " median" + suffix,
            f"≤{med}°",
            s["median"],
            s["median"] <= med,
            "Minimum rotation to SCSN",
        )
    for suffix, s in variants:
        check(
            name + " within 35°" + suffix,
            f"≥{count}/37",
            s["within"],
            s["within"] >= count,
            "Events in range",
        )
for suffix, key in [("", "automatic"), (suffix_own, "automatic_own_uncertainty")]:
    diff = stats[key]["median"] - stats["control"]["median"]
    check(
        "Median increase" + suffix, "≤10°", diff, diff <= 10, "Automatic minus control"
    )
angles.to_csv(fig / "rotations.csv", index=False)
# The default's mechanisms on the events that the picks' own uncertainties give one for, too.
stats["automatic"]["median_same_events"] = angles.automatic[
    angles.automatic_own_uncertainty.notna()
].median()
stats["catalog_with_ratios"] = int((ref.ratios > 0).sum())
stats["sensitivity_check"] = dict(dip=-90, negative=0)
stats["settings"] = options | dict(vp_vs=1.73)
save("summary.json", stats)
save("acceptance.json", checks)

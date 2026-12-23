# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Blind the analyst labels, measure first motions and compare HASH before and after the warning."""

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

import seis
from seis import core, pick, source
import seis.io as sio
import seis.source.hash as hash
from seis.core import velocity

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
with warnings.catch_warnings(record=True) as messages:
    warnings.simplefilter("always")
    measured = pick.polarity(spool, p)
for message in messages:
    warnings.showwarning(
        message.message, message.category, message.filename, message.lineno
    )
advice = [
    str(m.message) for m in messages if m.category.__name__ == "PickUncertaintyWarning"
]
assert measured.resource_id.equals(p.resource_id)
keys = ["network", "station", "location", "channel"]
audit = measured[keys + ["time", "polarity", "p_up", "p_down"]].copy()
audit["event"] = p.event_id.str.split("=").str[-1]
audit["analyst"] = truth
audit["id"] = audit[keys].agg(".".join, axis=1)
inventory_ids = set(core.channel_table(inv)[keys].agg(".".join, axis=1))
audit["metadata"] = audit.id.isin(inventory_ids)
audit["waveform"] = audit.id.isin(spool.get_channels().seed_id)
audit.to_csv(out / "polarity.csv", index=False)
audit[~audit.metadata].to_csv(out / "missing.csv", index=False)
known = truth.isin(["positive", "negative"])
automatic = measured.polarity.isin(["positive", "negative"])
stats = dict(
    channel_epochs=len(channels),
    reversals=0,
    missing=int((~audit.metadata).sum()),
    missing_ids=audit[~audit.metadata].id.unique().tolist(),
    analyst=truth.value_counts().to_dict(),
    automatic_labels=measured.polarity.fillna("unmeasured").value_counts().to_dict(),
    added=int((~known & automatic).sum()),
)
# Change only onset-time uncertainty. Keep every analyst pick time and the Pugh threshold.
probe = pick.polarity(spool, p, pick_uncertainty=0.01)
assert probe.resource_id.equals(p.resource_id)
audit[["polarity", "p_up", "p_down"]] = probe[["polarity", "p_up", "p_down"]]
audit.to_csv(out / "polarity_after_warning.csv", index=False)
stats["warning"] = advice
decided = probe.polarity.isin(["positive", "negative"])
stats["after_warning"] = dict(
    measured=probe.p_up.count(),
    sigma=0.01,
    decided=decided.sum(),
    added=(decided & ~known).sum(),
    joint=(decided & known).sum(),
    agree=(decided & known & probe.polarity.eq(truth)).sum(),
)
stats["coverage"] = dict(
    picks=len(p),
    measured=measured.p_up.count(),
    automatic=automatic.sum(),
    default_probability=pick.DEFAULTS["polarity"]["min_probability"],
)
after = " (after the warning)"
scenarios = [("", measured.polarity, automatic), (after, probe.polarity, decided)]
agreement = []
for channel in ["HHZ", "EHZ", "HNZ", "all", "BHZ"]:
    for suffix, labels, valid in scenarios:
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
                scenario="after warning" if suffix else "default",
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
model = velocity.layered_model(depth, vp, vp / 1.73)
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
angles = pd.DataFrame(index=ref.index)
for name, suffix, labels in [
    ("control", "", truth),
    ("automatic", "", measured.polarity),
    ("automatic", after, probe.polarity),
    ("restricted", "", measured.polarity.where(known, "undecidable")),
    ("restricted", after, probe.polarity.where(known, "undecidable")),
]:
    key = name + "_after_warning" if suffix else name
    picks = t.picks.copy()
    picks.loc[p.index, "polarity"] = labels
    events = core.EventTables(**{**t.as_dict(), "picks": picks})
    cat = hash.focal_mechanisms(
        events,
        inv,
        model,
        bad_fraction=0.05,
        max_station_distance=120000,
        max_takeoff_gap=90,
        max_azimuthal_gap=360,
        n_trials=30,
        grid_spacing=5,
        cutoff_angle=45,
        min_multiple_probability=0.1,
    )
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
        variants.append((after, stats["automatic_after_warning"]))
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
for suffix, key in [("", "automatic"), (after, "automatic_after_warning")]:
    diff = stats[key]["median"] - stats["control"]["median"]
    check(
        "Median increase" + suffix, "≤10°", diff, diff <= 10, "Automatic minus control"
    )
angles.to_csv(fig / "rotations.csv", index=False)
stats["catalog_with_ratios"] = int((ref.ratios > 0).sum())
stats["sensitivity_check"] = dict(dip=-90, negative=0)
stats["settings"] = dict(
    bad_fraction=0.05,
    max_station_distance=120000,
    max_takeoff_gap=90,
    max_azimuthal_gap=360,
    n_trials=30,
    grid_spacing=5,
    cutoff_angle=45,
    min_multiple_probability=0.1,
    vp_vs=1.73,
)
save("summary.json", stats)
save("acceptance.json", checks)

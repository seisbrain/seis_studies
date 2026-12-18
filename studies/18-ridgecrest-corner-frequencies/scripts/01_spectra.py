# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Reproduce the specified component selection and compare Brune fits."""

import json
from pathlib import Path
import pandas as pd

import seis
import seis.io as sio
from seis import source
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


data = STUDY / "data/ridgecrest-source"
catalog = sio.read_events(data / "events.xml")
inv = seis.read_inventory(data / "stations.xml")
raw = seis.read(data / "waveforms.mseed")
qc = source.clipped_traces(raw)
qc.to_csv(out / "clipping.csv", index=False)
vel = raw.remove_response(inv, output="VEL", pre_filt=(0.1, 0.2, 35, 45))
model = velocity.layered_model([0], [6000], [3500])
p = "B916 B917 B918 CCA CCC CGO CLC CWC DAW DTP JRC2 ISA".split()
components = {
    "P": {s: "Z" for s in p},
    "S": dict(
        B916="2",
        B917="1",
        B921="12",
        CWC="E",
        ISA="N",
        JRC2="EN",
        LRL="E",
        SRT="N",
        TEH="EN",
    ),
}
events = ["38471103", "38483215"]
mw_ref = [3.35, 3.15]
ranges = {
    "S": [(3.0, 12.1), (3.5, 7.6)],
    "P": [(3.2, 14.2), (3.7, 10.3)],
    "kappa": [(3.04, 5.5), (2.8, 4.9)],
}
stations = []
averages = []
for phase, selection in components.items():
    subset = seis.Stream(
        [
            tr
            for tr in vel
            if tr.stats.channel[-1] in selection.get(tr.stats.station, "")
        ]
    )
    spec = source.spectra(
        catalog,
        subset,
        phase=phase,
        window_length=5,
        noise_pre_time=6,
        signal_pre_time=1,
        freq_min=0.5,
        freq_max=30,
    )
    fits = source.fit_spectra(
        catalog, inv, model, spec, density=2700, free_surface=2, n=2, gamma=1
    )
    used = source.averaged_fits(fits)
    used["components"] = used.station.map(selection)
    used["event_id"] = used.event_id.str.split("=").str[-1]
    stations.append(used)
    for row in source.source_parameters(fits).itertuples():
        event = row.event_id.split("=")[-1]
        k = 0.32 if phase == "P" else 0.21
        radius = k * 3500 / row.fc
        m0 = source.seismic_moment(row.mw)
        count = (
            used.loc[used.event_id.eq(event) & used.fc_used, "components"]
            .str.len()
            .sum()
        )
        averages.append(
            dict(
                event=event,
                phase=phase,
                mw=row.mw,
                fc=row.fc,
                t_star=row.t_star,
                mw_count=row.mw_count,
                fc_count=row.fc_count,
                channels=int(count),
                k=k,
                moment=m0,
                stress_Pa=(7 / 16) * m0 / radius**3,
                study_mw=mw_ref[events.index(event)],
            )
        )
pd.concat(stations).to_csv(out / "stations.csv", index=False)
table = pd.DataFrame(averages)
table.to_csv(out / "averages.csv", index=False)
scores = table.set_index(["event", "phase"])
for i, event in enumerate(events):
    for phase in ["P", "S"]:
        mw = scores.loc[(event, phase), "mw"]
        check(
            f"{event} {phase} Mw",
            f"{mw_ref[i]} ± 0.3",
            mw,
            abs(mw - mw_ref[i]) <= 0.3,
            "Regression reference",
        )
# Shearer et al., Figure 6. These are published S corners, including
# station corrections for SSPEC. The local first pass is a separate test.
published = pd.DataFrame({"sspec": [3.8, 3.5], "spar": [4.4, 3.9]}, index=events)
plot = []
comparison = []
for key in ["S", "P", "kappa"]:
    phase = "S" if key == "kappa" else key
    for event, (lo, hi) in zip(events, ranges[key]):
        fc = scores.loc[(event, phase), "fc"]
        check(
            f"{event} SPAR/SSPEC S corner"
            if key == "kappa"
            else f"{event} {key} corner",
            f"{lo}–{hi} Hz",
            fc,
            lo <= fc <= hi,
            "SPAR/SSPEC envelope" if key == "kappa" else "Published method range",
        )
        row = dict(event=event, group=key, low=lo, high=hi, fc=fc)
        if key == "kappa":
            row.update(published.loc[event].to_dict())
            comparison.append(row)
        else:
            plot.append(row)
bench = pd.DataFrame(comparison)
bench.to_csv(fig / "published_s.csv", index=False)
for method in ("sspec", "spar"):
    values = bench[["fc", method]]
    bench[method + "_factor"] = values.max(axis=1) / values.min(axis=1)
bench["envelope_verdict"] = [
    "met" if r.low <= r.fc <= r.high else "missed" for r in bench.itertuples()
]
bench.to_csv(out / "published_s.csv", index=False)
for event in events:
    for phase, limit in [("S", 6), ("P", 8)]:
        row = scores.loc[(event, phase)]
        check(
            f"{event} {phase} channels",
            f"≥{limit}",
            int(row.channels),
            row.channels >= limit,
            f"{int(row.fc_count)} instrument fits used for fc",
        )
pd.DataFrame(plot).to_csv(fig / "corners.csv", index=False)
save(
    "ratios.json",
    {
        phase: scores.loc[(events[0], phase), "fc"]
        / scores.loc[(events[1], phase), "fc"]
        for phase in components
    },
)
save(
    "settings.json",
    dict(
        traces=len(raw),
        clipped=qc.clipped.sum(),
        pre_filter=[0.1, 0.2, 35, 45],
        band=[0.5, 30],
        window=5,
        signal_pre=1,
        noise_pre=6,
        vp=6000,
        vs=3500,
        density=2700,
        free_surface=2,
        n=2,
        gamma=1,
        radiation=[source.DEFAULTS["radiation_p"], source.DEFAULTS["radiation_s"]],
        stress_factor="7/16",
        t_star_bounds=[source.DEFAULTS["t_star_min"], source.DEFAULTS["t_star_max"]],
        components=components,
        reference_methods=dict(P=5, S=10),
        factor=1.25,
        upper_bound_status=4,
    ),
)
save("acceptance.json", checks)

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Build the automatic catalog without network picks or network origins."""

from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import seis
from seis import core, locate, pick, source
from seis.core import velocity
import seis.associate.octo as octo
import seis.locate.growclust as grow
import seis.locate.hypoinverse as hypo
import seis.source.hash as hash
import seis.waveform as wf

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
DATA = STUDY / "data/lahabra-pipeline"
times = {"picking": pd.read_csv(OUT / "picking.csv").seconds.iloc[0]}
start = perf_counter()


def elapsed(stage):
    global start
    times[stage] = perf_counter() - start
    print(stage, times[stage], flush=True)
    start = perf_counter()


def origins(cat, name):
    frame = cat.origins.query("preferred")[
        [
            "event_id",
            "time",
            "latitude",
            "longitude",
            "depth",
            "method_id",
            "cluster_size",
        ]
    ]
    frame.to_csv(OUT / f"{name}.csv", index=False)


inv = seis.read_inventory(DATA / "stations.xml")
z, vp = np.loadtxt(STUDY / "data/hash/vz.socal").T * 1000
model = velocity.layered_model(z, vp, vp / 1.73)
picks = pd.read_csv(
    OUT / "picks.csv",
    keep_default_na=False,
    dtype={"location": str},
    parse_dates=["time"],
    usecols=[
        "resource_id",
        "network",
        "station",
        "location",
        "channel",
        "phase_hint",
        "time",
    ],
)
options = dict(
    depth_range=(0.0, 25000.0), min_picks=8, min_p_picks=4, min_s_picks=2, min_p_and_s_picks=2
)
events = octo.associate(picks, inv, model, **options)
origins(events, "octo")
events.picks[["event_id", "resource_id", "station", "phase_hint", "time"]].to_csv(
    OUT / "assignments.csv", index=False
)
elapsed("association")
located = hypo.locate(events, inv, model, trial_depth=6000.0)
origins(located, "hypo")
elapsed("location")
st = seis.spool(DATA / "waveforms.mseed")
windows = []
for event in core.to_catalog(located):
    # trim_to expects a single event per record.
    for phase in ("P", "S"):
        windows.extend(wf.trim_to(st, event, phase=phase, pre=2.0, post=3.0))
filtered = seis.Spool(windows).pass_filter(time=(2.0, 12.0)).load()
ct = locate.catalog_differential_times(located).assign(cc=0.0)
cc = wf.correlation_differential_times(
    located, filtered, pre=0.25, post=0.75, max_lag=0.2
)
strong = cc[cc.cc >= 0.6]
relocated = grow.relocate(
    located,
    inv,
    model,
    differential_times=pd.concat([ct, strong]),
    min_cc=0.6,
    min_good=3,
    seed=1,
)
origins(relocated, "grow")
elapsed("relocation")

verticals = [ch for net in inv.to_obspy() for sta in net for ch in sta if ch.code.endswith("Z")]
assert all(
    ch.dip == -90 and ch.response.instrument_sensitivity.value > 0 for ch in verticals
)
polar = pick.polarity(
    st.select(channel="*Z"), located, pick_uncertainty=0.02, pick_offset=0.0
)
polar.picks[["event_id", "station", "time", "phase_hint", "polarity"]].to_csv(
    OUT / "polarity.csv", index=False
)
yhs = dict(
    bad_fraction=0.05,
    max_station_distance=120000.0,
    max_takeoff_gap=90,
    max_azimuthal_gap=360,
    n_trials=30,
    grid_spacing=5.0,
    cutoff_angle=45.0,
    min_multiple_probability=0.1,
    sp_noise=0.3,
    min_observations=5,
)
solutions = hash.focal_mechanisms(polar, inv, model, **yhs)
solutions.focal_mechanisms.query("preferred")[
    [
        "event_id",
        "strike_1",
        "dip_1",
        "rake_1",
        "quality",
        "misfit",
        "station_polarity_count",
    ]
].to_csv(OUT / "hash.csv", index=False)
elapsed("mechanisms")


def velocity_records(raw, inventory, hh=False):
    good, clipped, flat = [], 0, 0
    for patch in raw:
        flat_tops = source.clipped_traces(patch).clipped.to_numpy()
        bad = flat_tops | (hh and np.abs(patch.data).max(axis=1) >= 8e6)
        clipped, flat = clipped + int(bad.sum()), flat + int(flat_tops.sum())
        if not bad.all():
            good.append(patch.select(channel=~bad))
    vel = seis.Spool(good).remove_response(
        inventory, output="VEL", pre_filt=(0.1, 0.2, 25, 35)
    )
    return vel.load(), clipped, flat


rows = []
for e in core.to_catalog(located):
    t = e.preferred_origin().time
    # The samples nearest to the ends, as ObsPy's `slice` takes them (100 Hz records).
    raw = st.select(time=tuple(np.datetime64((t + s).ns, "ns") for s in (-15.005, 45.005)))
    vel, bad, flat = velocity_records(raw, inv, hh=True)
    wa = source.wood_anderson(vel)
    ml = source.local_magnitudes(e, inv, wa)
    m = next((m for m in ml.magnitudes if m.magnitude_type == "ML"), None)
    rows.append(
        dict(
            event_id=str(e.resource_id),
            clipped=bad,
            flat=flat,
            ml=m.mag if m else None,
            stations=m.station_count if m else 0,
        )
    )
pd.DataFrame(rows).to_csv(OUT / "ml.csv", index=False)
elapsed("local_magnitude")
# Select the largest automatic ML near the strong-motion record centre.
hn = seis.spool(DATA / "waveforms_hn_mainshock.mseed")
hn_inv = seis.read_inventory(DATA / "stations_hn.xml")
record = hn.get_channels().iloc[0]
subset = located.origins.query("preferred").set_index("event_id")
inside = [
    r
    for r in rows
    if record.starttime < subset.loc[r["event_id"], "time"] < record.endtime
    and r["ml"] is not None
]
main = located.select([max(inside, key=lambda r: r["ml"])["event_id"]])
vel, clipped, _ = velocity_records(hn, hn_inv)
spec = source.spectra(main, vel, window_length=12.0, freqmin=0.3, freqmax=20.0)
fits = source.fit_spectra(main, hn_inv, model, spec)
fits.to_csv(OUT / "fits.csv", index=False)
source.source_parameters(fits).to_csv(OUT / "mw.csv", index=False)
elapsed("moment_magnitude")
(OUT / "stages.json").write_text(
    json.dumps(
        dict(
            seconds=times,
            octo=options,
            hash=yhs,
            trial_depth=6000,
            vp_vs=1.73,
            windows=len(windows),
            catalog=len(ct),
            cc=len(cc),
            strong=len(strong),
            min_cc=0.6,
            min_good=3,
            verticals=len(verticals),
            hn_clipped=clipped,
            hh_limit=8000000,
            p_sigma=0.02,
            offset=0,
            filter=[2, 12],
            correlation=[-0.25, 0.75],
            lag=0.2,
            pre_filter=[0.1, 0.2, 25, 35],
            hh=[-15, 45],
            s_window=12,
            band=[0.3, 20],
        ),
        indent=2,
    )
)

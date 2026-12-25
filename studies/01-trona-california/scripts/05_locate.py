# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Absolute location with Hypoinverse (seis.locate.hypoinverse) in the SCSN
Hadley-Kanamori model, starting from the SCSN origins."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import time, warnings
import seis.locate.hypoinverse as hypo
from common import DATUM, OUT, hk_model, inventory, load_tables, save_tables

t = load_tables("tables_clean")
inv = inventory()
model = hk_model()
t0 = time.time()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    located = hypo.locate(t, inv, model).catalog
    elapsed = time.time() - t0
import json
from seis import core

channels = core.channel_table(inv)
layers = model.to_frame()

(OUT / "settings.json").write_text(
    json.dumps(
        dict(
            seconds=elapsed,
            stations=len({(c.network, c.station) for c in channels.itertuples()}),
            channels=len(channels),
            waveform_radius_deg=0.65,
            origin_window_s=[-10, 35],
            cluster_radius_km=3,
            cluster_window_s=[-2, 6],
            section_half_width_km=[3, 4],
            min_mw_stations=3,
            layers=layers.depth_min.tolist(),
            vp=layers.vp.tolist(),
            vp_vs=1.73,
            datum=DATUM,
            minimum_waveform_mag=1.0,
            cc_band=[1.5, 15.0],
            noise=-3.0,
            bootstrap=30,
            hash_gaps=[120, 90],
            onset=0.02,
            offset=0.0,
            highpass=1.0,
            pre_filter=[0.2, 0.4, 40, 45],
            water_level=60,
            cluster_band=[2, 12],
            cluster_cc=0.7,
            cluster_lag=0.3,
            profile=145.0,
            nll_min=1.5,
        ),
        indent=2,
    )
)
print(f"hypo.locate: {len(t.events)} events in {time.time() - t0:.1f} s")
for x in w:
    print(type(x.message).__name__, str(x.message)[:300])
save_tables(located, "tables_hypo")
tab = hypo.origin_table(located)
tab.to_pickle(OUT / "hypo_origin_table.pkl")
pref = tab.query("preferred")
print(pref.method_id.str.rsplit("/", n=1).str[-1].value_counts())
print(pref.quality.value_counts().sort_index(), pref.remark.value_counts())

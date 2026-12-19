# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""HypoDD's relocation with a later seis, seis#62 (3f1b2520), on this study's inputs: does its fix of
the weights once cross-correlation data count in full (seis#37) bring seis to the original hypoDD?

    python -I scripts/checks/hypodd_seis62.py SEIS_SRC

SEIS_SRC is the `src` folder of a seis checkout at 3f1b2520 with its extension built in place. Run it
after scripts/45_oracle_hypodd.py with the working tables kept (KEEP_TABLES=1). The differential times
are the study's (seis bbe14a0's ph2dt rows and correlation times), so only the relocation changes; the
original's locations come from results/oracle_hypodd_events.csv. Writes results/oracle_hypodd_seis62.json."""

import json
import sys
import warnings
from pathlib import Path

SRC = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(SRC), str(Path(__file__).resolve().parents[1])]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seis  # noqa: E402
import seis.locate.hypodd as hdd  # noqa: E402
from common import OUT, comcat_id, hk_model, inventory, load_tables, xy  # noqa: E402

assert Path(seis.__file__).is_relative_to(SRC), seis.__file__
warnings.simplefilter("ignore")
located, inv, model = load_tables("tables_hypo"), inventory(), hk_model()
ph = pd.read_pickle(OUT / "dt_ph2dt.pkl")
cc, null = pd.read_pickle(OUT / "dt_cc.pkl"), pd.read_pickle(OUT / "dt_cc_null.pkl")
threshold = {p: float(null[null.phase == p].cc.quantile(0.99)) for p in ("P", "S")}
good = cc[cc.cc >= cc.phase.astype(str).map(threshold)].drop(columns=["lag", "n_components"], errors="ignore")
out = hdd.relocate_tables(located, inv, model, differential_times=pd.concat([ph, good], ignore_index=True),
                          iterations=hdd.DEFAULTS["iterations_both"])
out = out[out.relocated]
mine = out.set_index(out.event_id.map(comcat_id))[["latitude", "longitude", "depth"]]
kept = pd.read_csv(OUT / "oracle_hypodd_events.csv", index_col="event_id")


def side(name):
    t = kept[[f"{c} ({name})" for c in mine.columns]].dropna()
    return t.set_axis(mine.columns, axis=1)


def compare(a, b):
    """The two sets of relocated events, and the distances between the events in both."""
    both = a.index.intersection(b.index)
    xa, ya = xy(a.latitude[both], a.longitude[both])
    xb, yb = xy(b.latitude[both], b.longitude[both])
    d = pd.DataFrame(dict(horizontal_m=np.hypot(xa - xb, ya - yb) * 1000, depth_m=(a.depth[both] - b.depth[both]).abs()),
                     index=both)
    far = d[(d.horizontal_m > 200) | (d.depth_m > 1000)].sort_values("horizontal_m")
    return dict(relocated=len(a), against_relocated=len(b), both=len(both),
                **{f"{q}_{c}": float(d[c].quantile(p)) for c in d for q, p in (("median", 0.5), ("p90", 0.9), ("p99", 0.99), ("largest", 1))},
                over_200m_horizontally=int((d.horizontal_m > 200).sum()), over_1km_in_depth=int((d.depth_m > 1000).sum()),
                far_events={k: [round(float(v), 1) for v in r] for k, r in zip(far.index, far.to_numpy())})


original = side("original")
rows = hdd.ph2dt_differential_times(located, inv)  # as scripts/09_hypodd_ct.py
report = dict(seis="3f1b2520 (seis#62)", cutoffs="none: WDCC and WDCT are off in every iteration set",
              against_original={"seis bbe14a0": compare(side("seis"), original), "seis#62": compare(mine, original)},
              seis62_against_bbe14a0=compare(mine, side("seis")), ph2dt_rows=len(rows),
              ph2dt_pairs=len(rows[["event_id_1", "event_id_2"]].drop_duplicates()))
(OUT / "oracle_hypodd_seis62.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))

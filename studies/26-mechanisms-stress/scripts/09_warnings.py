# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Do seis's warnings name the bad results? The first draw again, with its warnings kept.

HASH: which events its warnings name, and whether any of these has a mechanism.
ISOLA: which warnings name an event, beside how far its moment tensor is from the truth; `bad` is
an angle above the median of the 20 events.
SATSI: how many warnings the stresses of both volumes give.

Writes results/warnings.csv and results/warnings_isola.csv (event by event).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import angles  # noqa: E402
import case  # noqa: E402
import truth  # noqa: E402
import user  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
RESULTS = STUDY / "results"
KEYS = ["strike", "dip", "rake"]
DRAW = 1
events, located = truth.events(DRAW), truth.located(DRAW, truth.events(DRAW))
picks = truth.measured(DRAW, truth.arrivals(events))
true = events.set_index("event")
rows = []


def named(events):
    """The classes of the warnings since the last call, how many there are, and the events that each class names."""
    out = {}
    for name, text in user.CAUGHT:
        out.setdefault(name, [0, set()])
        out[name][0] += 1
        out[name][1] |= {e for e in events if e in text}
    user.CAUGHT.clear()
    return out


# --- HASH --------------------------------------------------------------------------------------------
for stations in case.NETWORKS:
    for way, use in (("polarities", False), ("ratios", True)):
        found = user.mechanisms(located, picks[picks.station.isin(case.STATIONS.station[:stations])], use_ratios=use)
        for name, (count, those) in named(events.event).items():
            rows.append(dict(program="HASH", stations=stations, way=way, results=len(found), warning=name, warnings=count, events_named=len(those), named_with_a_result=len(those & set(found.event))))

# --- ISOLA -------------------------------------------------------------------------------------------
large = events.mw.notna()
records, green = np.load(STUDY / "data" / f"records-{DRAW}.npz")["records"], user.store()
user.CAUGHT.clear()
each = []
for way, options in user.TENSOR_WAYS.items():
    found = user.tensors(located[large], records, events.time[large], green, **options)
    e = true.loc[found.event]
    one = pd.DataFrame(dict(way=way, event=found.event, error=angles.kagan(found[KEYS].T.to_numpy(), e[KEYS].T.to_numpy()), depth_off=found.depth.to_numpy() - e.depth.to_numpy(),
                            depth_error=found.depth_error, variance_reduction=found.variance_reduction))
    those = named(found.event)
    one["warnings"] = [" ".join(sorted(n for n, (_, names) in those.items() if event in names)) for event in one.event]
    for name, (count, names) in those.items():
        bad = one.event[one.error > one.error.median()]
        is_named = one.event.isin(names)
        rows.append(dict(program="ISOLA", stations=12, way=way, results=len(found), warning=name, warnings=count, events_named=len(names), named_with_a_result=int(is_named.sum()),
                         named_and_bad=int(bad.isin(names).sum()), median_named=one.error[is_named].median(), median_not_named=one.error[~is_named].median()))
    each.append(one)
pd.concat(each).to_csv(RESULTS / "warnings_isola.csv", index=False, float_format="%.4g")

# --- SATSI -------------------------------------------------------------------------------------------
side = located.set_index("event").x.lt(0).map({True: "west", False: "east"})
found = pd.concat([pd.read_parquet(RESULTS / f"{name}.parquet").query("draw == @DRAW") for name in ("mechanisms", "tensors")])
for (way, stations), m in found.groupby(["way", "stations"], sort=False):
    volume = m.event.map(side)
    for v in case.VOLUMES.volume:
        for options in user.STRESS_WAYS.values():
            user.stress(m[volume == v], **options)
    user.stress_field(m, volume)
    those = named(events.event)
    rows += [dict(program="SATSI", stations=stations, way=way, results=5, warning=name, warnings=count, events_named=len(names)) for name, (count, names) in (those or {"": (0, ())}).items()]
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "warnings.csv", index=False, float_format="%.4g")
print(table.to_string(index=False), pd.concat(each).to_string(index=False), sep="\n")

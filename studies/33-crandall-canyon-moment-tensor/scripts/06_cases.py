# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""How the made-up events come out, kind by kind: which signs tell a collapse from an earthquake?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
from case import ELEMENTS, OUT  # noqa: E402
from invert import angle, shape  # noqa: E402
from others import PAPER, TENSORS  # noqa: E402
from seis import source  # noqa: E402

# Two signs of a collapse. k below CLOSING, about halfway from a double couple, 0, to the crack, -0.57: laid down before
# the made-up events were run. A gain above GAIN points: drawn after their results with the paper's model were seen, not
# moved after those with the two others
CLOSING, GAIN = -0.25, 5.0
KINDS = {"closing crack at 1 km": "cracks", "earthquake at 1 km": "earthquakes_1_km",
         "earthquake at 9 km": "earthquakes_9_km"}


def signs(table, by):
    """Shares (%) and middle values of the solutions of a table."""
    table = table.assign(closing=table["k"] < CLOSING, gaining=table["gain"] > GAIN, shallow=table["depth"] <= 2000, down=table["highest"] < 0,
                         no_quake=table["double_couple"] < 0.7)
    out = table.groupby(by, sort=False).agg(
        events=("k", "size"), closing=("closing", "mean"), gaining=("gaining", "mean"), all_down=("down", "mean"), shallow=("shallow", "mean"),
        dc_under_70=("no_quake", "mean"), depth=("depth", "median"),
        k=("k", "median"), k_low=("k", lambda x: x.quantile(0.05)), k_high=("k", lambda x: x.quantile(0.95)),
        t=("t", "median"), double_couple=("double_couple", "median"), fit=("fit", "median"),
        gain=("gain", "median"), gain_least=("gain", "min"), gain_low=("gain", lambda x: x.quantile(0.05)),
        gain_high=("gain", lambda x: x.quantile(0.95)), gain_most=("gain", "max"),
        mw=("mw", "median"), mw_low=("mw", lambda x: x.quantile(0.05)),
        mw_high=("mw", lambda x: x.quantile(0.95)))
    shares = ["closing", "gaining", "all_down", "shallow", "dc_under_70", "double_couple"]
    out[shares] *= 100
    return out.reset_index()


def with_gain(table, by):
    """`gain`: how many points of % more the free tensor explains than the best one without a volume change, each at
    its best depth, in the same model."""
    fits = table.pivot_table(index=by, columns="mode", values="fit")
    return table.join((fits["full"] - fits["deviatoric"]).rename("gain"), on=by)


made = with_gain(pd.read_csv(OUT / "made_up.csv"), ["kind", "earth", "event_id", "model"])
signs(made, ["kind", "earth", "mode", "model"]).to_csv(OUT / "cases.csv", index=False)

# The same run with every model but the right one: how many events show a sign in all of them?
RIGHT = {"the model": 0.0, "5 % slower": -0.05, "5 % faster": 0.05}
free = made[made["mode"] == "full"].assign(
    closing=lambda d: d["k"] < CLOSING, gaining=lambda d: d["gain"] > GAIN, all_down=lambda d: d["highest"] < 0,
    dc_under_70=lambda d: d["double_couple"] < 0.7)
wrong = free[free["model"] != free["earth"].map(RIGHT)]
every = wrong.groupby(["kind", "earth", "event_id"], sort=False)[["closing", "gaining", "all_down", "dc_under_70"]].all()
# And the largest gain that one of them has in all of them
least = wrong.groupby(["kind", "earth", "event_id"], sort=False)["gain"].min().groupby(["kind", "earth"], sort=False).max()
(100 * every.groupby(["kind", "earth"], sort=False).mean()).assign(gain_in_all=least).reset_index().round(4).to_csv(
    OUT / "in_wrong_models.csv", index=False)

# The two signs side by side: of 100 events of each kind, how many does each take for a collapse?
rows = []
for models, table in {"the paper's": free[free["model"] == 0], "every wrong one": every.reset_index()}.items():
    signs_of = {"k": table["closing"], "gain": table["gaining"], "both": table["closing"] & table["gaining"],
                "either": table["closing"] | table["gaining"]}
    for sign, shown in signs_of.items():
        counts = shown.groupby([table["earth"], table["kind"]], sort=False).sum().unstack()
        rows.append(counts.rename(columns=KINDS)[list(KINDS.values())].reset_index().assign(models=models, sign=sign))
pd.concat(rows)[["models", "earth", "sign", *KINDS.values()]].to_csv(OUT / "signs.csv", index=False)

# And with the paper's model, each at the cutoff that lets the same number of the 200 earthquakes through
rows = []
for earth, table in free[free["model"] == 0].groupby("earth", sort=False):
    crack = table["kind"] == "closing crack at 1 km"
    for false in [n for n in (0, 5, 10, 20, 36) if n < (~crack).sum()]:
        k, gain = table["k"][~crack].sort_values().iloc[false], table["gain"][~crack].sort_values().iloc[-1 - false]
        rows.append({"earth": earth, "earthquakes": false, "k": k, "cracks_by_k": (table["k"][crack] < k).sum(),
                     "gain": gain, "cracks_by_gain": (table["gain"][crack] > gain).sum()})
pd.DataFrame(rows).round(4).to_csv(OUT / "cutoffs.csv", index=False)

# The real events: each solution against the paper's tensor, and the spread with half of the stations
PLANE = ["strike_1", "dip_1", "rake_1"]
rows = []
for event_id, m in TENSORS.items():
    parts = source.decompose_moment_tensor(m[None]).iloc[0]
    rows.append({"event_id": event_id, "mode": "paper", "depth": PAPER.loc[event_id, "depth"], **shape(m),
                 "mw": source.moment_magnitude(parts["scalar_moment"]), "double_couple": parts["double_couple"],
                 "fit": PAPER.loc[event_id, "fit"], **dict(zip(ELEMENTS, m, strict=True))})
real = with_gain(pd.concat([pd.read_csv(OUT / "solutions.csv"), pd.DataFrame(rows)]), ["event_id", "model"])
planes = source.decompose_moment_tensor(real[ELEMENTS].to_numpy())
theirs = source.decompose_moment_tensor(np.array([TENSORS[e] for e in real["event_id"]]))
real = real.assign(
    mw_bowers_hudson=source.moment_magnitude(real["m0_bowers_hudson"].to_numpy()),
    angle_to_paper=[angle(m, TENSORS[e]) for e, m in zip(real["event_id"], real[ELEMENTS].to_numpy(), strict=True)],
    kagan_to_paper=source.kagan_angle(*planes[PLANE].to_numpy().T, *theirs[PLANE].to_numpy().T))
real[["event_id", "mode", "model", "depth", "shift", "k", "t", "highest", "double_couple", "mw", "mw_bowers_hudson", "fit", "gain", "angle_to_paper", "kagan_to_paper"]].to_csv(
    OUT / "real_events.csv", index=False)

halves = pd.read_csv(OUT / "halves.csv")
halves.groupby("event_id")[["depth", "k", "t", "highest", "double_couple", "mw", "fit"]].quantile(
    [0, 0.05, 0.5, 0.95, 1]).rename_axis(["event_id", "share"]).reset_index().to_csv(OUT / "halves_spread.csv", index=False)

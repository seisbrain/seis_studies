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

CLOSING = -0.25  # k below it: taken for a collapse. About halfway from a double couple, 0, to the crack, -0.57


def signs(table, by):
    """Shares (%) and middle values of the solutions of a table."""
    table = table.assign(closing=table["k"] < CLOSING, shallow=table["depth"] <= 2000, down=table["highest"] < 0,
                         no_quake=table["double_couple"] < 0.7)
    out = table.groupby(by, sort=False).agg(
        events=("k", "size"), closing=("closing", "mean"), all_down=("down", "mean"), shallow=("shallow", "mean"),
        dc_under_70=("no_quake", "mean"), depth=("depth", "median"),
        k=("k", "median"), k_low=("k", lambda x: x.quantile(0.05)), k_high=("k", lambda x: x.quantile(0.95)),
        t=("t", "median"), double_couple=("double_couple", "median"), fit=("fit", "median"),
        gain=("gain", "median"), gain_least=("gain", "min"), gain_low=("gain", lambda x: x.quantile(0.05)),
        gain_high=("gain", lambda x: x.quantile(0.95)), gain_most=("gain", "max"),
        mw=("mw", "median"), mw_low=("mw", lambda x: x.quantile(0.05)),
        mw_high=("mw", lambda x: x.quantile(0.95)))
    shares = ["closing", "all_down", "shallow", "dc_under_70", "double_couple"]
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
right = made["earth"].map({"the model": 0.0, "5 % slower": -0.05, "5 % faster": 0.05})
wrong = made[(made["mode"] == "full") & (made["model"] != right)].assign(
    closing=lambda d: d["k"] < CLOSING, all_down=lambda d: d["highest"] < 0,
    dc_under_70=lambda d: d["double_couple"] < 0.7)
every = wrong.groupby(["kind", "earth", "event_id"], sort=False)[["closing", "all_down", "dc_under_70"]].all()
(100 * every.groupby(["kind", "earth"], sort=False).mean()).reset_index().to_csv(
    OUT / "in_wrong_models.csv", index=False)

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
real[["event_id", "mode", "model", "depth", "shift", "k", "t", "highest", "double_couple", "mw", "mw_error",
      "depth_error", "mw_bowers_hudson", "fit", "gain", "angle_to_paper", "kagan_to_paper"]].to_csv(
    OUT / "real_events.csv", index=False)

halves = pd.read_csv(OUT / "halves.csv")
halves.groupby("event_id")[["depth", "k", "t", "highest", "double_couple", "mw", "fit"]].quantile(
    [0, 0.05, 0.5, 0.95, 1]).rename_axis(["event_id", "share"]).reset_index().to_csv(OUT / "halves_spread.csv", index=False)

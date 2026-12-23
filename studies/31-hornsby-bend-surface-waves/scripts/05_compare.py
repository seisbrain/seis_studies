# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The curves against each other and the published ones, and the profiles against the paper's and
the borehole's.

results/curve_accuracy.csv, defaults.csv, clipping.csv, profile_accuracy.csv.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402

three = importlib.import_module("03_curves")

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
PUBLISHED = pd.read_csv(HERE / "published_curves.csv")
KEYS = ["array", "mode", "frequency"]


def beside(curves, other, on=KEYS):
    """`curves` with the velocity and std of `other` at the same frequencies, and how far off (%)."""
    curves, other = (t.assign(frequency=t.frequency.round(2)) for t in (curves, other))
    both = curves.merge(other, on=on, suffixes=("", "_other"))
    return both.assign(off=100 * (both.velocity / both.velocity_other - 1))


def curve_accuracy(curves, picks):
    rows = []
    each = pd.to_numeric(curves.shots, errors="coerce")  # how many; none where all are picked at once
    curves = curves.assign(enough=each >= case.PAPERS_LEAST)
    curves = curves.assign(shots=np.where(curves.shots == "all", "all at once", "each, then the mean"))
    for (shots, way, array, mode), mine in curves.groupby(["shots", "way", "array", "mode"], sort=False):
        row = dict(shots=shots, way=way, array=array, mode=mode, frequencies=len(mine), first=mine.frequency.min(), last=mine.frequency.max(),
                   shortest_wave=(mine.velocity / mine.frequency).min(),
                   shortest_wave_5_shots=(mine.velocity / mine.frequency)[mine.enough].min(),
                   scatter_percent=(100 * mine["std"] / mine.velocity).median())
        theirs = beside(mine, PUBLISHED)
        row |= dict(published=len(PUBLISHED.query("array == @array and mode == @mode")), in_common=len(theirs),
                    median_size=theirs.off.abs().median(), mean_size=theirs.off.abs().mean(), mean_off=theirs.off.mean(), largest=theirs.off.abs().max(),
                    inside_twice_std=int((np.abs(theirs.velocity - theirs.velocity_other) < 2 * theirs.std_other).sum()),
                    median_over_shots=(100 * (theirs["median"] / theirs.velocity_other - 1)).abs().median())
        if array != "geophones":
            line = beside(mine, curves[(curves.shots == shots) & (curves.way == way) & (curves.array == "geophones")], on=["mode", "frequency"])
            row |= dict(with_geophones=len(line), geophones_mean_size=line.off.abs().mean(), geophones_mean_off=line.off.mean(), geophones_largest=line.off.abs().max())
            if shots != "all at once":  # the same over the shots that both lines have
                alone = picks[(picks.way == way) & (picks["mode"] == mode)]
                same = three.over_shared_shots(alone[alone.array == array], alone[alone.array == "geophones"])
                row |= dict(same_shots=len(same), same_shots_mean_size=same.off.mean(), same_shots_largest=same.off.max())
        rows.append(row)
    return pd.DataFrame(rows).round(2)


def defaults(picks):
    """What the two calls without options give: on which ridge, and how short the waves."""
    runs = pd.read_csv(RESULTS / "runs.csv").query("way == 'defaults' and source != 'all'")
    rows = []
    for (array, source, offset), run in runs.groupby(["array", "source", "offset"], sort=False):
        mine = picks[(picks.way == "defaults") & (picks.array == array) & (picks.source == source) & (picks.offset == offset)]
        far = {mode: beside(mine.drop(columns="mode"), PUBLISHED[PUBLISHED["mode"] == mode], on=["array", "frequency"]).off.abs().median() for mode in range(3)}
        far = {m: v for m, v in far.items() if v == v}
        mode = min(far, key=far.get) if far else None
        rows.append(dict(array=array, source=source, offset=offset, picks=int(run.picks.iloc[0]), shortest_wave=run.shortest.iloc[0],
                         nearest_published_mode=mode, off_percent=far.get(mode), warnings=run.warnings.iloc[0]))
    out = pd.DataFrame(rows).round(2).astype({"nearest_published_mode": "Int64"})
    return out


def clipping(picks):
    """The geophones' picks against the cables', shot by shot, beside how much of the geophones' records
    is clipped. The cables' records were not checked."""
    mine = picks[picks.way == "guided, amplitudes"]
    keys = ["source", "offset", "mode", "frequency"]
    cable = mine[mine.array != "geophones"].groupby(keys, sort=False).velocity.mean().reset_index()
    both = mine[mine.array == "geophones"].merge(cable, on=keys, suffixes=("", "_cable"))
    both["off"] = 100 * (both.velocity / both.velocity_cable - 1)
    held = pd.read_csv(RESULTS / "records.csv").query("array == 'geophones'")
    rows = []
    for shot in held.itertuples():
        off = both[(both.source == shot.source) & (both.offset == shot.offset)].off
        rows.append(dict(source=shot.source, offset=shot.offset, clipped_percent=shot.clipped_percent, clipped_to=shot.clipped_to,
                         values=len(off), median_size=off.abs().median(), over_5_percent=int((off.abs() > 5).sum())))
    groups = pd.DataFrame(rows).assign(group=lambda t: np.select([t.clipped_percent == 0, t.clipped_percent < 5], ["none", "under 5 %"], "over 5 %"))
    joined = both.merge(groups[["source", "offset", "group"]], on=["source", "offset"])
    for name, t in joined.groupby("group", sort=False):
        rows.append(dict(source=f"clipped: {name}", values=len(t), median_size=t.off.abs().median(), over_5_percent=int((t.off.abs() > 5).sum())))
    return pd.DataFrame(rows).round(2).astype({"offset": "Int64"})


def profile_accuracy():
    layers = pd.read_csv(RESULTS / "profiles.csv")
    paper, hole = pd.read_csv(HERE / "published_vs.csv"), pd.read_csv(HERE / "borehole.csv")
    depth = np.arange(1.0, 20.01, 0.5)
    truth = {"paper": np.interp(depth, paper.depth, paper.vs), "borehole": hole.vs.to_numpy(float)[np.searchsorted(hole.top, depth, side="right") - 1]}

    def against(what, vs, uncertainty=None):
        for name, t in truth.items():
            if what["curves"] == name:
                continue
            ratio = vs / t
            row = what | dict(against=name, median_size=100 * np.median(np.abs(ratio - 1)), mean_off=100 * np.mean(ratio - 1),
                              worst_factor=np.exp(np.abs(np.log(ratio)).max()), worst_at=depth[np.abs(np.log(ratio)).argmax()],
                              within_factor_1_2=np.mean(np.abs(np.log(ratio)) <= np.log(1.2)))
            if uncertainty is not None:
                row |= dict(inside_uncertainty=np.mean(np.abs(vs - t) < uncertainty), slowest_below_10_m=vs[depth > 10].min())
            rows.append(row)

    rows = []
    for (curves, modes, start_vp, rule, start), m in layers.groupby(["curves", "modes", "start_vp", "vp_rule", "start"], sort=False):
        k = np.searchsorted(m.top, depth, side="right") - 1
        against(dict(curves=curves, modes=modes, start_vp=start_vp, vp_rule=rule, start=start), m.vs.to_numpy()[k], m.vs_uncertainty.to_numpy()[k])
    against(dict(curves="paper"), truth["paper"])
    return pd.DataFrame(rows).round(2)


def main():
    curves, picks = pd.read_csv(RESULTS / "curves.csv", dtype={"shots": str}), pd.read_csv(RESULTS / "picks.csv")
    for name, table in (("curve_accuracy", curve_accuracy(curves, picks)), ("defaults", defaults(picks)), ("clipping", clipping(picks)),
                        ("profile_accuracy", profile_accuracy())):
        table.to_csv(RESULTS / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Measure the curves on every draw of the records.

Writes results/curves.csv, a row for each velocity, with the true one beside it, and
results/measured.csv, a row for each curve that was tried, also where nothing came out.
Keeps the stacks of the first draw for the oracles (data/stacks.npz).
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measuring  # noqa: E402
import waves  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
START = pd.Timestamp("2024-01-01")
ONE_SHOT = (500.0, 1000.0, 2000.0, 3000.0)  # how far a clean blow is from its one station
KEEP = ["velocity_type", "period", "velocity", "uncertainty", "height", "snr", "cycles_settled"]


def one_hour(site, kind, draw, hour):
    """The stacks of the line and of the pair, and in the first hour those of its first ten minutes."""
    records = waves.noise(site, kind, draw, hour)
    at = START + pd.Timedelta(hours=hour)
    whole = measuring.caught(lambda: measuring.correlations(records, at))[0]
    if hour:
        return whole, None
    ten = records[:, :round(600 * case.NOISE["rate"])]
    return whole, measuring.caught(lambda: measuring.correlations(ten, at))[0]


def from_noise(site, kind, draw):
    """Every curve of one draw of the noise: (what, minutes, table, warnings), and the stacks."""
    hours = [one_hour(site, kind, draw, h) for h in range(case.HOURS)]
    lots = {10: [hours[0][1]], 60: [hours[0][0]], 60 * case.HOURS: [h[0] for h in hours]}
    found, model = [], None
    for minutes, stacks in reversed(lots.items()):
        line, pair = zip(*stacks)
        curve, said = measuring.caught(lambda: measuring.curve_from_line(line))
        found.append(("line", minutes, curve, said))
        if model is None and len(curve):  # the best that this user has: from the longest record
            model = measuring.caught(lambda: measuring.inverted(curve, measuring.start_model(curve, "third")))[0].model
        if model is not None:
            found.append(("pair", minutes, *measuring.caught(lambda: measuring.curves_from_pair(pair, model))))
    ends = [measuring.caught(lambda: measuring.wf.stack(measuring.seis.spool([h[0][i] for h in hours]))[0].data)[0] for i in (0, 1)]
    return found, ends


def main():
    true = pd.read_csv(RESULTS / "true_curves.csv").query("mode == 0")
    rows, tried, stacks = [], [], {}

    def add(site, kind, draw, what, minutes, curve, said):
        labels = dict(site=site, kind=kind, draw=draw, what=what, minutes=minutes)
        curve = curve.reindex(columns=KEEP).assign(**labels, true=np.nan)
        for of, t in true[true.site == site].groupby("velocity_type"):
            on = curve.velocity_type == of
            curve.loc[on, "true"] = np.interp(curve.period[on], t.period, t.velocity)
        rows.append(curve)
        phase = curve[curve.velocity_type != "group"]
        longest = (phase.velocity * phase.period).max()
        tried.append(labels | dict(velocities=len(curve), longest_wave=longest, warnings=" ".join(said)))

    for site in case.SITES:
        for draw in range(case.DRAWS):
            add(site, "blows", draw, "shots", 0, *measuring.caught(lambda: measuring.curve_from_shots(waves.shots(site, draw))))
        for far in ONE_SHOT:
            clean = waves.seismogram(site, far)
            add(site, f"clean blow, {far:g} m", 0, "one station", 0, *measuring.caught(lambda: measuring.curve_from_one(clean, far)))
    jobs = [(site, kind, draw) for site in case.SITES for kind in case.NOISE["kinds"] for draw in range(case.DRAWS)]
    with ProcessPoolExecutor(case.WORKERS) as pool:
        for job, (found, ends) in zip(jobs, pool.map(from_noise, *zip(*jobs))):
            for one in found:
                add(*job, *one)
            if job[1:] == ("all around", 0):
                stacks |= {f"{job[0]}-line": ends[0], f"{job[0]}-pair": ends[1]}
    np.savez_compressed(waves.DATA / "stacks.npz", **stacks)
    curves = pd.concat(rows, ignore_index=True)
    first = ["site", "kind", "draw", "what", "minutes"]
    curves = curves[first + KEEP + ["true"]].round({"period": 5, "velocity": 2, "uncertainty": 3, "height": 3, "snr": 1, "true": 2})
    curves.to_csv(RESULTS / "curves.csv", index=False)
    pd.DataFrame(tried).round(1).to_csv(RESULTS / "measured.csv", index=False)
    print(pd.DataFrame(tried).groupby(["site", "kind", "what", "minutes"]).velocities.describe()[["count", "mean", "min", "max"]].to_string())


if __name__ == "__main__":
    main()

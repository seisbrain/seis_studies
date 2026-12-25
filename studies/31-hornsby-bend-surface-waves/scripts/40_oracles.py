# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Other programs on the same records and models.

1. swprocess images the same files with the authors' method. Its peaks are followed from the same
   guide points, from each frequency to the nearest peak at the next, and averaged like seis's picks:
   over all shots that each has, as laid down before the run, and over the shots that both have.
   results/oracle_image.csv, oracle_curves.csv.
2. srfdis96 of Computer Programs in Seismology on the profiles that seis found: do they have the
   curves that seis says they have? results/oracle_models.csv.

First seis's own steps are repeated and must give what the run wrote. results/oracle_summary.csv has
the numbers, results/oracle_tolerances.json what was allowed.
"""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import others  # noqa: E402
import records  # noqa: E402
from seis import surface  # noqa: E402
from seis.test.reference import surface as cps  # noqa: E402

ours = importlib.import_module("03_curves")
HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
SWPROCESS = 2.0     # %: the median difference of two mean curves, chosen before the run
SRFDIS96 = 0.0003   # %: the largest difference of a velocity, the tolerance of seis's PORTING.md for it
STEP = 0.06  # our choice, not swprocess's: the most that a followed curve may change its velocity between two frequencies, 0.5 Hz apart


def same_as_written():
    """Repeats the picks of one shot on each line, and stops unless they are those of the run."""
    wrote = pd.read_csv(RESULTS / "picks.csv").query("way == @ours.BEST")
    source, offset = case.shots()[0]
    for array in case.ARRAYS:
        for mode, (curve, _) in ours.picked(ours.image_of(records.shot(array, source, offset), ours.BEST), ours.BEST, array).items():
            old = wrote[(wrote.array == array) & (wrote.source == source) & (wrote.offset == offset) & (wrote["mode"] == mode)]
            new = ours.at_frequencies(curve)
            if len(old) != len(new) or not np.allclose(old.velocity, new.velocity, atol=0.051, rtol=0):
                sys.exit(f"{array}, mode {mode}: not the picks of this run")


def followed(found, point, shortest):
    """The curve of one mode through swprocess's peaks, as a table of period and velocity."""
    f, peaks = np.array(found["frequencies"]), [np.array(p).reshape(-1, 2) for p in found["peaks"]]
    middle = int(np.argmin(np.abs(f - point[0])))
    curve = {}
    for way in (range(middle, len(f)), range(middle, -1, -1)):
        last = point[1]
        for i in way:
            p = peaks[i][peaks[i][:, 1] >= 0.3]
            near = p[np.abs(p[:, 0] / last - 1) < STEP] if len(p) else p
            if not len(near):
                break
            last = near[np.abs(near[:, 0] - last).argmin(), 0]
            curve[f[i]] = last
    t = pd.DataFrame(dict(period=[1 / k for k in curve], velocity=list(curve.values())))
    waves = t.velocity * t.period
    return t[(waves >= shortest) & (waves <= case.LONGEST)]


def images():
    files = [(str(records.path(array, *shot)), case.LINE + 0.5 + shot[1]) for array in case.ARRAYS for shot in case.shots()]
    asked = dict(files=files, band=case.IMAGE["approx_freq"], speeds=(100.0, 900.0, 401))
    alone = os.environ | {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}  # many threads only slow it down
    run = subprocess.run([os.environ["SEIS_DISPERSION_PYTHON"], "-I", str(HERE / "elsewhere.py")], input=json.dumps(asked),
                         capture_output=True, text=True, env=alone)
    if run.returncode:
        sys.exit(run.stderr[-2000:])
    answers = iter(json.loads(run.stdout.splitlines()[-1]))
    picks = []
    for array in case.ARRAYS:
        for source, offset in case.shots():
            found = next(answers)
            for mode, point in case.GUIDE.items():
                curve = followed(found, point, case.ARRAYS[array][1])
                picks.append(ours.at_frequencies(curve).assign(array=array, source=source, offset=offset, mode=mode))
    return pd.concat(picks, ignore_index=True)[["array", "source", "offset", "mode", "frequency", "velocity"]].round({"frequency": 3, "velocity": 1})


def models():
    rows = []
    by = ["curves", "modes", "start_vp", "vp_rule", "start"]
    for which, t in pd.read_csv(RESULTS / "profiles.csv").groupby(by, sort=False):
        model = t[["depth_min", "vp", "vs", "density"]].reset_index(drop=True)
        periods = np.geomspace(1 / 60, 1 / 6, 30)
        mine = surface.dispersion(model, periods, n_modes=3).query("velocity_type == 'phase'").dropna(subset="velocity")
        # srfdis96 looks for the modes in steps of 5 m/s, too wide for soil: steps of 0.25 m/s here
        theirs = cps.dispersion(model, periods, n_modes=3, velocity_step=0.25)
        theirs = theirs[theirs.velocity_type == "phase"] if "velocity_type" in theirs else theirs
        both = mine[["mode", "period", "velocity"]].merge(theirs[["mode", "period", "velocity"]], on=["mode", "period"], suffixes=("", "_srfdis96"))
        rows.append(both.assign(**dict(zip(by, which))))
    return pd.concat(rows, ignore_index=True)


def main():
    same_as_written()
    rows = []
    theirs, mine = images(), pd.read_csv(RESULTS / "picks.csv").query("way == @ours.BEST")
    theirs.to_csv(RESULTS / "oracle_image.csv", index=False)
    mean = ours.mean_curves(theirs).round({"velocity": 1, "std": 1, "median": 1})
    mean.to_csv(RESULTS / "oracle_curves.csv", index=False)
    published = others.CURVES.copy()
    published["frequency"] = published.frequency.round(2)
    written = pd.read_csv(RESULTS / "curves.csv", dtype={"shots": str}).query("way == @ours.BEST and shots != 'all'")
    for array in case.ARRAYS:
        for mode in case.GUIDE:
            on = lambda t: t[(t.array == array) & (t["mode"] == mode)].assign(frequency=lambda x: x.frequency.round(2))  # noqa: E731
            a, b, p = on(written), on(mean), on(published)
            curves = a.merge(b, on="frequency", suffixes=("", "_s"))
            shots = on(mine).merge(on(theirs), on=["source", "offset", "frequency"], suffixes=("", "_s"))
            paper = b.merge(p, on="frequency", suffixes=("", "_p"))
            off, middle, each, far = (100 * (t[c] / t[d] - 1).abs() for t, c, d in (
                (curves, "velocity_s", "velocity"), (curves, "median_s", "median"), (shots, "velocity_s", "velocity"), (paper, "velocity", "velocity_p")))
            same = ours.over_shared_shots(on(mine), on(theirs)).off
            rows.append(dict(program="swprocess", array=array, mode=mode, frequencies=len(off), median=off.median(), largest=off.max(),
                             same_shots=len(same), same_shots_median=same.median(), same_shots_largest=same.max(),
                             median_over_shots=middle.median(),
                             single_values=len(each), single_median=each.median(), single_over_5_percent=int((each > 5).sum()),
                             against_paper=len(far), paper_median=far.median(), shortest_wave=(b.velocity / b.frequency).min()))
    model = models()
    saved = model.round(4)
    saved.to_csv(RESULTS / "oracle_models.csv", index=False)
    off = 100 * (model.velocity / model.velocity_srfdis96 - 1).abs()
    rows.append(dict(program="srfdis96", array="profiles", frequencies=len(off), median=off.median(), largest=off.max()))
    out = pd.DataFrame(rows).round(5)
    for c in ("mode", "same_shots", "single_values", "single_over_5_percent", "against_paper"):
        out[c] = out[c].astype("Int64")
    out.to_csv(RESULTS / "oracle_summary.csv", index=False)
    curves = out[out.program == "swprocess"]
    held = {"swprocess": dict(what="median difference of a mean curve (%)", tolerance=SWPROCESS, largest=float(curves["median"].max()),
                              curves=int(curves["median"].notna().sum()), curves_within=int((curves["median"] < SWPROCESS).sum()),
                              largest_over_the_same_shots=float(curves.same_shots_median.max())),
            "srfdis96": dict(what="largest difference of a phase velocity (%)", tolerance=SRFDIS96, largest=float(out.largest.iloc[-1]),
                             velocities=len(model), velocities_within=int((off < SRFDIS96).sum()),
                             same_at_four_decimals=int(((saved.velocity - saved.velocity_srfdis96).abs() < 5e-5).sum()),
                             largest_m_per_s=round(float((model.velocity - model.velocity_srfdis96).abs().max()), 5),
                             # within 3 % of a mode's longest period it can miss the mode (PORTING.md)
                             not_found_by_srfdis96=int(model.velocity_srfdis96.isna().sum()))}
    (RESULTS / "oracle_tolerances.json").write_text(json.dumps(held, indent=2) + "\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Does the search end at its best model? The default `n_trials=20`, `n_trials=100`, and the truth.

`invert_velocity_model` seeks the least of a sum. It has several minima, so the search starts from
more models to find the lowest. Here the sum (`running.total`) is computed from the tables that each
run returns, with the uncertainties of the picks in the default run.

    20, 100   `n_trials`: a lower sum with 100 says that the default stopped in a poorer minimum
    truth     the true mean velocities held, delays and hypocentres sought: a lower sum than that
              of 20 or 100 proves the same

If neither is lower, that does not prove that the lowest minimum was found.

For the first CHECKED draws, both earths and all first models. Writes results/more_trials.csv.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import running  # noqa: E402
from synthetic import errors  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
CHECKED = min(case.DRAWS, int(os.environ.get("CHECKED", 2)))
events = pd.read_csv(STUDY / "results" / "events.csv")
stations = pd.read_csv(STUDY / "results" / "stations.csv")
true = dict(zip(("vp", "vs"), case.mean_by_depth()))
held = running.layers(*case.mean_by_depth())

rows = []
for earth in ("layers", "3d"):
    for draw in range(1, CHECKED + 1):
        picks = running.tables(running.read_picks(earth, draw), events.event[events.use == "catalog"])
        for name, (_, vp, vs) in case.first_models().items():
            first = running.layers(vp, vs)
            located, _ = running.quietly(running.hypo.locate, picks, stations, first)
            taken = located.select(running.chosen(located))
            own = taken.picks.set_index("resource_id").uncertainty
            extra = None
            for run, start, options in (("20", first, {}), ("100", first, dict(n_trials=100)),
                                        ("truth", held, dict(vp_uncertainty=0.0, vs_uncertainty=0.0))):
                began = time.time()
                model, late, out, fit, row = running.invert(taken, stations, start, **options)
                extra = extra or {"P": row["p_unexplained"], "S": row["s_unexplained"]}  # those of the default run
                off = {v: 100 * (model[v].to_numpy() / true[v] - 1) for v in true}
                both = np.abs(np.r_[off["vp"], off["vs"]])
                e = errors(running.origins(out), events, case.to_xy)
                rows.append(dict(
                    earth=earth, draw=draw, first=name, run=run, sum=running.total(model, first, late, fit, own, extra),
                    p_unexplained=row["p_unexplained"], s_unexplained=row["s_unexplained"], median_off=np.median(both), largest_off=both.max(),
                    depth_median=e.depth_error.abs().median(), depth_shift=e.depth_error.median(), warnings=row["warnings"],
                    **{f"{v}_{i + 1}": x for v in off for i, x in enumerate(off[v])}))
                print(f"{earth} {draw} {name} {run}: {time.time() - began:.0f} s", flush=True)
table = pd.DataFrame(rows)
table.round(4).to_csv(STUDY / "results" / "more_trials.csv", index=False)
print(table.drop(columns=["warnings"]).round(2).to_string())

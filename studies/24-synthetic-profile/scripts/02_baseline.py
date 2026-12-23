# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What must work: clean records give the true curve, and the true curve gives the true profile.

Writes results/baseline.csv and stops the study if a value is above what is allowed.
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
from seis.core import velocity  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
ALLOWED = {"curve": 3.0, "profile": 2.0}  # %, the median of the errors


def one_hour(site, hour):
    start = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=hour)
    records = waves.noise(site, "all around", "baseline", hour, clean=True)
    return measuring.caught(lambda: measuring.correlations(records, start))[0][0]


def main():
    true = pd.read_csv(RESULTS / "true_curves.csv").query("velocity_type == 'phase' and mode == 0")
    rows = []
    for site, (_, layers) in case.SITES.items():
        t = true[true.site == site]
        with ProcessPoolExecutor(case.WORKERS) as pool:
            stacks = list(pool.map(one_hour, [site] * case.HOURS, range(case.HOURS)))
        for name, curve in (("shots", measuring.caught(lambda: measuring.curve_from_shots(waves.shots(site)))[0]),
                            (f"line, {case.HOURS} h of noise", measuring.caught(lambda: measuring.curve_from_line(stacks))[0])):
            off = 100 * np.abs(curve.velocity / np.interp(curve.period, t.period, t.velocity) - 1)
            rows.append(dict(site=site, what="curve", of=name, values=len(off), median=off.median(), largest=off.max()))
        # the exact curve, the true layers and P velocities, and S velocities that are off by 10 % at the start
        periods = np.geomspace(0.02, 1.0, 40)
        exact = pd.DataFrame(dict(wave="rayleigh", velocity_type="phase", period=periods,
                                  velocity=np.interp(periods, t.period, t.velocity)))
        exact["uncertainty"] = 0.01 * exact.velocity  # as the damping bends the curve by up to 1 %
        start = velocity.layered_model(layers.top, layers.vp, 1.1 * layers.vs, density=layers.density)
        found = measuring.surface.invert_dispersion(exact, start, vp_rule="fixed")[0]
        off = 100 * np.abs(found.vs.to_numpy() / layers.vs.to_numpy() - 1)
        rows.append(dict(site=site, what="profile", of="exact curve", values=len(off), median=np.median(off), largest=off.max()))
    table = pd.DataFrame(rows).assign(allowed=lambda t: t.what.map(ALLOWED))
    table.round(3).to_csv(RESULTS / "baseline.csv", index=False)
    print(table.round(2).to_string(index=False))
    if (table["median"] > table.allowed).any() or (table["values"] < 5).any():
        sys.exit("the baseline does not hold: no use in going on")


if __name__ == "__main__":
    main()

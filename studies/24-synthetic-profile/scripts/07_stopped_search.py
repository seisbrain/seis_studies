# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Why the search for the profile can stop far from its best model, without any noise.

The exact curve of the first site at the periods that an hour of noise gives, inverted from the
straight line, and from the same with the ground below the last layer 1.2 times as fast. Writes
results/stopped_search.csv: after so many steps the misfit, and the velocity of the ground below the
last layer beside that of the longest wave.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import measuring  # noqa: E402
from seis import surface  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
true = pd.read_csv(RESULTS / "true_curves.csv").query("site == 'stiffer' and velocity_type == 'phase' and mode == 0")
period = np.geomspace(0.18, 0.27, 14)
curve = pd.DataFrame(dict(wave="rayleigh", mode=0, velocity_type="phase", period=period, velocity=np.interp(period, true.period, true.velocity)))
curve["uncertainty"] = 0.02 * curve.velocity
rows = []
for faster in (1.0, 1.2):
    start = measuring.caught(lambda: measuring.start_model(curve, "line"))[0].to_frame()
    start.loc[start.index[-1], ["vp", "vs"]] *= faster
    for steps in (0, 3, 6, 10, 50):
        found = start if not steps else measuring.caught(lambda: surface.invert_dispersion(curve, start, settings={"max_iterations": steps}))[0].layers
        rows.append(dict(faster_below=faster, steps=steps, misfit=found.attrs.get("rms_misfit"), converged=found.attrs.get("converged"),
                         below_the_last_layer=found.vs.iloc[-1], longest_wave=curve.velocity.iloc[-1]))
pd.DataFrame(rows).round(2).to_csv(RESULTS / "stopped_search.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string(index=False))

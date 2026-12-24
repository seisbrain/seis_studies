# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The waves in the ground as it is, with the top layer changed, and with all of it changed.

Writes data/waves/*.npy, 13 runs of SPECFEM2D of some 3 minutes each. A run that is there already
is not made again: remove the folder after a change of the ground in case.py.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import waves  # noqa: E402

RUNS = [(s, top, 0.0) for top in (0.0, case.LAYER, case.SMALL) for s in case.STATIONS]
RUNS.append((next(iter(case.STATIONS)), 0.0, 0.01))  # the check of the stretched time axis


def one(run):
    file = waves.path(*run)
    if not file.exists():
        moved = waves.push(*run)
        if not np.isfinite(moved).all():
            raise RuntimeError(f"{run}: not finite")
        np.save(file, moved)


if __name__ == "__main__":
    (waves.DATA / "waves").mkdir(parents=True, exist_ok=True)
    # a run needs 200 MB: all at once, where there are processors for it
    workers = case.WORKERS if "WORKERS" in os.environ else min(len(RUNS), os.cpu_count() or 1)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, RUNS))

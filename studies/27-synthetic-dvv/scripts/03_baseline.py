# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What must work: the true correlations, without any noise and with known changes everywhere.

Writes results/baseline.csv and stops the study if a method is further off than it may be.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import measuring  # noqa: E402
import noise  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
CHANGES = (0.0, 0.0001, -0.001, 0.005)
STEP = 1 / case.WAVES["rate"]
#: What a method may be off: 0.01 %, or 5 % of the change if that is more. `dtw` moves whole samples,
#: and may be off by one over the lags compared.
LEAST, PART, SAMPLE = 0.01, 0.05, 100 * STEP / np.ptp(measuring.LAGS)


def main():
    true = noise.correlations()
    days = [measuring.as_patch(noise.stretched(true, c)) for c in CHANGES]
    table = measuring.measured(days[0], days)
    table["change"] = 100 * np.array(CHANGES)[table.patch]
    table["error"] = (100 * table.dvv - table.change).abs()
    summary = table.groupby(["method", "change"]).agg(pairs=("event", "size"), measured=("error", "count"), largest=("error", "max")).reset_index()
    summary["allowed"] = np.where(summary.method == "dtw", SAMPLE, np.maximum(LEAST, PART * summary.change.abs()))
    summary.round(5).to_csv(RESULTS / "baseline.csv", index=False)
    print(summary.round(4).to_string(index=False))
    if (summary.largest > summary.allowed).any() or (summary.measured < summary.pairs).any():
        sys.exit("the baseline does not hold: no use in going on")


if __name__ == "__main__":
    main()

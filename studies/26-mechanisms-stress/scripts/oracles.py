# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""What the oracle scripts share: the draw they compare, and how they write."""

import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
DRAW = 1


def study_mechanisms(name="mechanisms"):
    """The mechanisms that the study found in the draw compared."""
    return pd.read_parquet(RESULTS / f"{name}.parquet").query("draw == @DRAW")


def write(table, name):
    table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.6g")
    print(f"\n{name}\n{table.round(4).to_string(index=False)}", flush=True)


def tolerances(found):
    """Add to results/oracle_tolerances.json what was allowed and what was seen."""
    path = RESULTS / "oracle_tolerances.json"
    path.write_text(json.dumps((json.loads(path.read_text()) if path.exists() else {}) | found, indent=1) + "\n")
    print(json.dumps(found, indent=1), flush=True)

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Write down the case: the numbers of scripts/case.py and the options of scripts/user.py, in
results/case.json. SI units, angles in degrees."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import case  # noqa: E402
import user  # noqa: E402


def plain(value):
    if isinstance(value, pd.DataFrame):
        return value.round(3).to_dict("records")
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value) if isinstance(value, (np.datetime64, np.timedelta64)) else value


out = {name.lower(): plain(value) for name, value in vars(case).items() if name.isupper() and not name.startswith("_")}
out |= {name.lower(): {k: plain(v) for k, v in getattr(user, name).items()} for name in ("TENSOR_OPTIONS", "TENSOR_WAYS", "STATED", "STRESS_WAYS")}
path = Path(__file__).resolve().parents[1] / "results" / "case.json"
path.write_text(json.dumps(out, indent=1) + "\n")
print(path.name, len(out), "entries")

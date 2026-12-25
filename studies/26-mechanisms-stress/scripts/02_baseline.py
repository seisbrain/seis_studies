# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The baseline: with all 30 stations, the right model and places and faultless polarities and S/P
ratios, HASH must be within 10 degrees of the truth (median angle), and the true mechanisms must
give the direction of compression within 5 degrees. Else the study stops. The first draw.

Writes results/baseline.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import angles  # noqa: E402
import case  # noqa: E402
import truth  # noqa: E402
import user  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
KEYS = ["strike", "dip", "rake"]
events = truth.events(1)
waves = truth.arrivals(events)
clean = waves.assign(polarity=np.sign(waves.p).astype(int), measured_log_ratio=waves.log_ratio)
out = {"allowed": {"mechanisms": 10.0, "compression": 5.0}, "events": len(events)}
for name, use in (("polarities", False), ("ratios", True)):
    found = user.mechanisms(events, clean, case.LAYERS, use)
    true = events.set_index("event").loc[found.event]
    out[name] = {"found": len(found), "median_angle": round(float(np.median(angles.kagan(found[KEYS].T.to_numpy(), true[KEYS].T.to_numpy()))), 2)}
for v in case.VOLUMES.itertuples():
    s = user.stress(events[events.volume == v.volume])
    out[v.volume] = {"compression_off": round(float(angles.turned(s["shmax_azimuth"], v.shmax)), 2), "phi": round(float(s["phi"]), 3)}
print(json.dumps(out))
(STUDY / "results").mkdir(exist_ok=True)
(STUDY / "results" / "baseline.json").write_text(json.dumps(out, indent=1) + "\n")
if out["ratios"]["median_angle"] >= 10 or max(abs(out[v]["compression_off"]) for v in case.VOLUMES.volume) >= 5:
    raise SystemExit("the baseline fails")

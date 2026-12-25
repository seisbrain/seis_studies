# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Why the truth lies so often outside the errors that ISOLA states: the same records inverted
again with the user's errors taken away, one after the other. The trial sources are those below the
epicentre, `tensor_below` of user.py, but for the first case, the search advised; the noise is measured in the records before the event
(`STATED`) in all cases, as seis states no errors without a measure of it.

Writes results/stated_errors.csv: for each case, how often the truth lies within the
stated error, and how many times larger the error would have to be to hold 68 % of them.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import angles  # noqa: E402
import case  # noqa: E402
import truth  # noqa: E402
import user  # noqa: E402
from seis import greens  # noqa: E402
from seismograms import moment_tensor  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
KEYS = ["strike", "dip", "rake"]
ELEMENTS = {"m_rr": (2, 2, 1), "m_tt": (0, 0, 1), "m_pp": (1, 1, 1), "m_rt": (2, 0, 1), "m_rp": (2, 1, -1), "m_tp": (0, 1, -1)}
SEARCH = "2 km around, as the user has it"
#: name: the true model, the true places, the reversed station the right way round
CASES = {
    SEARCH: (False, False, False),
    "as the user has it": (False, False, False),
    "true places": (False, True, False),
    "true model": (True, False, False),
    "true model and places": (True, True, False),
    "true model and places, no station reversed": (True, True, True),
}


def true_store():
    """As `user.store()`, in the true model. Its four layers need more work than `compute_for_pairs`
    accepts (1.4e10 kernels of 1e10), so hspec96 is asked itself, up to 1 Hz in place of 2: over six
    times the highest frequency that is used. seis is raising that limit: with a seis that has the
    higher one, `user.store()` can take the model and this function goes."""
    return greens.hspec96.compute(user.model(case.LAYERS), source_depths=user.TENSOR_OPTIONS["trial_depths"], distances=np.arange(0.0, 80.1e3, 1e3),
                                  sampling_rate=case.RATE, duration=60.0, max_frequency=1.0, components=greens.MOMENT_COMPONENTS)


stores = {True: true_store(), False: user.store()}
rows = []
for draw in range(1, case.TENSOR_DRAWS + 1):
    events = truth.events(draw)
    large = events.mw.notna()
    true, located = events[large], truth.located(draw, events)[large]
    records = np.load(STUDY / "data" / f"records-{draw}.npz")["records"]
    turned = records.copy()
    turned[:, case.STATIONS.station.eq(truth.reversed_station(draw)).to_numpy().argmax(), 0] *= -1
    for name, (model, places, right) in CASES.items():
        out = user.tensors(true if places else located, turned if right else records, true.time, stores[model], **user.TENSOR_WAYS["tensor" if name == SEARCH else "tensor_below"], **user.STATED)
        e = true.set_index("event").loc[out.event]
        unit = np.array([moment_tensor(*m) for m in e[KEYS].to_numpy()]) * (10 ** (1.5 * e.mw + 9.1)).to_numpy()[:, None, None]
        seen = {"depth": (out.depth - e.depth.to_numpy(), out.depth_error), "Mw": (out.mw - e.mw.to_numpy(), out.mw_error)}
        for k, (i, j, sign) in ELEMENTS.items():
            seen[k] = (out[k] - sign * unit[:, i, j], out[f"{k}_error"])
        kagan = angles.kagan(out[KEYS].T.to_numpy(), e[KEYS].T.to_numpy())
        for what, (off, stated) in seen.items():
            rows.append(pd.DataFrame(dict(draw=draw, case=name, event=out.event, what="tensor elements" if what in ELEMENTS else what,
                                          off=off, stated=stated, kagan=kagan, variance_reduction=out.variance_reduction)))
    print("draw", draw, flush=True)
each = pd.concat(rows, ignore_index=True)
each["ratio"] = each.off.abs() / each.stated
table = each.groupby(["what", "case"], sort=False).agg(
    number=("ratio", "size"), within=("ratio", lambda r: (r <= 1).mean()), needed=("ratio", lambda r: r.quantile(0.68)),
    median_off=("off", "median"), median_size_off=("off", lambda x: x.abs().median()), median_stated=("stated", "median"),
    median_kagan=("kagan", "median"), median_variance_reduction=("variance_reduction", "median")).reset_index()
table.to_csv(STUDY / "results" / "stated_errors.csv", index=False, float_format="%.4g")
print(table.round(3).to_string(index=False))

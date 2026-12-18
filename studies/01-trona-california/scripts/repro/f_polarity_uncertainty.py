# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Pugh polarities become undecidable when the picks carry catalog-style uncertainties."""

import numpy as np, obspy, pandas as pd
import seis, warnings
from seis import pick

rng = np.random.default_rng(0)
t = np.arange(4000) / 100.0
after = np.clip(t - 20.0, 0, None)
rows, traces = [], []
for k in range(20):
    sign = 1 if k % 2 else -1
    x = 0.5 * rng.normal(size=t.size) + 20 * sign * np.sin(
        2 * np.pi * 5 * after
    ) * np.exp(-2 * after)
    hdr = dict(
        network="XX",
        station=f"S{k:02d}",
        channel="HHZ",
        sampling_rate=100.0,
        starttime=obspy.UTCDateTime(2025, 1, 1),
    )
    traces.append(seis.Trace(x, header=hdr))
    rows.append(
        dict(
            network="XX",
            station=f"S{k:02d}",
            location="",
            channel="HHZ",
            phase_hint="P",
            time=pd.Timestamp("2025-01-01T00:00:20"),
            uncertainty=0.15,
        )
    )  # SCSN-style weight-class uncertainty
st = seis.Stream(traces)
picks = pd.DataFrame(rows)
for unc in (0.15, np.nan):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = pick.polarity(st, picks.assign(uncertainty=unc))
    print([x.category.__name__ for x in caught])
    print(f"pick uncertainty {unc}: {out.polarity.value_counts().to_dict()}")
print(
    "override",
    pick.polarity(st, picks, pick_uncertainty=0.01).polarity.value_counts().to_dict(),
)

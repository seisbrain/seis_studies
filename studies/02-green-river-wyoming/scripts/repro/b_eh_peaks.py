# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Test noisy clipping on 1995 BEI and 2000 DAU raw counts."""

from pathlib import Path
import warnings
import numpy as np
import seis
from seis import source

data = Path(__file__).resolve().parents[2] / "data/waveforms"
for event, station in [("uu50109970", "BEI"), ("uu50194715", "DAU")]:
    st = (
        seis.read(data / (event + ".mseed"))
        .select(station=station, channel="EHZ")
        .merge(fill_value=0)
    )
    x = np.abs(st[0].data)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = source.clipped_traces(st).iloc[0]
    print(
        event,
        station,
        "peak",
        x.max(),
        "within 2%",
        (x >= 0.98 * x.max()).sum(),
        "flat",
        r.flat_samples,
        "flag",
        r.clipped,
        "warnings",
        len(caught),
    )

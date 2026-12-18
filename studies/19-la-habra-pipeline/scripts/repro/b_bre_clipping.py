# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Compare the default clipping flag with a sustained near-limit excursion at BRE."""

from pathlib import Path
import json
import warnings

import numpy as np
from obspy import UTCDateTime
import seis
from seis import source

STUDY = Path(__file__).resolve().parents[2]
raw = seis.read(STUDY / "data/lahabra-pipeline/waveforms.mseed")
origin = UTCDateTime("2014-03-29T04:09:42.17")
st = raw.select(station="BRE", channel="HHZ").slice(origin - 15, origin + 45)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    row = source.clipped_traces(st).iloc[0]

a = st[0].data
near = a <= 0.98 * a.min()
edges = np.flatnonzero(np.diff(np.r_[False, near, False]))
i, j = max(edges.reshape(-1, 2), key=lambda p: p[1] - p[0])
result = dict(
    channel=st[0].id,
    minimum=int(a.min()),
    near_minimum_2pct=int(near.sum()),
    longest_run=int(j - i),
    seconds=float((j - i) * st[0].stats.delta),
    flat_samples=int(row.flat_samples),
    clipped=bool(row.clipped),
    warnings=[w.category.__name__ for w in caught],
)
print(result)
(STUDY / "results/bre_clip.json").write_text(json.dumps(result, indent=2))

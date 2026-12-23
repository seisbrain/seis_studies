# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Freeze PhaseNet picks from continuous counts before opening any catalog."""

from pathlib import Path
from time import perf_counter

import pandas as pd
import seis
from seis.pick import seisbench
import seisbench.models as sbm

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
start = perf_counter()
st = seis.spool(STUDY / "data/lahabra-pipeline/waveforms.mseed")
channels = st.get_channels()
model = sbm.PhaseNet.from_pretrained("original", version_str="2", update=False)
picks = seisbench.pick(model, st, P_threshold=0.1, S_threshold=0.1, batch_size=128)
picks.to_csv(OUT / "picks.csv", index=False)
pd.DataFrame(
    [
        dict(
            stations=channels.station.nunique(),
            traces=int(channels.n_records.sum()),
            seconds=perf_counter() - start,
            threshold=0.1,
            duration=channels.n_samples[0] / channels.sampling_rate[0],
        )
    ]
).to_csv(OUT / "picking.csv", index=False)

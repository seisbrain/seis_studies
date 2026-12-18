# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Pick raw CI counts with cached PhaseNet weights, preserving the buffer."""

import json
from pathlib import Path
from time import perf_counter

import seis
import seisbench.models as sbm
from seis.pick import seisbench

STUDY = Path(__file__).resolve().parents[1]
data = STUDY / "data" / "ridgecrest-ml"
out = STUDY / "results"
start = perf_counter()
st = seis.read(data / "waveforms.mseed")
bands = {tr.stats.station: tr.stats.channel[:2] for tr in st}
gaps = [dict(id=".".join(g[:4]), seconds=g[6], samples=g[7]) for g in st.get_gaps()]
loaded = perf_counter()
model = sbm.PhaseNet.from_pretrained("original", version_str="2")
threshold = 0.3
picks = seisbench.pick(
    model, st, strict=False, P_threshold=threshold, S_threshold=threshold
)
done = perf_counter()
picks[
    ["network", "station", "location", "channel", "phase_hint", "time", "strength"]
].to_csv(out / "picks.csv", index=False)
meta = dict(
    bands=bands,
    traces=len(st),
    rates=sorted({tr.stats.sampling_rate for tr in st}),
    gaps=gaps,
    components={
        sta: sorted({tr.stats.channel[-1] for tr in st.select(station=sta)})
        for sta in bands
    },
    read_s=loaded - start,
    model_and_pick_s=done - loaded,
    threshold=threshold,
    weights=model.weights_version,
    counts=picks.groupby(["station", "phase_hint"])
    .size()
    .unstack(fill_value=0)
    .to_dict(),
)
(out / "waveforms.json").write_text(json.dumps(meta, indent=2))

# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Pick raw CI counts with PhaseNet, preserving the buffer."""

import json
from pathlib import Path
from time import perf_counter

import seis
from seis import pick

STUDY = Path(__file__).resolve().parents[1]
data = STUDY / "data" / "ridgecrest-ml"
out = STUDY / "results"
start = perf_counter()
st = seis.spool(data / "waveforms.mseed").load()
channels = st.get_channels()
bands = dict(sorted(zip(channels.station, channels.channel.str[:2])))
gaps = [
    dict(id=g.seed_id, seconds=g.duration, samples=round(g.duration * g.sampling_rate))
    for g in st.get_gaps().itertuples()
]
loaded = perf_counter()
threshold = 0.3
picks = pick.model_pick(
    st, "phasenet", weights="original", p_threshold=threshold, s_threshold=threshold
)
done = perf_counter()
picks[
    ["network", "station", "location", "channel", "phase_hint", "time", "probability"]
].to_csv(out / "picks.csv", index=False)
meta = dict(
    bands=bands,
    traces=int(channels.n_records.sum()),
    rates=sorted(set(channels.sampling_rate)),
    gaps=gaps,
    components={
        sta: sorted(channels.channel[channels.station == sta].str[-1])
        for sta in bands
    },
    read_s=loaded - start,
    model_and_pick_s=done - loaded,
    threshold=threshold,
    weights=pick.weights.info("phasenet", "original")["version"],
    counts=picks.groupby(["station", "phase_hint"])
    .size()
    .unstack(fill_value=0)
    .to_dict(),
)
(out / "waveforms.json").write_text(json.dumps(meta, indent=2))

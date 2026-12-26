# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""P first-motion polarities from the waveforms (seis.pick.polarity, Pugh et al. 2016) at the
SCSN P picks, compared with the SCSN polarities, most of them of automatic picks. Writes tables_wfpol:
the relocated catalog with waveform polarities only (SCSN polarities removed)."""

import sys

sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).parent)
)  # scripts dir (python -I)
import json, warnings
import pandas as pd
import seis
from seis import pick
from common import OUT, ROOT, batches, load_tables, save_tables, tapered

name = sys.argv[1] if len(sys.argv) > 1 else "tables_hypo"
cat = load_tables(name)
ev = pd.read_csv(ROOT / "data/waveform_requests/events.csv").event_id.tolist()
st = seis.Spool(p for _, batch in batches() for p in batch.select(channel="HHZ"))
# remove long-period noise with a causal high-pass (keeps the onset's sign and timing)
z = tapered(st.detrend("time")).tr.filter("highpass", freq=1.0).load()
print(z.get_channels().n_records.sum(), "vertical records")
sub = cat.select(ev)
P = sub.picks.phase_hint == "P"
scsn = sub.picks.loc[
    P, ["resource_id", "polarity", "channel", "uncertainty", "evaluation_mode"]
].set_index("resource_id")
res = {}
for label, picks_unc, offset in (
    ("own_uncertainty", "own", None),
    ("fixed_0.02s_offset0", 0.02, 0.0),
):
    # blank: only polarities measured here remain
    tab = sub.replace(picks=sub.picks.assign(polarity=""))
    # An explicit onset uncertainty now overrides network weight classes.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = pick.polarity(
            z, tab, overwrite=True, pick_uncertainty=picks_unc, pick_offset=offset
        )
    for x in w:
        print(label, type(x.message).__name__, str(x.message)[:250])
    ours = out.picks.set_index("resource_id").polarity.reindex(scsn.index)
    print(label, "measured:", ours.value_counts().to_dict())
    both = scsn.polarity.isin(["positive", "negative"]) & ours.isin(
        ["positive", "negative"]
    )
    on_hh = scsn.channel.str.startswith("HH")
    agree = (ours[both] == scsn.polarity[both]).mean()
    counts = ours.replace("", "not measured (no trace or window)").value_counts()
    res[label] = {
        "P_picks": int(len(scsn)),
        "measured": {k: int(v) for k, v in counts.items()},
        "P_picks_on_HH": int(on_hh.sum()),
        "measured_decided": int(ours.isin(["positive", "negative"]).sum()),
        "scsn_decided_on_HH": int(
            (scsn.polarity.isin(["positive", "negative"]) & on_hh).sum()
        ),
        "both_decided": int(both.sum()),
        "both_decided_manual": int((both & (scsn.evaluation_mode == "manual")).sum()),
        "agreement": float(agree),
        "agreement_manual": float(
            (
                ours[both & (scsn.evaluation_mode == "manual")]
                == scsn.polarity[both & (scsn.evaluation_mode == "manual")]
            ).mean()
        ),
    }
    if label == "fixed_0.02s_offset0":
        final = out
print(json.dumps(res, indent=1))
json.dump(res, open(OUT / "polarity_compare.json", "w"), indent=1)
save_tables(final, "tables_wfpol")  # waveform polarities only

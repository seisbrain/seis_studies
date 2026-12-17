# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""P first-motion polarities from the waveforms (seis.pick.polarity, Pugh et al. 2016) at the
SCSN P picks, compared with the SCSN analyst/automatic polarities. Writes tables_wfpol:
the relocated catalog with waveform polarities only (SCSN polarities removed)."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))  # scripts dir (python -I)
import glob, json, time, warnings
import numpy as np, pandas as pd
import seis
import seis.pick as apick
from seis import core
from common import *

name = sys.argv[1] if len(sys.argv) > 1 else "tables_hypo"
cat = load_tables(name)
ev = set(pd.read_csv(ROOT / "data/waveform_requests/events.csv").event_id)
st = seis.Stream()
for f in sorted(glob.glob(str(ROOT / "data/waveforms/events/*.mseed"))):
    try:
        st += seis.read(f).select(channel="HHZ")
    except Exception as e:  # reported, as in 13 and 14 (none in the study's run)
        print("skip", f, type(e).__name__)
st = st.split()
# remove long-period noise with a causal high-pass (keeps the onset's sign and timing)
z = st.detrend("linear").taper(0.05, max_length=1.0).filter("highpass", freq=1.0, zerophase=False)
print(len(z), "vertical traces")
sub = core.EventTables(**{n: getattr(cat, n)[getattr(cat, n).event_id.isin(ev)] if "event_id" in getattr(cat, n) else getattr(cat, n) for n in NAMES})
P = sub.picks.phase_hint == "P"
scsn = sub.picks.loc[P, ["resource_id", "polarity", "channel", "uncertainty", "evaluation_mode"]].set_index("resource_id")
res = {}
for label, picks_unc, offset in (("own_uncertainty", None, None), ("fixed_0.02s_offset0", 0.02, 0.0)):
    tab = sub.copy()
    tab.picks["polarity"] = ""  # blank: only polarities measured here remain
    if picks_unc is not None:
        tab.picks["uncertainty"] = np.nan   # SCSN uncertainties are weight classes, not onset errors
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = apick.polarity(z, tab, overwrite=True, pick_uncertainty=picks_unc, pick_offset=offset)
    for x in w: print(label, type(x.message).__name__, str(x.message)[:250])
    ours = out.picks.set_index("resource_id").polarity.reindex(scsn.index)
    print(label, "measured:", ours.value_counts().to_dict())
    both = scsn.polarity.isin(["positive", "negative"]) & ours.isin(["positive", "negative"])
    on_hh = scsn.channel.str.startswith("HH")
    agree = (ours[both] == scsn.polarity[both]).mean()
    counts = ours.replace("", "not measured (no trace or window)").value_counts()
    res[label] = {"P_picks": int(len(scsn)), "measured": {k: int(v) for k, v in counts.items()},
                  "P_picks_on_HH": int(on_hh.sum()), "measured_decided": int(ours.isin(["positive", "negative"]).sum()),
                  "scsn_decided_on_HH": int((scsn.polarity.isin(["positive", "negative"]) & on_hh).sum()),
                  "both_decided": int(both.sum()), "agreement": float(agree),
                  "agreement_manual": float((ours[both & (scsn.evaluation_mode == "manual")] == scsn.polarity[both & (scsn.evaluation_mode == "manual")]).mean())}
    if label == "fixed_0.02s_offset0":
        final = out
print(json.dumps(res, indent=1)); json.dump(res, open(OUT / "polarity_compare.json", "w"), indent=1)
save_tables(final, "tables_wfpol")  # waveform polarities only

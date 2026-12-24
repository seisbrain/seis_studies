# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The second part: the 1D model from the operator's picks of 20 months, from two start models and from two halves of
the events, against the published one. An inversion of its own, with other events and settings than the authors'.

VELEST, with which they made theirs, gets the same picks. Writes results/{velocity,velocity_runs}.csv and data/measured/velocity.pkl."""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ (python -I)
import records as r  # noqa: E402
import seis.io as sio  # noqa: E402
from case import DATA, DEEPEST, MEASURED, MODEL_EVENTS, TRUSTED  # noqa: E402
from others import PUBLISHED_MODEL, START_MODELS  # noqa: E402
from run_velest import velest  # noqa: E402
from seis import locate  # noqa: E402
from seis.core import velocity  # noqa: E402

places = r.stations()
published = PUBLISHED_MODEL[PUBLISHED_MODEL.depth < DEEPEST].reset_index(drop=True)


def layered(points):
    """The published layers with the mean velocity that a model linear between points has in each."""
    tops = published.depth.to_numpy()
    bottoms = np.append(PUBLISHED_MODEL.depth.to_numpy()[1: len(tops)], PUBLISHED_MODEL.depth[len(tops)])
    fine = [np.linspace(a, b, 101) for a, b in zip(tops, bottoms, strict=True)]
    return velocity.layered_model(tops, *([np.interp(z, points.depth, points[v]).mean() for z in fine] for v in ("vp", "vs")))


def events():
    """The operator's events with enough picks, and their picks at the stations near Hengill."""
    chosen, picks = [], []
    for file in sorted((DATA / "model_events").glob("*.xml")):
        tables = sio.read_events(file)
        chosen.append(r.origins(tables)[["event_id", "time", "latitude", "longitude", "depth", "azimuthal_gap"]])
        picks.append(tables.picks[tables.picks.evaluation_mode == "manual"])
    chosen, picks = pd.concat(chosen, ignore_index=True), pd.concat(picks, ignore_index=True)
    picks = picks[picks.station.isin(places.station)]
    n = picks.groupby([picks.event_id, picks.phase_hint.str[0]]).size().unstack(fill_value=0)
    n = n.reindex(chosen.event_id, fill_value=0)
    good = (n.P >= MODEL_EVENTS["min_p"]) & (n.S >= MODEL_EVENTS["min_s"])
    chosen = chosen[good.to_numpy() & (chosen.azimuthal_gap < MODEL_EVENTS["max_gap"]).to_numpy()].reset_index(drop=True)
    return chosen, picks[picks.event_id.isin(chosen.event_id)].reset_index(drop=True)


def compare(model):
    """How far the velocities of the layers that the authors trust are from the published ones (%)."""
    trusted = published.depth.between(*TRUSTED).to_numpy()
    return 100 * np.array([np.asarray(model[v])[trusted] / published[v][trusted] - 1 for v in ("vp", "vs")])


chosen, picks = events()
half = np.arange(len(chosen)) % 2 == 0  # in order of time, every other one
every = np.ones(len(chosen), bool)
#: name: the model it starts from, the events, and the options
RUNS = {"seis": ("Tryggvason", every, {}), "seis, other start": ("SIL", every, {}), "seis, first half": ("Tryggvason", half, {}),
        "seis, second half": ("Tryggvason", ~half, {}),
        "published velocities held": ("published", every, {"vp_uncertainty": 0.0, "vs_uncertainty": 0.0})}
starts = {name: layered(points) for name, points in START_MODELS.items()} | {"published": velocity.layered_model(*published.to_numpy().T)}
table = published.assign(vp_start=starts["Tryggvason"].vp.round(), vs_start=starts["Tryggvason"].vs.round())
old, rows, kept = chosen.set_index("event_id").depth, [], {}
for name, (start, which, options) in RUNS.items():
    some = {"events": chosen[which], "picks": picks[picks.event_id.isin(chosen.event_id[which])]}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, delays, located, fit = locate.invert_velocity_model(some, places, starts[start], **options)
    kept[name] = {"given": some, "start": starts[start], "model": model, "delays": delays, "located": located}
    off = compare(model)
    new = r.origins(located).set_index("event_id").depth
    is_p = fit.phase.str.startswith("P")
    rows.append({"run": name, "start": start, "events": int(which.sum()), "p": int(is_p.sum()), "s": int((~is_p).sum()),
                 "start_off_percent": np.median(np.abs(compare(starts[start]))), "off_percent": np.median(np.abs(off)),
                 "largest_off_percent": np.abs(off).max(), "within_5_percent": int((np.abs(off) <= 5).sum()), "of": off.size,
                 "p_residual_s": fit.residual[is_p].abs().median(), "s_residual_s": fit.residual[~is_p].abs().median(),
                 "p_rms_s": fit.residual[is_p].pow(2).mean() ** 0.5, "s_rms_s": fit.residual[~is_p].pow(2).mean() ** 0.5,
                 "deeper_km": (new - old.reindex(new.index)).median() / 1000,
                 "warnings": "; ".join(sorted({type(w.message).__name__ for w in caught}))})
    if name == "seis":
        doubt = np.array([(model[v] - published[v]) / model[f"{v}_uncertainty"] for v in ("vp", "vs")])
        rows[-1]["within_two_uncertainties"] = int((np.abs(doubt[:, published.depth.between(*TRUSTED)]) <= 2).sum())
        for v in ("vp", "vs"):
            table[f"{v}_seis"], table[f"{v}_uncertainty"] = model[v].round(), model[f"{v}_uncertainty"].round()
    print(name, *{str(w.message)[:400] for w in caught}, sep="\n   ", flush=True)

# VELEST, the program of the published model, on the same picks (REPRODUCE.md): once from each start
trusted = published.depth.between(*TRUSTED).to_numpy()
given = kept["seis"]["given"]
same = given["picks"].merge(places[["network", "station"]], on=["network", "station"]).drop_duplicates(["event_id", "station", "phase_hint"])
used = places[places.station.isin(same.station)].reset_index(drop=True)
for start, begin in starts.items():
    out = velest(given["events"], same, used, begin.copy())
    off = compare(vars(out))
    ours = np.abs([np.asarray(vars(out)[v])[trusted] - kept["seis"]["model"][v].to_numpy()[trusted] for v in ("vp", "vs")])
    rows.append({"run": "VELEST", "start": start, "events": len(chosen), "p": int((same.phase_hint.str[0] == "P").sum()),
                 "s": int((same.phase_hint.str[0] == "S").sum()), "start_off_percent": np.median(np.abs(compare(begin))),
                 "off_percent": np.median(np.abs(off)), "largest_off_percent": np.abs(off).max(),
                 "within_5_percent": int((np.abs(off) <= 5).sum()), "of": off.size, "off_seis_m_s": np.median(ours), "largest_off_seis_m_s": ours.max(),
                 "deeper_km": np.median(out.depth - given["events"].depth) / 1000})
    if start in ("Tryggvason", "published"):
        name = "velest" if start == "Tryggvason" else "velest_from_published"
        table[f"vp_{name}"], table[f"vs_{name}"] = out.vp, out.vs
r.write(table, "velocity")
r.write(pd.DataFrame(rows), "velocity_runs", 3)
MEASURED.mkdir(parents=True, exist_ok=True)
(MEASURED / "velocity.pkl").write_bytes(pickle.dumps(kept))

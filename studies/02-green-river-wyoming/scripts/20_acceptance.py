# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Score the run against the study's acceptance criteria (results/acceptance.json)."""

from pathlib import Path
import json
import pickle
import re

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"


def load(name):
    return json.loads((OUT / (name + ".json")).read_text())


scores = []


def score(name, limit, observed, passed, reason):
    scores.append(
        dict(
            criterion=name,
            limit=limit,
            observed=observed,
            verdict="met" if passed else "missed",
            reason=reason,
        )
    )


hyp = load("hypo_summary")["free_terms"]
rms = hyp["rms_s_median"]
score("Station terms", "≤0.12 s", rms, rms <= 0.12, "Median free-depth Hypoinverse RMS")
dist = hyp["epicentre_shift_km_p5_50_95"][1]
score("Epicentres", "≤1.5 km", dist, dist <= 1.5, "Median against UUSS")
src = load("source_collapses")
for year, key in [(1995, "uu50109970"), (2000, "uu50194715")]:
    r = src[key]
    n = int(r["eh_channels_with_over_20_samples_at_max"].split()[0])
    score(
        str(year) + " EH clipping",
        "Flag all suspected clips",
        [r["flagged_near_peak"], n],
        r["flagged_near_peak"] == n,
        "Raw seis flags among the channels with more than 20 samples within 2% of their peak",
    )
mw = src["uu50194715"]["P_r_power_n_BH only"]["mw"]
score(
    "2000 broadband Mw",
    "4.27 ± 0.5",
    mw,
    abs(mw - 4.27) <= 0.5,
    "P, inverse-distance spreading",
)
rel = load("relocation_summary")
msg = next(
    s for k, s in rel["warnings"] if k == "OutsideModelWarning" and "above the top" in s
)
top = float(re.search(r"\((-?[0-9.]+) m", msg)[1])
frames = pickle.load(open(OUT / "relocation.pkl", "rb"))["results"]
n = int((frames["growclust"].depth < top).sum())
count = int(msg.split()[0])
# Scored against the input model's top; GrowClust warns against its own working top (the mean
# station elevation), which lies above it.
above = rel["growclust"]["above_input_top"]
score(
    "Above model top",
    "No unwarned relocation",
    dict(
        working_top=top,
        above_working_top=n,
        warned=count,
        above_input_top=above,
        hypodd=rel["hypodd"]["above_input_top"],
    ),
    above == count and rel["hypodd"]["above_input_top"] == 0,
    "Above the input model's top; GrowClust warns against the mean receiver elevation",
)
(OUT / "acceptance.json").write_text(json.dumps(scores, indent=2))

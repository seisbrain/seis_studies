# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The acceptance table scored on the original programs' results, stage by stage, and the oracle figure.

Each stage's original got the inputs seis's stage got (scripts/43_oracle_catalog.py and
44_oracle_magnitudes.py), so each row is scored with that stage's original in place of seis and
everything else as seis made it: Hypoinverse 1.41's origins for the location rows, the original
GrowClust's for the relocation rows, each realization of HASH v1.2 for the mechanism rows (those of
scripts/43_oracle_catalog.py, the original's and seis's), SourceSpec 1.8's local magnitudes and Mw
for the magnitude rows (its average of seis's station fits, the stage's oracle; and of its own
fits, through the fit stage); the picks and the associations are the originals' own (identical).
The scoring is scripts/03_compare.py itself, run on a copy of results/ with that stage's file
replaced.

Writes results/oracle_acceptance.json and fig/oracle_relative.{csv,png,dark.png}: the relocation
figure with the original GrowClust's points beside seis's.
"""

from pathlib import Path
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import plotstyle  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
COMPARE = (STUDY / "scripts/03_compare.py").read_text()
# 03_compare.py reads and writes results/ and writes two figure tables: point both at a copy.
for text in ('OUT = STUDY / "results"', 'STUDY / "fig/relative.csv"', 'STUDY / "fig/magnitudes.csv"'):
    assert COMPARE.count(text) == 1, text
COMPARE = (COMPARE.replace('OUT = STUDY / "results"', 'OUT = Path(__import__("os").environ["ORACLE_RESULTS"])')
           .replace('STUDY / "fig/relative.csv"', 'OUT / "relative.csv"')
           .replace('STUDY / "fig/magnitudes.csv"', 'OUT / "magnitudes.csv"'))


def scored(**files):
    """03_compare.py on a copy of results/ in which each NAME=TABLE replaces results/NAME.csv:
    its acceptance rows, its metrics and its relocation figure table."""
    with tempfile.TemporaryDirectory() as tmp:
        for f in OUT.glob("*.csv"):
            shutil.copy(f, tmp)
        for name, table in files.items():
            table.to_csv(Path(tmp) / f"{name}.csv", index=False)
        saved = os.environ.get("ORACLE_RESULTS")
        os.environ["ORACLE_RESULTS"] = tmp
        try:
            exec(compile(COMPARE, "03_compare.py (results copy)", "exec"),
                 {"__name__": "__compare__", "__file__": str(STUDY / "scripts/03_compare.py")})
        finally:
            if saved is None:
                del os.environ["ORACLE_RESULTS"]
            else:
                os.environ["ORACLE_RESULTS"] = saved
        return (json.loads((Path(tmp) / "acceptance.json").read_text()),
                json.loads((Path(tmp) / "metrics.json").read_text()),
                pd.read_csv(Path(tmp) / "relative.csv"))


seis_rows, seis_metrics, seis_relative = scored()
assert seis_rows == json.loads((OUT / "acceptance.json").read_text()), "03_compare.py on the copy is the study's"
assert seis_relative.equals(pd.read_csv(STUDY / "fig/relative.csv"))
STAGES = {"Hypoinverse distance": "location", "Hypoinverse dz": "location", "Relative improvement": "relocation",
          "GrowClust": "relocation", "Mainshock": "mechanisms", "Other B/C": "mechanisms", "ML": "magnitudes",
          "Mw": "magnitudes", "P recall": "picks", "P median absolute error": "picks", "M ≥ 2": "association"}
assert [r["criterion"] for r in seis_rows] == list(STAGES) or set(STAGES) == {r["criterion"] for r in seis_rows}

# The originals' results in the study's formats.
hypo = pd.read_csv(OUT / "oracle_hypo.csv")
grow = pd.read_csv(OUT / "oracle_grow.csv")
mechanisms = pd.read_csv(OUT / "oracle_mechanisms.csv")
event_ml = pd.read_csv(OUT / "oracle_event_ml.csv")
magnitudes = json.loads((OUT / "oracle_magnitudes.json").read_text())
ml = pd.read_csv(OUT / "ml.csv").set_index("event_id")
oracle_ml = event_ml.set_index("event_id").reindex(ml.index)
# an event without amplitudes has no ML in either (empty in ml.csv, absent from oracle_event_ml.csv)
assert oracle_ml.oracle_ml.isna().equals(ml.ml.isna())
ml_table = ml.assign(ml=oracle_ml.oracle_ml.to_numpy(),
                     stations=oracle_ml.oracle_stations.fillna(ml.stations).to_numpy()).reset_index()
mw_table = pd.read_csv(OUT / "mw.csv").assign(mw=magnitudes["mw"]["sourcespec_averaging"])
mw_fits_table = pd.read_csv(OUT / "mw.csv").assign(mw=magnitudes["mw"]["sourcespec_fits"])

runs = {"Hypoinverse 1.41": scored(hypo=hypo), "GrowClust": scored(grow=grow),
        "SourceSpec 1.8": scored(ml=ml_table, mw=mw_table),
        "SourceSpec 1.8, its own fits": scored(ml=ml_table, mw=mw_fits_table)}
by_realization = {}
for program, g in mechanisms.groupby("program", sort=False):
    by_realization[program] = [scored(hash=x.drop(columns=["program", "realization"]))[0]
                               for _, x in g.groupby("realization")]
assert by_realization["seis"][0] == seis_rows, "seis's realization 0 is the study's run"

table = []
for k, row in enumerate(seis_rows):
    stage = STAGES[row["criterion"]]
    entry = dict(criterion=row["criterion"], stage=stage, limit=row["limit"], seis=row["observed"],
                 seis_verdict=row["verdict"])
    if stage == "location":
        x = runs["Hypoinverse 1.41"][0][k]
        entry.update(oracle="Hypoinverse 1.41", original=x["observed"], original_verdict=x["verdict"])
    elif stage == "relocation":
        x = runs["GrowClust"][0][k]
        entry.update(oracle="GrowClust 53226cf", original=x["observed"], original_verdict=x["verdict"])
    elif stage == "magnitudes":
        x = runs["SourceSpec 1.8"][0][k]
        entry.update(oracle="SourceSpec 1.8", original=x["observed"], original_verdict=x["verdict"])
        if row["criterion"] == "Mw":
            x = runs["SourceSpec 1.8, its own fits"][0][k]
            entry.update(original_own_fits=x["observed"], original_own_fits_verdict=x["verdict"])
    elif stage == "mechanisms":
        for program, rows_ in by_realization.items():
            values = [r[k]["observed"] for r in rows_]
            entry[program] = dict(realizations=values, min=float(np.min(values)), median=float(np.median(values)),
                                  max=float(np.max(values)), met=sum(r[k]["verdict"] == "met" for r in rows_),
                                  of=len(rows_))
        entry.update(oracle="HASH v1.2", original=entry["original"]["median"],
                     original_verdict=("met" if entry["original"]["met"] == entry["original"]["of"] else
                                       "missed" if entry["original"]["met"] == 0 else "varies"))
    else:  # the picks and the associations: the originals' own are identical (40_, 43_)
        entry.update(oracle="SeisBench 0.13.0" if stage == "picks" else "PyOcto 0.2.2", original=row["observed"],
                     original_verdict=row["verdict"])
    entry["same_verdict"] = entry["original_verdict"] == row["verdict"]
    table.append(entry)

relative = runs["GrowClust"][2]
assert relative.hypo_3d.equals(seis_relative.hypo_3d)  # the same starting points
result = dict(
    note="each row scored by scripts/03_compare.py with that stage's original in place of seis (every other stage "
         f"as seis ran it); the mechanism rows over {len(by_realization['seis'])} realizations of each program "
         f"(seis's seeds 0 to {len(by_realization['seis']) - 1}, the original's random stream moved on by "
         "reordering the events), the study's run being seis's seed 0",
    rows=table, met={"seis": sum(r["seis_verdict"] == "met" for r in table),
                     "originals, stage by stage": sum(r["original_verdict"] == "met" for r in table)},
    same_verdicts=sum(r["same_verdict"] for r in table), of=len(table),
    metrics={name: {k: v for k, v in run[1].items() if k in ("rel_horizontal", "rel_depth", "before", "after",
                                                            "ml", "ml_bias", "mw", "relocated")}
             for name, run in runs.items()})
(OUT / "oracle_acceptance.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

# The relocation figure, with the original GrowClust's points beside seis's.
fig_table = pd.DataFrame(dict(hypo_3d=seis_relative.hypo_3d, grow_3d=seis_relative.grow_3d,
                              oracle_grow_3d=relative.grow_3d))
fig_table.to_csv(STUDY / "fig/oracle_relative.csv", index=False)


def draw(fig, c):
    ax = fig.axes[0]
    lo, hi = float(np.nanmin(fig_table.to_numpy())), float(np.nanmax(fig_table.to_numpy()))
    ax.plot([lo, hi], [lo, hi], ls="--", color=c["reference"])
    ax.scatter(fig_table.hypo_3d, fig_table.grow_3d, color=c["seis"], alpha=0.8, label="seis")
    ax.scatter(fig_table.hypo_3d, fig_table.oracle_grow_3d, facecolors="none", edgecolors=c["growclust"],
               linewidths=1.2, label="GrowClust (original)")
    ax.set(xlabel="Hypoinverse error (km)", ylabel="GrowClust error (km)", aspect="equal")
    ax.legend(loc="upper left")


plotstyle.save("oracle_relative", draw, STUDY / "fig", figsize=(5, 4.4))

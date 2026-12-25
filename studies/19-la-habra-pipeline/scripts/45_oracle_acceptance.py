# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The acceptance table scored on the original programs' results, stage by stage, and the oracle figure.

Each stage's original got the inputs seis's stage got (scripts/43_oracle_catalog.py and
44_oracle_magnitudes.py), so each row is scored with that stage's original in place of seis and
everything else as seis made it: PyOcto 0.2.2's events for the association row, Hypoinverse 1.41's origins for the location rows, the original
GrowClust's for the relocation rows, each realization of HASH v1.2 for the mechanism rows (those of
scripts/43_oracle_catalog.py, the original's and seis's), SourceSpec 1.8's local magnitudes and Mw
for the magnitude rows (its average of seis's station fits, the stage's oracle; and of its own
fits, through the fit stage); the picks are the original's own (identical).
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
    its acceptance rows, its metrics, its relocation figure table and the names it defined."""
    with tempfile.TemporaryDirectory() as tmp:
        for f in OUT.glob("*.csv"):
            shutil.copy(f, tmp)
        for name, table in files.items():
            table.to_csv(Path(tmp) / f"{name}.csv", index=False)
        saved = os.environ.get("ORACLE_RESULTS")
        os.environ["ORACLE_RESULTS"] = tmp
        try:
            names = {"__name__": "__compare__", "__file__": str(STUDY / "scripts/03_compare.py")}
            exec(compile(COMPARE, "03_compare.py (results copy)", "exec"), names)
        finally:
            if saved is None:
                del os.environ["ORACLE_RESULTS"]
            else:
                os.environ["ORACLE_RESULTS"] = saved
        return (json.loads((Path(tmp) / "acceptance.json").read_text()),
                json.loads((Path(tmp) / "metrics.json").read_text()),
                pd.read_csv(Path(tmp) / "relative.csv"), names)


seis_rows, seis_metrics, seis_relative, names = scored()
assert seis_rows == json.loads((OUT / "acceptance.json").read_text()), "03_compare.py on the copy is the study's"
assert seis_relative.equals(pd.read_csv(STUDY / "fig/relative.csv"))
STAGES = {"Hypoinverse distance": "location", "Hypoinverse dz": "location", "Relative improvement": "relocation",
          "GrowClust": "relocation", "Mainshock": "mechanisms", "Other B/C": "mechanisms", "ML": "magnitudes",
          "Mw": "magnitudes", "P recall": "picks", "P median absolute error": "picks", "M ≥ 2": "association"}
assert set(STAGES) == {r["criterion"] for r in seis_rows} and len(STAGES) == len(seis_rows)
# The rows of the picks take seis's scores for the original's: only while every pick is the same
# (scripts/40_oracle_seisbench.py).
same = {"picks": json.loads((OUT / "oracle_seisbench.json").read_text())["verdict"]}
if set(same.values()) != {"identical"}:
    raise SystemExit(f"the original's picks are not seis's, so they need scores of their own: {same}")

# PyOcto's events, matched with SCSN's as 03_compare.py matches seis's. The later stages stay seis's.
scsn, octo_seis = names["o"], names["octo"]


def association(octo):
    """How many SCSN events, all and those of M >= 2, are in `octo`, and its depths against theirs (km)."""
    pairs = names["match"](scsn, octo, 3)
    found = scsn.loc[[i for i, _, _ in pairs]]
    deeper = (octo.loc[[j for _, j, _ in pairs]].depth.to_numpy() - found.depth.to_numpy()) / 1000
    return dict(events=len(octo), found=len(pairs), big_found=int((found.magnitude >= 2).sum()),
                median_depth_difference=float(np.median(deeper)), deeper=int((deeper > 0).sum()))


pyocto = pd.read_csv(OUT / "oracle_octo_origins.csv", parse_dates=["time"]).set_index("event_id")
associations = {"seis": association(octo_seis), "PyOcto 0.2.2": association(pyocto)}
assert associations["seis"]["big_found"] == seis_metrics["big_found"] and associations["seis"]["found"] == seis_metrics["found"]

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
HASH_COLUMNS = pd.read_csv(OUT / "hash.csv", nrows=0).columns  # 43_ adds its own to the realizations'
by_realization = {}
for program, g in mechanisms.groupby("program", sort=False):
    by_realization[program] = [scored(hash=x[HASH_COLUMNS])[0]
                               for _, x in g.groupby("realization")]
assert by_realization["seis"][0] == seis_rows, "seis's realization 0 is the study's run"

ORACLES = dict(picks="SeisBench 0.13.0", association="PyOcto 0.2.2", location="Hypoinverse 1.41",
               relocation="GrowClust 53226cf", mechanisms="HASH v1.2", magnitudes="SourceSpec 1.8")
table = []
for k, row in enumerate(seis_rows):
    stage = STAGES[row["criterion"]]
    # `seis`: the study's own value and verdict; `original`: that of the stage's original, for the mechanisms
    # the median of its realizations and whether all of them, none or some meet the limit.
    entry = dict(criterion=row["criterion"], stage=stage, limit=row["limit"], seis=row["observed"],
                 seis_verdict=row["verdict"], oracle=ORACLES[stage])
    if stage == "mechanisms":
        spread = {}
        for program, rows_ in by_realization.items():
            values = [r[k]["observed"] for r in rows_]
            spread[program] = dict(min=float(np.min(values)), median=float(np.median(values)), max=float(np.max(values)),
                                   met=sum(r[k]["verdict"] == "met" for r in rows_), of=len(rows_), values=values)
        met, of = spread["original"]["met"], spread["original"]["of"]
        entry.update(original=spread["original"]["median"],
                     original_verdict="met" if met == of else "missed" if met == 0 else "varies", realizations=spread)
    elif stage == "association":
        n = associations[ORACLES[stage]]["big_found"]
        entry.update(original=n, original_verdict="met" if n >= 18 else "missed")
    else:
        x = row if stage in same else runs[{"relocation": "GrowClust"}.get(stage, ORACLES[stage])][0][k]
        entry.update(original=x["observed"], original_verdict=x["verdict"])
        if row["criterion"] == "Mw":
            x = runs["SourceSpec 1.8, its own fits"][0][k]
            entry.update(original_own_fits=x["observed"], original_own_fits_verdict=x["verdict"])
    entry["same_verdict"] = entry["original_verdict"] == row["verdict"]
    table.append(entry)

relative = runs["GrowClust"][2]
assert relative.hypo_3d.equals(seis_relative.hypo_3d)  # the same starting points
result = dict(
    note="each row scored by scripts/03_compare.py with that stage's original in place of seis (every other stage "
         f"as seis ran it); the mechanism rows over {len(by_realization['seis'])} realizations of each program "
         f"(seis's seeds 0 to {len(by_realization['seis']) - 1}; the original with its events in as many orders), "
         "the study's run being seis's seed 0",
    rows=table, met={"seis": sum(r["seis_verdict"] == "met" for r in table),
                     "originals, stage by stage": sum(r["original_verdict"] == "met" for r in table)},
    same_verdicts=sum(r["same_verdict"] for r in table), of=len(table),
    metrics={name: {k: v for k, v in run[1].items() if k in ("rel_horizontal", "rel_depth", "before", "after",
                                                            "ml", "ml_bias", "mw", "relocated")}
             for name, run in runs.items()},
    association=associations)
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

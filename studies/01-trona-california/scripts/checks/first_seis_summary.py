# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Collect the separation of the data change from the seis change into one file.

    python -I scripts/checks/first_seis_summary.py OLD_RESULTS FIRST_RESULTS WORK OUT_JSON

OLD_RESULTS: the first run's pipeline on this download (scripts/checks/first_seis_rerun.sh).
FIRST_RESULTS: the first run's committed results (seis_studies cc0e0e5).
WORK: the GrowClust runs of scripts/checks/separate_causes.sh. This run's numbers come from
this study's results/."""

import json
import sys
from pathlib import Path

import pandas as pd

STUDY = Path(__file__).resolve().parents[2]
WHO = {"O": "first pipeline", "N": "this run"}  # first pipeline: the first run's scripts and seis on this download


def pipeline(d, picks):
    names = ("relocation_summary", "relocator_comparison", "hash_scsn", "dt_counts", "cc_summary")
    rel, cmp_, hs, dtc, ccs = (json.loads((d / f"{n}.json").read_text()) for n in names)
    g, h = rel["growclust"], rel["hypodd"]
    return dict(
        growclust_relocated=g["n_relocated"],
        growclust_clusters=g["n_clusters_ge2"],
        growclust_largest=g["largest_cluster"],
        growclust_rms_p=round(g["rms_p_median"], 4),
        bootstrap_horizontal_m=g["boot_eh_m"]["0.5"],
        bootstrap_depth_m=g["boot_ez_m"]["0.5"],
        hypodd_relocated=h["n_relocated"],
        relocator_horizontal_m=cmp_["dh_m"]["0.5"],
        relocator_abs_depth_m=round(cmp_["dz_abs_median_m"]),
        kagan_median=round(hs["kagan_median"], 2),
        mechanisms=hs["n_mechanisms"],
        catalog_dt_rows=dtc["catalog_dt_rows"],
        ph2dt_rows=dtc["hypodd"]["catalog_ph2dt"],
        cc_measured=ccs["n_cc"],
        cc_kept=rel["n_cc_kept"],
        picks=picks,
    )


def run(path):
    d = json.loads(path.read_text())
    keep = ("dropped_catalog_rows", "seed", "rows", "catalog_rows", "correlation_rows")
    return {k: d[k] for k in keep} | dict(
        relocated=d["n_relocated"], clusters=d["n_clusters_ge2"], largest=d["largest_cluster"], rms_p=round(d["rms_p_median"], 4)
    )


def main(old, first, work, out):
    results = STUDY / "results"
    mixes = []
    for mix in ("OOO", "NOO", "ONO", "OON", "NNO", "NON", "ONN", "NNN"):
        who = dict(zip(("locations", "catalog_times", "correlations"), (WHO[c] for c in mix)))
        mixes.append(who | run(work / f"mix_{mix}.json"))
    drops = [
        dict(inputs=WHO[p[0]]) | run(work / f"drop_{p}_{seed}.json") for p in ("NNN", "OOO") for seed in (0, 1, 2)
    ]
    res = dict(
        method=(
            "scripts/checks/first_seis_rerun.sh ran the first run's scripts (seis_studies cc0e0e5) with the first run's "
            "seis (db759e8) on this run's download (17 December 2026), with 30 bootstrap samples as in both runs. "
            "scripts/checks/separate_causes.sh then ran GrowClust alone (no bootstrap) with this run's seis (bbe14a0) "
            "on each mix of the two pipelines' starting locations, catalog times and correlations, and on each "
            "pipeline's inputs less 600 random catalog rows (seeds 0-2), drawn after the catalog rows that have a "
            "kept correlation are dropped, as in the study."
        ),
        sources=(
            "first_run: the first run's committed results at seis_studies cc0e0e5, picks from results/reference.json. "
            "first_seis_this_download: the results of first_seis_rerun.sh. this_run: this study's results. "
            "The GrowClust runs: scripts/checks/growclust_inputs.py."
        ),
        first_run=pipeline(first, json.loads((results / "reference.json").read_text())["raw"]),
        first_seis_this_download=pipeline(old, len(pd.read_pickle(old / "tables_scedc" / "picks.pkl"))),
        this_run=pipeline(results, json.loads((results / "input.json").read_text())["counts"]["picks"]),
        growclust_input_mixes=mixes,
        growclust_drop_600_catalog_rows=drops,
    )
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(*(Path(a) for a in sys.argv[1:5]))

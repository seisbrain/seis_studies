# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""Archive historical regression checks and compare overlapping result fields."""

from pathlib import Path
import json
import subprocess
import sys
import csv

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
# The previous run's results/ (seis_studies commit cc0e0e5, this study's
# results/ folder), copied to previous/results/ to recompute changes.csv.
OLD = STUDY / "previous/results"


def regression_checks():
    checks = {}
    for path in sorted((STUDY / "scripts/repro").glob("*.py")):
        print(path.name, flush=True)
        result = subprocess.run(
            [sys.executable, "-I", str(path)],
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        checks[path.stem] = result.stdout.splitlines()
        print(result.stdout)
    (OUT / "rechecks.json").write_text(json.dumps(checks, indent=2))


def fields(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k not in ("warnings", "warning_examples"):
                yield from fields(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from fields(v, f"{path}/{i}")
    else:
        yield path, obj


def read(path):
    if path.suffix == ".json":
        return dict(fields(json.loads(path.read_text())))
    with path.open() as stream:
        return {
            f"{r['event_id'].split('/')[-1]}/{key}": v
            for r in csv.DictReader(stream)
            for key, v in r.items()
            if key != "event_id"
        }


def compare(causes):
    with (OUT / "changes.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(["file", "field", "previous", "current", "interpretation"])
        # Some benchmarks were printed only on the previous page.
        for key, current in {
            "raw": load("input")["counts"]["picks"],
            "clean": load("cleaning")["picks"],
            "traces": load("cc_summary")["n_traces"],
            "catalog_pairs": load("pairs")["pairs"],
            "ph2dt_pairs": load("ph2dt")["pairs"],
            "read_seconds": load("input")["seconds"],
            "location_seconds": load("settings")["seconds"],
            "nll_seconds": load("nll_compare")["seconds"],
            "pair_seconds": load("pairs")["seconds"],
            "cc_seconds": load("cc_summary")["seconds"],
            "grow_minutes": load("relocation_summary")["grow_seconds"] / 60,
            "hypodd_seconds": load("relocation_summary")["hypodd_seconds"],
            "response_seconds": load("source_summary")["response_seconds"],
        }.items():
            if current != reference[key]:
                why = (
                    "Rerun timing. Machine load, implementation and processing batches can vary."
                    if key.endswith(("seconds", "minutes"))
                    else "Changed archived inputs, selection or locations. See raw XML count in input.json."
                )
                w.writerow(["index.qmd", key, reference[key], current, why])
        for path in sorted(OLD.glob("*")):
            if path.suffix not in (".json", ".csv") or not (OUT / path.name).exists():
                continue
            before, after = read(path), read(OUT / path.name)
            for key in sorted(before.keys() | after.keys()):
                a, b = before.get(key), after.get(key)
                if a == b:
                    continue
                why = causes.get(path.stem, "Unattributed change on the new wheel")
                if a is None or b is None:
                    why = "Field added or removed. " + why
                else:
                    try:
                        if abs(float(a) - float(b)) < 1e-10:
                            why = "Numerical precision"
                    except (ValueError, TypeError):
                        pass
                w.writerow([path.name, key, a, b, why])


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


regression_checks()

# Published headline values remain available even in a download without previous/.
reference = dict(
    horizontal=[0.102, 0.401, 1.019],
    depth=[-1.766, -0.019, 2.855],
    growclust=2596,
    hypodd=2611,
    kagan=28,
    ml=0.09313103625375585,
    mad=0.05297099458706156,
    raw=109414,
    clean=102295,
    traces=63667,
    magnitude_limit=1.0,
    read_seconds=128,
    cc_seconds=206,
    location_seconds=1.8,
    nll_seconds=16,
    grow_minutes=14,
    catalog_pairs=306705,
    ph2dt_pairs=17242,
    pair_seconds=11,
    hypodd_seconds=3.6,
    response_seconds=71,
)
(OUT / "reference.json").write_text(json.dumps(reference, indent=2))
loc = load("hypo_vs_scsn")
for key, metric in [("horizontal", "dh_km"), ("depth", "dz_km")]:
    lo, target, hi = reference[key]
    current = loc[metric]["0.5"]
    score(
        "SCSN " + key + " median",
        f"{target} ± 0.01 km",
        current,
        abs(round(current * 1000) - round(target * 1000)) <= 10,  # in whole metres
        "Previous median; the first page printed it to 0.01 km",
    )
rel = load("relocation_summary")
for name in ("growclust", "hypodd"):
    x = rel[name]["n_relocated"]
    score(
        name + " count",
        reference[name],
        x,
        x == reference[name],
        "Exact count. No spread reported.",
    )
angle = load("hash_scsn")["kagan_median"]
score(
    "Kagan median",
    "28° to nearest degree",
    angle,
    round(angle) == reference["kagan"],
    "Compare at the precision of the published headline. No uncertainty on the median.",
)
ml = load("source_summary")["ml"]["median_diff"]
score(
    "ML offset",
    "Within one previous MAD",
    ml,
    abs(ml - reference["ml"]) <= reference["mad"],
    "Previous median and MAD in reference.json",
)
(OUT / "acceptance.json").write_text(json.dumps(scores, indent=2))
if OLD.is_dir():
    compare(
        dict(
            hypo_vs_scsn="Different catalog snapshot or wheel. Origin and pick changes cannot be isolated.",
            nll_compare="Different source catalog or location inputs",
            dt_counts="Pair selection on refreshed locations and revised correlations",
            cc_summary="Different pick coverage, windows or mixed-rate handling",
            relocation_summary="Differential times and starting locations changed",
            relocator_comparison="Relocation inputs changed",
            hash_scsn="Changed GrowClust hypocentres or HASH inputs",
            hash_scsn_hypo="Changed Hypoinverse hypocentres or HASH inputs",
            hash_wf="Changed hypocentres or waveform decisions",
            polarity_compare="Refreshed picks and records, explicit onset override",
            mechanism_figs="Different eligible mechanisms and native axes",
            faulting_style="Different eligible mechanisms and native axes",
            source_summary="Refreshed records, raw clip screen, batched fits and updated distances",
            report_checks="Derived from revised locations, mechanisms or source fits",
            catalog_summary="Refreshed ComCat snapshot",
            swarm_cluster_SLA="Updated hypocentre selection and available windows",
        )
    )
else:
    print("previous/results not found: changes.csv not recomputed")

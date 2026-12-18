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

import pickle
import re
from seis.core.stations import StationLookup

sys.path.insert(0, str(Path(__file__).parent))
from common import load_inventory

hyp = load("hypo_summary")["free_terms"]
rms = hyp["rms_s_median"]
score("Station terms", "≤0.12 s", rms, rms <= 0.12, "Median free-depth Hypoinverse RMS")
dist = hyp["epicentre_shift_km_p5_50_95"][1]
score("Epicentres", "≤1.5 km", dist, dist <= 1.5, "Median against UUSS")
nll = load("report_checks")["nonlinloc_located_in_every_run"]
before, after = [nll[k]["rms_s_median"] for k in ("none", "terms")]
score(
    "Station codes",
    "RMS falls with the delays",
    [before, after],
    after < before,
    "NonLinLoc median RMS without and with terms, common events (s)",
)
cat = pickle.load(open(OUT / "hypo.pkl", "rb"))["catalogs"]["fixed_terms"]
p = cat.picks.query('time < "2013-01-01" and location=="01"').copy()
lookup = StationLookup(load_inventory())
p["position"] = [
    lookup.get(r.network, r.station, r.location, r.channel, r.time) is not None
    for r in p.itertuples()
]
orig = cat.origins[
    cat.origins.preferred & cat.origins.method_id.str.contains("hypoinverse")
]
arr = cat.arrivals[cat.arrivals.origin_id.isin(orig.resource_id)]
p["located_event"] = p.event_id.isin(orig.event_id)
p["arrival"] = p.resource_id.isin(arr.pick_id)
p[
    [
        "time",
        "network",
        "station",
        "location",
        "channel",
        "position",
        "located_event",
        "arrival",
    ]
].to_csv(OUT / "epoch_check.csv", index=False)
affected = p[p.station.isin(["GZU", "KLJ", "TCUT", "HLJ"])]
score(
    "Pre-2013 location 01",
    "Keep B2 picks",
    [int(affected.position.sum()), len(affected)],
    affected.position.all() and affected[affected.located_event].arrival.all(),
    "Station lookup and preferred Hypoinverse arrivals at the four B2 stations",
)
src = load("source_collapses")
for year, key in [(1995, "uu50109970"), (2000, "uu50194715")]:
    r = src[key]
    n = int(r["eh_channels_with_over_20_samples_at_max"].split()[0])
    score(
        str(year) + " EH clipping",
        "Flag all suspected clips",
        [r["flagged_near_peak"], n],
        r["flagged_near_peak"] == n,
        "Raw seis flags intersected with the previous >20 samples within 2% screen",
    )
mw = src["uu50194715"]["P_r_power_n_BH only"]["mw"]
score(
    "2000 broadband Mw",
    "4.27 ± 0.5",
    mw,
    abs(mw - 4.27) <= 0.5,
    "P, inverse-distance spreading",
)
warn = load("polarity_mechanisms")["warnings"]
ok = any(
    k == "PolarityCoverageWarning"
    and "almost all of one sign" in s
    and "50194715" in s
    and "50109970" in s
    for k, s in warn
)
score(
    "All-dilatational HASH",
    "Warn",
    ok,
    ok,
    "One-sign polarity warning naming both collapses",
)
rel = load("relocation_summary")
msg = next(
    s for k, s in rel["warnings"] if k == "TravelTimeWarning" and "above the top" in s
)
top = float(re.search(r"\((-?[0-9.]+) m", msg)[1])
frames = pickle.load(open(OUT / "relocation.pkl", "rb"))["results"]
n = int((frames["growclust"].depth < top).sum())
count = int(msg.split()[0])
# Scored against the input model's top, as in the first run; GrowClust warns against its
# own working top (the mean station elevation), which lies above it.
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
if OLD.is_dir():
    compare(
        dict(
            hypo_summary="Changed historical receiver lookup",
            hash_uu="Historical station fallback changes the polarity sample",
            polarity_mechanisms="Changed historical phase coverage and HASH inputs",
            polarity_per_event="Historical receiver fallback",
            relocation_summary="Mixed-rate correlations included",
            report_checks="Historical locations or mixed-rate relocation",
            source_collapses="Historical positions and raw clipping filter",
            source_summary="Raw clipping filter and historical arrivals",
            ml_seis="Historical receiver or raw clipping selection",
        )
    )
else:
    print("previous/results not found: changes.csv not recomputed")

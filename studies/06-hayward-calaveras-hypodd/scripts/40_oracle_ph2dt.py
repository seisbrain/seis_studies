# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracle of the catalog differential times: the original ph2dt on both examples.

ph2dt (HypoDD 2.1b, from SEIS_BIN_DIR, run as a black box: seis's HypoDD is clean room, and
the original's source is never read) runs each example's ph2dt.inp in a copy of the station
list and phase file that seis read. Its outputs are compared with the files the example ships
(written by an older build) and with seis's rows, recomputed as scripts/01_compare.py computes
them. Two pairs of example 2 come out with their events in the other order; an experiment
swaps the two events that tie at the same separation in the phase file and runs both again.
"""

from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import seis.locate.hypodd as hdd

sys.path.insert(0, str(Path(__file__).parent))
from phase_catalog import catalog_of  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
OUT = STUDY / "results"
EXAMPLES = {"Hayward": STUDY / "data/hypodd/example1", "Calaveras": STUDY / "data/hypodd/example2"}
BIN = Path(os.environ.get("SEIS_BIN_DIR", "")) / "ph2dt"
# Optional: the same programs built without optimisation (-O0; REPRODUCE.md), to check that the
# results do not depend on the build's -O3.
O0 = Path(os.environ.get("HYPODD_O0_BIN_DIR", "/nonexistent")) / "ph2dt"
if not BIN.is_file():
    raise SystemExit("set SEIS_BIN_DIR to the reference programs with ph2dt (seis's scripts/build_reference.sh with SEIS_HYPODD=ON)")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.item()) + "\n")


def seis_rows(path, phase_text=None):
    """seis's catalog differential times, as scripts/01_compare.py computes them, and the events."""
    options = hdd.io.read_ph2dt_inp(path / "ph2dt.inp")
    st = hdd.io.read_stations(path / options.pop("station_file"))
    st = st.rename(columns={"code": "station"}).assign(network="")
    phase_file = path / options.pop("phase_file")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the stations without coordinates (the study reports them)
        events, p = hdd.io.read_phase(text=phase_text or phase_file.read_text(), stations=st)
    t = hdd.ph2dt_differential_times(catalog_of(events, p), st, **options)
    t = t.assign(id_1=t.event_id_1.astype(int), id_2=t.event_id_2.astype(int))
    t = t.rename(columns={"travel_time_1": "tt_1", "travel_time_2": "tt_2"})
    return t[["id_1", "id_2", "station", "phase", "tt_1", "tt_2", "weight"]], events


def read_dt_ct(path):
    """The rows of a dt.ct: pair, station, phase, both travel times and the weight."""
    rows, pair = [], None
    for line in path.read_text().splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "#":
            pair = int(f[1]), int(f[2])
            continue
        rows.append((*pair, f[0], f[4], float(f[1]), float(f[2]), float(f[3])))
    return pd.DataFrame(rows, columns=["id_1", "id_2", "station", "phase", "tt_1", "tt_2", "weight"])


def read_events(path):
    """event.dat or event.sel as values."""
    cols = "date time lat lon depth mag eh ez rms id".split()
    return pd.read_csv(path, sep=r"\s+", header=None, names=cols, dtype={"date": str, "time": str})


def same_events(a, b):
    """The same events, the magnitude to the one decimal the bundled files print (the build here
    prints two) and every other column exactly."""
    rest = [c for c in a.columns if c != "mag"]
    return bool(a[rest].equals(b[rest]) and (np.abs(a.mag - b.mag) <= 0.05 + 1e-9).all())


def log_outliers(text):
    """The outliers ph2dt.log lists: station, both events, offset (km), both times."""
    rows = [line.split()[1:7] for line in text.splitlines() if line.startswith("Outlier:")]
    t = pd.DataFrame(rows, columns=["station", "id_1", "id_2", "separation_km", "tt_1", "tt_2"])
    return t.astype(dict(id_1=int, id_2=int, separation_km=float, tt_1=float, tt_2=float))


STATS = (  # the statistics of ph2dt.log
    "P-phase pairs total", "S-phase pairs total", "outliers", "phases at distances larger than MAXDIST",
    "P-phase pairs selected", "S-phase pairs selected", "weakly linked events", "linked event pairs",
    "average links per pair", "average offset (km) betw. linked events",
    "avg. offset (km) betw. strongly linked events", "max. offset (km) betw. strongly linked events")


def log_stats(text):
    """The statistics of a ph2dt.log, as printed (strings)."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*>\s*(.+?)\s*=\s*([-0-9.eE+]+)", line)
        if m and m.group(1) in STATS:
            out[m.group(1)] = m.group(2)
    return out


def same_printed(a, b):
    """Two printed numbers equal to the digits of the shorter one."""
    d = min(len(x.partition(".")[2]) for x in (a, b))
    return round(float(a), d) == round(float(b), d)


def run_ph2dt(src, tmp, name, phase_text=None, binary=BIN):
    """ph2dt in a copy of the example's ph2dt.inp, station list and phase file."""
    options = hdd.io.read_ph2dt_inp(src / "ph2dt.inp")
    run = Path(tmp) / name
    run.mkdir()
    for f in ("ph2dt.inp", options["station_file"], options["phase_file"]):
        shutil.copyfile(src / f, run / f)
    if phase_text is not None:
        (run / options["phase_file"]).write_text(phase_text)
    proc = subprocess.run([str(binary), "ph2dt.inp"], cwd=run, capture_output=True, text=True, timeout=600)
    if proc.returncode or not (run / "dt.ct").stat().st_size:
        raise RuntimeError(f"ph2dt failed in {name}: {proc.stderr[-500:]}")
    return run


def compare(seis, oracle):
    """seis's rows against the oracle's: ordered pairs, unordered pairs, and the rows one to one
    (a reversed pair's rows matched with the events and times swapped)."""
    key = ["id_1", "id_2", "station", "phase"]
    sp, op = set(zip(seis.id_1, seis.id_2)), set(zip(oracle.id_1, oracle.id_2))
    unordered = lambda s: {tuple(sorted(p)) for p in s}  # noqa: E731
    reversed_pairs = sorted(p for p in sp - op if (p[1], p[0]) in op)
    flip = seis[[(a, b) in set(reversed_pairs) for a, b in zip(seis.id_1, seis.id_2)]]
    swapped = seis.copy()
    swapped.loc[flip.index, ["id_1", "id_2", "tt_1", "tt_2"]] = flip[["id_2", "id_1", "tt_2", "tt_1"]].to_numpy()
    tables = []
    for t in (oracle.copy(), swapped):
        t["occurrence"] = t.groupby(key).cumcount()
        tables.append(t)
    common = tables[0].merge(tables[1], on=key + ["occurrence"], suffixes=("_oracle", "_seis"), validate="1:1")
    # dt.ct prints travel times to 1e-3 s and weights to 1e-4: compare each to its printed digit
    tt = np.maximum(np.abs(common.tt_1_oracle - common.tt_1_seis.round(3)),
                    np.abs(common.tt_2_oracle - common.tt_2_seis.round(3)))
    w = np.abs(common.weight_oracle - common.weight_seis.round(4))
    return dict(
        oracle_pairs=len(op), seis_pairs=len(sp), same_ordered_pairs=len(sp & op),
        same_unordered_pairs=len(unordered(sp) & unordered(op)), reversed_pairs=[list(p) for p in reversed_pairs],
        pairs_only_in_seis=len(unordered(sp) - unordered(op)), pairs_only_in_oracle=len(unordered(op) - unordered(sp)),
        oracle_rows=len(oracle), seis_rows=len(seis), rows_matched_one_to_one=len(common),
        rows_in_reversed_pairs=len(flip), largest_travel_time_difference_s=float(tt.max()),
        rows_same_printed_travel_times=int((tt < 5e-7).sum()), largest_weight_difference=float(w.max()),
        rows_same_printed_weight=int((w < 5e-9).sum()))


summary = json.loads((OUT / "summary.json").read_text())
report = {}
with tempfile.TemporaryDirectory() as tmp:
    for name, src in EXAMPLES.items():
        seis, events = seis_rows(src)
        # the same seis, the same rows: the study's summary of them
        s = summary[name]
        headers = [tuple(map(int, line.split()[1:3])) for line in (src / "dt.ct").read_text().splitlines()
                   if line.startswith("#")]
        pairs = set(zip(seis.id_1, seis.id_2))
        assert len(seis) == s["generated_rows"] and len(pairs) == s["generated_pairs"], name
        assert sorted(map(list, set(headers) - pairs)) == s["missing_pairs"], name
        assert sorted(map(list, pairs - set(headers))) == s["extra_pairs"], name
        # and the study's comparison of those rows with the bundled dt.ct: the same differences
        keys = ["id_1", "id_2", "station", "phase"]
        expected, mine = read_dt_ct(src / "dt.ct"), seis.assign(dt=seis.tt_1 - seis.tt_2)
        for t in (expected, mine):
            t["occurrence"] = t.groupby(keys).cumcount()
        common = expected.merge(mine, on=keys + ["occurrence"], validate="1:1", suffixes=("", "_seis"))
        assert len(common) == s["matched_rows"], name
        assert (common.dt - (common.tt_1 - common.tt_2)).abs().max() == s["max_error_s"], name
        assert (common.weight - common.weight_seis).abs().max() == s["max_weight_difference"], name

        run = run_ph2dt(src, tmp, name)
        oracle = read_dt_ct(run / "dt.ct")
        same_files = {f: (run / f).read_bytes() == (src / f).read_bytes() for f in ("dt.ct", "station.sel")}
        for f in ("event.dat", "event.sel"):
            same_files[f + " (values; magnitude to one decimal)"] = same_events(read_events(run / f), read_events(src / f))
        log, bundled_log = (run / "ph2dt.log").read_text(errors="replace"), (src / "ph2dt.log").read_text(errors="replace")
        lo, lb = log_stats(log), log_stats(bundled_log)
        same_files["ph2dt.log (statistics, to the digits of the shorter print)"] = lo.keys() == lb.keys() and all(
            same_printed(lo[k], lb[k]) for k in lo)
        same_files["ph2dt.log (outliers)"] = log_outliers(log).equals(log_outliers(bundled_log))
        if O0.is_file():  # the unoptimised build (optional): the same files?
            r0 = run_ph2dt(src, tmp, name + "-O0", binary=O0)
            for f in ("dt.ct", "station.sel", "event.dat", "event.sel"):
                same_files[f"{f}: unoptimised build (-O0), byte for byte as this one (-O3)"] = (
                    (r0 / f).read_bytes() == (run / f).read_bytes())

        selected = read_events(run / "event.sel").id
        linked = {*seis.id_1, *seis.id_2}
        report[name] = dict(
            bundled_outputs_reproduced=same_files,
            dt_ct=compare(seis, oracle),
            event_sel=dict(oracle=int(len(selected)), seis_linked=len(linked),
                           same=bool(set(selected) == linked)))

    # --- The two reversed pairs of example 2: a tie in separation -------------------------
    src = EXAMPLES["Calaveras"]
    seis, events = seis_rows(src)
    ev = events.set_index("id")
    reversed_pairs = report["Calaveras"]["dt_ct"]["reversed_pairs"]
    shared = sorted(set.intersection(*(set(p) for p in reversed_pairs)))
    assert len(shared) == 1, reversed_pairs
    centre = shared[0]
    others = sorted({e for p in reversed_pairs for e in p} - {centre})
    m_per_deg = 111.195  # ph2dt's flat projection at the pair's mean latitude (seis's PORTING.md)

    def separation(a, b):
        la, lb_ = ev.loc[a], ev.loc[b]
        dx = (la.longitude - lb_.longitude) * m_per_deg * np.cos(np.radians((la.latitude + lb_.latitude) / 2))
        return float(np.sqrt(dx ** 2 + ((la.latitude - lb_.latitude) * m_per_deg) ** 2 + ((la.depth - lb_.depth) / 1000) ** 2))

    # The neighbours of the shared event, nearest first: the events of its pairs
    linked = {b if a == centre else a for a, b in zip(seis.id_1, seis.id_2) if centre in (a, b)}
    ranking = sorted(linked, key=lambda e: separation(centre, e))
    tie = dict(event=centre, others=others, same_hypocentre=bool((ev.loc[others[0], ["latitude", "longitude", "depth"]]
                                                                  == ev.loc[others[1], ["latitude", "longitude", "depth"]]).all()),
               separations_km=[separation(centre, e) for e in others],
               rank_among_linked_neighbours=[ranking.index(e) + 1 for e in others], linked_neighbours=len(ranking),
               max_neighbors=summary["Calaveras"]["options"]["max_neighbors"],
               phase_file_order=others)
    # Swap the two tied events' blocks in the phase file: which pairs does each program write now?
    options = hdd.io.read_ph2dt_inp(src / "ph2dt.inp")
    text = (src / options["phase_file"]).read_text()
    blocks = re.split(r"(?m)^(?=#)", text)
    ids = [int(b.split()[-1]) if b.startswith("#") else None for b in (blk.splitlines()[0] if blk else "" for blk in blocks)]
    i, j = ids.index(others[0]), ids.index(others[1])
    blocks[i], blocks[j] = blocks[j], blocks[i]
    swapped = "".join(blocks)
    assert sorted(swapped.splitlines()) == sorted(text.splitlines())
    run = run_ph2dt(src, tmp, "swapped", swapped)
    o2 = read_dt_ct(run / "dt.ct")
    s2, _ = seis_rows(src, swapped)
    written = lambda t: sorted([int(a), int(b)] for a, b in set(zip(t.id_1, t.id_2)) if centre in (a, b) and {a, b} & set(others))  # noqa: E731
    tie["as_given"] = dict(oracle=written(read_dt_ct(EXAMPLES["Calaveras"] / "dt.ct")), seis=written(seis))
    tie["swapped"] = dict(oracle=written(o2), seis=written(s2), same_ordered_pairs_everywhere=bool(
        set(zip(o2.id_1, o2.id_2)) == set(zip(s2.id_1, s2.id_2))), comparison=compare(s2, o2))
    report["Calaveras"]["tie"] = tie

# Tolerances and verdicts: the printed digits of dt.ct (1e-3 s, 1e-4 weight), pairs one to one.
tol = {}
for name, r in report.items():
    d = r["dt_ct"]
    tol[name] = {
        "same ordered pairs": dict(tolerance=f"all {d['oracle_pairs']}", observed=d["same_ordered_pairs"],
                                   met=d["same_ordered_pairs"] == d["oracle_pairs"] == d["seis_pairs"]),
        "same unordered pairs": dict(tolerance=f"all {d['oracle_pairs']}", observed=d["same_unordered_pairs"],
                                     met=d["same_unordered_pairs"] == d["oracle_pairs"] == d["seis_pairs"]),
        "rows matched one to one": dict(tolerance=f"all {d['oracle_rows']}", observed=d["rows_matched_one_to_one"],
                                        met=d["rows_matched_one_to_one"] == d["oracle_rows"] == d["seis_rows"]),
        "travel times to the printed 1e-3 s": dict(tolerance=f"all {d['oracle_rows']}",
                                                   observed=d["rows_same_printed_travel_times"],
                                                   met=d["rows_same_printed_travel_times"] == d["oracle_rows"]),
        "weights to the printed 1e-4": dict(tolerance=f"all {d['oracle_rows']}", observed=d["rows_same_printed_weight"],
                                            met=d["rows_same_printed_weight"] == d["oracle_rows"]),
    }
report["tolerances"] = tol
# The verdict (CONTRIBUTING.md, "Oracles"): identical where every row and pair matches to the
# printed digit. A documented deviation (seis-hypodd PORTING.md, "Exact separation ties") where only
# pair order misses and the tie experiment accounts for every reversed pair: the two events are
# equidistant from the third, and with their phase-file blocks swapped each program writes the
# other's order.
missed = [(name, k) for name, t in tol.items() for k, v in t.items() if not v["met"]]
tie = report["Calaveras"]["tie"]
tie_explains = bool(
    tie["same_hypocentre"] and len(set(tie["separations_km"])) == 1
    and sorted(map(sorted, report["Calaveras"]["dt_ct"]["reversed_pairs"])) == sorted(map(sorted, tie["as_given"]["seis"]))
    and tie["swapped"]["oracle"] == tie["as_given"]["seis"] and tie["swapped"]["seis"] == tie["as_given"]["oracle"])
report["verdicts"] = {"ph2dt": "identical" if not missed else "differs: documented deviation"
                      if missed == [("Calaveras", "same ordered pairs")] and tie_explains else "differs: not explained"}
report["program"] = dict(binary="ph2dt", version=re.search(r"starting ph2dt \((.+?)\)", log).group(1))
save("oracle_ph2dt", report)
print(json.dumps({k: v["dt_ct"] for k, v in report.items() if "dt_ct" in v}, indent=1))
print(json.dumps(report["Calaveras"]["tie"], indent=1, default=str)[:3000])

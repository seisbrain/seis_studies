# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the chain, stage by stage on seis's own output from the stage before, then the
originals chained end to end (scripts/chain_oracle.py):

- response removal and band-pass: ObsPy 1.5.2, on the merged records and the original StationXML;
- picks: filterpicker 1.1.0 (a Python reimplementation of FilterPicker, not Lomax's program);
- association: PyOcto 0.2.2 and seis's `octo.compat`, which has its interface, on seis's picks;
- location: Hypoinverse 1.41 (hyp2000 from SEIS_BIN_DIR).

seis is rerun as scripts/01_bingham.py runs it and must reproduce the results it wrote; then once
more in its legacy modes (`pick.legacy`, `octo.compat`'s `legacy_pyocto`, `hypo.legacy`),
which undo its documented deviations from those originals, to isolate them.
"""

from pathlib import Path
import json
import os
import shutil
import sys
import tempfile
import warnings

import numpy as np
import obsplus
import obspy
import pandas as pd
from obspy.geodetics import gps2dist_azimuth
import seis
from seis import core, pick
import seis.associate.octo as octo
import seis.locate.hypoinverse as hypo

sys.path.insert(0, str(Path(__file__).parent))
import chain_oracle as co  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
DATA = STUDY / "data"
OUT = STUDY / "results"
if not (Path(os.environ.get("SEIS_BIN_DIR", "")) / "hyp2000").is_file():
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (hyp2000): seis's scripts/build_reference.sh")
if not (co.DOUBLE / "hyp2000").is_file():
    raise SystemExit("build the double-precision experiment first: bash scripts/39_build_hyp2000_double.sh")
assert co.ref_pyocto.available() and co.ref_pick.have_filterpicker110(), "pyocto==0.2.2 and filterpicker==1.1.0"
warnings.simplefilter("ignore")


def save(name, value):
    (OUT / f"{name}.json").write_text(json.dumps(
        value, indent=2, ensure_ascii=False, allow_nan=False,
        default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")


def distance(a, b, c, d):
    return gps2dist_azimuth(a, b, c, d)[0] / 1000


# --- seis, as scripts/01_bingham.py runs it -------------------------------------------------------
ds = obsplus.load_dataset("bingham_test")
inv = ds.station_client
root = DATA / "obsplus/bingham_test/waveforms"
records = obspy.Stream()
for path in sorted(root.rglob("*.mseed")):
    records += obspy.read(path, format="MSEED")
records.sort()
pieces = []
for tr in records:  # 01_bingham.py's merge of identical overlaps (it checked there are no conflicts)
    if pieces and pieces[-1].id == tr.id:
        a = pieces[-1]
        k = round((tr.stats.starttime - a.stats.starttime) * a.stats.sampling_rate)
        n = min(len(a) - k, len(tr))
        if n >= 0:
            pieces[-1] = a + tr
            continue
    pieces.append(tr)
st = seis.spool(obspy.Stream(pieces))
minimum = 4
zlim = (-3000, 20000)
vp = np.array([3400, 5900, 6400, 7500, 7900])
model = seis.LayeredModel(depth_min=np.array([0, 1400, 15500, 25400, 42000]) - 1500, vp=vp, vs=vp / 1.74)
response = dict(output="VEL", pre_filt=(.3, .6, 25, 40), water_level=60, zero_mean=False, taper=False)
band = dict(freqmin=2, freqmax=15, corners=4, zerophase=False)
association = dict(depth_min=zlim[0], depth_max=zlim[1], min_picks=minimum, min_p_picks=minimum)
# (A taper of 0.99 s has 100 samples at each end, those of ObsPy's max_length=1.)
vel = st.detrend("time").taper(time=(.99, "s")).remove_response(inv, **response).to_obspy().sort()
vertical = vel.select(component="Z")
filtered = seis.spool(vertical).tr.filter("bandpass", **band)
raw = pick.filterpicker(filtered).sort_values("time").reset_index(drop=True)
triggers = pd.read_csv(OUT / "triggers.csv", dtype={"location": str}, keep_default_na=False, parse_dates=["time"])
codes = ["network", "station", "location", "channel", "phase_hint"]
assert (raw[codes].to_numpy() == triggers[codes].to_numpy()).all()
assert (raw.time == triggers.time).all() and (raw.uncertainty == triggers.uncertainty).all()  # the study's picks
associations = octo.associate(raw, inv, model, **association).catalog
located = hypo.locate(associations, inv, model).catalog
# The study's assignments and predictions, every field as written.
cols = ["event_id", "network", "station", "location", "channel", "time", "phase_hint"]
assert associations.picks[cols].to_csv(index=False) == (OUT / "assigned.csv").read_text()
assert co.predictions_table(located).to_csv(index=False) == (OUT / "predictions.csv").read_text()
work = Path(tempfile.mkdtemp(prefix="seis-chain-"))  # the files of the originals

# --- Stage 1: response removal, ObsPy on the merged records and the original StationXML ---------
obspy_inv = obspy.Inventory()
for path in sorted((DATA / "obsplus/bingham_test/stations").glob("*.xml")):
    obspy_inv += obspy.read_inventory(str(path))
theirs = co.obspy_velocity(obspy.Stream([tr.copy() for tr in pieces]), obspy_inv, response)
response_rows = co.compare_traces(vel, theirs)
response_rows.to_csv(OUT / "oracle_response.csv", index=False)

# --- Stage 2: band-pass of seis's verticals ------------------------------------------------------
bandpass_rows = co.compare_traces(filtered.to_obspy(), co.obspy_bandpass(vertical, **band))
bandpass_rows.to_csv(OUT / "oracle_bandpass.csv", index=False)

# --- Stage 3: FilterPicker on seis's filtered verticals -----------------------------------------
picks = co.filterpicker(filtered.to_obspy())
assert (np.sort(picks.time[picks.source == "seis"]) == np.sort(triggers.time)).all()  # the study's picks
picks.to_csv(OUT / "oracle_picks.csv", index=False)
pick_summary = dict(default=co.compare_picks(picks, "seis", "filterpicker110"),
                    legacy=co.compare_picks(picks, "seis_legacy", "filterpicker110"))

# --- Stage 4: association of seis's picks -------------------------------------------------------
stage_octo = co.Associators(raw, inv, model, work, **association)
pyocto = stage_octo.pyocto()
octo_summary = dict(default=co.compare_octo(stage_octo.seis(), pyocto),
                    legacy=co.compare_octo(stage_octo.seis(legacy=True), pyocto),
                    # The study's own events: `octo.associate` makes its tables of travel times itself.
                    study=dict(co.compare_events(associations, stage_octo.catalog(pyocto)), input=co.STUDY_EVENTS),
                    stations=len(stage_octo.stations), picks=len(raw), time_before=stage_octo.settings["time_before"])
pyocto[0].assign(picks=pyocto[1].sort_values("pick_idx").groupby("event_idx").pick_idx.agg(list)).to_csv(
    OUT / "oracle_octo_events.csv", index=False)

# --- Stage 5: location of seis's catalog ----------------------------------------------------------
stage_files = work / "hyp2000"
stage_files.mkdir()
oracle_located = co.ref_hypo.locate(associations, inv, model, workdir=stage_files)
# `hypo.locate` takes the depths of the layers as below sea level, Hypoinverse the top of the model as at the
# stations: for the comparison seis has it there too, and the study's way against that shows what it does.
ground = co.below_stations(associations, inv, model)
hypo_rows, hypo_summary = co.compare_locations(ground, oracle_located)
hypo_rows.assign(mode="default").to_csv(OUT / "oracle_locations.csv", index=False)
legacy_located = hypo.legacy.locate(associations, inv, model).catalog
legacy_rows, legacy_summary = co.compare_locations(legacy_located, oracle_located)
_, study_summary = co.compare_locations(located, oracle_located)
_, datum_summary = co.compare_locations(located, ground)
# seis's reference wrapper writes rounded files: the pick times to Hypoinverse's phase cards (0.01 s; some
# traces start between samples of a 0.01 s grid), the trial hypocentre (the catalog's origin) to the archive
# header (0.01 s, 0.01 minute, 0.01 km), and the model to CRH files (0.001 km/s). seis takes the picks and the
# trial in full. So: both modes on the card times, with the header's trial, and with every input as hyp2000
# read it (seis-hypoinverse PORTING.md, "Reference inputs and the stop test").
FILE_RUNS = {"card times": ("times",), "card times and header trial": ("times", "trial"),
             "every input as read": co.FILE_INPUTS}
cards, *_ = co.as_read(associations, inv, model, stage_files, ("times",))
moved = (cards.picks.time - associations.picks.time).abs()
on_files, file_rows = co.on_files(associations, inv, model, oracle_located, stage_files, FILE_RUNS)
pd.concat([legacy_rows.assign(mode="legacy"), file_rows]).to_csv(OUT / "oracle_locations_experiments.csv", index=False)
# The original's own sensitivity to its trial, for the first event (15:10:58), which legacy mode ended
# elsewhere on the card times alone: the 81 header trials within one unit of the one it read, with both of
# seis's modes on the same files.
trials = co.header_trials(stage_files, 0, work / "trials")
trials.to_csv(OUT / "oracle_header_trials.csv", index=False)
# How far do pick times that all write the same phase cards move seis from the original's locations, per
# event and mode?
draws = co.on_moved_picks(cards, inv, model, oracle_located, seed=20130411)
draws.to_csv(OUT / "oracle_locations_card_draws.csv", index=False)
card_spread = {}
for (mode, event), g in draws.groupby(["mode", "event_id"]):
    quantities = ["horizontal", "depth", "time", "rms", "weight"]
    card_spread.setdefault(mode, {})[event] = dict(
        **{f"{k}_median": float(g[k].median()) for k in quantities},
        **{f"{k}_p95": float(g[k].quantile(0.95)) for k in quantities},
        seis_rms_min=float(g.seis_rms.min()), seis_rms_max=float(g.seis_rms.max()),
        draws_rms_beyond_test=int((g.rms > co.HYPO_TOLERANCE["rms"]).sum()),
        draws_within_test_quantities=co.ORIGIN,
        draws_within_test=int(np.logical_and.reduce([g[k] <= co.HYPO_TOLERANCE[k] for k in co.ORIGIN]).sum()))
arrivals = pd.concat([co.arrivals_table(catalog, oracle_located).assign(mode=mode) for mode, catalog in {
    "default": ground, "legacy": legacy_located, "default, card times": co.below_stations(cards, inv, model),
    "legacy, card times": hypo.legacy.locate(cards, inv, model).catalog}.items()])
arrivals.to_csv(OUT / "oracle_arrivals.csv", index=False)


def location_verdict(summary, mode):
    """The location tolerances of seis's Python oracle test, and for weights also those of
    seis-hypoinverse's own differential tests (for readings on the residual taper); the verdict is that
    of the runs on every input as hyp2000 read it (chain_oracle.files_verdict)."""
    rows = arrivals[arrivals["mode"] == mode]
    beyond = rows[rows.weight_difference > co.HYPO_TOLERANCE["weight"]]
    taper = co.WEIGHT_TOLERANCE["legacy" if mode.startswith("legacy") else "default"]
    failed = [k for k, ok in summary["within"].items() if not ok]
    return dict(failed=failed, weights_beyond_test=beyond[["event_id", "station", "seis_residual", "oracle_residual",
                                                          "seis_weight", "oracle_weight", "seis_rms", "oracle_rms",
                                                          "seis_residual_in_rms"]].to_dict("records"),
                weight_tolerance_differential_tests=taper,
                weights_within_differential_tests=bool(rows.weight_difference.max() <= taper),
                **(co.files_verdict(on_files, mode.split(",")[0]) if mode.endswith("card times")
                   else dict(input=co.SEIS_TIMES)))


# --- End to end: ObsPy -> filterpicker 1.1.0 -> PyOcto -> Hypoinverse ----------------------------
e2e_filtered = co.obspy_bandpass(theirs.select(component="Z"), **band)
e2e_picks = co.picks_table(co.filterpicker(e2e_filtered), "filterpicker110")
chain = co.Associators(e2e_picks, inv, model, work / "chain", **association)
e2e_events = chain.catalog(chain.pyocto())
e2e_located = co.ref_hypo.locate(e2e_events, inv, model)
reviewed = pd.read_csv(OUT / "reviewed.csv", parse_dates=["time"])
reference = pd.read_csv(OUT / "reference.csv", parse_dates=["time"])


def nearest(candidates):
    """01_bingham.py's one-to-one pairing, closest first."""
    used, pairs = set(), {}
    for _, i, j in sorted(candidates):
        if i not in pairs and j not in used:
            pairs[i] = j
            used.add(j)
    return pairs


def scores(catalog):
    """01_bingham.py's scoring of a located catalog: events paired one to one by origin time within 2 s, then
    the reviewed P picks of each pair matched by station within 1 s; the acceptance's medians."""
    pred, assigned = hypo.origin_table(catalog).query("preferred"), catalog.picks
    pairs = nearest((abs((r.time - p.time).total_seconds()), i, j) for i, r in reference.iterrows()
                    for j, p in pred.iterrows() if abs((r.time - p.time).total_seconds()) <= 2)
    found = sorted(reference.loc[i, "event_id"] for i in pairs)
    mapping = {pred.loc[j, "event_id"]: reference.loc[i, "event_id"] for i, j in pairs.items()}
    matches = pd.DataFrame([dict(dt=(p.time - r.time).total_seconds(), horizontal=co.metres(r, p) / 1000,
                                 vertical=(p.depth - r.depth) / 1000)
                            for r, p in ((reference.loc[i], pred.loc[j]) for i, j in pairs.items())])
    candidates = []
    for i, r in reviewed.iterrows():
        for j, p in assigned[(assigned.network == r.network) & (assigned.station == r.station)].iterrows():
            if mapping.get(p.event_id) == r.event_id:
                candidates.append((abs((p.time - r.time).total_seconds()), i, j))
    selection = nearest(c for c in candidates if c[0] <= 1)
    errors = [(assigned.loc[j, "time"] - reviewed.loc[i, "time"]).total_seconds() for i, j in selection.items()]
    matched_picks = sorted((reviewed.loc[i, "event_id"], reviewed.loc[i, "station"], str(assigned.loc[j, "time"]))
                           for i, j in selection.items())
    return dict(found=found, matched_pick_list=matched_picks,
                located=len(pred), matched_events=len(pairs), extra_events=len(pred) - len(pairs),
                associated=len(assigned), matched_picks=len(errors),
                median_abs_pick_error=float(np.median(np.abs(errors))) if errors else None,
                median_abs_time=float(matches.dt.abs().median()) if len(matches) else None,
                median_horizontal_km=float(matches.horizontal.median()) if len(matches) else None,
                median_abs_vertical_km=float(matches.vertical.abs().median()) if len(matches) else None)


# The experiment: seis's own chain with FilterPicker in legacy mode (1.1.0's picks), to separate
# the picker's documented differences from the rest of the chain: the same picks as the originals'
# chain? the same events? and Hypoinverse on that chain's catalog, stage by stage.
legacy_picks = pick.legacy.filterpicker(filtered).sort_values("time").reset_index(drop=True)
legacy_events = octo.associate(legacy_picks, inv, model, **association).catalog
key = ["network", "station", "location", "channel", "time", "uncertainty"]
same_picks = legacy_picks[key].equals(e2e_picks[key])
same_events = co.by_station_and_time(legacy_events).keys() == co.by_station_and_time(e2e_events).keys()
chain_files = work / "hyp2000-originals-picks"
chain_files.mkdir()
legacy_chain_oracle = co.ref_hypo.locate(legacy_events, inv, model, workdir=chain_files)
chain_on_files, _ = co.on_files(legacy_events, inv, model, legacy_chain_oracle, chain_files, FILE_RUNS)
_, legacy_chain_summary = co.compare_locations(co.below_stations(legacy_events, inv, model), legacy_chain_oracle)
end_to_end = dict(seis=scores(located), oracles=scores(e2e_located),
                  seis_legacy_picks=scores(hypo.locate(legacy_events, inv, model).catalog),
                  oracle_picks=len(e2e_picks), oracle_events=len(e2e_events.events),
                  legacy_picks_equal_oracle_chain_picks=same_picks,
                  legacy_chain_events_equal_oracle_chain_events=same_events,
                  legacy_chain_location=legacy_chain_summary,
                  legacy_chain_location_input=co.SEIS_TIMES, legacy_chain_on_files=chain_on_files,
                  legacy_chain_verdict=co.files_verdict(chain_on_files, "default"),
                  legacy_chain_legacy_mode_verdict=co.files_verdict(chain_on_files, "legacy"))
e = end_to_end
e["same_events_found"] = e["oracles"]["found"] == e["seis_legacy_picks"]["found"]
e["same_matched_picks"] = e["oracles"]["matched_pick_list"] == e["seis_legacy_picks"]["matched_pick_list"]
e["missed_by_oracles_found_by_seis"] = sorted(set(e["seis"]["found"]) - set(e["oracles"]["found"]))
study_score = json.loads((OUT / "score.json").read_text())
assert e["seis"]["matched_picks"] == study_score["matched"]  # the same scoring as the study's
assert sorted(set(reference.event_id) - set(e["seis"]["found"])) == sorted(study_score["missed"])

# --- Tolerances, observed values and verdicts ----------------------------------------------------
def within(observed, tolerance):
    return ("identical" if observed == 0 else
            "agrees within tolerance" if observed <= tolerance else "differs: not explained")


lp, od = pick_summary["legacy"], octo_summary["default"]
summary = dict(
    oracles=dict(response="ObsPy 1.5.2", picks="filterpicker 1.1.0 (Bagagli's NumPy reimplementation of FilterPicker)",
                 association="PyOcto 0.2.2", location="Hypoinverse 1.41 (hyp2000, seis's vendor/, line endings only)"),
    response=dict(tolerance=1e-9, traces=len(response_rows), observed=float(response_rows.relative.max()),
                  identical_samples=int(response_rows.identical.sum()), samples=int(response_rows.samples.sum()),
                  verdict=within(float(response_rows.relative.max()), 1e-9)),
    bandpass=dict(tolerance=1e-11, traces=len(bandpass_rows), observed=float(bandpass_rows.relative.max()),
                  identical_samples=int(bandpass_rows.identical.sum()), samples=int(bandpass_rows.samples.sum()),
                  verdict=within(float(bandpass_rows.relative.max()), 1e-11)),
    filterpicker=dict(pick_summary,
                      verdict="differs: documented deviation (seis-pick PORTING.md, FilterPicker differences 1-5)",
                      legacy_verdict="identical" if lp["seis_legacy"] == lp["filterpicker110"] == lp["same_sample"]
                      == lp["same_band"] == lp["same_uncertainty"] else "differs: not explained"),
    octo=dict(octo_summary, compared="octo.compat with PyOcto, on the same files of travel times",
              verdict="identical" if od["identical"] == od["seis_events"] == od["oracle_events"]
              and od["residual"] == 0 else "differs: not explained"),
    hypoinverse=dict(default=dict(hypo_summary, **location_verdict(hypo_summary, "default")),
                     legacy=dict(legacy_summary, **location_verdict(legacy_summary, "legacy")),
                     **{name: dict(on_files[run], **location_verdict(on_files[run], run_mode)) for name, run, run_mode in (
                         ("cards", "card times, default", "default, card times"),
                         ("cards_legacy", "card times, legacy", "legacy, card times"))},
                     picks_moved_to_card_times=int((moved > pd.Timedelta(0)).sum()), picks=len(moved),
                     largest_move=moved.max().total_seconds(),
                     layers_below_sea_level_vs_below_stations=datum_summary,
                     study=dict(study_summary, input=co.STUDY_PLACES + ", so no verdict"),
                     depth_uncertainty_km={
                         name: (hypo.origin_table(c).query("preferred").set_index("event_id").depth_uncertainty / 1000).to_dict()
                         for name, c in {"study": located, "layers from the stations": ground, "original": oracle_located}.items()},
                     card_precision_spread=card_spread,
                     on_files=on_files, header_trials=co.summarize_trials(trials)),
    end_to_end=end_to_end,
    settings=dict(response=response, taper=dict(max_percentage=0.05, type="hann", max_length=1), band=band,
                  association=association, octo=dict(octo.SETTINGS),
                  pyocto_model=f"files of travel times in the model's layers by seis's octo.compat, {stage_octo.DELTA} km apart, as PyOcto's "
                               f"{stage_octo.kind}, tolerance 2 s",
                  hypoinverse=dict(hypo.SETTINGS)),
)
summary["verdict"] = co.worst_verdict(
    response=summary["response"]["verdict"], bandpass=summary["bandpass"]["verdict"],
    picks=summary["filterpicker"]["verdict"], picks_legacy=summary["filterpicker"]["legacy_verdict"],
    association=summary["octo"]["verdict"],
    location=summary["hypoinverse"]["cards"]["verdict"], legacy_location=summary["hypoinverse"]["cards_legacy"]["verdict"],
    end_to_end=summary["end_to_end"]["legacy_chain_verdict"]["verdict"],
    end_to_end_legacy=summary["end_to_end"]["legacy_chain_legacy_mode_verdict"]["verdict"])
# An experiment on inputs the study does not have, with a verdict of its own: both programs from the
# moved header trials.
summary["moved_inputs_verdict"] = co.worst_verdict(header_trials=summary["hypoinverse"]["header_trials"]["verdict"])
save("oracle_comparison", summary)
shutil.rmtree(work)
print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=1, default=str)[:6000])

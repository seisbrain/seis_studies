# Part of seis_studies, https://github.com/seisbrain/seis_studies
# SPDX-License-Identifier: GPL-3.0-only
"""The oracles of the chain, stage by stage on seis's own output from the stage before, then the
originals chained end to end (scripts/chain_oracle.py):

- response removal and band-pass: ObsPy 1.5.2, on the merged records and the original StationXML;
- picks: filterpicker 1.1.0 (a Python reimplementation of FilterPicker, not Lomax's program);
- association: PyOcto 0.2.2 on the stations, picks, station tables and settings seis's Octo
  passed on;
- location: Hypoinverse 1.41 (hyp2000 from SEIS_BIN_DIR).

seis is rerun as scripts/01_bingham.py runs it and must reproduce the results it wrote; then once
more in its legacy modes (`legacy_filterpicker110`, `legacy_pyocto`, `legacy_hypoinverse141`),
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
from seis.core import velocity
import seis.associate.octo as octo
import seis.locate.hypoinverse as hypo

sys.path.insert(0, str(Path(__file__).parent))
import chain_oracle as co  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
DATA = STUDY / "data"
OUT = STUDY / "results"
if not (Path(os.environ.get("SEIS_BIN_DIR", "")) / "hyp2000").is_file():
    raise SystemExit("set SEIS_BIN_DIR to seis's reference programs (hyp2000): seis's scripts/build_reference.sh")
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
model = velocity.layered_model(np.array([0, 1400, 15500, 25400, 42000]) - 1500, vp, vp / 1.74)
table = octo.station_tables(model, inv, max_distance=200000, depth_range=zlim)
response = dict(output="VEL", pre_filt=(.3, .6, 25, 40), water_level=60, zero_mean=False, taper=False)
band = dict(freqmin=2, freqmax=15, corners=4, zerophase=False)
association = dict(depth_range=zlim, min_picks=minimum, min_p_picks=minimum, min_s_picks=0, min_p_and_s_picks=0)
# (A taper of 0.99 s has 100 samples at each end, those of ObsPy's max_length=1.)
vel = co.as_obspy(st.detrend("time").taper(time=(.99, "s")).remove_response(inv, **response)).sort()
vertical = vel.select(component="Z")
filtered = seis.spool(vertical).tr.filter("bandpass", **band)
raw = pick.filterpicker(filtered).sort_values("time").reset_index(drop=True)
triggers = pd.read_csv(OUT / "triggers.csv", dtype={"location": str}, keep_default_na=False)
codes = ["network", "station", "location", "channel", "phase_hint"]
assert len(raw) == len(triggers) and (raw[codes].astype(str).to_numpy() == triggers[codes].to_numpy()).all()
assert (raw.time.to_numpy() == pd.to_datetime(triggers.time).to_numpy()).all()  # the study's picks
work = Path(tempfile.mkdtemp(prefix="seis-octo-"))  # PyOcto's table files
recorder = co.Octo(work)
with recorder.record():
    associations = octo.associate(raw, inv, table, **association)
catalog = core.to_catalog(associations)
located = hypo.locate(catalog, inv, model)
# The study's predictions and assignments, every field as written (the same CSV text).
assert co.predictions_table(located, catalog, minimum).to_csv(index=False) == (OUT / "predictions.csv").read_text()
cols = ["event_id", "network", "station", "location", "channel", "time", "phase_hint"]
assert associations.picks[cols].reset_index(drop=True).to_csv(index=False) == (OUT / "assigned.csv").read_text()

# --- Stage 1: response removal, ObsPy on the merged records and the original StationXML ---------
obspy_inv = obspy.Inventory()
for path in sorted((DATA / "obsplus/bingham_test/stations").glob("*.xml")):
    obspy_inv += obspy.read_inventory(str(path))
theirs = co.obspy_velocity(obspy.Stream([tr.copy() for tr in pieces]), obspy_inv, response)
response_rows = co.compare_traces(vel, theirs)
response_rows.to_csv(OUT / "oracle_response.csv", index=False)

# --- Stage 2: band-pass of seis's verticals ------------------------------------------------------
bandpass_rows = co.compare_traces(co.as_obspy(filtered), co.obspy_bandpass(vertical, **band))
bandpass_rows.to_csv(OUT / "oracle_bandpass.csv", index=False)

# --- Stage 3: FilterPicker on seis's filtered verticals -----------------------------------------
picks = co.filterpicker(co.as_obspy(filtered))
seis_picks = picks[picks.source == "seis"]
assert (np.sort(seis_picks.time.to_numpy()) == np.sort(pd.to_datetime(triggers.time).to_numpy())).all()  # the same picks as the study's
picks.to_csv(OUT / "oracle_picks.csv", index=False)
pick_summary = dict(default=co.compare_picks(picks, "seis", "filterpicker110"),
                    legacy=co.compare_picks(picks, "seis_legacy", "filterpicker110"))

# --- Stage 4: association of seis's picks -------------------------------------------------------
oracle_octo = co.Octo(work)
with oracle_octo.pyocto():
    octo.associate(raw, inv, table, **association)
legacy_octo = co.Octo(work)
with legacy_octo.record():
    octo.associate(raw, inv, table, legacy_pyocto=True, **association)
octo_summary = dict(default=co.compare_octo(recorder.calls[0]["out"], oracle_octo.calls[0]["out"]),
                    legacy=co.compare_octo(legacy_octo.calls[0]["out"], oracle_octo.calls[0]["out"]),
                    stations=len(recorder.calls[0]["ids"]), picks=len(raw),
                    time_before=float(recorder.calls[0]["kwargs"]["time_before"]))
co.octo_events(oracle_octo.calls[0]["out"]).assign(picks=lambda d: d.picks.map(sorted)).to_csv(
    OUT / "oracle_octo_events.csv", index=False)

# --- Stage 5: location of seis's catalog ----------------------------------------------------------
stage_files = work / "hyp2000"
stage_files.mkdir()
oracle_located = co.hypoinverse(catalog, inv, model, workdir=stage_files)
hypo_rows, hypo_summary = co.compare_locations(located, oracle_located)
legacy_located_stage = hypo.locate(catalog, inv, model, legacy_hypoinverse141=True)
legacy_rows, legacy_summary = co.compare_locations(legacy_located_stage, oracle_located)
# The experiment: seis's oracle wrapper writes the picks to Hypoinverse's phase cards to 0.01 s
# (the cards' precision); seis locates them as they are, and some traces start between samples of
# a 0.01 s grid. seis, both modes, on the times Hypoinverse read from the cards.
cards = co.on_cards(catalog)
moved = [abs(a.time - b.time) for e, f in zip(catalog, cards) for a, b in zip(e.picks, f.picks)]
cards_located = hypo.locate(cards, inv, model)
cards_legacy_located = hypo.locate(cards, inv, model, legacy_hypoinverse141=True)
cards_rows, cards_summary = co.compare_locations(cards_located, oracle_located)
cards_legacy_rows, cards_legacy_summary = co.compare_locations(cards_legacy_located, oracle_located)
# The cards are not the only input seis's reference wrapper rounds. It also writes the trial
# hypocentre (the catalog's origin) to the archive header, to 0.01 s, 0.01 minute and 0.01 km, and the
# model to CRH files, to 0.001 km/s. seis starts from the catalog's trial in full. So: both modes on the
# card times with the header's trial, and with every input as hyp2000 read it, and where each program's
# iterations stop (seis-hypoinverse PORTING.md, "Reference inputs and the stop test").
FILE_RUNS = {"card times": ("times",), "card times and header trial": ("times", "trial"),
             "every input as read": tuple(co.FILE_INPUTS)}


def on_hypoinverse_files(cat, theirs, workdir):
    """Both modes of seis on hyp2000's inputs in `workdir` against its locations `theirs`: the summary of
    each run, and the events' rows of those that go beyond the card times."""
    out, per_event = dict(oracle_iterations=co.stop_iterations(workdir)), []
    for name, inputs in FILE_RUNS.items():
        for mode in ("default", "legacy"):
            located_, iterations = co.locate_on_files(cat, inv, model, workdir, inputs=inputs,
                                                      legacy_hypoinverse141=mode == "legacy")
            rows, s = co.compare_locations(located_, theirs)
            out[f"{name}, {mode}"] = dict(s, iterations=iterations)
            if name != "card times":  # (cards_rows and cards_legacy_rows already hold those)
                per_event.append(rows.assign(mode=f"{mode}, {name}", iterations=iterations,
                                             oracle_iterations=out["oracle_iterations"]))
    return out, per_event


on_files, file_rows = on_hypoinverse_files(catalog, oracle_located, stage_files)
hypo_rows.assign(mode="default").to_csv(OUT / "oracle_locations.csv", index=False)
pd.concat([legacy_rows.assign(mode="legacy"), cards_rows.assign(mode="default, card times"),
           cards_legacy_rows.assign(mode="legacy, card times"), *file_rows]).to_csv(
    OUT / "oracle_locations_experiments.csv", index=False)
# The original's own sensitivity to its trial, for the event legacy mode ends elsewhere on the card
# times (15:10:58): the 81 header trials within one unit of the one it read, with both of seis's modes on
# the same files.
(main_row,) = np.flatnonzero(cards_legacy_rows.time > 0.1)
trials = co.header_trials(stage_files, int(main_row))
trials.to_csv(OUT / "oracle_header_trials.csv", index=False)
trial_moves = co.trial_moves(catalog, stage_files, int(main_row))
# How far do pick times that all write the same phase cards (card time plus a uniform offset of at
# most 0.005 s, 100 seeded draws) move seis from the original's locations, per event and mode?
rng = np.random.default_rng(20130411)
draws = []
for k in range(100):
    draw = cards.replace(events=[e.replace(picks=[q.replace(time=q.time + float(rng.uniform(-0.005, 0.005)))
                                                  for q in e.picks]) for e in cards])
    for mode in ("default", "legacy"):
        rows, _ = co.compare_locations(hypo.locate(draw, inv, model, legacy_hypoinverse141=mode == "legacy"),
                                       oracle_located)
        draws.append(rows.assign(mode=mode, draw=k))
draws = pd.concat(draws, ignore_index=True)
draws.to_csv(OUT / "oracle_locations_card_draws.csv", index=False)
card_spread = {}
for (mode, event), g in draws.groupby(["mode", "event_id"]):
    card_spread.setdefault(mode, {})[event] = dict(
        **{f"{k}_median": float(g[k].median()) for k in ("horizontal", "depth", "time", "rms", "weight")},
        **{f"{k}_p95": float(g[k].quantile(0.95)) for k in ("horizontal", "depth", "time", "rms", "weight")},
        seis_rms_min=float(g.seis_rms.min()), seis_rms_max=float(g.seis_rms.max()),
        draws_rms_beyond_test=int((g.rms > co.HYPO_TOLERANCE["rms"]).sum()),
        draws_within_test_quantities=["horizontal", "depth", "time", "rms"],
        draws_within_test=int(((g.horizontal <= co.HYPO_TOLERANCE["horizontal"]) & (g.depth <= co.HYPO_TOLERANCE["depth"])
                               & (g.time <= co.HYPO_TOLERANCE["time"]) & (g.rms <= co.HYPO_TOLERANCE["rms"])).sum()))
arrivals = pd.concat([co.arrivals_table(located, oracle_located).assign(mode="default"),
                      co.arrivals_table(legacy_located_stage, oracle_located).assign(mode="legacy"),
                      co.arrivals_table(cards_located, oracle_located).assign(mode="default, card times"),
                      co.arrivals_table(cards_legacy_located, oracle_located).assign(mode="legacy, card times")])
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
e2e_filtered = theirs.select(component="Z").copy().filter("bandpass", **band)
e2e_picks = co.picks_table(co.filterpicker(e2e_filtered).query("source == 'filterpicker110'"), "filterpicker110")
chain = co.Octo(work)
with chain.pyocto():
    e2e_events = octo.associate(e2e_picks, inv, table, **association)
e2e_catalog = core.to_catalog(e2e_events)
e2e_located = co.hypoinverse(e2e_catalog, inv, model)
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


def scores(located, events):
    """01_bingham.py's scoring of a located catalog and its event tables: events paired one to one
    by origin time within 2 s, then the reviewed P picks of each pair matched by station within
    1 s; the acceptance's medians."""
    new = []
    for e in located:
        o = e.preferred_origin()
        if o is not None and o.method_id is not None and o.method_id.id.endswith("hypoinverse"):
            new.append(dict(event_id=str(e.resource_id), time=pd.Timestamp(o.time.datetime), lat=o.latitude,
                            lon=o.longitude, depth=o.depth / 1000))
    pred = pd.DataFrame(new)
    pairs = nearest((abs((r.time - p.time).total_seconds()), i, j) for i, r in reference.iterrows()
                    for j, p in pred.iterrows() if abs((r.time - p.time).total_seconds()) <= 2)
    found = sorted(reference.loc[i, "event_id"] for i in pairs)
    mapping = {pred.loc[j, "event_id"]: reference.loc[i, "event_id"] for i, j in pairs.items()}
    matches = pd.DataFrame([dict(dt=(pred.loc[j, "time"] - reference.loc[i, "time"]).total_seconds(),
                                 horizontal=distance(reference.loc[i, "latitude"], reference.loc[i, "longitude"],
                                                     pred.loc[j, "lat"], pred.loc[j, "lon"]),
                                 vertical=pred.loc[j, "depth"] - reference.loc[i, "depth"] / 1000)
                            for i, j in pairs.items()])
    assigned = events.picks.assign(time=lambda d: pd.to_datetime(d.time))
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
legacy_picks = pick.filterpicker(filtered, legacy_filterpicker110=True).sort_values("time").reset_index(drop=True)
legacy_events = octo.associate(legacy_picks, inv, table, **association)
legacy_catalog = core.to_catalog(legacy_events)
legacy_located = hypo.locate(legacy_catalog, inv, model)
key = ["network", "station", "location", "channel", "time", "uncertainty"]
same_picks = legacy_picks[key].reset_index(drop=True).equals(e2e_picks[key].reset_index(drop=True))


def event_sets(events):
    """Each event's picks as sorted (station, time) pairs."""
    return sorted(sorted(zip(g.station, g.time.astype(str), strict=True)) for _, g in events.picks.groupby("event_id"))


chain_files = work / "hyp2000-originals-picks"
chain_files.mkdir()
legacy_chain_oracle = co.hypoinverse(legacy_catalog, inv, model, workdir=chain_files)
chain_on_files, _ = on_hypoinverse_files(legacy_catalog, legacy_chain_oracle, chain_files)
_, legacy_chain_summary = co.compare_locations(legacy_located, legacy_chain_oracle)
_, legacy_chain_cards_summary = co.compare_locations(hypo.locate(co.on_cards(legacy_catalog), inv, model),
                                                     legacy_chain_oracle)
end_to_end = dict(seis=scores(located, associations), oracles=scores(e2e_located, e2e_events),
                  seis_legacy_picks=scores(legacy_located, legacy_events),
                  oracle_picks=len(e2e_picks), oracle_events=len(e2e_catalog),
                  legacy_picks_equal_oracle_chain_picks=bool(same_picks),
                  legacy_chain_events_equal_oracle_chain_events=event_sets(legacy_events) == event_sets(e2e_events),
                  legacy_chain_location=legacy_chain_summary, legacy_chain_location_cards=legacy_chain_cards_summary,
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


fp = pick_summary["default"]
summary = dict(
    oracles=dict(response="ObsPy 1.5.2", picks="filterpicker 1.1.0 (Bagagli's NumPy reimplementation of FilterPicker)",
                 association="PyOcto 0.2.2", location="Hypoinverse 1.41 (hyp2000, seis a7a8943 vendor/, line endings only)"),
    response=dict(tolerance=1e-9, traces=len(response_rows), observed=float(response_rows.relative.max()),
                  identical_samples=int(response_rows.identical.sum()), samples=int(response_rows.samples.sum()),
                  verdict=within(float(response_rows.relative.max()), 1e-9)),
    bandpass=dict(tolerance=1e-11, traces=len(bandpass_rows), observed=float(bandpass_rows.relative.max()),
                  identical_samples=int(bandpass_rows.identical.sum()), samples=int(bandpass_rows.samples.sum()),
                  verdict=within(float(bandpass_rows.relative.max()), 1e-11)),
    filterpicker=dict(pick_summary, uncertainty_tolerance=1e-12,
                      verdict="differs: documented deviation (seis-pick PORTING.md, FilterPicker differences 1-5)",
                      legacy_verdict="identical" if pick_summary["legacy"]["same_sample"] == fp["filterpicker110"]
                      == pick_summary["legacy"]["same_uncertainty"] == pick_summary["legacy"]["same_band"]
                      == pick_summary["legacy"]["seis_legacy"] else "differs: not explained"),
    octo=dict(octo_summary, verdict="identical" if octo_summary["default"]["identical"] == octo_summary["default"]["seis_events"]
              == octo_summary["default"]["oracle_events"] and octo_summary["default"]["residual"] == 0
              else "differs: not explained"),
    hypoinverse=dict(default=dict(hypo_summary, **location_verdict(hypo_summary, "default")),
                     legacy=dict(legacy_summary, **location_verdict(legacy_summary, "legacy")),
                     cards=dict(cards_summary, **location_verdict(cards_summary, "default, card times")),
                     cards_legacy=dict(cards_legacy_summary, **location_verdict(cards_legacy_summary, "legacy, card times")),
                     picks_moved_to_card_times=int(sum(m > 0 for m in moved)), picks=len(moved),
                     largest_move=float(max(moved)),
                     depth_uncertainty_km=[float(e.preferred_origin().depth_errors.uncertainty) / 1000 for e in located],
                     card_precision_spread=card_spread,
                     on_files=on_files, header_trial=trial_moves, header_trials=co.summarize_trials(trials)),
    end_to_end=end_to_end,
    settings=dict(response=response, taper=dict(max_percentage=0.05, type="hann", max_length=1), band=band,
                  filterpicker=dict(pick.DEFAULTS["filterpicker"]), association=association,
                  pyocto_model="seis's station tables of the model (octo.station_tables, plfd eikonal, 1000 m), "
                               "as PyOcto's StationSpecificVelocityModel1D directory, tolerance 2 s",
                  hypoinverse=dict(hypo.DEFAULTS)),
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
